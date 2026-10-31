"""
Tests for layout.pdk: reading ``layout.pdk.element/2`` files and building them as components.

Element files are written by hand (:func:`tests.pdk.conftest.write_element`), so the reader
is tested independently of photonicspipeline's writer.
"""

import json

import pytest

from layout import pdk
from tests.pdk.conftest import GRATING, ribbons, write_element


def test_read_element_returns_the_payload(tmp_lib):
    write_element(tmp_lib, "dc_1550nm_magic_f700_TE", ribbons([-0.675, 0.675]))
    data = pdk.read_element(tmp_lib, "dc_1550nm_magic_f700_TE")
    assert (data["type"], data["min_feature"], data["polarization"]) == ("dc", 0.7, "TE")


def test_read_element_refuses_a_malformed_file(tmp_lib, subtests):
    swapped = ribbons([-0.675, 0.675])
    swapped["ribbons"][0]["ports"] = ["o1", "o3"]  # pp's west-to-east numbering
    backward = ribbons([0.0])
    backward["ribbons"][0]["xyw"].reverse()
    cases = {
        "a 2x2 in pp numbering": ("dc_1550nm_swapped", swapped, {}, "counterclockwise"),
        "a ribbon running east to west": ("taper_1550nm_back", backward, {}, "west to east"),
        "an unknown key": ("dc_1550nm_extra", ribbons([0.0]), {"uncertainty": {}}, "unknown"),
        "a v1 schema": ("dc_1550nm_old", ribbons([0.0]), {"schema": "pp.pdk.element/1"}, "schema"),
        "a header disagreeing with the stem": (
            "dc_1550nm_magic_f700",
            ribbons([0.0]),
            {"min_feature": 0.2},
            "the stem says 0.7",
        ),
        "a token the stem lacks": ("dc_1550nm_bare", ribbons([0.0]), {"polarization": "TE"}, "TE"),
        "two geometry kinds": ("dc_1550nm_both", {**ribbons([0.0]), **GRATING}, {}, "one kind"),
        "a grating with a stray key": (
            "gc_1550nm_stray",
            {"focusing_grating": {**GRATING["focusing_grating"], "layer_name": "wg"}},
            {},
            "exactly the keys",
        ),
    }
    for name, (stem, geometry, fields, match) in cases.items():
        with subtests.test(f"{name} raises, naming why", case=name):
            write_element(tmp_lib, stem, geometry, **fields)
            with pytest.raises(ValueError, match=match):
                pdk.read_element(tmp_lib, stem)


def test_a_slot_word_qualifier_is_refused(tmp_lib, subtests):
    with subtests.test("te in the qualifier slot is a misplaced polarization"):
        with pytest.raises(ValueError, match="spells a slot token"):
            pdk.parse_element("dc_1550nm_te")

    with subtests.test("a word that only contains te passes"):
        assert pdk.parse_element("dc_1550nm_fastest")["qualifiers"] == ("fastest",)


def test_missing_element_lists_the_available_stems(tmp_lib, subtests):
    write_element(tmp_lib, "dc_1550nm_present", ribbons([0.0]))
    for name in ("dc_1550nm_absent", "dc_1550nm_present.json", "tech"):
        with subtests.test("the error names the stems present", name=name):
            with pytest.raises(FileNotFoundError, match=r"available: dc_1550nm_present\)"):
                pdk.read_element(tmp_lib, name)


def test_a_device_element_draws_with_ports_and_pathlength(tmp_lib):
    pytest.importorskip("gdsfactory")
    write_element(tmp_lib, "taper_1550nm", ribbons([0.0], width=1.0, x0=0.0, x1=10.0))
    c = pdk.load_component(tmp_lib, "taper_1550nm")
    assert sorted(p.name for p in c.ports) == ["o1", "o2"]
    assert c.ports["o1"].width == pytest.approx(1.0)
    assert c.ports["o1"].info["pathlength"] == pytest.approx(10.0)
    assert sum(len(v) for v in c.get_polygons().values()) == 1


def test_a_tapered_fiber_element_takes_a_width_bias(tmp_lib):
    pytest.importorskip("gdsfactory")
    tapered = {
        "ribbons": [
            {"layer": "wg", "ports": ["o1", "o2"], "xyw": [[-5, 0, 0.5], [0, 0, 0.3], [5, 0, 0.2]]}
        ]
    }
    write_element(tmp_lib, "tf_1550nm_f200_TE", tapered)
    c = pdk.load_component(tmp_lib, "tf_1550nm_f200_TE", bias_width=0.02)
    assert (c.ports["o1"].width, c.ports["o2"].width) == pytest.approx((0.52, 0.22))


def test_renderer_options_reach_the_renderer(tmp_lib):
    pytest.importorskip("gdsfactory")
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    plain = pdk.load_component(tmp_lib, "gc_1550nm_invdes")
    biased = pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_tooth=0.05)
    # Three teeth, each 0.05 um longer, lengthen the grating along its axis by 0.15 um.
    assert biased.dbbox().width() - plain.dbbox().width() == pytest.approx(0.15, abs=2e-3)


def test_renderer_options_are_part_of_the_cell_identity(tmp_lib, subtests):
    """Two biases must be two cells: the name cache would otherwise serve the first geometry."""
    pytest.importorskip("gdsfactory")
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    write_element(tmp_lib, "dc_1550nm", ribbons([-0.675, 0.675]))
    for stem, options in (
        ("gc_1550nm_invdes", ({}, {"bias_gap": 0.02}, {"bias_gap": 0.04}, {"bias_tooth": 0.02})),
        (
            "dc_1550nm",
            (
                {},
                {"bias_width": 0.05},
                {"bias_spacing": 0.05},
                {"bias_width": 0.05, "bias_spacing": 0.05},
            ),
        ),
    ):
        with subtests.test("each option set is its own cell", element=stem):
            names = {pdk.load_component(tmp_lib, stem, **kw).name for kw in options}
            assert len(names) == len(options)

    with subtests.test("the same options hit the cache, and a zero names the plain cell"):
        again = pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_gap=0.02)
        assert "bias_gap0p02" in again.name
        assert (
            pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_gap=0).name
            == pdk.load_component(tmp_lib, "gc_1550nm_invdes").name
        )

    with subtests.test("one bias spelled two ways is one cell"):
        assert (
            pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_gap=1).name
            == pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_gap=1.0).name
        )


def test_an_option_the_geometry_does_not_take_raises(tmp_lib, subtests):
    """The options are the process biases; a renderer's other defaults are the file's own style."""
    pytest.importorskip("gdsfactory")
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    write_element(tmp_lib, "dc_1550nm", ribbons([0.0]))
    for stem, option in (
        ("gc_1550nm_invdes", {"width": 0.9}),
        ("gc_1550nm_invdes", {"layer": (10, 0)}),
        ("gc_1550nm_invdes", {"bias_width": 0.0}),
        ("dc_1550nm", {"bias_gap": 0.1}),
    ):
        with subtests.test("raises whatever its value", element=stem, option=option):
            with pytest.raises(TypeError, match="takes no options"):
                pdk.load_component(tmp_lib, stem, **option)


def _declare(pdk_name, *names):
    """Rewrite a tmp technology so it declares only ``names`` (e.g. "1550nm")."""
    path = pdk.LIBRARY / pdk_name / "tech.json"
    tech = json.loads(path.read_text())
    tech["wavelengths"] = {name: {} for name in names}
    if not names:
        del tech["wavelengths"]
    path.write_text(json.dumps(tech))


def test_element_wavelength_must_be_declared_by_the_technology(tmp_lib, subtests):
    write_element(tmp_lib, "gc_780nm_invdes", GRATING)
    with subtests.test("an undeclared wavelength raises"):
        _declare(tmp_lib, "1550nm")
        with pytest.raises(ValueError, match="matches none"):
            pdk.read_element(tmp_lib, "gc_780nm_invdes")

    with subtests.test("one declared wavelength among several passes"):
        _declare(tmp_lib, "780nm", "1550nm")
        assert pdk.read_element(tmp_lib, "gc_780nm_invdes")["wavelength"] == [0.78]

    with subtests.test("a technology declaring none skips the check"):
        _declare(tmp_lib)
        assert pdk.read_element(tmp_lib, "gc_780nm_invdes")["wavelength"] == [0.78]


def test_build_pdk_registers_every_element(tmp_lib):
    pytest.importorskip("gdsfactory")
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    write_element(tmp_lib, "dc_1550nm", ribbons([-0.675, 0.675]))
    cells = pdk.build_pdk(tmp_lib).cells
    assert {"gc_1550nm_invdes", "dc_1550nm"} <= set(cells)
