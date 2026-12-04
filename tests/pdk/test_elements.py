"""
Tests for layout.pdk: reading ``layout.pdk.element/2`` files and building them as components.

Element files are written by hand (:func:`tests.pdk.conftest.write_element`), so the reader
is tested independently of photonicspipeline's writer.
"""

import json
from pathlib import Path

import pytest

from layout import pdk
from tests.pdk.conftest import GRATING, ribbons, write_element


def test_load_element_returns_the_payload(tmp_lib):
    write_element(tmp_lib, "dc_1550nm_magic_f700_TE", ribbons([-0.675, 0.675]))
    data = pdk.load_element(tmp_lib, "dc_1550nm_magic_f700_TE")
    assert (data["type"], data["min_feature"], data["polarization"]) == ("dc", 0.7, "TE")


def test_load_element_refuses_a_malformed_file(tmp_lib, subtests):
    swapped = ribbons([-0.675, 0.675])
    swapped["ribbons"][0]["ports"] = ["o1", "o3"]  # pp's west-to-east numbering
    backward = ribbons([0.0])
    backward["ribbons"][0]["xyw"].reverse()
    crossing = ribbons([-0.675, 0.675])
    crossing["ribbons"][0]["xyw"][-1][1] = 2.0
    nan = ribbons([-0.675, 0.675])
    nan["ribbons"][0]["xyw"][3][2] = float("nan")
    still = ribbons([0.0], x0=0.0, x1=0.0)
    cases = {
        "a 2x2 in pp numbering": ("dc_1550nm_swapped", swapped, {}, "counterclockwise"),
        "a ribbon running east to west": ("taper_1550nm_back", backward, {}, "west to east"),
        "an unknown key": ("dc_1550nm_extra", ribbons([0.0]), {"uncertainty": {}}, "unknown"),
        "another schema": (
            "dc_1550nm_old",
            ribbons([0.0]),
            {"schema": "pp.pdk.element/1"},
            "schema",
        ),
        "ribbons that cross": ("dc_1550nm_crossing", crossing, {}, "change order"),
        "a non-finite row": ("dc_1550nm_nan", nan, {}, "non-finite"),
        "no ribbons": ("dc_1550nm_empty", {"ribbons": []}, {}, "non-empty"),
        "a ribbon whose x never advances": ("taper_1550nm_still", still, {}, "advance"),
        "a grating type drawn as ribbons": ("gc_1550nm_ribbon", ribbons([0.0]), {}, "takes no"),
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
        with subtests.test(f"{name} raises, naming why, from a file or in memory", case=name):
            data = json.loads(write_element(tmp_lib, stem, geometry, **fields).read_text())
            with pytest.raises(ValueError, match=match):
                pdk.load_element(tmp_lib, stem)
            with pytest.raises(ValueError, match=match):
                pdk.validate_element(data, tmp_lib, stem)


def test_a_slot_word_qualifier_is_refused(tmp_lib, subtests):
    with subtests.test("te in the qualifier slot is a misplaced polarization"):
        with pytest.raises(ValueError, match="spells a slot token"):
            pdk.parse_element("dc_1550nm_te")

    with subtests.test("a word that only contains te passes"):
        assert pdk.parse_element("dc_1550nm_fastest")["qualifiers"] == ("fastest",)


def test_missing_element_lists_the_available_stems(tmp_lib, subtests):
    write_element(tmp_lib, "dc_1550nm_present", ribbons([0.0]))
    for name in ("dc_1550nm_absent", "dc_1550nm_present.json"):
        with subtests.test("the error names the stems present", name=name):
            with pytest.raises(FileNotFoundError, match=r"available: dc_1550nm_present\)"):
                pdk.load_element(tmp_lib, name)


def test_a_device_element_draws_with_ports_and_pathlength(tmp_lib):
    write_element(tmp_lib, "taper_1550nm", ribbons([0.0], width=1.0, x0=0.0, x1=10.0))
    c = pdk.load_component(tmp_lib, "taper_1550nm")
    assert sorted(p.name for p in c.ports) == ["o1", "o2"]
    assert c.ports["o1"].width == pytest.approx(1.0)
    assert c.ports["o1"].info["pathlength"] == pytest.approx(10.0)
    assert sum(len(v) for v in c.get_polygons().values()) == 1


def test_a_tapered_fiber_element_takes_a_width_bias(tmp_lib):
    tapered = {
        "ribbons": [
            {"layer": "wg", "ports": ["o1", "o2"], "xyw": [[-5, 0, 0.5], [0, 0, 0.3], [5, 0, 0.2]]}
        ]
    }
    write_element(tmp_lib, "tf_1550nm_f200_TE", tapered)
    c = pdk.load_component(tmp_lib, "tf_1550nm_f200_TE", bias_width=0.02)
    assert (c.ports["o1"].width, c.ports["o2"].width) == pytest.approx((0.52, 0.22))


def test_renderer_options_reach_the_renderer(tmp_lib):
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    plain = pdk.load_component(tmp_lib, "gc_1550nm_invdes")
    biased = pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_tooth=0.05)
    # Three teeth, each 0.05 um longer, lengthen the grating along its axis by 0.15 um.
    assert biased.dbbox().width() - plain.dbbox().width() == pytest.approx(0.15, abs=2e-3)


def test_renderer_options_are_part_of_the_cell_identity(tmp_lib, subtests):
    """Two biases must be two cells: the name cache would otherwise serve the first geometry."""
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

    with subtests.test("a path names the cell its string does"):
        assert (
            pdk.load_component(Path(tmp_lib), "gc_1550nm_invdes").name
            == pdk.load_component(tmp_lib, "gc_1550nm_invdes").name
        )

    with subtests.test("one bias spelled two ways is one cell"):
        assert (
            pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_gap=1).name
            == pdk.load_component(tmp_lib, "gc_1550nm_invdes", bias_gap=1.0).name
        )


def test_an_option_the_geometry_does_not_take_raises(tmp_lib, subtests):
    """A grating takes its port width and taper length beside the process biases; nothing else."""
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    write_element(tmp_lib, "dc_1550nm", ribbons([0.0]))
    for stem, option in (
        ("gc_1550nm_invdes", {"layer": (10, 0)}),
        ("gc_1550nm_invdes", {"bias_width": 0.0}),
        ("dc_1550nm", {"bias_gap": 0.1}),
    ):
        with subtests.test("raises whatever its value", element=stem, option=option):
            with pytest.raises(TypeError, match="takes no options"):
                pdk.load_component(tmp_lib, stem, **option)


def test_a_grating_takes_its_port_width(tmp_lib):
    """``width`` sets the grating's ``o1`` width and names its own cell."""
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    plain = pdk.load_component(tmp_lib, "gc_1550nm_invdes")
    wide = pdk.load_component(tmp_lib, "gc_1550nm_invdes", width=2)
    assert wide.ports["o1"].width == 2
    assert wide.name != plain.name


def test_a_grating_takes_its_taper_length(tmp_lib):
    """``adiabat`` sets the taper from ``o1`` to the fill, and names its own cell."""
    from layout.coupling.grating import _focusing_grating_geometry

    for adiabat in (30.0, 10.0):
        params = {**GRATING["focusing_grating"], "adiabat": adiabat, "wavelength": 1.55}
        polys, _ = _focusing_grating_geometry(params)
        xs = polys[0][:, 0]
        assert max(xs) - min(xs) == pytest.approx(adiabat)

    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    plain = pdk.load_component(tmp_lib, "gc_1550nm_invdes")
    short = pdk.load_component(tmp_lib, "gc_1550nm_invdes", adiabat=10)
    assert short.ports["o1"].dcenter[0] > plain.ports["o1"].dcenter[0]
    assert short.name != plain.name


def _declare(pdk_name, *names):
    """Rewrite a tmp technology so it declares only ``names`` (e.g. "1550nm")."""
    path = pdk.LIBRARY / pdk_name / "tech.json"
    tech = json.loads(path.read_text())
    tech["wavelengths"] = {name: {} for name in names}
    if not names:
        del tech["wavelengths"]
    path.write_text(json.dumps(tech))


def test_element_wavelength_must_be_declared_by_the_technology(tmp_lib, subtests):
    data = json.loads(write_element(tmp_lib, "gc_780nm_invdes", GRATING).read_text())
    with subtests.test("an undeclared wavelength raises, from a file or in memory"):
        _declare(tmp_lib, "1550nm")
        with pytest.raises(ValueError, match="matches none"):
            pdk.load_element(tmp_lib, "gc_780nm_invdes")
        with pytest.raises(ValueError, match="matches none"):
            pdk.validate_element(data, tmp_lib, "gc_780nm_invdes")

    with subtests.test("one declared wavelength among several passes"):
        _declare(tmp_lib, "780nm", "1550nm")
        assert pdk.load_element(tmp_lib, "gc_780nm_invdes")["wavelength"] == [0.78]

    with subtests.test("a technology declaring none skips the check"):
        _declare(tmp_lib)
        assert pdk.load_element(tmp_lib, "gc_780nm_invdes")["wavelength"] == [0.78]


def test_build_pdk_registers_every_element(tmp_lib):
    write_element(tmp_lib, "gc_1550nm_invdes", GRATING)
    write_element(tmp_lib, "dc_1550nm", ribbons([-0.675, 0.675]))
    cells = pdk.build_pdk(tmp_lib).cells
    assert {"gc_1550nm_invdes", "dc_1550nm"} <= set(cells)
