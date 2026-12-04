"""
Tests for tech.json loading, layer resolution, schema checks, and the library.
"""

import json
from pathlib import Path

import pytest

from layout import pdk
from layout.core import layers
from layout.pdk import list_pdks, load_tech

from .conftest import TECH


def test_load_tech_returns_dict(tmp_lib):
    tech = load_tech(tmp_lib)
    assert tech["wavelengths"]["1550nm"]["width"] == 0.8
    assert tech["stack"]["film_thickness"] == 0.6


def test_load_tech_refuses_a_malformed_file(tmp_path, subtests):
    cases = {
        "another schema": ({**TECH, "schema": "layout.pdk.tech/1"}, "Wrong PDK schema"),
        "a stray top-level key": ({**TECH, "layers": ["wg"]}, "key 'layers'"),
        "a stray stack key": (
            {**TECH, "stack": {**TECH["stack"], "slab_thickness": 0.3}},
            "stack key 'slab_thickness'",
        ),
        "a missing stack key": (
            {**TECH, "stack": {k: v for k, v in TECH["stack"].items() if k != "etch_depth"}},
            "stack key 'etch_depth'",
        ),
        "a stray entry key": (
            {**TECH, "wavelengths": {"1550nm": {"design": {}}}},
            "wavelengths entry '1550nm'",
        ),
        "a null wavelengths map": ({**TECH, "wavelengths": None}, "must be objects"),
        "an entry that is not an object": (
            {**TECH, "wavelengths": {"1550nm": 0.8}},
            "wavelengths entry '1550nm'",
        ),
    }
    for i, (name, (tech, match)) in enumerate(cases.items()):
        with subtests.test(f"{name} raises, from a file or in memory", case=name):
            folder = tmp_path / str(i)
            folder.mkdir()
            (folder / "tech.json").write_text(json.dumps(tech))
            with pytest.raises(ValueError, match=match):
                load_tech(str(folder))
            with pytest.raises(ValueError, match=match):
                pdk.validate_tech(tech, str(folder))


def test_layer_resolution():
    assert layers.layer("wg") == (10, 0)
    assert layers.layer("grating") == (12, 0)
    assert layers.layer((5, 0)) == (5, 0)  # tuples pass through
    with pytest.raises(KeyError):
        layers.layer("does_not_exist")


def test_committed_library_technology_loads():
    # A committed technology must parse, and it is named by its nested (stack) path.
    name = "ln600/etch300/cladSiO2"
    assert name in list_pdks()
    assert "ln600/etch300" not in list_pdks()  # no tech.json, so no technology
    assert "1550nm" in load_tech(name)["wavelengths"]  # the stack itself carries no wavelength


def _technology(tmp_path, name, wavelengths):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "tech.json").write_text(json.dumps({**TECH, "wavelengths": wavelengths}))
    return str(folder)


def test_wavelengths_map_gives_one_cross_section_each(tmp_path):
    multi = _technology(
        tmp_path,
        "multi",
        {"780nm": {"width": 0.4, "radius": 100.0}, "1550nm": {"width": 0.8, "radius": 150.0}},
    )
    with pytest.warns(UserWarning, match="binds no plain 'strip'"):
        built = pdk.build_pdk(multi)
    assert built.get_cross_section("strip_780nm").width == pytest.approx(0.4)
    assert built.get_cross_section("strip_1550nm").radius == pytest.approx(150)
    # Ambiguous stack: "strip" is left to the base PDK rather than guessing a wavelength.
    assert built.get_cross_section("strip").width != pytest.approx(0.8)


def test_an_entry_without_width_and_radius_binds_nothing(tmp_path):
    partial = _technology(
        tmp_path, "partial", {"780nm": {"neff_slab": 1.9}, "1550nm": {"width": 0.8}}
    )
    with pytest.warns(UserWarning, match="binds no plain 'strip'"):
        built = pdk.build_pdk(partial)
    assert not {"strip_780nm", "strip_1550nm"} & set(built.cross_sections)


def test_single_wavelength_stack_binds_plain_strip(tmp_path):
    one = _technology(tmp_path, "one", {"1550nm": {"width": 0.8, "radius": 100.0}})
    assert pdk.build_pdk(one).get_cross_section("strip").width == pytest.approx(0.8)


def test_a_pdk_is_named_as_its_cells_are_prefixed(tmp_path, subtests):
    one = _technology(tmp_path, "one", {"1550nm": {"width": 0.8, "radius": 100.0}})
    for given in ("ln600/etch300/cladSiO2", Path("ln600/etch300/cladSiO2")):
        with subtests.test("a nested name, as str or Path", given=repr(given)):
            assert pdk.build_pdk(given).name == "ln600_etch300_cladSiO2"
    with subtests.test("an absolute folder leaves no separator or drive colon"):
        assert not set("/\\:") & set(pdk.build_pdk(one).name)
    with subtests.test("a library folder spelled as an absolute path names the same cells"):
        given = pdk.LIBRARY / "ln600/etch300/cladSiO2"
        assert pdk.build_pdk(given).name == "ln600_etch300_cladSiO2"
        stem = "dc_1064nm_magic_f385_TE"
        absolute = pdk.load_component(given, stem)
        assert absolute.name == pdk.load_component("ln600/etch300/cladSiO2", stem).name


def test_committed_library_cross_sections_are_designed():
    """A production stack must route on its own waveguide, not the generic 0.5 um strip."""
    built = pdk.build_pdk("ln600/etch300/cladSiO2")
    strip = built.get_cross_section("strip_1064nm")
    assert strip.width == pytest.approx(0.6)
    assert strip.radius == pytest.approx(40)


def test_build_layer_stack(subtests):
    from layout.pdk import build_layer_stack

    stack = TECH["stack"]
    ls = build_layer_stack(stack)
    with subtests.test("a partial etch carries a slab of film_thickness - etch_depth"):
        slabs = [lv for name, lv in ls.layers.items() if name != "core" and lv.material == "LN"]
        assert [lv.thickness for lv in slabs] == pytest.approx([0.3])

    with subtests.test("a full etch and no cladding leave no empty level"):
        bare = build_layer_stack(
            dict(stack, etch_depth=0.6, cladding_material="Air", cladding_thickness=0.0)
        )
        assert sorted(bare.layers) == ["box", "core"]

    with subtests.test("the cladding does not occupy the core's z range on the core's layer"):
        core, clad = ls.layers["core"], ls.layers["clad"]
        assert clad.layer != core.layer or clad.zmin >= core.zmin + core.thickness

    with subtests.test("the box lies under the film and the cladding tops it by its thickness"):
        core, clad, box = (ls.layers[name] for name in ("core", "clad", "box"))
        assert (box.zmin + box.thickness, box.thickness) == pytest.approx((core.zmin, 4.7))
        assert clad.zmin + clad.thickness == pytest.approx(core.zmin + core.thickness + 2.0)

    with subtests.test("a stack missing its film keys raises"):
        with pytest.raises(KeyError):
            build_layer_stack({"cladding_material": "SiO2"})
