"""Tests for tech.json loading, layer resolution, schema checks, and the library."""

import json

import pytest

from layout import pdk
from layout.pdk import load_tech, list_pdks
from layout.core import layers

from .conftest import TECH


def test_load_tech_returns_dict(tmp_lib):
    tech = load_tech(tmp_lib)
    assert tech["wavelength"] == 1.55
    assert tech["design"]["single_mode_width"]["wg"] == 0.8
    assert tech["stack"]["film_thickness"] == 0.6


def test_list_pdks(tmp_lib, subtests):
    with subtests.test("the tests fixture technology is left out, yet loads by name"):
        (pdk.LIBRARY / "tests").mkdir()
        (pdk.LIBRARY / "tests" / "tech.json").write_text(json.dumps(TECH))
        assert list_pdks() == [tmp_lib]
        assert load_tech("tests") == TECH


def test_layer_resolution():
    assert layers.layer("wg") == (10, 0)
    assert layers.layer("grating") == (12, 0)
    assert layers.layer((5, 0)) == (5, 0)               # tuples pass through
    with pytest.raises(KeyError):
        layers.layer("does_not_exist")


def test_schema_check():
    pdk._check_schema("layout.pdk.tech/1", "layout.pdk.tech/1")   # matching -> ok
    with pytest.raises(ValueError):
        pdk._check_schema("layout.pdk.tech/2", "layout.pdk.tech/1")
    with pytest.raises(ValueError):
        pdk._check_schema("", "layout.pdk.tech/1")


def test_load_tech_rejects_wrong_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(pdk, "LIBRARY", tmp_path)
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "tech.json").write_text(json.dumps({"__schema__": "layout.pdk.tech/2"}))
    with pytest.raises(ValueError):
        pdk.load_tech("bad")


def test_committed_library_technology_loads():
    # A committed technology must parse, and it is named by its nested (stack) path.
    name = "ln600/etch300/cladSiO2"
    assert name in list_pdks()
    tech = load_tech(name)
    assert tech["name"] == name
    assert "1550nm" in tech["wavelengths"]      # per-wavelength design nested; stack carries no wavelength


def test_wavelengths_map_gives_one_cross_section_each(tmp_path, monkeypatch):
    pytest.importorskip("gdsfactory")
    monkeypatch.setattr(pdk, "LIBRARY", tmp_path)
    tech = {k: v for k, v in TECH.items() if k not in ("wavelength", "design")}
    tech["wavelengths"] = {
        "780nm": {"design": {"single_mode_width": {"wg": 0.4}, "bend_radius": {"min": 100}}},
        "1550nm": {"design": {"single_mode_width": {"wg": 0.8}, "bend_radius": {"min": 150}}},
    }
    (tmp_path / "multi").mkdir()
    (tmp_path / "multi" / "tech.json").write_text(json.dumps(dict(tech, name="multi")))
    built = pdk.build_pdk("multi")
    assert built.get_cross_section("strip_780nm").width == pytest.approx(0.4)
    assert built.get_cross_section("strip_1550nm").radius == pytest.approx(150)
    # Ambiguous stack: "strip" is left to the base PDK rather than guessing a wavelength.
    assert built.get_cross_section("strip").width != pytest.approx(0.8)


def test_single_wavelength_stack_binds_plain_strip(tmp_path, monkeypatch):
    pytest.importorskip("gdsfactory")
    monkeypatch.setattr(pdk, "LIBRARY", tmp_path)
    tech = {k: v for k, v in TECH.items() if k not in ("wavelength", "design")}
    tech["wavelengths"] = {"1550nm": {"design": {"single_mode_width": {"wg": 0.8},
                                                 "bend_radius": {"min": 100}}}}
    (tmp_path / "one").mkdir()
    (tmp_path / "one" / "tech.json").write_text(json.dumps(dict(tech, name="one")))
    built = pdk.build_pdk("one")
    assert built.get_cross_section("strip").width == pytest.approx(0.8)


def test_committed_library_cross_sections_are_designed():
    """A production stack must route on its own waveguide, not the generic 0.5 um strip."""
    pytest.importorskip("gdsfactory")
    built = pdk.build_pdk("ln600/etch300/cladSiO2")
    strip = built.get_cross_section("strip_1550nm")
    assert strip.width == pytest.approx(0.8)
    assert strip.radius == pytest.approx(100)


def test_nested_technologies_are_named_by_path(tmp_path, monkeypatch):
    monkeypatch.setattr(pdk, "LIBRARY", tmp_path)
    nested = tmp_path / "ln600" / "etch300" / "cladAir" / "w1300"
    nested.mkdir(parents=True)
    (nested / "tech.json").write_text(json.dumps(dict(TECH, name="ln600/etch300/cladAir/w1300")))
    (tmp_path / "ln600" / "etch300" / "notatech").mkdir()      # no tech.json -> not a PDK
    assert list_pdks() == ["ln600/etch300/cladAir/w1300"]
    assert load_tech("ln600/etch300/cladAir/w1300")["wavelength"] == 1.55


def test_build_layer_stack(subtests):
    pytest.importorskip("gdsfactory")
    from layout.pdk import build_layer_stack
    stack = TECH["stack"]
    ls = build_layer_stack(stack)
    with subtests.test("a partial etch carries a slab of film_thickness - etch_depth"):
        slabs = [lv for name, lv in ls.layers.items() if name != "core" and lv.material == "LN"]
        assert [lv.thickness for lv in slabs] == pytest.approx([0.3])

    with subtests.test("a full etch and no cladding leave no empty level"):
        bare = build_layer_stack(dict(stack, etch_depth=0.6, cladding_material="Air",
                                      cladding_thickness=0.0))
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
