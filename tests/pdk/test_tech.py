"""Tests for tech.json loading, layer resolution, schema checks, and the library."""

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


def test_list_pdks(tmp_lib):
    assert tmp_lib in list_pdks()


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
    import json
    monkeypatch.setattr(pdk, "LIBRARY", tmp_path)
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "tech.json").write_text(json.dumps({"__schema__": "layout.pdk.tech/2"}))
    with pytest.raises(ValueError):
        pdk.load_tech("bad")


def test_committed_library_technology_loads():
    # A committed technology must parse, and it is named by its nested path.
    name = "ln600/etch300/cladSiO2/w1550"
    assert name in list_pdks()
    tech = load_tech(name)
    assert tech["wavelength"] == 1.55
    assert tech["name"] == name


def test_nested_technologies_are_named_by_path(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(pdk, "LIBRARY", tmp_path)
    nested = tmp_path / "ln600" / "etch300" / "cladAir" / "w1300"
    nested.mkdir(parents=True)
    (nested / "tech.json").write_text(json.dumps(dict(TECH, name="ln600/etch300/cladAir/w1300")))
    (tmp_path / "ln600" / "etch300" / "notatech").mkdir()      # no tech.json -> not a PDK
    assert list_pdks() == ["ln600/etch300/cladAir/w1300"]
    assert load_tech("ln600/etch300/cladAir/w1300")["wavelength"] == 1.55


def test_build_layer_stack(tmp_lib):
    pytest.importorskip("gdsfactory")
    from layout.pdk import build_layer_stack
    ls = build_layer_stack(load_tech(tmp_lib)["stack"])
    assert ls.layers["film"].thickness == pytest.approx(0.6)
    assert ls.layers["clad"].material == "SiO2"
