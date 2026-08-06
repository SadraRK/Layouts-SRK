"""Tests for layout.pdk freezing/resolution: lossless, full-parameter round-trips."""

import json
import functools

import pytest

from layout.components import pdk


# A plain function (no gdsfactory) to exercise the freeze/encode logic directly.
def _plain(a=0.4071234567, b=1.0, name="x", layer=(10, 0), n=3, flag=True):
    return (a, b, name, layer, n, flag)


def test_encode_full_precision_and_all_params():
    d = pdk._freeze(functools.partial(_plain, b=2.5))
    s = d["settings"]
    assert set(s) == {"a", "b", "name", "layer", "n", "flag"}   # all params filled
    assert s["a"] == 0.4071234567                                # not rounded to 3 digits
    assert s["b"] == 2.5
    assert s["layer"] == [10, 0]                                 # tuple -> list
    assert s["flag"] is True
    assert d["function"] == "_plain"


def test_kwargs_function_freezes():
    def f(a=1, **kwargs):
        return a
    d = pdk._freeze(functools.partial(f, a=2, extra=9))
    assert d["settings"] == {"a": 2, "extra": 9}                 # VAR_KEYWORD skipped, override kept


def test_missing_default_raises():
    def f(a):
        return a
    with pytest.raises(ValueError):
        pdk._freeze(f)


def test_reject_unencodable_leaf():
    with pytest.raises(TypeError):
        pdk._encode(object())


def test_reject_non_callable_spec():
    with pytest.raises(TypeError):
        pdk._freeze(42)


def test_save_writes_full_dotted_path(tmp_lib):
    path = pdk.save(tmp_lib, "plain", functools.partial(_plain, a=0.123456789))
    data = json.loads(path.read_text())
    assert data["__schema__"] == "layout.pdk.component/1"
    assert data["module"] == _plain.__module__
    assert data["function"] == "_plain"
    assert data["settings"]["a"] == 0.123456789


def test_save_refuses_overwrite(tmp_lib):
    pdk.save(tmp_lib, "plain", _plain)
    with pytest.raises(FileExistsError):
        pdk.save(tmp_lib, "plain", _plain)
    pdk.save(tmp_lib, "plain", _plain, overwrite=True)         # ok


# --- gdsfactory integration (real component round-trips) ------------------

def test_bragg_roundtrip_matches_direct_build(tmp_lib):
    pytest.importorskip("gdsfactory")
    from layout.components.bragg import ramped_chirped_bragg

    from layout.core.layers import layer

    pdk.save(tmp_lib, "b", functools.partial(ramped_chirped_bragg, base_width=1.0))
    loaded = pdk.load_component(tmp_lib, "b")
    # The freeze resolves `layer` to the (10, 0) tuple, since a Layers member's int is a
    # volatile kcl index. gdsfactory names that cell "L10_0" where the enum names it "Lwg",
    # so the reference build has to pin the same canonical form.
    direct = ramped_chirped_bragg(base_width=1.0, layer=layer("wg"))

    # Full-settings freeze reproduces the identical gdsfactory cell (name encodes settings).
    assert loaded.name == direct.name
    assert {p.name for p in loaded.ports} == {p.name for p in direct.ports}


def test_recursive_component_valued_spec(tmp_lib):
    pytest.importorskip("gdsfactory")
    from layout.components.bragg import dispersive_element, ramped_chirped_bragg
    from layout.components.couplers import directional_coupler

    # Both nested specs must agree on the waveguide width: dispersive_element connects the
    # coupler straight to the Bragg, and a mismatch is a (correct) PortWidthMismatchError.
    pdk.save(
        tmp_lib, "disp",
        functools.partial(
            dispersive_element,
            coupler_spec=functools.partial(directional_coupler, width=0.9),
            bragg_spec=functools.partial(ramped_chirped_bragg, base_width=0.9),
        ),
    )
    data = json.loads((pdk.LIBRARY / tmp_lib / "disp.json").read_text())
    coupler_spec = data["settings"]["coupler_spec"]
    assert coupler_spec["function"] == "directional_coupler"
    assert coupler_spec["settings"]["width"] == 0.9              # nested, frozen recursively
    assert data["settings"]["bragg_spec"]["settings"]["base_width"] == 0.9

    loaded = pdk.load_component(tmp_lib, "disp")
    assert loaded is not None


def test_load_component_dispatches_frozen_specs_and_pp_elements(tmp_lib):
    """One loader for both kinds: the file's ``__schema__`` decides, not the caller."""
    pytest.importorskip("gdsfactory")
    from layout.components import photonicspipeline as ppl

    pdk.save(tmp_lib, "dc_short", functools.partial(_plain, a=1.0))   # not a real component,
    spec = json.loads((pdk.LIBRARY / tmp_lib / "dc_short.json").read_text())  # just a spec file
    assert spec["__schema__"] == "layout.pdk.component/1"

    (pdk.LIBRARY / tmp_lib / "dc_1550nm_elem.json").write_text(json.dumps({
        "__meta__": {"__schema__": ppl._ELEMENT_SCHEMA, "kind": "device", "wavelength": 1.55},
        "polygons": {"wg": {"vertices": [[0, 0], [10, 0], [10, 1]], "offsets": [0, 3]}},
    }))
    element = pdk.load_component(tmp_lib, "dc_1550nm_elem")
    assert element.get_polygons()                                     # went to load_element

    # The frozen spec goes the other way: _plain returns its args, so building it is the proof.
    assert pdk.load_component(tmp_lib, "dc_short")[0] == pytest.approx(1.0)
