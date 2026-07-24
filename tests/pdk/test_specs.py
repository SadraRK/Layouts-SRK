"""Tests for layout.pdk freezing/resolution: lossless, full-parameter round-trips."""

import json
import functools

import pytest

from layout import pdk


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

    pdk.save(tmp_lib, "b", functools.partial(ramped_chirped_bragg, base_width=1.0))
    loaded = pdk.load(tmp_lib, "b")
    direct = ramped_chirped_bragg(base_width=1.0)

    # Full-settings freeze reproduces the identical gdsfactory cell (name encodes settings).
    assert loaded.name == direct.name
    assert set(loaded.ports.keys()) == set(direct.ports.keys())


def test_recursive_component_valued_spec(tmp_lib):
    pytest.importorskip("gdsfactory")
    from layout.components.bragg import dispersive_element
    from layout.components.couplers import directional_coupler

    pdk.save(
        tmp_lib, "disp",
        functools.partial(dispersive_element, coupler_spec=functools.partial(directional_coupler, width=0.9)),
    )
    data = json.loads((pdk.LIBRARY / tmp_lib / "disp.json").read_text())
    coupler_spec = data["settings"]["coupler_spec"]
    assert coupler_spec["function"] == "directional_coupler"
    assert coupler_spec["settings"]["width"] == 0.9              # nested, frozen recursively

    loaded = pdk.load(tmp_lib, "disp")
    assert loaded is not None
