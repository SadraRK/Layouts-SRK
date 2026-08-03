"""Tests for layout.components.photonicspipeline: loading pp element .h5 into gf components.

Synthesizes element files by hand with h5py (mirroring pp's save_h5 byte/str
conventions) so the layout reader is tested independently of photonicspipeline.
"""

import numpy as np
import pytest

from layout import pdk
from layout.components import photonicspipeline as ppl


def _write_device(path, *, with_ports=True, wavelength=1.55):
    h5py = pytest.importorskip("h5py")
    verts = np.array([[0, 0], [10, 0], [10, 1], [0, 1]], dtype=float)
    offsets = np.array([0, 4], dtype=np.int64)
    with h5py.File(path, "w") as f:
        meta = f.create_group("__meta__")
        meta["__schema__"] = b"pp.pdk.element/1"
        meta["kind"] = b"device"
        meta["wavelength"] = float(wavelength)
        wg = f.create_group("polygons").create_group("wg")
        wg["vertices"] = verts
        wg["offsets"] = offsets
        if with_ports:
            port = f.create_group("ports").create_group("o1")
            port["center"] = np.array([0.0, 0.5])
            port["width"] = 1.0
            port["orientation"] = 180.0
            port["layer"] = b"wg"
            port["port_type"] = b"optical"
            port["pathlength"] = 10.0


def test_device_element_polygons_and_ports(tmp_lib):
    pytest.importorskip("gdsfactory")
    path = pdk.LIBRARY / tmp_lib / "dc_1550nm_probe.h5"
    _write_device(path)

    c = ppl.load_element(tmp_lib, "dc_1550nm_probe")
    assert "o1" in c.ports
    assert c.ports["o1"].width == pytest.approx(1.0)
    assert c.ports["o1"].info["pathlength"] == pytest.approx(10.0)
    polys = c.get_polygons()
    assert sum(len(v) for v in polys.values()) >= 1


def test_device_element_missing_ports_tolerated(tmp_lib):
    pytest.importorskip("gdsfactory")
    # A distinct stem: elements are cached by <pdk>_<element> cell name.
    path = pdk.LIBRARY / tmp_lib / "dc_1550nm_noports.h5"
    _write_device(path, with_ports=False)
    c = ppl.load_element(tmp_lib, "dc_1550nm_noports")
    assert len(c.ports) == 0


def test_bad_schema_raises(tmp_lib):
    h5py = pytest.importorskip("h5py")
    path = pdk.LIBRARY / tmp_lib / "dc_1550nm_badschema.h5"
    with h5py.File(path, "w") as f:
        f.create_group("__meta__")["__schema__"] = b"pp.pdk.element/999"
    with pytest.raises(ValueError):
        ppl.load_element(tmp_lib, "dc_1550nm_badschema")


def _tech_with_wavelengths(pdk_name, *names):
    """Rewrite a tmp technology so it declares only ``names`` (e.g. "1550nm")."""
    import json
    path = pdk.LIBRARY / pdk_name / "tech.json"
    tech = json.loads(path.read_text())
    tech.pop("wavelength", None)
    tech["wavelengths"] = {name: {} for name in names}
    path.write_text(json.dumps(tech))


def test_grating_wavelength_mismatch_raises(tmp_lib):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("gdsfactory")
    _tech_with_wavelengths(tmp_lib, "1550nm")
    path = pdk.LIBRARY / tmp_lib / "gc_1550nm_invdes.h5"
    with h5py.File(path, "w") as f:
        meta = f.create_group("__meta__")
        meta["__schema__"] = b"pp.pdk.element/1"
        meta["kind"] = b"focusing_grating"
        meta["wavelength"] = 0.78                    # tech declares 1550nm only
        f["teeth"] = np.array([[0.3, 0.2]], dtype=float)
        f["neff_slab"] = 2.0
        f["focus_distance"] = 10.0
        f["wg_width"] = 0.4
        f["NA"] = 0.12
        f["adiabat"] = 30.0
        f["layer_name"] = b"wg"
    with pytest.raises(ValueError):
        ppl.load_element(tmp_lib, "gc_1550nm_invdes")


def test_element_wavelength_must_be_declared_by_the_technology(tmp_lib):
    pytest.importorskip("gdsfactory")
    _tech_with_wavelengths(tmp_lib, "1550nm")
    _write_device(pdk.LIBRARY / tmp_lib / "gc_780nm_analytic.h5", wavelength=0.78)
    with pytest.raises(ValueError, match="matches none"):
        ppl.load_element(tmp_lib, "gc_780nm_analytic")


def test_element_wavelength_accepts_a_declared_one(tmp_lib):
    pytest.importorskip("gdsfactory")
    _tech_with_wavelengths(tmp_lib, "780nm", "1550nm")
    _write_device(pdk.LIBRARY / tmp_lib / "gc_1550nm_analytic.h5", wavelength=1.55)
    assert ppl.load_element(tmp_lib, "gc_1550nm_analytic").ports["o1"].width == pytest.approx(1.0)


def test_technology_without_a_wavelengths_map_skips_the_check(tmp_lib):
    pytest.importorskip("gdsfactory")
    _write_device(pdk.LIBRARY / tmp_lib / "gc_400nm_analytic.h5", wavelength=0.4)
    assert ppl.load_element(tmp_lib, "gc_400nm_analytic") is not None
