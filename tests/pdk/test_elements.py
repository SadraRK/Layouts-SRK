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
    path = pdk.LIBRARY / tmp_lib / "dev.h5"
    _write_device(path)

    c = ppl.load_element(tmp_lib, "dev")
    assert "o1" in c.ports
    assert c.ports["o1"].width == pytest.approx(1.0)
    assert c.ports["o1"].info["pathlength"] == pytest.approx(10.0)
    polys = c.get_polygons()
    assert sum(len(v) for v in polys.values()) >= 1


def test_device_element_missing_ports_tolerated(tmp_lib):
    pytest.importorskip("gdsfactory")
    # A distinct stem: elements are cached by <pdk>_<element> cell name.
    path = pdk.LIBRARY / tmp_lib / "dev_noports.h5"
    _write_device(path, with_ports=False)
    c = ppl.load_element(tmp_lib, "dev_noports")
    assert len(c.ports) == 0


def test_bad_schema_raises(tmp_lib):
    h5py = pytest.importorskip("h5py")
    path = pdk.LIBRARY / tmp_lib / "bad.h5"
    with h5py.File(path, "w") as f:
        f.create_group("__meta__")["__schema__"] = b"pp.pdk.element/999"
    with pytest.raises(ValueError):
        ppl.load_element(tmp_lib, "bad")


def test_grating_wavelength_mismatch_raises(tmp_lib):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("gdsfactory")
    path = pdk.LIBRARY / tmp_lib / "gr.h5"
    with h5py.File(path, "w") as f:
        meta = f.create_group("__meta__")
        meta["__schema__"] = b"pp.pdk.element/1"
        meta["kind"] = b"focusing_grating"
        meta["wavelength"] = 0.78                    # tech is 1.55 -> mismatch
        f["teeth"] = np.array([[0.3, 0.2]], dtype=float)
        f["neff_slab"] = 2.0
        f["focus_distance"] = 10.0
        f["wg_width"] = 0.4
        f["NA"] = 0.12
        f["adiabat"] = 30.0
        f["layer_name"] = b"wg"
    with pytest.raises(ValueError):
        ppl.load_element(tmp_lib, "gr")
