"""Tests for layout.core.qrcodes."""

import re

import pytest
import gdsfactory as gf

from layout.core.layers import Layers
from tests.helpers import assert_valid_component, load_module, poly_count

_qrcodes = load_module("layout/core/qrcodes.py", "layout.core.qrcodes")
pixel = _qrcodes.pixel
qrcode = _qrcodes.qrcode
get_coordinate_qrcode_data = _qrcodes.get_coordinate_qrcode_data
add_coordinate_qrcode = _qrcodes.add_coordinate_qrcode
qrcode_array = _qrcodes.qrcode_array


def _label_count(component):
    return len(_label_texts(component))


def _label_texts(component):
    import klayout.db as kdb
    cell = component.kdb_cell
    return [t.text.string
            for li in range(cell.layout().layers())
            for t in cell.shapes(li).each(kdb.Shapes.STexts)]


class TestQrcodes:
    """layout.core.qrcodes"""

    def test_pixel(self, subtests):
        with subtests.test("square bbox spans half size"):
            c = pixel(size=2, layer=Layers.wg, pixel_type="square")
            assert poly_count(c) == 1
            bb = c.dbbox()
            assert bb.left == pytest.approx(-1.0, abs=1e-6)
            assert bb.right == pytest.approx(1.0, abs=1e-6)
            assert bb.bottom == pytest.approx(-1.0, abs=1e-6)
            assert bb.top == pytest.approx(1.0, abs=1e-6)

        with subtests.test("lines type returns multiple polygons"):
            assert poly_count(pixel(size=2, layer=Layers.wg, pixel_type="lines")) > 1

        with subtests.test("square bbox scales with size"):
            bb2 = pixel(size=2, layer=Layers.wg, pixel_type="square").dbbox()
            bb4 = pixel(size=4, layer=Layers.wg, pixel_type="square").dbbox()
            assert (bb4.right - bb4.left) == pytest.approx(2 * (bb2.right - bb2.left), abs=1e-6)
            assert (bb4.top - bb4.bottom) == pytest.approx(2 * (bb2.top - bb2.bottom), abs=1e-6)

        with subtests.test("unknown pixel type raises"):
            for bad in ("nonexistent", "Square", "squares"):
                with pytest.raises(ValueError, match="pixel_type"):
                    pixel(size=2, layer=Layers.wg, pixel_type=bad)

    def test_qrcode(self, subtests):
        with subtests.test("returns component with geometry (Layers.wg -> lines)"):
            c = qrcode(data="qr_geom_abc", scale=2, layer=Layers.wg)
            assert_valid_component(c)

        with subtests.test("unknown layer falls back to lines"):
            c = qrcode(data="qr_unknown_abc", scale=2, layer=(99, 0))
            assert_valid_component(c)

        with subtests.test("component name contains data"):
            data = "qr_name_check_abc"
            assert data in qrcode(data=data, scale=2, layer=Layers.wg).name

        with subtests.test("has label"):
            assert _label_count(qrcode(data="qr_label_abc", scale=2, layer=Layers.wg)) > 0

        with subtests.test("d= stamp matches the placed matrix dimension"):
            # Regression: the dimension used to be probed on a base64 payload
            # while the plain payload was placed, stamping d= ~10% too large —
            # a scale error for any camera-calibration reader.
            scale = 5
            data = get_coordinate_qrcode_data(coordinate=(3000, -3000), scale=scale,
                                              pattern_name="dim_check")
            c = qrcode(data=data, scale=scale, layer=Layers.label)
            label = next(t for t in _label_texts(c) if t.startswith("__qr__"))
            stamped = int(re.search(r"d=(\d+)", label).group(1))
            n_placed = round(c.dbbox().width() / scale)
            assert stamped == n_placed

        with subtests.test("repeated identical data returns the cached cell (no name crash)"):
            a = qrcode(data="qr_dup_check", scale=2, layer=Layers.wg)
            b = qrcode(data="qr_dup_check", scale=2, layer=Layers.wg)
            assert a is b

    def test_get_coordinate_qrcode_data(self, subtests):
        # The 2026-07 "QR compression" payload: pattern name + unique n=
        # counter + s= scale + d= dimension + v= version. The coordinate is
        # no longer encoded — readers recover position from the GDS label /
        # the n= index.
        with subtests.test("returns string"):
            assert isinstance(get_coordinate_qrcode_data(coordinate=(0, 0)), str)

        with subtests.test("contains pattern name"):
            assert "MyPattern" in get_coordinate_qrcode_data(coordinate=(0, 0), pattern_name="MyPattern")

        with subtests.test("contains counter, scale and version keys"):
            result = get_coordinate_qrcode_data(coordinate=(10, 20), scale=7)
            assert "n=" in result and "s=7" in result and "v=" in result

        with subtests.test("counter increments per call"):
            n1 = int(re.search(r"n=(\d+)", get_coordinate_qrcode_data()).group(1))
            n2 = int(re.search(r"n=(\d+)", get_coordinate_qrcode_data()).group(1))
            assert n2 == n1 + 1

        with subtests.test("contains dimension placeholder"):
            assert "d=??" in get_coordinate_qrcode_data(coordinate=(0, 0))

    def test_add_coordinate_qrcode(self, subtests):
        with subtests.test("adds geometry to parent"):
            parent = gf.Component()
            add_coordinate_qrcode(parent, coordinate=(0, 0))
            assert len(parent.insts) > 0

        with subtests.test("adds instance to parent"):
            parent = gf.Component()
            before = len(parent.insts)
            add_coordinate_qrcode(parent, coordinate=(100, 200))
            assert len(parent.insts) > before

    def test_qrcode_array(self, subtests):
        with subtests.test("2x2 returns component with instances"):
            c = qrcode_array(array_shape=(2, 2), array_pitch=(500, 500), scale=5)
            assert_valid_component(c, geometry=False)
            assert len(c.insts) > 0

        with subtests.test("3x3 has more instances than 2x2"):
            c2 = qrcode_array(array_shape=(2, 2), array_pitch=(500, 500), scale=5)
            c3 = qrcode_array(array_shape=(3, 3), array_pitch=(500, 500), scale=5)
            assert len(c3.insts) > len(c2.insts)

        with subtests.test("none shape and none component raises"):
            with pytest.raises(ValueError):
                qrcode_array(array_shape=None, component=None)

        with subtests.test("with component, none shape infers from bbox"):
            dummy = gf.Component("qrarray_test_dummy_bbox")
            dummy.add_polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)], layer=Layers.wg)
            c = qrcode_array(array_shape=None, array_pitch=(500, 500), scale=5,
                             component=dummy, pattern_name="test_bbox_pattern")
            assert_valid_component(c, geometry=False)

        with subtests.test("overlap avoidance suppresses placements"):
            blocker = gf.Component("qrarray_test_blocker")
            blocker.add_polygon([(-1e4, -1e4), (1e4, -1e4), (1e4, 1e4), (-1e4, 1e4)], layer=Layers.wg)
            c_blocked = qrcode_array(array_shape=(3, 3), array_pitch=(500, 500), scale=5,
                                     component=blocker, pattern_name="overlap_blocked")
            c_free = qrcode_array(array_shape=(3, 3), array_pitch=(500, 500), scale=5,
                                  pattern_name="overlap_free")
            assert len(c_blocked.insts) == 0 and len(c_free.insts) == 9
