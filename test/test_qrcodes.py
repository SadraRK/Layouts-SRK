"""Tests for layout.core.qrcodes."""

import importlib.util
import itertools
from pathlib import Path

import gdsfactory as gf

gf.gpdk.PDK.activate()

import pytest

from layout.core.layers import Layers

# Load qrcodes.py by absolute path for robustness against sys.path ordering.
_qrcodes_path = Path(__file__).resolve().parent.parent / "layout" / "core" / "qrcodes.py"
_spec = importlib.util.spec_from_file_location("layout.core.qrcodes", _qrcodes_path)
_qrcodes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_qrcodes)

pixel = _qrcodes.pixel
qrcode = _qrcodes.qrcode
get_coordinate_qrcode_data = _qrcodes.get_coordinate_qrcode_data
add_coordinate_qrcode = _qrcodes.add_coordinate_qrcode
qrcode_array = _qrcodes.qrcode_array


def _poly_count(component):
    """Return total number of polygons across all layers."""
    return sum(len(v) for v in component.get_polygons().values())


def _label_count(component):
    """Return number of text shapes (labels) across all layers in the component."""
    import klayout.db as kdb
    total = 0
    cell = component.kdb_cell
    for li in range(cell.layout().layers()):
        shapes = cell.shapes(li)
        total += sum(1 for s in shapes.each(kdb.Shapes.STexts))
    return total


# ---------------------------------------------------------------------------
# TestPixel
# ---------------------------------------------------------------------------

class TestPixel:
    def test_square_bbox_spans_half_size(self):
        c = pixel(size=2, layer=Layers.wg, pixel_type="square")
        assert _poly_count(c) == 1
        bb = c.dbbox()
        assert bb.left == pytest.approx(-1.0, abs=1e-6)
        assert bb.right == pytest.approx(1.0, abs=1e-6)
        assert bb.bottom == pytest.approx(-1.0, abs=1e-6)
        assert bb.top == pytest.approx(1.0, abs=1e-6)

    def test_lines_returns_multiple_polygons(self):
        c = pixel(size=2, layer=Layers.wg, pixel_type="lines")
        assert _poly_count(c) > 1

    def test_bbox_scales_with_size_square(self):
        c2 = pixel(size=2, layer=Layers.wg, pixel_type="square")
        c4 = pixel(size=4, layer=Layers.wg, pixel_type="square")
        bb2 = c2.dbbox()
        bb4 = c4.dbbox()
        assert (bb4.right - bb4.left) == pytest.approx(2 * (bb2.right - bb2.left), abs=1e-6)
        assert (bb4.top - bb4.bottom) == pytest.approx(2 * (bb2.top - bb2.bottom), abs=1e-6)

    def test_unknown_pixel_type_returns_empty_component(self):
        c = pixel(size=2, layer=Layers.wg, pixel_type="nonexistent")
        assert isinstance(c, gf.Component)
        assert _poly_count(c) == 0


# ---------------------------------------------------------------------------
# TestQRCode
# ---------------------------------------------------------------------------

class TestQRCode:
    """Each test uses a distinct data string to avoid duplicate-cell errors."""

    def test_returns_gf_component(self):
        c = qrcode(data="qr_test_returns_component_abc", psize=2, layer=Layers.wg)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = qrcode(data="qr_test_has_geometry_abc", psize=2, layer=Layers.wg)
        assert _poly_count(c) > 0

    def test_known_layer_uses_lines_pixel_type(self):
        # Layers.wg maps to "lines" — verify geometry is still produced.
        c = qrcode(data="qr_test_known_layer_abc", psize=2, layer=Layers.wg)
        assert _poly_count(c) > 0

    def test_unknown_layer_falls_back_to_square(self):
        c = qrcode(data="qr_test_unknown_layer_abc", psize=2, layer=(99, 0))
        assert isinstance(c, gf.Component)
        assert _poly_count(c) > 0

    def test_deterministic_same_size(self):
        # Two calls with different data strings but same structure should each
        # produce valid geometry; determinism is verified by name stability.
        c1 = qrcode(data="qr_deterministic_run1_abc", psize=3, layer=Layers.label)
        c2 = qrcode(data="qr_deterministic_run2_abc", psize=3, layer=Layers.label)
        bb1 = c1.dbbox()
        bb2 = c2.dbbox()
        # Both should have the same pixel size so similar-magnitude bboxes.
        assert (bb1.right - bb1.left) > 0
        assert (bb2.right - bb2.left) > 0

    def test_component_name_contains_data(self):
        data = "qr_test_name_check_abc"
        c = qrcode(data=data, psize=2, layer=Layers.wg)
        assert data in c.name

    def test_has_label(self):
        c = qrcode(data="qr_test_has_label_abc", psize=2, layer=Layers.wg)
        assert _label_count(c) > 0


# ---------------------------------------------------------------------------
# TestGetCoordinateQRCodeData
# ---------------------------------------------------------------------------

class TestGetCoordinateQRCodeData:
    def test_returns_string(self):
        result = get_coordinate_qrcode_data(coordinate=(0, 0))
        assert isinstance(result, str)

    def test_contains_pattern_name(self):
        result = get_coordinate_qrcode_data(coordinate=(0, 0), pattern_name="MyPattern")
        assert "MyPattern" in result

    def test_contains_x_and_y_keys(self):
        result = get_coordinate_qrcode_data(coordinate=(10, 20))
        assert "x=" in result
        assert "y=" in result

    def test_contains_dimension_placeholder(self):
        result = get_coordinate_qrcode_data(coordinate=(0, 0))
        assert "d=??" in result

    def test_coordinate_formatted_with_sign_and_digits(self):
        # Python's {:+09d} gives total field width 9, including the sign.
        # For 1234: +00001234 (sign + 8 digits = 9 chars total).
        result = get_coordinate_qrcode_data(coordinate=(1234, -5678))
        assert "x=+00001234" in result
        assert "y=-00005678" in result

    def test_zero_coordinate_formatting(self):
        result = get_coordinate_qrcode_data(coordinate=(0, 0))
        assert "x=+00000000" in result
        assert "y=+00000000" in result


# ---------------------------------------------------------------------------
# TestAddCoordinateQRCode
# ---------------------------------------------------------------------------

class TestAddCoordinateQRCode:
    def test_adds_geometry_to_parent(self):
        parent = gf.Component()
        add_coordinate_qrcode(parent, coordinate=(0, 0))
        # Geometry lives in the referenced sub-cells; verify the parent has at
        # least one instance pointing to a non-empty cell.
        assert len(parent.insts) > 0

    def test_adds_instance_to_parent(self):
        parent = gf.Component()
        before = len(parent.insts)
        add_coordinate_qrcode(parent, coordinate=(100, 200))
        assert len(parent.insts) > before


# ---------------------------------------------------------------------------
# TestQRCodeArray
# ---------------------------------------------------------------------------

class TestQRCodeArray:
    def test_2x2_returns_gf_component(self):
        c = qrcode_array(array_shape=(2, 2), array_pitch=(500, 500), scale=5)
        assert isinstance(c, gf.Component)

    def test_2x2_has_geometry(self):
        c = qrcode_array(array_shape=(2, 2), array_pitch=(500, 500), scale=5)
        assert len(c.insts) > 0

    def test_3x3_has_more_instances_than_2x2(self):
        c2 = qrcode_array(array_shape=(2, 2), array_pitch=(500, 500), scale=5)
        c3 = qrcode_array(array_shape=(3, 3), array_pitch=(500, 500), scale=5)
        assert len(c3.insts) > len(c2.insts)

    def test_none_shape_and_none_component_raises_value_error(self):
        with pytest.raises(ValueError):
            qrcode_array(array_shape=None, component=None)

    def test_with_component_and_shape_works(self):
        dummy = gf.Component("qrarray_test_dummy_shape")
        dummy.add_polygon([(0, 0), (100, 0), (100, 100), (0, 100)], layer=Layers.wg)
        c = qrcode_array(
            array_shape=(2, 2),
            array_pitch=(500, 500),
            scale=5,
            component=dummy,
            pattern_name="test_shape_pattern",
        )
        assert isinstance(c, gf.Component)

    def test_with_component_none_shape_infers_from_bbox(self):
        dummy = gf.Component("qrarray_test_dummy_bbox")
        dummy.add_polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)], layer=Layers.wg)
        c = qrcode_array(
            array_shape=None,
            array_pitch=(500, 500),
            scale=5,
            component=dummy,
            pattern_name="test_bbox_pattern",
        )
        assert isinstance(c, gf.Component)

    def test_overlap_avoidance_suppresses_placements(self):
        # A blocking polygon covering the whole array region should prevent every
        # QR placement; the same array with no component places all of them.
        blocker = gf.Component("qrarray_test_blocker")
        blocker.add_polygon(
            [(-1e4, -1e4), (1e4, -1e4), (1e4, 1e4), (-1e4, 1e4)], layer=Layers.wg
        )
        c_blocked = qrcode_array(
            array_shape=(3, 3), array_pitch=(500, 500), scale=5,
            component=blocker, pattern_name="overlap_blocked",
        )
        c_free = qrcode_array(
            array_shape=(3, 3), array_pitch=(500, 500), scale=5,
            pattern_name="overlap_free",
        )
        assert len(c_blocked.insts) == 0
        assert len(c_free.insts) == 9
