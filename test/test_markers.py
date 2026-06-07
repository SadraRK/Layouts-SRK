"""Tests for layout.core.markers."""

import numpy as np
import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.core.markers import (
    marker_cross,
    marker_cross_array,
    caliperarm,
    calipermarker,
    calipermarker_array,
    recframe,
    DLalignmarker,
    DLalignmarker_array,
    marker_square_array,
    marker_ebl,
)
from layout.core.layers import Layers

LAYER1 = Layers.label        # (1, 0)
LAYER2 = Layers.globalmarker # (2, 0)


# ---------------------------------------------------------------------------
# TestMarkerCross
# ---------------------------------------------------------------------------

class TestMarkerCross:
    def test_returns_component(self):
        c = marker_cross(center=(0, 0), arm_length=50, arm_width=2, layer=LAYER1)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = marker_cross(center=(0, 0), arm_length=50, arm_width=2, layer=LAYER1)
        assert len(c.get_polygons()) > 0

    def test_label_adds_geometry(self):
        def poly_count(c):
            return sum(len(v) for v in c.get_polygons().values())
        without = marker_cross(arm_length=50, arm_width=2, layer=LAYER1, label=None)
        with_label = marker_cross(arm_length=50, arm_width=2, layer=LAYER1, label="X")
        assert poly_count(with_label) > poly_count(without)

    def test_arm_length_affects_bbox(self):
        small = marker_cross(arm_length=30, arm_width=2, layer=LAYER1)
        large = marker_cross(arm_length=100, arm_width=2, layer=LAYER1)
        bb_small = small.dbbox()
        bb_large = large.dbbox()
        assert (bb_large.right - bb_large.left) > (bb_small.right - bb_small.left)


# ---------------------------------------------------------------------------
# TestMarkerCrossArray
# ---------------------------------------------------------------------------

class TestMarkerCrossArray:
    def test_returns_component(self):
        c = marker_cross_array(marker_x=200, marker_y=150, arm_length=50, layer=LAYER1)
        assert isinstance(c, gf.Component)

    def test_bbox_covers_four_corners(self):
        mx, my = 200, 150
        c = marker_cross_array(marker_x=mx, marker_y=my, arm_length=10, arm_width=2, layer=LAYER1)
        bb = c.dbbox()
        # All four crosses sit at ±mx, ±my so the bbox must span them.
        assert bb.left < -mx + 1
        assert bb.right > mx - 1
        assert bb.bottom < -my + 1
        assert bb.top > my - 1


# ---------------------------------------------------------------------------
# TestCaliperArm
# ---------------------------------------------------------------------------

class TestCaliperArm:
    def test_returns_component(self):
        c = caliperarm(angle=0, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = caliperarm(angle=0, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2)
        assert len(c.get_polygons()) > 0

    def test_angle_rotates_bbox(self):
        c0 = caliperarm(angle=0,  num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2)
        c90 = caliperarm(angle=90, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2)
        bb0  = c0.dbbox()
        bb90 = c90.dbbox()
        width0  = bb0.right  - bb0.left
        height0 = bb0.top    - bb0.bottom
        width90  = bb90.right  - bb90.left
        height90 = bb90.top    - bb90.bottom
        # Rotating 90° swaps the dominant dimension.
        assert width0 > height0   # unrotated: wider than tall
        assert height90 > width90  # rotated 90°: taller than wide


# ---------------------------------------------------------------------------
# TestCaliperMarker
# ---------------------------------------------------------------------------

class TestCaliperMarker:
    def test_returns_component(self):
        c = calipermarker(arm_length=50, arm_width=2, num_notches=5, layer1=LAYER1, layer2=LAYER2)
        assert isinstance(c, gf.Component)

    def test_has_ports_center_down_and_up(self):
        c = calipermarker(arm_length=50, arm_width=2, num_notches=5, layer1=LAYER1, layer2=LAYER2)
        assert 'center_down' in c.ports
        assert 'center_up' in c.ports

    def test_ports_at_origin(self):
        c = calipermarker(arm_length=50, arm_width=2, num_notches=5, layer1=LAYER1, layer2=LAYER2)
        np.testing.assert_allclose(c.ports['center_down'].center, [0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(c.ports['center_up'].center,   [0.0, 0.0], atol=1e-9)


# ---------------------------------------------------------------------------
# TestCaliperMarkerArray
# ---------------------------------------------------------------------------

class TestCaliperMarkerArray:
    def test_returns_component(self):
        c = calipermarker_array(
            chip_shape=(400, 300), arm_length=50, arm_width=2,
            num_notches=5, layer1=LAYER1, layer2=LAYER2
        )
        assert isinstance(c, gf.Component)

    def test_has_ports(self):
        c = calipermarker_array(
            chip_shape=(400, 300), arm_length=50, arm_width=2,
            num_notches=5, layer1=LAYER1, layer2=LAYER2
        )
        assert 'center_down' in c.ports
        assert 'center_up' in c.ports

    def test_bbox_spans_chip_corners(self):
        chip = (400, 300)
        c = calipermarker_array(
            chip_shape=chip, arm_length=50, arm_width=2,
            num_notches=5, layer1=LAYER1, layer2=LAYER2
        )
        bb = c.dbbox()
        # Markers placed at ±chip/2, so bbox must span both halves.
        assert bb.left < 0 and bb.right > 0
        assert bb.bottom < 0 and bb.top > 0


# ---------------------------------------------------------------------------
# TestRecframe
# ---------------------------------------------------------------------------

class TestRecframe:
    def test_returns_component(self):
        c = recframe(arm_width=2, square_size=30, layer1=LAYER1)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = recframe(arm_width=2, square_size=30, layer1=LAYER1)
        assert len(c.get_polygons()) > 0

    def test_larger_square_size_produces_larger_bbox(self):
        small = recframe(arm_width=2, square_size=30, layer1=LAYER1)
        large = recframe(arm_width=2, square_size=80, layer1=LAYER1)
        bb_small = small.dbbox()
        bb_large = large.dbbox()
        size_small = (bb_small.right - bb_small.left) * (bb_small.top - bb_small.bottom)
        size_large = (bb_large.right - bb_large.left) * (bb_large.top - bb_large.bottom)
        assert size_large > size_small


# ---------------------------------------------------------------------------
# TestDLAlignMarker
# ---------------------------------------------------------------------------

class TestDLAlignMarker:
    def test_returns_component(self):
        c = DLalignmarker(center=(0, 0), arm_length=50, layer1=LAYER1, layer2=LAYER2)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = DLalignmarker(center=(0, 0), arm_length=50, layer1=LAYER1, layer2=LAYER2)
        assert len(c.get_polygons()) > 0

    def test_arm_length_changes_bbox(self):
        small = DLalignmarker(center=(0, 0), arm_length=40,  layer1=LAYER1, layer2=LAYER2)
        large = DLalignmarker(center=(0, 0), arm_length=100, layer1=LAYER1, layer2=LAYER2)
        bb_small = small.dbbox()
        bb_large = large.dbbox()
        span_small = bb_small.right - bb_small.left
        span_large = bb_large.right - bb_large.left
        assert span_large > span_small

    def test_center_shifts_bbox(self):
        c0 = DLalignmarker(center=(0,   0),  arm_length=50, layer1=LAYER1, layer2=LAYER2)
        c1 = DLalignmarker(center=(100, 200), arm_length=50, layer1=LAYER1, layer2=LAYER2)
        bb0 = c0.dbbox()
        bb1 = c1.dbbox()
        np.testing.assert_allclose(
            bb1.center().x - bb0.center().x, 100, atol=1.0
        )
        np.testing.assert_allclose(
            bb1.center().y - bb0.center().y, 200, atol=1.0
        )


# ---------------------------------------------------------------------------
# TestDLAlignMarkerArray
# ---------------------------------------------------------------------------

class TestDLAlignMarkerArray:
    def test_returns_component(self):
        c = DLalignmarker_array(
            marker_x=200, marker_y=150, arm_length=50, layer1=LAYER1, layer2=LAYER2
        )
        assert isinstance(c, gf.Component)

    def test_bbox_covers_four_corners(self):
        mx, my = 200, 150
        c = DLalignmarker_array(
            marker_x=mx, marker_y=my, arm_length=50, layer1=LAYER1, layer2=LAYER2
        )
        bb = c.dbbox()
        assert bb.left < -mx + 1
        assert bb.right > mx - 1
        assert bb.bottom < -my + 1
        assert bb.top > my - 1


# ---------------------------------------------------------------------------
# TestMarkerSquareArray
# ---------------------------------------------------------------------------

class TestMarkerSquareArray:
    def test_returns_component(self):
        c = marker_square_array(marker_x=200, marker_y=150, size=10, layer=LAYER1)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = marker_square_array(marker_x=200, marker_y=150, size=10, layer=LAYER1)
        assert len(c.get_polygons()) > 0

    def test_bbox_covers_all_four_squares(self):
        mx, my = 200, 150
        c = marker_square_array(marker_x=mx, marker_y=my, size=10, layer=LAYER1)
        bb = c.dbbox()
        assert bb.left < -mx + 1
        assert bb.right > mx - 1
        assert bb.bottom < -my + 1
        assert bb.top > my - 1

    def test_four_separate_polygons(self):
        # One square per corner → exactly 4 polygons total across all layers.
        c = marker_square_array(marker_x=200, marker_y=150, size=10, layer=LAYER1)
        total = sum(len(v) for v in c.get_polygons().values())
        assert total == 4


# ---------------------------------------------------------------------------
# TestMarkerEBL
# ---------------------------------------------------------------------------

class TestMarkerEBL:
    def test_returns_component(self):
        c = marker_ebl(chip_shape=(1000, 500), facet_length1=100)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = marker_ebl(chip_shape=(1000, 500), facet_length1=100)
        assert len(c.get_polygons()) > 0

    def test_chip_shape_affects_bbox(self):
        small = marker_ebl(chip_shape=(500,  300), facet_length1=50)
        large = marker_ebl(chip_shape=(2000, 800), facet_length1=50)
        bb_small = small.dbbox()
        bb_large = large.dbbox()
        span_x_small = bb_small.right - bb_small.left
        span_x_large = bb_large.right - bb_large.left
        assert span_x_large > span_x_small

    def test_facet_length_affects_y_bbox(self):
        short = marker_ebl(chip_shape=(1000, 500), facet_length1=50)
        tall  = marker_ebl(chip_shape=(1000, 500), facet_length1=400)
        bb_short = short.dbbox()
        bb_tall  = tall.dbbox()
        span_y_short = bb_short.top - bb_short.bottom
        span_y_tall  = bb_tall.top  - bb_tall.bottom
        assert span_y_tall > span_y_short
