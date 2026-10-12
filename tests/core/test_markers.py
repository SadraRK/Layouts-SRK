"""
Tests for layout.core.markers.
"""

import numpy as np
import pytest

from layout.core.layers import Layers
from layout.core.markers import (
    DLalignmarker,
    DLalignmarker_array,
    caliperarm,
    calipermarker,
    calipermarker_array,
    marker_cross,
    marker_cross_array,
    marker_ebl,
    marker_square_array,
    recframe,
)
from tests.helpers import assert_has_ports, assert_valid_component, poly_count

LAYER1 = Layers.label  # (1, 0)
LAYER2 = Layers.globalmarker  # (2, 0)


class TestMarkers:
    """layout.core.markers"""

    def test_marker_cross(self, subtests):
        with subtests.test("returns component with geometry"):
            c = marker_cross(center=(0, 0), arm_length=50, arm_width=2, layer=LAYER1)
            assert_valid_component(c)

        with subtests.test("label adds geometry"):
            without = marker_cross(arm_length=50, arm_width=2, layer=LAYER1, label=None)
            with_label = marker_cross(arm_length=50, arm_width=2, layer=LAYER1, label="X")
            assert poly_count(with_label) > poly_count(without)

        with subtests.test("arm_length affects bbox"):
            bb_small = marker_cross(arm_length=30, arm_width=2, layer=LAYER1).dbbox()
            bb_large = marker_cross(arm_length=100, arm_width=2, layer=LAYER1).dbbox()
            assert (bb_large.right - bb_large.left) > (bb_small.right - bb_small.left)

    def test_marker_cross_array(self, subtests):
        with subtests.test("returns component"):
            assert_valid_component(
                marker_cross_array(marker_x=200, marker_y=150, arm_length=50, layer=LAYER1),
                geometry=False,
            )

        with subtests.test("bbox covers four corners"):
            mx, my = 200, 150
            bb = marker_cross_array(
                marker_x=mx, marker_y=my, arm_length=10, arm_width=2, layer=LAYER1
            ).dbbox()
            assert bb.left < -mx + 1 and bb.right > mx - 1
            assert bb.bottom < -my + 1 and bb.top > my - 1

    def test_caliperarm(self, subtests):
        with subtests.test("returns component with geometry"):
            c = caliperarm(angle=0, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2)
            assert_valid_component(c)

        with subtests.test("angle rotates bbox"):
            bb0 = caliperarm(
                angle=0, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            bb90 = caliperarm(
                angle=90, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            assert (bb0.right - bb0.left) > (bb0.top - bb0.bottom)  # unrotated: wider than tall
            assert (bb90.top - bb90.bottom) > (bb90.right - bb90.left)  # rotated: taller than wide

    def test_calipermarker(self, subtests):
        c = calipermarker(arm_length=50, arm_width=2, num_notches=5, layer1=LAYER1, layer2=LAYER2)
        with subtests.test("returns component"):
            assert_valid_component(c, geometry=False)

        with subtests.test("has center_down and center_up ports"):
            assert_has_ports(c, "center_down", "center_up")

        with subtests.test("ports at origin"):
            np.testing.assert_allclose(c.ports["center_down"].center, [0.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(c.ports["center_up"].center, [0.0, 0.0], atol=1e-9)

    def test_calipermarker_array(self, subtests):
        kw = dict(
            chip_shape=(400, 300),
            arm_length=50,
            arm_width=2,
            num_notches=5,
            layer1=LAYER1,
            layer2=LAYER2,
        )
        with subtests.test("returns component"):
            assert_valid_component(calipermarker_array(**kw), geometry=False)

        with subtests.test("has ports"):
            c = calipermarker_array(**kw)
            assert_has_ports(c, "center_down", "center_up")

        with subtests.test("bbox spans chip corners"):
            bb = calipermarker_array(**kw).dbbox()
            assert bb.left < 0 and bb.right > 0 and bb.bottom < 0 and bb.top > 0

    def test_recframe(self, subtests):
        with subtests.test("larger square size produces larger bbox"):
            small = recframe(arm_width=2, square_size=30, layer1=LAYER1).dbbox()
            large = recframe(arm_width=2, square_size=80, layer1=LAYER1).dbbox()
            area = lambda b: (b.right - b.left) * (b.top - b.bottom)
            assert area(large) > area(small)

        with subtests.test("honors layer1 with a uniform-width frame"):
            c = recframe(arm_width=2, square_size=30, layer1=(7, 0))
            assert [tuple(l) for l in c.layers] == [(7, 0)]
            area = (
                sum(abs(p.area()) for v in c.get_polygons(by="tuple").values() for p in v)
                * c.kcl.dbu**2
            )
            assert area == pytest.approx(30 * 30 - 26 * 26, rel=1e-3)

    def test_DLalignmarker(self, subtests):
        with subtests.test("arm_length changes bbox"):
            small = DLalignmarker(
                center=(0, 0), arm_length=40, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            large = DLalignmarker(
                center=(0, 0), arm_length=100, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            assert (large.right - large.left) > (small.right - small.left)

        for center in ((0, 0), (100, 200)):
            c = DLalignmarker(center=center, arm_length=150, layer1=LAYER1, layer2=LAYER2)
            roles = ("the cross", "the inner solid grid", "the frame grid", "the outer solid grid")
            for role, inst in zip(roles, c.insts, strict=True):
                with subtests.test(f"{role} is centered on {center}"):
                    bb = inst.dbbox()
                    np.testing.assert_allclose((bb.center().x, bb.center().y), center, atol=0.01)

    def test_DLalignmarker_array(self, subtests):
        with subtests.test("returns component"):
            assert_valid_component(
                DLalignmarker_array(
                    marker_x=200, marker_y=150, arm_length=50, layer1=LAYER1, layer2=LAYER2
                ),
                geometry=False,
            )

        with subtests.test("bbox covers four corners"):
            mx, my = 200, 150
            bb = DLalignmarker_array(
                marker_x=mx, marker_y=my, arm_length=50, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            assert bb.left < -mx + 1 and bb.right > mx - 1
            assert bb.bottom < -my + 1 and bb.top > my - 1

    def test_marker_square_array(self, subtests):
        with subtests.test("bbox covers all four squares"):
            mx, my = 200, 150
            bb = marker_square_array(marker_x=mx, marker_y=my, size=10, layer=LAYER1).dbbox()
            assert bb.left < -mx + 1 and bb.right > mx - 1
            assert bb.bottom < -my + 1 and bb.top > my - 1

        with subtests.test("four separate polygons"):
            assert (
                poly_count(marker_square_array(marker_x=200, marker_y=150, size=10, layer=LAYER1))
                == 4
            )

    def test_marker_ebl(self, subtests):
        with subtests.test("returns component with geometry"):
            c = marker_ebl(chip_shape=(1000, 500), facet_length1=100)
            assert_valid_component(c)

        with subtests.test("chip shape affects x bbox"):
            small = marker_ebl(chip_shape=(500, 300), facet_length1=50).dbbox()
            large = marker_ebl(chip_shape=(2000, 800), facet_length1=50).dbbox()
            assert (large.right - large.left) > (small.right - small.left)

        with subtests.test("facet length affects y bbox"):
            short = marker_ebl(chip_shape=(1000, 500), facet_length1=50).dbbox()
            tall = marker_ebl(chip_shape=(1000, 500), facet_length1=400).dbbox()
            assert (tall.top - tall.bottom) > (short.top - short.bottom)
