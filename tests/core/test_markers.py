"""
Tests for layout.core.markers.
"""

import numpy as np
import pytest

from layout.core.layers import Layers
from layout.core.markers import (
    _marker_caliper_arm,
    _marker_frame,
    marker_caliper,
    marker_caliper_array,
    marker_cross,
    marker_cross_array,
    marker_dicing,
    marker_ebl,
    marker_square_array,
    marker_vernier,
    marker_vernier_array,
)
from tests.helpers import assert_has_ports, assert_valid_component, merged_region, poly_count

LAYER1 = Layers.label  # (1, 0)
LAYER2 = Layers.globalmarker  # (2, 0)


class TestMarkers:
    """layout.core.markers"""

    def test_every_marker_publishes_placement_center_ports(self, subtests):
        markers = {
            "marker_cross": marker_cross(arm_length=25, layer=LAYER1),
            "marker_cross_array": marker_cross_array(chip_shape=(400, 300), arm_length=25),
            "marker_caliper": marker_caliper(arm_length=50, num_notches=5),
            "marker_caliper_array": marker_caliper_array(chip_shape=(400, 300), arm_length=50),
            "marker_vernier": marker_vernier(arm_length=50),
            "marker_vernier_array": marker_vernier_array(chip_shape=(400, 300), arm_length=50),
            "marker_square_array": marker_square_array(chip_shape=(400, 300), size=10),
            "marker_ebl": marker_ebl(chip_shape=(2000, 1000)),
            "marker_dicing": marker_dicing(chip_shape=(2000, 1000), facet_length=100),
        }
        for name, c in markers.items():
            with subtests.test(f"{name} has placement ports at its center"):
                assert_has_ports(c, "center_down", "center_up")
                for port in ("center_down", "center_up"):
                    assert c.ports[port].port_type == "placement"
                    np.testing.assert_allclose(c.ports[port].center, [0.0, 0.0], atol=1e-9)

    def test_arm_length_is_center_to_tip(self, subtests):
        with subtests.test("cross spans twice arm_length"):
            bb = marker_cross(arm_length=40, arm_width=2, layer=LAYER1).dbbox()
            assert bb.right - bb.left == pytest.approx(80)

        with subtests.test("caliper cross spans twice arm_length"):
            bb = marker_caliper(arm_length=40, arm_width=2, layer2=None).dbbox()
            assert bb.right - bb.left == pytest.approx(80)

        with subtests.test("vernier cross spans twice arm_length"):
            c = marker_vernier(arm_length=40)
            bb = c.insts[0].dbbox()
            assert bb.right - bb.left == pytest.approx(80)

    def test_marker_cross(self, subtests):
        with subtests.test("returns component with geometry"):
            c = marker_cross(arm_length=25, arm_width=2, layer=LAYER1)
            assert_valid_component(c)

        with subtests.test("label adds geometry"):
            without = marker_cross(arm_length=25, arm_width=2, layer=LAYER1, label=None)
            with_label = marker_cross(arm_length=25, arm_width=2, layer=LAYER1, label="X")
            assert poly_count(with_label) > poly_count(without)

        with subtests.test("arm_length affects bbox"):
            bb_small = marker_cross(arm_length=15, arm_width=2, layer=LAYER1).dbbox()
            bb_large = marker_cross(arm_length=50, arm_width=2, layer=LAYER1).dbbox()
            assert (bb_large.right - bb_large.left) > (bb_small.right - bb_small.left)

    def test_marker_cross_array(self, subtests):
        with subtests.test("returns component"):
            assert_valid_component(
                marker_cross_array(chip_shape=(400, 300), arm_length=25, layer=LAYER1),
                geometry=False,
            )

        with subtests.test("bbox covers four corners"):
            mx, my = 200, 150
            bb = marker_cross_array(
                chip_shape=(2 * mx, 2 * my), arm_length=5, arm_width=2, layer=LAYER1
            ).dbbox()
            assert bb.left < -mx + 1 and bb.right > mx - 1
            assert bb.bottom < -my + 1 and bb.top > my - 1

    def test_marker_caliper_arm(self, subtests):
        with subtests.test("returns component with geometry"):
            c = _marker_caliper_arm(
                angle=0, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2
            )
            assert_valid_component(c)

        with subtests.test("angle rotates bbox"):
            bb0 = _marker_caliper_arm(
                angle=0, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            bb90 = _marker_caliper_arm(
                angle=90, num_notches=5, notch_width=1, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            assert (bb0.right - bb0.left) > (bb0.top - bb0.bottom)  # unrotated: wider than tall
            assert (bb90.top - bb90.bottom) > (bb90.right - bb90.left)  # rotated: taller than wide

    def test_marker_caliper(self, subtests):
        c = marker_caliper(arm_length=50, arm_width=2, num_notches=5, layer1=LAYER1, layer2=LAYER2)
        with subtests.test("returns component"):
            assert_valid_component(c, geometry=False)

        with subtests.test("has center_down and center_up ports"):
            assert_has_ports(c, "center_down", "center_up")

        with subtests.test("ports at origin"):
            np.testing.assert_allclose(c.ports["center_down"].center, [0.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(c.ports["center_up"].center, [0.0, 0.0], atol=1e-9)

    def test_marker_caliper_array(self, subtests):
        kw = dict(
            chip_shape=(400, 300),
            arm_length=50,
            arm_width=2,
            num_notches=5,
            layer1=LAYER1,
            layer2=LAYER2,
        )
        with subtests.test("returns component"):
            assert_valid_component(marker_caliper_array(**kw), geometry=False)

        with subtests.test("has ports"):
            c = marker_caliper_array(**kw)
            assert_has_ports(c, "center_down", "center_up")

        with subtests.test("bbox spans chip corners"):
            bb = marker_caliper_array(**kw).dbbox()
            assert bb.left < 0 and bb.right > 0 and bb.bottom < 0 and bb.top > 0

        def center_area(size):
            c = marker_caliper_array(
                chip_shape=(400, 300), arm_length=50, layer2=None, center_square_size=size
            )
            return merged_region(c, LAYER1).area() * c.kcl.dbu**2

        with subtests.test("a center_square_size below 3 draws smaller squares"):
            # Four markers, two squares each, the cross arms unchanged.
            assert center_area(3) - center_area(2) == pytest.approx(8 * (9 - 4), abs=1e-6)

        with subtests.test("a center_square_size above 3 draws larger squares"):
            assert center_area(5) > center_area(3)

    def test_marker_frame(self, subtests):
        with subtests.test("larger size produces larger bbox"):
            small = _marker_frame(arm_width=2, size=30, layer=LAYER1).dbbox()
            large = _marker_frame(arm_width=2, size=80, layer=LAYER1).dbbox()
            area = lambda b: (b.right - b.left) * (b.top - b.bottom)
            assert area(large) > area(small)

        with subtests.test("honors layer with a uniform-width frame"):
            c = _marker_frame(arm_width=2, size=30, layer=(7, 0))
            assert [tuple(l) for l in c.layers] == [(7, 0)]
            area = (
                sum(abs(p.area()) for v in c.get_polygons(by="tuple").values() for p in v)
                * c.kcl.dbu**2
            )
            assert area == pytest.approx(30 * 30 - 26 * 26, rel=1e-3)

    def test_marker_vernier(self, subtests):
        with subtests.test("arm_length changes bbox"):
            small = marker_vernier(arm_length=40, layer1=LAYER1, layer2=LAYER2).dbbox()
            large = marker_vernier(arm_length=100, layer1=LAYER1, layer2=LAYER2).dbbox()
            assert (large.right - large.left) > (small.right - small.left)

        c = marker_vernier(arm_length=150, layer1=LAYER1, layer2=LAYER2)
        roles = ("the cross", "the inner solid grid", "the frame grid", "the outer solid grid")
        for role, inst in zip(roles, c.insts, strict=True):
            with subtests.test(f"{role} is centered on the origin"):
                bb = inst.dbbox()
                np.testing.assert_allclose((bb.center().x, bb.center().y), (0, 0), atol=0.01)

    def test_marker_vernier_array(self, subtests):
        with subtests.test("returns component"):
            assert_valid_component(
                marker_vernier_array(
                    chip_shape=(400, 300), arm_length=50, layer1=LAYER1, layer2=LAYER2
                ),
                geometry=False,
            )

        with subtests.test("bbox covers four corners"):
            mx, my = 200, 150
            bb = marker_vernier_array(
                chip_shape=(2 * mx, 2 * my), arm_length=50, layer1=LAYER1, layer2=LAYER2
            ).dbbox()
            assert bb.left < -mx + 1 and bb.right > mx - 1
            assert bb.bottom < -my + 1 and bb.top > my - 1

    def test_marker_square_array(self, subtests):
        with subtests.test("bbox covers all four squares"):
            mx, my = 200, 150
            bb = marker_square_array(chip_shape=(2 * mx, 2 * my), size=10, layer=LAYER1).dbbox()
            assert bb.left < -mx + 1 and bb.right > mx - 1
            assert bb.bottom < -my + 1 and bb.top > my - 1

        with subtests.test("four separate polygons"):
            assert (
                poly_count(marker_square_array(chip_shape=(400, 300), size=10, layer=LAYER1)) == 4
            )

    def test_marker_ebl(self, subtests):
        c = marker_ebl(chip_shape=(2000, 1000), layer=LAYER1)
        with subtests.test("draws on layer and the shield squares on shield"):
            assert {tuple(l) for l in c.layers} == {tuple(LAYER1), (17, 0)}

        with subtests.test("shield squares are centered on the chip corners"):
            bb = merged_region(c, Layers.shield).bbox()
            dbu = c.kcl.dbu
            assert (bb.left * dbu, bb.top * dbu) == pytest.approx((-1200, 700))

    def test_marker_dicing(self, subtests):
        with subtests.test("returns component with geometry"):
            c = marker_dicing(chip_shape=(1000, 500), facet_length=100)
            assert_valid_component(c)

        with subtests.test("chip shape affects x bbox"):
            small = marker_dicing(chip_shape=(500, 300), facet_length=50).dbbox()
            large = marker_dicing(chip_shape=(2000, 800), facet_length=50).dbbox()
            assert (large.right - large.left) > (small.right - small.left)

        with subtests.test("facet length affects y bbox"):
            short = marker_dicing(chip_shape=(1000, 500), facet_length=50).dbbox()
            tall = marker_dicing(chip_shape=(1000, 500), facet_length=400).dbbox()
            assert (tall.top - tall.bottom) > (short.top - short.bottom)

        with subtests.test("layer sets the drawn layer"):
            c = marker_dicing(chip_shape=(1000, 500), facet_length=100, layer=LAYER1)
            assert [tuple(l) for l in c.layers] == [tuple(LAYER1)]
