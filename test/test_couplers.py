"""Tests for layout.components.couplers."""

import numpy as np
import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.components.couplers import (
    crossing,
    crossing_tapered,
    directional_coupler,
    directional_coupler_straight,
    y_junction,
)


# ---------------------------------------------------------------------------
# TestCrossing
# ---------------------------------------------------------------------------

class TestCrossing:
    def test_returns_component(self):
        c = crossing()
        assert isinstance(c, gf.Component)

    def test_has_four_named_ports(self):
        c = crossing()
        for name in ("o1", "o2", "o3", "o4"):
            assert name in c.ports

    def test_port_positions_at_cardinal_edges(self):
        base_length = 50
        c = crossing(base_length=base_length)
        half = base_length / 2
        # o1 east (0°), o2 north (90°), o3 west (180°), o4 south (270°)
        expected = {
            "o1": (half, 0),
            "o2": (0, half),
            "o3": (-half, 0),
            "o4": (0, -half),
        }
        for name, (ex, ey) in expected.items():
            center = np.array(c.ports[name].center)
            np.testing.assert_allclose(center, [ex, ey], atol=1e-3)

    def test_port_orientations_cardinal(self):
        c = crossing()
        orientations = {name: c.ports[name].orientation for name in ("o1", "o2", "o3", "o4")}
        expected = {"o1": 0, "o2": 90, "o3": 180, "o4": 270}
        for name, deg in expected.items():
            assert abs(orientations[name] % 360 - deg) < 0.5, (
                f"port {name}: expected {deg}°, got {orientations[name]}"
            )

    def test_has_geometry(self):
        assert len(crossing().get_polygons()) > 0

    def test_base_length_scales_port_positions(self):
        c_small = crossing(base_length=30)
        c_large = crossing(base_length=80)
        x_small = abs(np.array(c_small.ports["o1"].center)[0])
        x_large = abs(np.array(c_large.ports["o1"].center)[0])
        assert x_large > x_small


# ---------------------------------------------------------------------------
# TestDirectionalCoupler
# ---------------------------------------------------------------------------

class TestDirectionalCoupler:
    def test_returns_component(self):
        assert isinstance(directional_coupler(), gf.Component)

    def test_has_all_eight_ports(self):
        c = directional_coupler()
        for name in ("o1", "o2", "o3", "o4", "ur", "ul", "lr", "ll"):
            assert name in c.ports, f"missing port {name!r}"

    def test_o1_o2_on_left(self):
        c = directional_coupler()
        assert c.ports["o1"].center[0] < 0
        assert c.ports["o2"].center[0] < 0

    def test_o3_o4_on_right(self):
        c = directional_coupler()
        assert c.ports["o3"].center[0] > 0
        assert c.ports["o4"].center[0] > 0

    def test_gap_affects_vertical_separation(self):
        c_small = directional_coupler(gap=0.5)
        c_large = directional_coupler(gap=3.0)
        # o3 and o4 are upper/lower right ports; their y-separation should grow with gap
        y3_small = c_small.ports["o3"].center[1]
        y4_small = c_small.ports["o4"].center[1]
        y3_large = c_large.ports["o3"].center[1]
        y4_large = c_large.ports["o4"].center[1]
        sep_small = abs(y3_small - y4_small)
        sep_large = abs(y3_large - y4_large)
        assert sep_large > sep_small

    def test_length_affects_horizontal_extent(self):
        c_short = directional_coupler(length=20)
        c_long = directional_coupler(length=100)
        bb_short = c_short.dbbox()
        bb_long = c_long.dbbox()
        assert (bb_long.right - bb_long.left) > (bb_short.right - bb_short.left)

    def test_has_geometry(self):
        assert len(directional_coupler().get_polygons()) > 0


# ---------------------------------------------------------------------------
# TestDirectionalCouplerStraight
# ---------------------------------------------------------------------------

class TestDirectionalCouplerStraight:
    def test_returns_component(self):
        assert isinstance(directional_coupler_straight(), gf.Component)

    def test_has_four_output_ports(self):
        c = directional_coupler_straight()
        for name in ("lr", "ll", "ur", "ul"):
            assert name in c.ports, f"missing port {name!r}"

    def test_output_ports_east_or_west_facing(self):
        c = directional_coupler_straight()
        for name in ("lr", "ll", "ur", "ul"):
            ori = c.ports[name].orientation % 360
            # Should be near 0° (east) or 180° (west)
            assert min(ori, abs(ori - 180), abs(ori - 360)) < 5, (
                f"port {name}: orientation {ori}° not near 0° or 180°"
            )

    def test_has_geometry(self):
        assert len(directional_coupler_straight().get_polygons()) > 0

    def test_lr_ur_on_right_ll_ul_on_left(self):
        c = directional_coupler_straight()
        assert c.ports["lr"].center[0] > 0
        assert c.ports["ur"].center[0] > 0
        assert c.ports["ll"].center[0] < 0
        assert c.ports["ul"].center[0] < 0


# ---------------------------------------------------------------------------
# TestYJunction
# ---------------------------------------------------------------------------

class TestYJunction:
    def test_returns_component(self):
        assert isinstance(y_junction(), gf.Component)

    def test_has_geometry(self):
        assert len(y_junction().get_polygons()) > 0


# ---------------------------------------------------------------------------
# TestCrossingTapered
# ---------------------------------------------------------------------------

class TestCrossingTapered:
    def test_returns_component(self):
        c = crossing_tapered()
        assert isinstance(c, gf.Component)

    def test_has_four_ports(self):
        c = crossing_tapered()
        for name in ("o1", "o2", "o3", "o4"):
            assert name in c.ports

    def test_has_geometry(self):
        c = crossing_tapered()
        assert len(c.get_polygons()) > 0
