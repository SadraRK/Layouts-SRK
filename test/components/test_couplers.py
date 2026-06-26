"""Tests for layout.components.couplers."""

import numpy as np
import pytest
import gdsfactory as gf

from layout.components.couplers import (
    crossing,
    crossing_tapered,
    directional_coupler,
    directional_coupler_straight,
    y_junction,
)
from test.helpers import assert_has_ports, assert_orientations, assert_valid_component


class TestCouplers:
    """layout.components.couplers"""

    def test_crossing(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(crossing())

        with subtests.test("o1..o4 at cardinal edges"):
            base_length = 50
            c = crossing(base_length=base_length)
            half = base_length / 2
            expected = {"o1": (half, 0), "o2": (0, half), "o3": (-half, 0), "o4": (0, -half)}
            for name, (ex, ey) in expected.items():
                np.testing.assert_allclose(np.array(c.ports[name].center), [ex, ey], atol=1e-3)

        with subtests.test("port orientations cardinal"):
            assert_orientations(crossing(), {"o1": 0, "o2": 90, "o3": 180, "o4": 270})

        with subtests.test("base_length scales port positions"):
            x_small = abs(np.array(crossing(base_length=30).ports["o1"].center)[0])
            x_large = abs(np.array(crossing(base_length=80).ports["o1"].center)[0])
            assert x_large > x_small

    def test_directional_coupler(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(directional_coupler())

        with subtests.test("o1/o2 on left, o3/o4 on right"):
            c = directional_coupler()
            assert c.ports["o1"].center[0] < 0 and c.ports["o2"].center[0] < 0
            assert c.ports["o3"].center[0] > 0 and c.ports["o4"].center[0] > 0

        with subtests.test("named corner ports in correct quadrants"):
            c = directional_coupler()
            assert c.ports["ur"].center[0] > 0 and c.ports["ur"].center[1] > 0
            assert c.ports["ul"].center[0] < 0 and c.ports["ul"].center[1] > 0
            assert c.ports["lr"].center[0] > 0 and c.ports["lr"].center[1] < 0
            assert c.ports["ll"].center[0] < 0 and c.ports["ll"].center[1] < 0

        with subtests.test("gap affects vertical separation"):
            sep = lambda c: abs(c.ports["o3"].center[1] - c.ports["o4"].center[1])
            assert sep(directional_coupler(gap=3.0)) > sep(directional_coupler(gap=0.5))

        with subtests.test("length affects horizontal extent"):
            w = lambda c: c.dbbox().right - c.dbbox().left
            assert w(directional_coupler(length=100)) > w(directional_coupler(length=20))

    def test_directional_coupler_straight(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(directional_coupler_straight())

        with subtests.test("output ports east or west facing"):
            c = directional_coupler_straight()
            for name in ("lr", "ll", "ur", "ul"):
                ori = c.ports[name].orientation % 360
                assert min(ori, abs(ori - 180), abs(ori - 360)) < 5

        with subtests.test("lr/ur on right, ll/ul on left"):
            c = directional_coupler_straight()
            assert c.ports["lr"].center[0] > 0 and c.ports["ur"].center[0] > 0
            assert c.ports["ll"].center[0] < 0 and c.ports["ul"].center[0] < 0

    def test_y_junction(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(y_junction())

    def test_crossing_tapered(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(crossing_tapered())

        with subtests.test("has four ports"):
            assert_has_ports(crossing_tapered(), "o1", "o2", "o3", "o4")
