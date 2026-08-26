"""Tests for layout.resonators.rings."""

import pytest

from layout.resonators.rings import ring_point
from layout.core.layers import Layers
from tests.helpers import assert_has_ports, assert_valid_component


class TestRings:
    """layout.resonators.rings"""

    def test_ring_point(self, subtests):
        with subtests.test("returns component with geometry and o1/o2 ports"):
            c = ring_point(radius=80)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2")

        with subtests.test("larger radius larger bbox height"):
            small = ring_point(radius=50).dbbox()
            large = ring_point(radius=150).dbbox()
            assert (large.top - large.bottom) > (small.top - small.bottom)

        with subtests.test("metal=0 has no gold"):
            assert tuple(Layers.metal1) not in {tuple(l) for l in ring_point(radius=80, metal=0).layers}

        with subtests.test("metal>0 adds gold"):
            assert tuple(Layers.metal1) in {tuple(l) for l in ring_point(radius=80, metal=10).layers}

    def test_pathlengths(self, subtests):
        with subtests.test("ring_point bus ports report the bus length"):
            c = ring_point(radius=80, bus_length=150)
            assert c.ports["o1"].pathlength == pytest.approx(150)
            assert c.ports["o2"].pathlength == pytest.approx(150)
