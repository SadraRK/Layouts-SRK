"""
Tests for layout.resonators.rings.
"""

import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.resonators.rings import ring_point
from tests.helpers import assert_has_ports, merged_region


class TestRings:
    """layout.resonators.rings"""

    def test_ring_point(self, subtests):
        with subtests.test("has o1/o2 ports"):
            assert_has_ports(ring_point(radius=80), "o1", "o2")

        for radius, width in ((80, 1.5), (150, 1.0)):
            with subtests.test(f"the ring is a {width} um band on radius {radius}"):
                c = ring_point(radius=radius, width=width, bus_length=10)
                loops = [p for p in merged_region(c, Layers.wg).each() if p.holes() == 1]
                assert len(loops) == 1
                assert loops[0].area() * 1e-6 / width == pytest.approx(2 * np.pi * radius, rel=1e-4)

        with subtests.test("metal=0 has no gold"):
            assert tuple(Layers.metal1) not in {
                tuple(l) for l in ring_point(radius=80, metal=0).layers
            }

        for metal in (-2.0, -3.0):
            with subtests.test(f"metal={metal} leaves {abs(metal)} um clear between the tracks"):
                c = ring_point(radius=100, metal=metal, metal_angle=180, metal_width=0.5)
                row = merged_region(c, Layers.metal1) & kdb.Region(kdb.Box(0, -1, 10**9, 1))
                tracks = sorted((p.bbox().left * 1e-3, p.bbox().right * 1e-3) for p in row.each())
                assert len(tracks) == 2
                assert tracks[1][0] - tracks[0][1] == pytest.approx(abs(metal), abs=2e-3)
                assert (tracks[0][0] + tracks[1][1]) / 2 == pytest.approx(100, abs=2e-3)

        with subtests.test("a single electrode covers metal_angle of the ring at width metal"):
            for angle in (90, 180):
                area = (
                    merged_region(
                        ring_point(radius=100, metal=5, metal_angle=angle), Layers.metal1
                    ).area()
                    * 1e-6
                )
                assert area == pytest.approx(np.deg2rad(angle) * 100 * 5, rel=1e-3)

        with subtests.test("ring_point bus ports report the bus length"):
            c = ring_point(radius=80, bus_length=150)
            assert c.ports["o1"].pathlength == pytest.approx(150)
            assert c.ports["o2"].pathlength == pytest.approx(150)


class TestTheBusSeparationIsReported:
    """``bus_x_offset`` moves the bus away from the ring so that a guide routed back to its
    ports -- a loopback return leg, say -- lands at ``gap`` instead of the bus doing so.
    The bus itself then sits further out, and ``info["bus_separation"]`` is that distance:
    the one number the parameters do not state directly.
    """

    @staticmethod
    def _drawn_gap(component):
        """Smallest edge-to-edge distance between the bus and the ring, on the cut y=0."""
        import gdsfactory as gf
        from kfactory import kdb

        region = kdb.Region(component.kdb_cell.begin_shapes_rec(gf.get_layer(Layers.wg))).merged()
        dbu = component.kcl.dbu
        cut = region & kdb.Region(kdb.Box(-(10**9), -1, 10**9, 1))
        spans = sorted((p.bbox().left * dbu, p.bbox().right * dbu) for p in cut.each())
        return min(spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1))

    def test_without_an_offset_the_bus_sits_at_the_gap(self, subtests):
        for gap in (0.3, 0.7, 1.5):
            with subtests.test(f"gap={gap}"):
                c = ring_point(radius=180, gap=gap, width=3, bus_width=0.8, bus_length=60)
                assert self._drawn_gap(c) == pytest.approx(gap, abs=1e-3)
                assert c.info["bus_separation"] == pytest.approx(gap, abs=1e-9)

    def test_an_offset_moves_the_bus_and_reports_where_it_went(self, subtests):
        for offset in (-1.0, -5.0, -160.0):
            with subtests.test(f"bus_x_offset={offset}"):
                c = ring_point(
                    radius=180, gap=0.6, width=3, bus_width=0.8, bus_length=60, bus_x_offset=offset
                )
                expected = 0.6 - offset
                assert self._drawn_gap(c) == pytest.approx(expected, abs=1e-3)
                assert c.info["bus_separation"] == pytest.approx(expected, abs=1e-9)

    def test_a_loopback_return_leg_lands_at_the_requested_gap(self, subtests):
        """The reason the parameter exists: `grating_loopback` brings `o1` back through two
        radius-80 bends, 160 um east of the bus, so an offset of -160 puts that return leg
        -- the guide the ring actually couples to -- at `gap`."""
        from functools import partial

        import gdsfactory as gf
        from kfactory import kdb

        from layout.coupling.grating import grating_loopback

        for gap in (0.6, 1.0):
            with subtests.test(f"gap={gap}"):
                c = grating_loopback(
                    device_spec=partial(
                        ring_point, radius=180, width=3, bus_length=60, bus_x_offset=-160.0, gap=gap
                    ),
                    reduce_etaloning=False,
                )
                region = kdb.Region(c.kdb_cell.begin_shapes_rec(gf.get_layer(Layers.wg))).merged()
                dbu = c.kcl.dbu
                cut = region & kdb.Region(kdb.Box(-(10**9), -1, 10**9, 1))
                spans = sorted((p.bbox().left * dbu, p.bbox().right * dbu) for p in cut.each())
                # bus, return leg, then the ring's two walls
                assert len(spans) == 4
                bus, leg = spans[0], spans[1]
                # the return leg comes back 2 x 80 um east of the bus, center to center
                assert leg[0] - bus[1] == pytest.approx(160 - 0.8, abs=1e-2)
                assert spans[2][0] - leg[1] == pytest.approx(gap, abs=1e-3)
