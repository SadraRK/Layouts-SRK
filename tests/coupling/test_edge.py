"""
Tests for layout.coupling.edge.
"""

import gdsfactory as gf
import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.coupling.edge import edge_coupler
from tests.helpers import assert_has_ports, assert_valid_component, overlap_area

DBU = 0.001
BIG = 10**9


def _region(c, lay):
    """Merged drawn geometry of *c* on *lay*, in database units."""
    r = kdb.Region(c.kdb_cell.begin_shapes_rec(c.kcl.layout.layer(*tuple(lay))))
    r.merge()
    return r


def _width_at(r, x, eps=1e-3):
    """Drawn y-extent of *r* in a thin vertical cut at *x* (microns)."""
    cut = r & kdb.Region(kdb.Box(round((x - eps) / DBU), -BIG, round((x + eps) / DBU), BIG))
    if cut.is_empty():
        return 0.0
    return (cut.bbox().top - cut.bbox().bottom) * DBU


def _covers(r, x, y):
    """Whether *r* has geometry at the point ``(x, y)`` (microns)."""
    ix, iy = round(x / DBU), round(y / DBU)
    return not (r & kdb.Region(kdb.Box(ix - 1, iy - 1, ix + 1, iy + 1))).is_empty()


class TestEdgeCoupler:
    """layout.coupling.edge"""

    def test_drawn_profile(self, subtests):
        length, width, taper_length, taper_width = 800, 4, 120, 1
        c = edge_coupler(
            length=length, width=width, taper_length=taper_length, taper_width=taper_width
        )
        r = _region(c, Layers.wg)

        with subtests.test("returns a component with geometry and both ports"):
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2")

        with subtests.test("the straight holds the full width over the whole length"):
            for x in np.linspace(-length / 2 + 0.01, length / 2 - 0.01, 7):
                assert _width_at(r, x) == pytest.approx(width, abs=0.01)

        with subtests.test("drawn extent is length + taper_length"):
            bb = r.bbox().to_dtype(DBU)
            assert bb.right - bb.left == pytest.approx(length + taper_length, abs=0.01)

        with subtests.test("the taper narrows monotonically to taper_width"):
            xs = np.linspace(length / 2 + 0.01, length / 2 + taper_length - 0.01, 9)
            widths = [_width_at(r, x) for x in xs]
            assert all(b < a for a, b in zip(widths, widths[1:])), widths
            assert widths[0] == pytest.approx(width, abs=0.05)
            assert widths[-1] == pytest.approx(taper_width, abs=0.05)

        with subtests.test("each port's width is the width drawn where it sits"):
            assert c.ports["o1"].width == pytest.approx(_width_at(r, -length / 2 + 0.01), abs=0.01)
            assert c.ports["o2"].width == pytest.approx(
                _width_at(r, length / 2 + taper_length - 0.01), abs=0.05
            )

        with subtests.test("both ports sit on drawn geometry"):
            for name in ("o1", "o2"):
                x, y = c.ports[name].center
                assert _covers(r, x, y), f"port {name} is off the drawn waveguide"

        with subtests.test("o1 is the wide facet end, o2 the narrow chip end"):
            assert c.ports["o1"].width > c.ports["o2"].width
            assert c.ports["o1"].center[0] < c.ports["o2"].center[0]

        with subtests.test("mirror symmetric about y = 0"):
            assert (r ^ r.transformed(kdb.Trans(kdb.Trans.M0))).is_empty()

        with subtests.test("nothing is drawn off the waveguide layer"):
            assert list(c.layers) == [tuple(Layers.wg)]

    def test_port_placement(self, subtests):
        with subtests.test("ports are length + taper_length apart"):
            for length, taper_length in [(1e3, 100), (2e3, 250)]:
                c = edge_coupler(length=length, taper_length=taper_length)
                span = c.ports["o2"].center[0] - c.ports["o1"].center[0]
                assert span == pytest.approx(length + taper_length, abs=0.01)

        with subtests.test("length grows the straight symmetrically about the origin"):
            a, b = edge_coupler(length=1000), edge_coupler(length=1400)
            assert b.ports["o1"].center[0] - a.ports["o1"].center[0] == pytest.approx(-200)
            assert b.ports["o2"].center[0] - a.ports["o2"].center[0] == pytest.approx(+200)

        with subtests.test("taper_length grows only the chip end"):
            a, b = edge_coupler(taper_length=100), edge_coupler(taper_length=300)
            assert a.ports["o1"].center == b.ports["o1"].center
            assert b.ports["o2"].center[0] - a.ports["o2"].center[0] == pytest.approx(200)

        with subtests.test("width and taper_width are drawn, not just reported"):
            r = _region(edge_coupler(width=5, taper_width=1.5), Layers.wg)
            assert _width_at(r, 0) == pytest.approx(5, abs=0.01)
            assert _width_at(r, 599.99) == pytest.approx(1.5, abs=0.05)

        with subtests.test("a guide at o1 lies beyond the facet, and at o2 beyond the chip end"):
            for name, width in (("o1", 3), ("o2", 0.8)):
                c = gf.Component()
                ec = c.add_ref(edge_coupler())
                stub = c.add_ref(
                    gf.components.straight(
                        length=10,
                        cross_section=gf.cross_section.strip(width=width, layer=Layers.wg),
                    )
                )
                stub.connect("o1", ec.ports[name])
                assert overlap_area(c, Layers.wg) == pytest.approx(0, abs=1e-3), name
