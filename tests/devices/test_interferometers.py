"""Tests for layout.devices.interferometers."""

import warnings
from functools import partial

import numpy as np
import pytest

import gdsfactory as gf

from layout.devices.couplers import directional_coupler, y_junction
from layout.devices.interferometers import mzi
from tests.helpers import assert_has_ports, assert_valid_component


def _no_warnings(**kwargs):
    """Build an mzi, failing on any warning (a routing fallback is a bad arm)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return mzi(directional_coupler, **kwargs)


class TestMzi:
    """layout.devices.interferometers.mzi"""

    def test_mzi(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(mzi(directional_coupler, distance=1000))

        with subtests.test("keeps the couplers' port naming"):
            assert_has_ports(mzi(directional_coupler, distance=1000),
                             "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")

        with subtests.test("couplers sit at +-distance/2: o1/o3 keep the bare coupler's offset"):
            distance = 1000
            c = mzi(directional_coupler, distance=distance)
            dc = directional_coupler()
            for name, dx in (("o1", -distance / 2), ("o3", distance / 2)):
                np.testing.assert_allclose(
                    np.array(c.ports[name].center),
                    np.array(dc.ports[name].center) + [dx, 0], atol=1e-3)

        with subtests.test("distance=None fits the couplers back to back"):
            auto = mzi(directional_coupler)
            wide = mzi(directional_coupler, distance=1000)
            assert auto.dxsize < wide.dxsize

        with subtests.test("built without a routing fallback at the default unbalance"):
            _no_warnings(distance=1000)

        with subtests.test("coupler_spec2 defaults to coupler_spec but can be overridden"):
            c = mzi(directional_coupler, distance=1000,
                    coupler_spec2=partial(directional_coupler, width=1.2))
            assert c.ports["o1"].width == pytest.approx(0.8)
            assert c.ports["o3"].width == pytest.approx(1.2)

        with subtests.test("a coupler missing o1..o4 is rejected"):
            with pytest.raises(KeyError, match="o3"):
                mzi(gf.components.straight)

    def test_unbalance_length(self, subtests):
        with subtests.test("None leaves both arms unbent (flat, near-zero y-extent)"):
            c = mzi(directional_coupler, distance=1000, unbalance_length=None)
            assert c.dysize < 20

        with subtests.test("0 still bends both arms (bends cancel, but add nothing)"):
            flat = mzi(directional_coupler, distance=1000, unbalance_length=None)
            zero = mzi(directional_coupler, distance=1000, unbalance_length=0)
            assert zero.dysize > flat.dysize + 100

        with subtests.test("a positive scalar only grows the upper arm's bulge"):
            # The other arm still gets the "0 still bends" bulge, same as unbalance_length=0.
            zero = mzi(directional_coupler, distance=1000, unbalance_length=0).dbbox()
            bb = mzi(directional_coupler, distance=1000, unbalance_length=300).dbbox()
            assert bb.top > zero.top
            assert bb.bottom == pytest.approx(zero.bottom)

        with subtests.test("a negative scalar only grows the lower arm's bulge"):
            zero = mzi(directional_coupler, distance=1000, unbalance_length=0).dbbox()
            bb = mzi(directional_coupler, distance=1000, unbalance_length=-300).dbbox()
            assert bb.bottom < zero.bottom
            assert bb.top == pytest.approx(zero.top)

        with subtests.test("a scalar decomposes to (u, 0) or (0, -u), not (u, None)"):
            scalar = mzi(directional_coupler, distance=1000, unbalance_length=300)
            explicit = mzi(directional_coupler, distance=1000, unbalance_length=(300, 0))
            assert scalar.info == explicit.info
            np.testing.assert_allclose(scalar.dbbox().top, explicit.dbbox().top, atol=1e-3)
            np.testing.assert_allclose(scalar.dbbox().bottom, explicit.dbbox().bottom, atol=1e-3)

        with subtests.test("a larger unbalance bulges the arm further"):
            small = mzi(directional_coupler, distance=1000, unbalance_length=300)
            large = mzi(directional_coupler, distance=1000, unbalance_length=900)
            assert large.dbbox().top > small.dbbox().top

        with subtests.test("built without a routing fallback across the sweep"):
            for u in (None, 0, 300, -300):
                _no_warnings(distance=1000, unbalance_length=u)

    def test_unbalance_width(self, subtests):
        with subtests.test("equal to the coupler width: no taper, no extra back-to-back room"):
            plain = mzi(directional_coupler)
            same = mzi(directional_coupler, unbalance_width=0.8)  # == coupler's own width
            assert same.dxsize == pytest.approx(plain.dxsize)

        with subtests.test("a different width tapers in, widening the back-to-back fit"):
            plain = mzi(directional_coupler)
            wide = mzi(directional_coupler, unbalance_width=2.0)
            assert wide.dxsize > plain.dxsize

    def test_arrangement_vertical(self, subtests):
        with subtests.test("returns a valid component with the same port names"):
            c = mzi(directional_coupler, arrangement="vertical", distance=1000)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")

        with subtests.test("couplers stack along y, not x"):
            c = mzi(directional_coupler, arrangement="vertical", distance=1000)
            assert c.ports["o1"].center[0] == pytest.approx(c.ports["o3"].center[0], abs=1e-3)
            assert (c.ports["o1"].center[1] - c.ports["o3"].center[1]) == pytest.approx(1000)

        with subtests.test("distance=None falls back to a fixed 150 um pitch"):
            c = mzi(directional_coupler, arrangement="vertical")
            assert (c.ports["o1"].center[1] - c.ports["o3"].center[1]) == pytest.approx(150)

    def test_arrangement_horizontal_1arm(self, subtests):
        kw = dict(arrangement="horizontal-1arm", distance=1000)

        # First, before any @gf.cell cache hit skips a build entirely.
        with subtests.test("built without a routing fallback across regimes"):
            for u in (None, 0, 50, 500, -50, -500):
                _no_warnings(**kw, unbalance_length=u)
            _no_warnings(**kw, unbalance_length=500, heater_width=5)

        with subtests.test("returns a valid component with the same port names"):
            c = mzi(directional_coupler, **kw, unbalance_length=500)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")

        with subtests.test("a positive unbalance keeps the lower arm straight"):
            flat = mzi(directional_coupler, **kw, unbalance_length=None).dbbox()
            bb = mzi(directional_coupler, **kw, unbalance_length=500).dbbox()
            assert bb.top > flat.top
            assert bb.bottom == pytest.approx(flat.bottom)

        with subtests.test("a negative unbalance keeps the upper arm straight"):
            flat = mzi(directional_coupler, **kw, unbalance_length=None).dbbox()
            bb = mzi(directional_coupler, **kw, unbalance_length=-500).dbbox()
            assert bb.bottom < flat.bottom
            assert bb.top == pytest.approx(flat.top)

        with subtests.test("the drawn arm-length difference equals the unbalance"):
            for u in (5, 50, 200, 500, 900):
                lengths = mzi(directional_coupler, **kw, unbalance_length=u).info["arm_lengths"]
                assert lengths[0] - lengths[1] == pytest.approx(u, abs=1e-2)
            lengths = mzi(directional_coupler, **kw, unbalance_length=-50).info["arm_lengths"]
            assert lengths[1] - lengths[0] == pytest.approx(50, abs=1e-2)

        with subtests.test("a bend-dominated unbalance shrinks the tilt, not the length"):
            big = mzi(directional_coupler, **kw, unbalance_length=500).dbbox()
            small = mzi(directional_coupler, **kw, unbalance_length=50).dbbox()
            assert small.top < big.top

        with subtests.test("a negative tuple entry is rejected"):
            with pytest.raises(ValueError, match=">= 0"):
                mzi(directional_coupler, **kw, unbalance_length=(-50, 0))

        with subtests.test("asymmetric couplers warn about their unequal joins"):
            with pytest.warns(UserWarning, match="asymmetric"):
                mzi(directional_coupler, **kw, unbalance_length=200,
                    coupler_spec2=partial(directional_coupler, width=1.2))

    def test_y_junction(self, subtests):
        with subtests.test("two junctions give a 1x1 with ports o1 (west) and o2 (east)"):
            c = mzi(y_junction, distance=1000)
            assert_valid_component(c)
            assert [p.name for p in c.ports] == ["o1", "o2"]
            assert c.ports["o1"].orientation == pytest.approx(180)
            assert c.ports["o2"].orientation == pytest.approx(0)

        with subtests.test("a junction on either side numbers the ports west to east"):
            c = mzi(y_junction, coupler_spec2=directional_coupler, distance=1000)
            assert_has_ports(c, "o1", "o2", "o3", "ur", "lr")
            assert c.ports["o1"].center[0] < 0 < c.ports["o3"].center[0]
            assert c.ports["o2"].center[1] > c.ports["o3"].center[1]
            c = mzi(directional_coupler, coupler_spec2=y_junction, distance=1000)
            assert_has_ports(c, "o1", "o2", "o3", "ll", "ul")
            assert c.ports["o3"].center[0] > 0

        with subtests.test("vertical junctions both leave westwards"):
            c = mzi(y_junction, arrangement="vertical", distance=1000)
            assert [p.name for p in c.ports] == ["o1", "o2"]
            assert all(p.orientation == pytest.approx(180) for p in c.ports)

        with subtests.test("the arms still meet the unbalance, including horizontal-1arm"):
            for kw in (dict(), dict(arrangement="horizontal-1arm")):
                lengths = mzi(y_junction, distance=1000, unbalance_length=300, **kw).info["arm_lengths"]
                assert lengths[0] - lengths[1] == pytest.approx(300, abs=1e-2)

        with subtests.test("a Y-2x2 mzi is itself a 1x2 coupler_spec"):
            c = mzi(partial(mzi, y_junction, coupler_spec2=directional_coupler, distance=500),
                    distance=1200, unbalance_length=200)
            assert [p.name for p in c.ports] == ["o1", "o2"]

        with subtests.test("built without a routing fallback"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                mzi(y_junction, distance=1000, unbalance_length=300, heater_width=5)
                mzi(y_junction)

    def test_heater(self, subtests):
        with subtests.test("None draws no electrical ports"):
            c = mzi(directional_coupler, distance=1000)
            assert not any(p.port_type == "electrical" for p in c.ports)

        with subtests.test("a scalar strip width exposes e1..e4"):
            c = mzi(directional_coupler, distance=1000, heater_width=5)
            assert_has_ports(c, "e1", "e2", "e3", "e4")
            for name in ("e1", "e2", "e3", "e4"):
                assert c.ports[name].port_type == "electrical"
                assert c.ports[name].width == pytest.approx(5)

        with subtests.test("a non-scalar heater_width is not implemented"):
            with pytest.raises(NotImplementedError, match="scalar"):
                mzi(directional_coupler, distance=1000, heater_width=(1, 2))

        with subtests.test("heater_offset moves the strip's contacts outward"):
            near = mzi(directional_coupler, distance=1000, heater_width=5, heater_offset=0)
            far = mzi(directional_coupler, distance=1000, heater_width=5, heater_offset=20)
            assert far.ports["e1"].center[0] == pytest.approx(
                near.ports["e1"].center[0] - 20, abs=1e-3)

        with subtests.test("combines with an unbalance without raising"):
            _no_warnings(distance=1000, unbalance_length=300, heater_width=5)

    def test_bend_kwargs(self, subtests):
        with subtests.test("a larger arm radius widens the back-to-back fit"):
            tight = mzi(directional_coupler)
            loose = mzi(directional_coupler, bend_kwargs=dict(radius=300))
            assert loose.dxsize > tight.dxsize

    def test_a_vertical_heater_is_drawn_on_the_arms(self, subtests):
        """The vertical riser splice must not route a port to itself.

        ``arrangement="vertical"`` shares one port list between the arms and the heater
        anchors, so an unguarded splice draws a degenerate strip at the coordinate limit.
        """
        import klayout.db as kdb

        from layout.core.layers import Layers

        def metal2(c):
            li = c.kdb_cell.layout().layer(Layers.metal2.layer, Layers.metal2.datatype)
            return kdb.Region(c.kdb_cell.begin_shapes_rec(li)).merged()

        reference = metal2(mzi(directional_coupler, arrangement="horizontal",
                              unbalance_length=150, heater_width=3, heater_offset=2))

        for unbalance in (0, 150, 300):
            with subtests.test(unbalance_length=unbalance):
                strip = metal2(mzi(directional_coupler, arrangement="vertical",
                                   unbalance_length=unbalance, heater_width=3, heater_offset=2))
                # A degenerate polygon reaches the dbu coordinate limit rather than the arm.
                assert strip.bbox().left > -1e9 and strip.bbox().right < 1e9
                # Within an order of magnitude of a horizontal heater over the same arms.
                assert reference.area() / 10 < strip.area() < reference.area() * 10
