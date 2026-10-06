"""Tests for layout.devices.coiled."""

import numpy as np
import pytest

from layout.core.routing import bend_circular
from layout.devices.coiled import coiled, width_profile
from layout.core.layers import Layers
from tests.helpers import (assert_valid_component, assert_has_ports, drawn_length, merged_region,
                           overlap_area)


def _layer_area(component, layer):
    flat = component.dup()
    flat.flatten()
    polys = flat.get_polygons(by="tuple").get(tuple(layer), [])
    return sum(p.area() for p in polys) * component.kcl.dbu ** 2


class TestCoiled:
    """layout.devices.coiled"""

    def test_width_profile(self, subtests):
        points = [[0, 10, 11, 21], [1.2, 1.2, 1.4, 1.6]]
        f = width_profile(points)

        with subtests.test("interpolates control points"):
            assert f(0.0) == pytest.approx(1.2)
            assert f(10 / 21) == pytest.approx(1.2)
            assert f(10.5 / 21) == pytest.approx(1.3)
            assert f(11 / 21) == pytest.approx(1.4)
            assert f(1.0) == pytest.approx(1.6)

        with subtests.test("x is normalized by span, not absolute"):
            g = width_profile([[5, 15, 16, 26], points[1]])
            t = np.linspace(0, 1, 101)
            assert np.allclose(g(t), f(t))

        with subtests.test("vectorized"):
            assert f(np.linspace(0, 1, 33)).shape == (33,)

        with subtests.test("non-increasing x raises"):
            with pytest.raises(ValueError):
                width_profile([[0, 2, 1], [1.0, 1.2, 1.4]])
            with pytest.raises(ValueError):
                width_profile([[1, 1], [1.0, 1.2]])

    def test_coiled(self, subtests):
        kw = dict(length=6e4, arm_length=10e3)
        f = width_profile([[0, 10, 11, 21], [1.2, 1.2, 1.4, 1.6]])

        with subtests.test("scalar width"):
            c = coiled(width=2, **kw)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2")
            assert _layer_area(c, Layers.wg) / 2 == pytest.approx(kw["length"], rel=1e-5)
            assert c.ports["o1"].width == pytest.approx(2.0)

        with subtests.test("each port reports the drawn length"):
            c = coiled(width=2, **kw)
            drawn = drawn_length(c, Layers.wg, 2)
            for port in c.ports:
                assert port.pathlength == pytest.approx(drawn, rel=1e-5), port.name

        with subtests.test("callable width sets port widths to profile ends"):
            c = coiled(width=f, **kw)
            assert_valid_component(c)
            assert c.ports["o1"].width == pytest.approx(f(0.0))
            assert c.ports["o2"].width == pytest.approx(f(1.0))

        with subtests.test("waveguide area matches profile integral"):
            c = coiled(width=f, **kw)
            t = np.linspace(0, 1, 2001)
            integrate = getattr(np, "trapezoid", None) or np.trapz
            expected = kw["length"] * integrate(f(t), t)
            assert _layer_area(c, Layers.wg) == pytest.approx(expected, rel=1e-3)

        with subtests.test("distinct profiles get distinct cells"):
            c1 = coiled(width=f, **kw)
            c2 = coiled(width=width_profile([[0, 1], [1.2, 1.6]]), **kw)
            c3 = coiled(width=width_profile([[0, 10, 11, 21],
                                             [1.2, 1.2, 1.4, 1.6]]), **kw)
            assert c1.name != c2.name
            assert c1.name == c3.name

        with subtests.test("non-vectorized callable"):
            c = coiled(width=lambda t: 1.2 + 0.4 * float(t), **kw)
            assert c.ports["o2"].width == pytest.approx(1.6)

        modes = {"same_side": dict(same_side=True), "turn_side left": dict(turn_side="left"),
                 "same_side, turn_side left": dict(same_side=True, turn_side="left"),
                 "circular bends": dict(bend=bend_circular), "same_side=-1": dict(same_side=-1),
                 "same_side=-1, turn_side left": dict(same_side=-1, turn_side="left")}
        for mode, extra in modes.items():
            with subtests.test("the drawn length is length and no guide overlaps another",
                               mode=mode):
                c = coiled(width=2, **kw, **extra)
                assert drawn_length(c, Layers.wg, 2) == pytest.approx(kw["length"], rel=1e-5)
                assert overlap_area(c, Layers.wg) == pytest.approx(0, abs=1e-3)

        with subtests.test("same_side=1/-1 exits both ports on the +x/-x end"):
            for sign in (1, -1):
                c = coiled(width=2, same_side=sign, **kw)
                for port in c.ports:
                    assert np.sign(port.center[0]) == sign, (sign, port.name)

        with subtests.test("deep_etch windows cover the whole coil"):
            c = coiled(width=2, deep_etch=True, **kw)
            wg = merged_region(c, Layers.wg)
            for layer in (Layers.wg_doubleetch, Layers.via):
                assert (wg - merged_region(c, layer)).is_empty(), layer
            assert merged_region(coiled(width=2, **kw), Layers.wg_doubleetch).is_empty()
