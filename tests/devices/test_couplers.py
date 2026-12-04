"""
Tests for layout.devices.couplers.
"""

import importlib
import inspect
import pkgutil
import re

import gdsfactory as gf
import numpy as np
import pytest
from kfactory import kdb

import layout
from layout import pdk
from layout.core.layers import Layers
from layout.core.ports import Port
from layout.devices.couplers import (
    crossing,
    crossing_bent,
    crossing_tapered,
    directional_coupler,
    directional_coupler_rotated,
    directional_coupler_straight,
    sagnac,
    y_junction,
)
from tests.helpers import (
    assert_has_ports,
    assert_orientations,
    assert_ports_clockwise,
    assert_valid_component,
    drawn_length,
    drawn_region,
    merged_region,
    overlap_area,
)

#: Factories that number their ports otherwise, and why.
NOT_CLOCKWISE = {
    "devices.couplers.crossing_bent": "crossing's numbers turned 45 degrees, to swap in for it",
    "devices.couplers.crossing_tapered": "alias of crossing_bent",
}


def _bend_arc(orientation, towards):
    """Arc length of the default bend turning from *orientation* to *towards* (dry run)."""
    return Port((0, 0), orientation, width=0.8).bend_towards(towards).pathlength


def _spans_at(c, x):
    """Sorted ``(bottom, top)`` of the drawn guides on a 2-dbu cut at *x*, in microns."""
    dbu = c.kcl.dbu
    v = int(round(x / dbu))
    cut = drawn_region(c, Layers.wg).merged() & kdb.Region(kdb.Box(v - 1, -(10**9), v + 1, 10**9))
    return sorted((p.bbox().bottom * dbu, p.bbox().top * dbu) for p in cut.merged().each())


class TestCouplers:
    """layout.devices.couplers"""

    def test_crossing(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(crossing())

        with subtests.test("o1..o4 at cardinal edges"):
            base_length = 50
            c = crossing(base_length=base_length)
            half = base_length / 2
            expected = {"o1": (-half, 0), "o2": (0, half), "o3": (half, 0), "o4": (0, -half)}
            for name, (ex, ey) in expected.items():
                np.testing.assert_allclose(np.array(c.ports[name].center), [ex, ey], atol=1e-3)

        with subtests.test("port orientations cardinal"):
            assert_orientations(crossing(), {"o1": 180, "o2": 90, "o3": 0, "o4": 270})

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

        with subtests.test("the drawn widths and gap at the waist are the requested ones"):
            for kw, width, gap in (
                (dict(), 0.8, 1.0),
                (dict(gap=0.5, width=1.0), 1.0, 0.5),
                (dict(bias_width=0.05, bias_spacing=0.1), 0.85, 1.05),
            ):
                (lo, hi), (lo2, hi2) = _spans_at(directional_coupler(**kw), x=0.0)
                assert (hi - lo, hi2 - lo2) == pytest.approx((width, width), abs=1e-3), kw
                assert lo2 - hi == pytest.approx(gap, abs=1e-3), kw

        with subtests.test("each guide is drawn length + 2 R theta long, as every port reports"):
            c = directional_coupler(length=100, radius=100, bend_angle=10)
            arm = 100 + 2 * 100 * np.deg2rad(10)
            assert drawn_length(c, Layers.wg, 0.8) / 2 == pytest.approx(arm, abs=0.02)
            for port in c.ports:
                assert port.pathlength == pytest.approx(arm, abs=0.02), port.name

    def test_pdk_element(self, subtests):
        with subtests.test("a straightened element reports the drawn length of its guides"):
            c = directional_coupler_straight(
                coupler_spec=pdk.load_component,
                pdk_name="ln600/etch300/cladSiO2",
                name="dc_1550nm_magic_f547_TE",
            )
            area = drawn_region(c, Layers.wg).merged().area() * c.kcl.dbu**2
            for name in ("o1", "o2", "o3", "o4"):
                port = c.ports[name]
                # Area over width estimates a centerline length; it is not an identity.
                assert port.pathlength == pytest.approx(area / port.width / 2, rel=1e-3), name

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

        with subtests.test("every port reports the drawn length of its guide"):
            c = directional_coupler_straight(angle_out=5)
            for port in c.ports:
                assert port.pathlength == pytest.approx(
                    drawn_length(c, Layers.wg, 0.8) / 2, abs=0.02
                ), port.name

        with subtests.test("dy fans each straightened pair out to that separation"):
            c = directional_coupler_straight(dy=60)
            for upper, lower in (("ul", "ll"), ("ur", "lr")):
                assert c.ports[upper].center[1] - c.ports[lower].center[1] == pytest.approx(
                    60, abs=1e-3
                )

        with subtests.test("dy adds the fan-out straight at both ends of each guide"):
            plain = directional_coupler_straight()
            run = (30 - plain.ports["ur"].center[1]) / np.sin(np.deg2rad(10))
            for port in c.ports:
                assert port.pathlength == pytest.approx(
                    plain.ports["ur"].pathlength + 2 * run, abs=0.01
                ), port.name

        with subtests.test("sides leaves the other face's ports as the coupler's"):
            dc, c = directional_coupler(), directional_coupler_straight(dy=60, sides=(1,))
            for name in ("ul", "ll", "o1", "o2"):
                assert np.allclose(c.ports[name].center, dc.ports[name].center)
                assert c.ports[name].orientation == pytest.approx(dc.ports[name].orientation)
            assert c.ports["ur"].orientation % 360 == pytest.approx(0)

        with subtests.test("a 1x2 fans its branches and keeps its numbering"):
            c = directional_coupler_straight(y_junction, dy=60)
            assert {p.name for p in c.ports} == {"o1", "o2", "o3", "ur", "lr"}
            assert c.ports["o2"].center[1] - c.ports["o3"].center[1] == pytest.approx(60, abs=1e-3)
            assert c.ports["o1"].pathlength == pytest.approx(c.ports["o2"].pathlength)

        with subtests.test("a dy inside the fan-out raises"):
            with pytest.raises(ValueError, match="dy"):
                directional_coupler_straight(dy=1)

    def test_directional_coupler_rotated(self, subtests):
        dc = directional_coupler()
        c = directional_coupler_rotated()
        with subtests.test("returns component with geometry"):
            assert_valid_component(c)

        with subtests.test("corner ports renamed to their new quadrants"):
            assert c.ports["ur"].center[0] > 0 and c.ports["ur"].center[1] > 0
            assert c.ports["ul"].center[0] < 0 and c.ports["ul"].center[1] > 0
            assert c.ports["lr"].center[0] > 0 and c.ports["lr"].center[1] < 0
            assert c.ports["ll"].center[0] < 0 and c.ports["ll"].center[1] < 0

        with subtests.test("each port is the original diagonal corner rotated"):
            for new, old in [("ll", "ur"), ("ul", "lr"), ("ur", "ll"), ("lr", "ul")]:
                assert np.allclose(c.ports[new].center, -np.asarray(dc.ports[old].center))
                assert (
                    c.ports[new].orientation - dc.ports[old].orientation - 180
                ) % 360 == pytest.approx(0)
                assert c.ports[new].pathlength == pytest.approx(dc.ports[old].pathlength)

        with subtests.test("o-numbers follow the corners"):
            for o, corner in [("o1", "ll"), ("o2", "ul"), ("o3", "ur"), ("o4", "lr")]:
                assert np.allclose(c.ports[o].center, c.ports[corner].center)

        with subtests.test("wraps other coupler specs"):
            c = directional_coupler_rotated(coupler_spec=directional_coupler_straight, angle_out=3)
            assert_has_ports(c, "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")
            assert c.ports["lr"].center[0] > 0 and c.ports["ll"].center[0] < 0

        with subtests.test("coupler without corner aliases still gets them"):
            c = directional_coupler_rotated(coupler_spec=gf.components.coupler)
            assert_has_ports(c, "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")
            assert c.ports["ll"].center[0] < 0 and c.ports["ll"].center[1] < 0
            assert c.ports["ur"].center[0] > 0 and c.ports["ur"].center[1] > 0
            assert np.allclose(c.ports["o1"].center, c.ports["ll"].center)

    def test_y_junction(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(y_junction())

        with subtests.test("stem o1 leaves west, branches o2/o3 (ur/lr) east"):
            c = y_junction()
            assert_has_ports(c, "o1", "o2", "o3", "ur", "lr")
            assert c.ports["o1"].orientation == pytest.approx(180)
            assert c.ports["o1"].center[0] < 0 < c.ports["o2"].center[0]
            assert c.ports["o2"].center[1] > 0 > c.ports["o3"].center[1]
            assert c.ports["o2"].orientation == pytest.approx(10)

        with subtests.test("branch fan-out is exact and symmetric"):
            c = y_junction(bend_angle=20)
            assert c.ports["o2"].orientation == pytest.approx(20)
            assert c.ports["o3"].orientation == pytest.approx(340)

    def test_crossing_bent(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(crossing_bent())

        with subtests.test("has four ports"):
            assert_has_ports(crossing_bent(), "o1", "o2", "o3", "o4")

        with subtests.test("crossing_tapered is a legacy alias"):
            assert crossing_tapered is crossing_bent

    def test_every_factory_numbers_its_ports_clockwise(self, subtests):
        """Each ``@gf.cell`` that builds from its defaults runs ``o1``, ``o2``, ... clockwise."""
        checked = set()
        for sub in pkgutil.iter_modules(layout.__path__, "layout."):
            if sub.name in ("layout.core", "layout.pdk"):
                continue
            names = [sub.name]
            if sub.ispkg:
                package = importlib.import_module(sub.name)
                names = [m.name for m in pkgutil.walk_packages(package.__path__, sub.name + ".")]
            for module_name in names:
                for name, factory in list(vars(importlib.import_module(module_name)).items()):
                    key = f"{module_name.removeprefix('layout.')}.{name}"
                    if (
                        name.startswith("_")
                        or not getattr(factory, "is_gf_cell", False)
                        or factory.__module__ != module_name
                        or key in NOT_CLOCKWISE
                        or any(
                            p.default is p.empty
                            for p in inspect.signature(factory).parameters.values()
                        )
                    ):
                        continue
                    c = factory()
                    if any(re.fullmatch(r"o\d+", p.name) for p in c.ports):
                        checked.add(key)
                        with subtests.test(factory=key):
                            assert_ports_clockwise(c)

        with subtests.test("the walk reached the 2x2s and the composites"):
            assert {"devices.couplers.directional_coupler", "resonators.opos.opo"} <= checked

    def test_pathlengths(self, subtests):
        with subtests.test("crossing ports report the through-waveguide span"):
            c = crossing(base_length=50)
            for name in ("o1", "o2", "o3", "o4"):
                assert c.ports[name].pathlength == pytest.approx(50)

        with subtests.test("directional coupler: every port reports one arm"):
            length, radius, bend_angle = 58.5, 100, 10
            c = directional_coupler(length=length, radius=radius, bend_angle=bend_angle)
            # One arm = two mirrored halves, each straight length/2 + arc.
            arm = 2 * (length / 2 + radius * np.deg2rad(bend_angle))
            assert len(list(c.ports)) == 8  # o1..o4 plus the corner aliases
            for port in c.ports:
                assert port.pathlength == pytest.approx(arm, rel=1e-3)

        with subtests.test("crossing_bent: crossing plus a 45 deg bend at each end"):
            c = crossing_bent()
            base = crossing().ports["o1"].pathlength
            expected = base + 2 * _bend_arc(45, 90)
            for name in ("o1", "o2", "o3", "o4"):
                assert c.ports[name].pathlength == pytest.approx(expected, rel=1e-3)

        with subtests.test("directional_coupler_straight: arm plus both fan-out bends"):
            dc = directional_coupler()
            c = directional_coupler_straight()
            arm = dc.ports["ll"].pathlength
            # angle_out=0: each side straightens the coupler's fan-out angle.
            # Probe the arc with the actual port so this stays exact for any
            # fan-out angle.
            fanout = dc.ports["lr"].copy(pathlength=0).bend_east().pathlength  # dry run
            expected = arm + 2 * fanout
            for name in ("lr", "ll", "ur", "ul"):
                assert c.ports[name].pathlength == pytest.approx(expected, rel=1e-3)

        with subtests.test("directional_coupler_straight pairs share a waveguide"):
            c = directional_coupler_straight(angle_out=3)
            assert c.ports["lr"].pathlength == pytest.approx(c.ports["ll"].pathlength)
            assert c.ports["ur"].pathlength == pytest.approx(c.ports["ul"].pathlength)
            assert c.ports["lr"].pathlength > directional_coupler().ports["ll"].pathlength

        with subtests.test("a positive angle_out fans the ports away from the axis"):
            straight = directional_coupler_straight(angle_out=0)
            fanned = directional_coupler_straight(angle_out=10)
            for name in ("lr", "ll", "ur", "ul"):
                assert abs(fanned.ports[name].center[1]) > abs(straight.ports[name].center[1])

    def test_sagnac(self, subtests):
        c = sagnac(radius=40)
        with subtests.test("keeps the coupler's west ports"):
            assert_has_ports(c, "o1", "o2")
            assert {p.name for p in c.ports} == {"o1", "o2"}
            assert_orientations(c, {"o1": 190, "o2": 170})

        with subtests.test("one loop joins o3 to o4, nothing drawn twice"):
            assert merged_region(c, Layers.wg).count() == 1
            assert overlap_area(c, Layers.wg) == pytest.approx(0, abs=1e-3)

        with subtests.test("the loop turns at radius"):
            wide = sagnac(radius=80).dbbox().height()
            assert wide > c.dbbox().height() + 60
