"""Tests for layout.components.resonators."""

import pytest
import numpy as np
import gdsfactory as gf

from layout.components.resonators import (
    path,
    coupler_pulley,
    nonuniform_ring_racetrack_v4,
    nonuniform_ring_racetrack_v3,
    racetrack,
    ring_point,
    TestDeepRT,
)
from layout.core.layers import Layers
from tests.helpers import assert_has_ports, assert_orientations, assert_valid_component

_V_KW = dict(width1=1.2, width2=1.6, ring_x_len=100, taperlength=50, radius=50)


def _area(bb):
    return (bb.right - bb.left) * (bb.top - bb.bottom)


class TestResonators:
    """layout.components.resonators"""

    def test_path(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(path(path_w=1, path_len=10))

        with subtests.test("horizontal has l/r ports with orientations"):
            c = path(path_w=1, path_len=20, orientation=0)
            assert_has_ports(c, "l", "r")
            assert_orientations(c, {"l": 180, "r": 0})

        with subtests.test("horizontal bbox matches dimensions"):
            bb = path(path_w=2, path_len=20, orientation=0).dbbox()
            assert abs((bb.right - bb.left) - 20) < 1 and abs((bb.top - bb.bottom) - 2) < 1

        with subtests.test("vertical has all ports"):
            assert_has_ports(path(path_w=1, path_len=10, orientation=90), "l", "r", "u", "d")

    def test_coupler_pulley(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(coupler_pulley(width=1, radius=30, angle=20))

        with subtests.test("has base port"):
            assert_has_ports(coupler_pulley(width=1, radius=30, angle=20), "base")

        with subtests.test("larger radius larger bbox"):
            small = coupler_pulley(width=1, radius=20, angle=20).dbbox()
            large = coupler_pulley(width=1, radius=50, angle=20).dbbox()
            assert _area(large) > _area(small)

    def test_nonuniform_ring_racetrack_v4(self, subtests):
        with subtests.test("returns component (not a tuple) with geometry and ports"):
            c = nonuniform_ring_racetrack_v4(**_V_KW)
            assert isinstance(c, gf.Component) and not isinstance(c, tuple)
            assert len(c.get_polygons()) > 0 and len(c.ports) > 0

        with subtests.test("longer ring wider bbox"):
            short = nonuniform_ring_racetrack_v4(width1=1.2, width2=1.6, ring_x_len=50, taperlength=30, radius=40).dbbox()
            long = nonuniform_ring_racetrack_v4(width1=1.2, width2=1.6, ring_x_len=200, taperlength=30, radius=40).dbbox()
            assert (long.right - long.left) > (short.right - short.left)

    def test_nonuniform_ring_racetrack_v3(self, subtests):
        # v3 builds its straights from a strip cross_section so the o1/o2 ports survive.
        with subtests.test("returns component with geometry"):
            assert_valid_component(nonuniform_ring_racetrack_v3(**_V_KW))

        with subtests.test("has l/r/u/d ports"):
            assert_has_ports(nonuniform_ring_racetrack_v3(**_V_KW), "l", "r", "u", "d")

    def test_racetrack(self, subtests):
        base = dict(radius=80, taper_length=50, coupler_length=20)
        with subtests.test("returns component with geometry and o1/o2 ports"):
            c = racetrack(**base)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2")

        with subtests.test("deep adds via and doubleetch layers"):
            shallow = {tuple(l) for l in racetrack(**base, deep=False).layers}
            deep = {tuple(l) for l in racetrack(**base, deep=True).layers}
            assert tuple(Layers.via) in deep and tuple(Layers.wg_doubleetch) in deep
            assert tuple(Layers.via) not in shallow

        with subtests.test("larger radius larger bbox height"):
            small = racetrack(radius=60, taper_length=50, coupler_length=20).dbbox()
            large = racetrack(radius=120, taper_length=50, coupler_length=20).dbbox()
            assert (large.top - large.bottom) > (small.top - small.bottom)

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

    def test_TestDeepRT(self, subtests):
        with subtests.test("builds via v4 (v5 never existed)"):
            assert isinstance(TestDeepRT(), gf.Component)

    def test_pathlengths(self, subtests):
        with subtests.test("path end ports report the strip length; helpers stay 0"):
            c = path(path_w=1, path_len=20, orientation=0)
            assert c.ports["l"].pathlength == pytest.approx(20)
            assert c.ports["r"].pathlength == pytest.approx(20)
            assert c.ports["u"].pathlength == 0 and c.ports["d"].pathlength == 0

        with subtests.test("vertical path stamps its end ports (d/u)"):
            c = path(path_w=1, path_len=20, orientation=90)
            assert c.ports["d"].pathlength == pytest.approx(20)
            assert c.ports["u"].pathlength == pytest.approx(20)
            assert c.ports["l"].pathlength == 0 and c.ports["r"].pathlength == 0

        with subtests.test("coupler_pulley base reports the four arcs; helpers stay 0"):
            radius, angle = 30, 20
            c = coupler_pulley(width=1, radius=radius, angle=angle)
            assert c.ports["base"].pathlength == pytest.approx(4 * radius * np.deg2rad(angle))
            for name in ("l", "r", "u", "d", "center_up", "gap_center"):
                assert c.ports[name].pathlength == 0

        with subtests.test("v4 ring stamps the exact drawn loop length on info"):
            c = nonuniform_ring_racetrack_v4(**_V_KW)
            bend = gf.components.bend_euler_all_angle(
                radius=_V_KW["radius"], angle=180, p=1,
                width=_V_KW["width1"], layer=Layers.ring)
            expected = (2 * (_V_KW["ring_x_len"] + 2 * _V_KW["taperlength"])
                        + 2 * bend.info.length)
            assert c.info["length"] == pytest.approx(expected, rel=1e-3)
            for port in c.ports:
                assert port.pathlength == 0  # floating placement helpers

        with subtests.test("v3 ring stamps the exact drawn loop length on info"):
            c = nonuniform_ring_racetrack_v3(**_V_KW)
            bend = gf.components.bend_euler(
                radius=_V_KW["radius"], angle=180, p=1,
                width=_V_KW["width1"], layer=Layers.ring)
            expected = (2 * _V_KW["ring_x_len"] + 2 * bend.info.length
                        + 4 * _V_KW["taperlength"])
            assert c.info["length"] == pytest.approx(expected, rel=1e-3)

        with subtests.test("ring_point bus ports report the bus length"):
            c = ring_point(radius=80, bus_length=150)
            assert c.ports["o1"].pathlength == pytest.approx(150)
            assert c.ports["o2"].pathlength == pytest.approx(150)

        with subtests.test("racetrack o1/o2/u/d are helpers (0)"):
            c = racetrack(radius=80, taper_length=50, coupler_length=20)
            for name in ("o1", "o2", "u", "d"):
                assert c.ports[name].pathlength == 0
