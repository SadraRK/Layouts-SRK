"""Tests for layout.resonators.racetracks."""

import pytest
import numpy as np
import gdsfactory as gf

from layout.resonators.racetracks import (
    cascade, coupler_pulley, nonuniform_ring_racetrack_v4, racetrack)
from layout.devices.bragg import bragg
from layout.core.layers import Layers
from tests.helpers import assert_has_ports, assert_valid_component

_V_KW = dict(bend_width=1.2, arm_width=1.6, ring_x_len=100, taper_length=50, radius=50)


def _area(bb):
    return (bb.right - bb.left) * (bb.top - bb.bottom)


class TestRacetracks:
    """layout.resonators.racetracks"""

    def test_cascade(self, subtests):
        with subtests.test("one copy is the device itself"):
            one = cascade(device_spec=bragg, num_devices=1)
            assert_valid_component(one)
            assert_has_ports(one, "o1", "o2")

        with subtests.test("length scales with the count"):
            lengths = [cascade(device_spec=bragg, num_devices=n).info.get("length")
                       for n in (1, 2, 3)]
            if lengths[0] is not None:
                assert lengths[1] == pytest.approx(2 * lengths[0])
                assert lengths[2] == pytest.approx(3 * lengths[0])

        with subtests.test("the free ends stay o1 and o2 however many copies"):
            for n in (1, 2, 3, 4):
                assert_has_ports(cascade(device_spec=bragg, num_devices=n), "o1", "o2")

        with subtests.test("num_devices below one is refused"):
            with pytest.raises(ValueError, match="num_devices must be"):
                cascade(device_spec=bragg, num_devices=0)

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
            short = nonuniform_ring_racetrack_v4(bend_width=1.2, arm_width=1.6, ring_x_len=50, taper_length=30, radius=40).dbbox()
            long = nonuniform_ring_racetrack_v4(bend_width=1.2, arm_width=1.6, ring_x_len=200, taper_length=30, radius=40).dbbox()
            assert (long.right - long.left) > (short.right - short.left)

    def test_racetrack(self, subtests):
        base = dict(radius=80, taper_length=50, coupler_length=20)
        with subtests.test("returns component with geometry and o1/o2 ports"):
            c = racetrack(**base)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2")

        with subtests.test("deep adds via and doubleetch layers"):
            shallow = {tuple(l) for l in racetrack(**base, deep_etch=False).layers}
            deep = {tuple(l) for l in racetrack(**base, deep_etch=True).layers}
            assert tuple(Layers.via) in deep and tuple(Layers.wg_doubleetch) in deep
            assert tuple(Layers.via) not in shallow

        with subtests.test("larger radius larger bbox height"):
            small = racetrack(radius=60, taper_length=50, coupler_length=20).dbbox()
            large = racetrack(radius=120, taper_length=50, coupler_length=20).dbbox()
            assert (large.top - large.bottom) > (small.top - small.bottom)

    def test_pathlengths(self, subtests):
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
                width=_V_KW["bend_width"], layer=Layers.ring)
            expected = (2 * (_V_KW["ring_x_len"] + 2 * _V_KW["taper_length"])
                        + 2 * bend.info.length)
            assert c.info["length"] == pytest.approx(expected, rel=1e-3)
            for port in c.ports:
                assert port.pathlength == 0  # floating placement helpers

        with subtests.test("racetrack o1/o2/u/d are helpers (0)"):
            c = racetrack(radius=80, taper_length=50, coupler_length=20)
            for name in ("o1", "o2", "u", "d"):
                assert c.ports[name].pathlength == 0
