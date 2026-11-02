"""
Tests for layout.resonators.racetracks.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.devices.bragg import bragg
from layout.resonators.racetracks import (
    cascade,
    coupler_pulley,
    nonuniform_ring_racetrack_v4,
    racetrack,
    racetrack_split,
)
from tests.helpers import assert_has_ports, assert_valid_component, merged_region

_V_KW = dict(bend_width=1.2, arm_width=1.6, ring_x_len=100, taper_length=50, radius=50)


def _loop_length(c, layer, width):
    """Centerline length of the one closed loop on ``layer``: its area over its width."""
    loops = [p for p in merged_region(c, layer).each() if p.holes() == 1]
    assert len(loops) == 1
    return loops[0].area() * c.kcl.dbu**2 / width


class TestRacetracks:
    """layout.resonators.racetracks"""

    def test_cascade(self, subtests):
        with subtests.test("one copy is the device itself"):
            one = cascade(device_spec=bragg, num_devices=1)
            assert_valid_component(one)
            assert_has_ports(one, "o1", "o2")

        with subtests.test("the port-to-port span scales with the count"):
            spans = []
            for n in (1, 2, 3):
                c = cascade(device_spec=bragg, num_devices=n)
                spans.append(
                    np.hypot(
                        *(
                            np.asarray(c.ports["o2"].center, float)
                            - np.asarray(c.ports["o1"].center, float)
                        )
                    )
                )
            assert spans[0] > 0
            assert spans[1] == pytest.approx(2 * spans[0], abs=1e-3)
            assert spans[2] == pytest.approx(3 * spans[0], abs=1e-3)

        with subtests.test("the free ends stay o1 and o2 however many copies"):
            for n in (1, 2, 3, 4):
                assert_has_ports(cascade(device_spec=bragg, num_devices=n), "o1", "o2")

        with subtests.test("num_devices below one is refused"):
            with pytest.raises(ValueError, match="num_devices must be"):
                cascade(device_spec=bragg, num_devices=0)

    def test_coupler_pulley(self, subtests):
        with subtests.test("has base port"):
            assert_has_ports(coupler_pulley(width=1, radius=30, angle=20), "base")

        for radius, angle in ((30, 20), (80, 12)):
            with subtests.test(
                f"base reports the drawn length of the four arcs at radius={radius}"
            ):
                c = coupler_pulley(width=1, radius=radius, angle=angle)
                drawn = merged_region(c, Layers.wg).area() * c.kcl.dbu**2
                assert drawn == pytest.approx(4 * radius * np.deg2rad(angle), rel=1e-3)
                assert c.ports["base"].pathlength == pytest.approx(4 * radius * np.deg2rad(angle))

        with subtests.test("the bus helpers carry no pathlength"):
            c = coupler_pulley(width=1, radius=30, angle=20)
            for name in ("l", "r", "u", "d", "center_up", "gap_center"):
                assert c.ports[name].pathlength == 0

        with subtests.test("bbox helpers are placement ports; base and the bus ends are optical"):
            c = coupler_pulley(width=1, radius=30, angle=20)
            assert {p.name: p.port_type for p in c.ports} == {
                "base": "optical",
                "l": "optical",
                "r": "optical",
                "u": "placement",
                "d": "placement",
                "center_up": "placement",
                "gap_center": "placement",
            }

    def test_nonuniform_ring_racetrack_v4(self, subtests):
        with subtests.test("returns component (not a tuple) with geometry and ports"):
            c = nonuniform_ring_racetrack_v4(**_V_KW)
            assert isinstance(c, gf.Component) and not isinstance(c, tuple)
            assert len(c.get_polygons()) > 0 and len(c.ports) > 0

        flat = dict(_V_KW, arm_width=_V_KW["bend_width"])
        w = flat["bend_width"]
        with subtests.test("info['length'] is the loop drawn on the mask"):
            c = nonuniform_ring_racetrack_v4(**flat)
            assert c.info["length"] == pytest.approx(_loop_length(c, Layers.ring, w), abs=0.05)

        with subtests.test("each arm grows one for one with ring_x_len"):
            short = nonuniform_ring_racetrack_v4(**dict(flat, ring_x_len=50))
            long = nonuniform_ring_racetrack_v4(**dict(flat, ring_x_len=200))
            assert _loop_length(long, Layers.ring, w) - _loop_length(short, Layers.ring, w) == (
                pytest.approx(2 * 150, abs=0.05)
            )

        with subtests.test("its ports are floating placement helpers"):
            for port in nonuniform_ring_racetrack_v4(**_V_KW).ports:
                assert port.pathlength == 0
                assert port.port_type == "placement", port.name

    def test_racetrack(self, subtests):
        base = dict(radius=80, taper_length=50, coupler_length=20)
        with subtests.test(
            "o1/o2 are the optical bus and u/d placement helpers, none with a pathlength"
        ):
            c = racetrack(**base)
            for name, port_type in (
                ("o1", "optical"),
                ("o2", "optical"),
                ("u", "placement"),
                ("d", "placement"),
            ):
                assert c.ports[name].pathlength == 0
                assert c.ports[name].port_type == port_type, name

        w = 1.2
        for length, radius, taper in ((3000, 150, 100), (5000, 80, 50), (2500, 60, 0.0)):
            with subtests.test(f"the drawn loop is length={length} long at radius={radius}"):
                c = racetrack(
                    length=length,
                    radius=radius,
                    taper_length=taper,
                    bend_width=w,
                    arm_width=w,
                    bus_width=w,
                    coupler_length=20,
                )
                assert _loop_length(c, Layers.wg, w) == pytest.approx(length, abs=0.05)
                assert c.info["length"] == pytest.approx(length, abs=1e-6)

        device = partial(
            gf.components.straight,
            length=60,
            cross_section=gf.cross_section.cross_section(width=w, layer=Layers.wg),
        )
        for n in (1, 2):
            with subtests.test(f"an interrupter chained {n} deep keeps the loop at length"):
                c = racetrack(
                    length=4000,
                    radius=100,
                    taper_length=50,
                    bend_width=w,
                    arm_width=w,
                    bus_width=w,
                    device_spec=device,
                    num_devices=n,
                )
                assert _loop_length(c, Layers.wg, w) == pytest.approx(4000, abs=0.05)
                assert c.info["length"] == pytest.approx(4000, abs=1e-6)

        with subtests.test("arm_width and bus_width of None fall back to bend_width"):
            c = racetrack(length=3000, radius=100, bend_width=w, arm_width=None, bus_width=None)
            assert _loop_length(c, Layers.wg, w) == pytest.approx(3000, abs=0.05)

        with subtests.test("a length the bends and tapers alone overrun is refused"):
            with pytest.raises(ValueError, match="ring_x_len1"):
                racetrack(length=500, radius=100, taper_length=100)

        with subtests.test("a fractional deep_etch window keeps its right edge on the ring's"):
            full = racetrack(length=3000, radius=100, deep_etch=True).dbbox(Layers.wg_doubleetch)
            half = racetrack(length=3000, radius=100, deep_etch=0.5).dbbox(Layers.wg_doubleetch)
            assert half.right == pytest.approx(full.right, abs=2e-3)
            # 40 um is the double-etch window's fixed margin around the ring
            assert half.width() == pytest.approx((full.width() - 40) / 2 + 40, abs=2e-3)

        with subtests.test("deep adds via and doubleetch layers"):
            shallow = {tuple(l) for l in racetrack(**base, deep_etch=False).layers}
            deep = {tuple(l) for l in racetrack(**base, deep_etch=True).layers}
            assert tuple(Layers.via) in deep and tuple(Layers.wg_doubleetch) in deep
            assert tuple(Layers.via) not in shallow

        for gap in (1.04, 2.0):
            with subtests.test(f"the bus clears the ring by gap={gap} at the coupling point"):
                c = racetrack(**base, gap=gap)
                dbu = c.kcl.dbu
                bb = c.dbbox()
                wg = merged_region(c, Layers.wg)
                row = kdb.Region(kdb.Box(round(bb.left / dbu) - 1, 0, round(bb.right / dbu) + 1, 1))
                (_, bus_right), (ring_left, _) = sorted(
                    (p.bbox().left * dbu, p.bbox().right * dbu) for p in (wg & row).each()
                )[:2]
                assert ring_left - bus_right == pytest.approx(gap, abs=2e-3)

    def test_racetrack_split(self, subtests):
        base = dict(length=3000, radius=100, taper_length=50, deep_etch=0.5)
        whole = racetrack(**base)
        dbu = whole.kcl.dbu
        bb = whole.dbbox()
        for split in (40, -40):
            c = racetrack_split(length_split=split, **base)
            keep = kdb.DBox(bb.left - 1, bb.bottom - 1, 0, bb.top + 1)
            if split < 0:
                keep = kdb.DBox(0, bb.bottom - 1, bb.right + 1, bb.top + 1)
            keep = kdb.Region(keep.to_itype(dbu))

            with subtests.test(
                f"length_split={split} is the whole clipped on every layer, plus tips"
            ):
                for layer in (Layers.wg, Layers.wg_doubleetch, Layers.via):
                    extra = merged_region(c, layer) ^ (merged_region(whole, layer) & keep)
                    tips = abs(split) * 1.6 if layer == Layers.wg else 0  # two triangles
                    assert extra.area() * dbu**2 == pytest.approx(tips, abs=0.05), layer

            with subtests.test(f"length_split={split} keeps the whole's ports on its side"):
                names = {"o1", "o2", "u", "d"} if split > 0 else {"u", "d"}
                assert {p.name for p in c.ports} == names
                for name in names:
                    assert c.ports[name].center == pytest.approx(whole.ports[name].center)

        w = 1.2
        with subtests.test("info['length'] is the drawn half, tips included"):
            c = racetrack_split(
                length_split=-40, length=3000, radius=100, bend_width=w, arm_width=w, bus_width=w
            )
            # Each tip is a triangle: half the area of a straight as long.
            drawn = merged_region(c, Layers.wg).area() * dbu**2 / w + 40
            assert c.info["length"] == pytest.approx(drawn, abs=0.05)
            assert c.info["length"] == pytest.approx(1500 + 80, abs=0.05)

        with subtests.test("a zero split or an interrupter on the cut is refused"):
            with pytest.raises(ValueError, match="nonzero"):
                racetrack_split(length_split=0)
            with pytest.raises(ValueError, match="device_spec"):
                racetrack_split(length_split=40, device_spec=bragg)
