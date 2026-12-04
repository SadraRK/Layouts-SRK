"""
Tests for layout.devices.bragg.
"""

import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from tests.helpers import (
    assert_has_ports,
    assert_orientations,
    assert_ports_clockwise,
    assert_valid_component,
    drawn_region,
)


def _fins(c, width=0.8, perturbation=0.15):
    """``(widths, pitches)`` of the fins standing at least half height, in microns."""
    dbu = c.kcl.dbu
    v = int(round((width + perturbation) / 2 / dbu))
    cut = drawn_region(c, Layers.wg).merged() & kdb.Region(kdb.Box(-(10**9), v - 1, 10**9, v + 1))
    spans = np.array(sorted((p.bbox().left, p.bbox().right) for p in cut.merged().each())) * dbu
    return spans[:, 1] - spans[:, 0], np.diff(spans[:, 0])


class TestBragg:
    """layout.devices.bragg"""

    def test_bragg_ramped_chirped(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(bragg_ramped_chirped(length=200, length_padding=1))

        with subtests.test("has o1/o2 ports facing outward"):
            c = bragg_ramped_chirped(length=200, length_padding=1)
            assert_has_ports(c, "o1", "o2")
            assert_orientations(c, {"o1": 180, "o2": 0})

        with subtests.test("port width equals width"):
            c = bragg_ramped_chirped(width=0.9, length=200, length_padding=1)
            assert c.ports["o1"].width == pytest.approx(0.9)
            assert c.ports["o2"].width == pytest.approx(0.9)

        with subtests.test("length_padding scales bbox width"):
            w = lambda c: c.dbbox().right - c.dbbox().left
            assert w(bragg_ramped_chirped(length=400, length_padding=2)) > 1.5 * w(
                bragg_ramped_chirped(length=400, length_padding=1)
            )

        with subtests.test("o2 right of o1"):
            c = bragg_ramped_chirped(length=300, length_padding=1)
            assert c.ports["o2"].center[0] > c.ports["o1"].center[0]

        with subtests.test("port pathlength equals the o1-o2 span"):
            c = bragg_ramped_chirped(length=300, length_padding=1)
            span = c.ports["o2"].center[0] - c.ports["o1"].center[0]
            assert span > 0
            assert c.ports["o1"].pathlength == pytest.approx(span)
            assert c.ports["o2"].pathlength == pytest.approx(span)

        with subtests.test("a full fin stands width + 2 perturbation tall"):
            for pert in (0.05, 0.25):
                c = bragg_ramped_chirped(perturbation=pert, length=300, width=0.8, markers=False)
                height = drawn_region(c, Layers.wg).bbox().height() * c.kcl.dbu
                assert height == pytest.approx(0.8 + 2 * pert, abs=2e-3), pert

        # Drawn edges sit on the 1 nm grid.
        for period, duty in ((0.407, 0.25), (0.5, 0.4)):
            with subtests.test(
                "unchirped, every pitch is the period and every fin duty x period",
                period=period,
                duty=duty,
            ):
                fins, pitches = _fins(
                    bragg_ramped_chirped(
                        length=100,
                        ramp_length=5,
                        period_center=period,
                        period_span=0,
                        duty_cycle=duty,
                        markers=False,
                    )
                )
                assert pitches == pytest.approx(period, abs=2e-3)
                assert fins == pytest.approx(period * duty, abs=2e-3)

        with subtests.test("chirped, the pitch ramps linearly by period_span over the length"):
            _, pitches = _fins(
                bragg_ramped_chirped(
                    length=100, ramp_length=5, period_center=0.407, period_span=0.02, markers=False
                )
            )
            slope = np.polyfit(np.arange(len(pitches)), pitches, 1)[0]
            assert slope == pytest.approx(0.02 / int(100 / 0.407), rel=0.02)
            assert pitches[len(pitches) // 2] == pytest.approx(0.407, abs=2e-3)

    def test_dispersive_element(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(dispersive_element())

        with subtests.test("has four ports"):
            assert_has_ports(dispersive_element(), "o1", "o2", "o3", "o4")

        with subtests.test("outcoupling=None still valid"):
            assert_valid_component(dispersive_element(outcoupling=None))

        with subtests.test("outcoupling=left o1 faces west"):
            assert (
                abs(dispersive_element(outcoupling="left").ports["o1"].orientation % 360 - 180) < 10
            )

        with subtests.test("outcoupling=updown ports vertical"):
            c = dispersive_element(outcoupling="updown")
            for name in ("ll", "ul"):
                ori = c.ports[name].orientation % 360
                assert ori in (90, 270) or abs(ori - 90) < 10 or abs(ori - 270) < 10

        with subtests.test("pathlengths pair up across the coupler"):
            c = dispersive_element()
            pl = {name: c.ports[name].pathlength for name in ("ll", "ul", "ur", "lr")}
            assert pl["ll"] == pytest.approx(pl["lr"])  # lower arm + its Bragg
            assert pl["ul"] == pytest.approx(pl["ur"])  # upper arm + its Bragg
            # every waveguide contains a full Bragg plus the coupler arm
            bragg_length = bragg_ramped_chirped().ports["o2"].pathlength
            assert min(pl.values()) > bragg_length > 0
            # "testing" outcoupling draws two bends on ll vs one small one on ul
            assert pl["ll"] > pl["ul"]

        for outcoupling in (None, "left", "updown", "testing"):
            with subtests.test(
                "o1-o4 run clockwise and alias the corners", outcoupling=outcoupling
            ):
                c = dispersive_element(outcoupling=outcoupling)
                assert_ports_clockwise(c)
                numbered = {tuple(c.ports[f"o{i}"].center) for i in range(1, 5)}
                assert numbered == {tuple(c.ports[k].center) for k in ("ll", "ul", "ur", "lr")}
