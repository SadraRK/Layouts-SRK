"""
Tests for layout.electrooptics.rf.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
import pytest

from layout.core.layers import Layers
from layout.electrooptics.rf import (
    coplanar,
    coplanar_pads,
    coplanar_segmented_electrode,
    coplanar_waveguide,
    get_electrode_length,
    get_rf_crosssection,
)
from tests.helpers import assert_has_ports, column, merged_region, net_at


def _rf_wide():
    """A named cross-section factory, i.e. the callable form of a CrossSectionSpec."""
    return get_rf_crosssection(width=60, gap=20, ground=120)


def _metal(c):
    """Merged drawn ``metal1`` of ``c``."""
    return merged_region(c, Layers.metal1)


class TestRf:
    """layout.electrooptics.rf"""

    def test_get_rf_crosssection(self, subtests):
        with subtests.test("returns cross section with three sections"):
            xs = get_rf_crosssection()
            assert isinstance(xs, gf.CrossSection) and len(xs.sections) == 3

        with subtests.test("signal section width"):
            assert get_rf_crosssection(width=60).sections[0].width == pytest.approx(60)

        with subtests.test("ground plane offset"):
            width, gap, ground = 50, 17.7, 100
            xs = get_rf_crosssection(width=width, gap=gap, ground=ground)
            expected = width / 2 + gap + ground / 2
            assert abs(xs.sections[1].offset) == pytest.approx(expected)
            assert abs(xs.sections[2].offset) == pytest.approx(expected)

        with subtests.test("ground planes symmetric"):
            xs = get_rf_crosssection(width=50, gap=20, ground=100)
            assert xs.sections[1].offset == pytest.approx(-xs.sections[2].offset)

    def test_coplanar_waveguide(self, subtests):
        with subtests.test("has wg, corner, and rf ports"):
            assert_has_ports(
                coplanar_waveguide(length=200),
                "wg1",
                "wg2",
                "wg3",
                "wg4",
                "ll",
                "ul",
                "lr",
                "ur",
                "rf1",
                "rf2",
            )

        with subtests.test("wg ports sit inset from each end"):
            length, inset = 500, 20
            c = coplanar_waveguide(length=length, inset=inset)
            for name in ("wg1", "wg2", "wg3", "wg4"):
                assert abs(c.ports[name].center[0]) == pytest.approx((length - 2 * inset) / 2)

        with subtests.test("geometry is centered so the ports lie on the metal"):
            length = 500
            bb = coplanar_waveguide(length=length).dbbox()
            assert bb.left == pytest.approx(-length / 2, abs=1e-3)
            assert bb.right == pytest.approx(length / 2, abs=1e-3)

        with subtests.test("rf ports at opposite ends"):
            length = 500
            c = coplanar_waveguide(length=length)
            x1, x2 = c.ports["rf1"].center[0], c.ports["rf2"].center[0]
            np.testing.assert_allclose(abs(x1), length / 2, atol=1e-3)
            np.testing.assert_allclose(abs(x2), length / 2, atol=1e-3)
            assert x1 * x2 < 0

        with subtests.test("a cross-section without grounds raises, saying why"):
            for factory in (partial(coplanar_waveguide, length=500), coplanar_pads):
                with pytest.raises(ValueError, match="not coplanar"):
                    factory(cross_section="strip")

        with subtests.test("rf ports report the trace length; wg helpers stay 0"):
            length = 500
            c = coplanar_waveguide(length=length)
            assert c.ports["rf1"].pathlength == pytest.approx(length)
            assert c.ports["rf2"].pathlength == pytest.approx(length)
            for name in ("wg1", "wg2", "wg3", "wg4", "ll", "ul", "lr", "ur"):
                assert c.ports[name].pathlength == 0

        with subtests.test("the wg helpers mark a place, so they are not optical ports"):
            c = coplanar_waveguide(length=500)
            for name in ("wg1", "wg2", "wg3", "wg4", "ll", "ul", "lr", "ur"):
                assert c.ports[name].port_type == "placement", name

        for name, xs in (
            ("default", get_rf_crosssection()),
            ("wide gap", get_rf_crosssection(width=60, gap=25, ground=80)),
            ("factory spec", _rf_wide),
        ):
            with subtests.test(f"the wg ports sit mid-gap in the drawn metal of a {name} trace"):
                c = coplanar_waveguide(length=1000, cross_section=xs)
                # x = 0 falls in the space between two loading fingers
                (_, g_lo), (s_lo, s_hi), (g_hi, _) = column(_metal(c), 0.0)
                assert c.ports["wg2"].center[1] == pytest.approx((s_hi + g_hi) / 2, abs=1e-3)
                assert c.ports["wg1"].center[1] == pytest.approx((g_lo + s_lo) / 2, abs=1e-3)

        with subtests.test("the finger crossbars face each other across the gap center"):
            c = coplanar_waveguide(length=1000)
            (_, g_lo), (s_lo, s_hi), (g_hi, _) = column(_metal(c), 25.0)
            assert (s_hi + g_hi) / 2 == pytest.approx(c.ports["wg2"].center[1], abs=1e-3)
            assert g_hi - s_hi == pytest.approx(
                coplanar_segmented_electrode().settings["segment_gap"], abs=1e-3
            )

        with subtests.test("loading fingers follow the caller's cross-section"):
            gap = 30
            xs = get_rf_crosssection(gap=gap)
            c = coplanar_waveguide(length=500, cross_section=xs)
            fingers = [i.cell for i in c.insts if "segmented" in i.cell.name]
            assert fingers and all(f.settings["gap"] == pytest.approx(gap) for f in fingers)
            # the fingers must still bridge the trace edge to the ground plane
            assert fingers[0].dbbox().top == pytest.approx(
                xs.sections[1].offset - xs.sections[1].width / 2
            )

        with subtests.test("loading fingers are placed on their own segment_pitch"):
            pitch = coplanar_segmented_electrode().settings["segment_pitch"]
            length = 500
            c = coplanar_waveguide(length=length)
            xs_placed = sorted(i.dtrans.disp.x for i in c.insts if "segmented" in i.cell.name)
            assert len(xs_placed) == int(length / pitch)
            assert xs_placed[1] - xs_placed[0] == pytest.approx(pitch)

    def test_coplanar_pads(self, subtests):
        with subtests.test("has an rf1 port"):
            assert_has_ports(coplanar_pads(), "rf1")

        with subtests.test("unrecognized style raises"):
            for style in ("nonsense", "roundsquare"):
                with pytest.raises(ValueError, match="exactly one of"):
                    coplanar_pads(style=style)

        for name, xs in (
            ("default", get_rf_crosssection()),
            ("wide signal", get_rf_crosssection(width=100, gap=10)),
            ("narrow gap", get_rf_crosssection(width=10, gap=5)),
            ("wide", _rf_wide),
        ):
            for style in ("round", "square", "square_backconnect"):
                with subtests.test(f"{style} pads keep signal and grounds apart on a {name} trace"):
                    c = coplanar_pads(cross_section=xs, style=style)
                    assert _metal(c).count() == (2 if "back" in style else 3)

    def test_coplanar(self, subtests):
        with subtests.test("has wg ports"):
            assert_has_ports(coplanar(length=500, sides=[-1, 1]), "wg1", "wg2", "wg3", "wg4")

        with subtests.test("the metal extends past +-length/2 only on the sides asked for"):
            length = 500
            for sides in ([], [-1], [1], [-1, 1]):
                box = _metal(coplanar(length=length, sides=sides)).bbox()
                assert (box.left * 1e-3 < -length / 2 - 1) == (-1 in sides), sides
                assert (box.right * 1e-3 > length / 2 + 1) == (1 in sides), sides
                assert box.left * 1e-3 <= -length / 2 and box.right * 1e-3 >= length / 2, sides

        for name, xs in (
            ("default", get_rf_crosssection()),
            ("wide signal", get_rf_crosssection(width=100, gap=10)),
            ("narrow", get_rf_crosssection(width=10, gap=5, ground=60)),
        ):
            offset = xs.sections[1].offset
            for style in ("square", "square_backconnect", "round"):
                for sides in ([-1], [1], [-1, 1]):
                    with subtests.test(
                        f"{style} pads on sides {sides} keep signal off ground on a {name} trace"
                    ):
                        c = coplanar(
                            length=2000,
                            sides=sides,
                            cross_section=xs,
                            pad_spec=partial(coplanar_pads, style=style),
                        )
                        metal = _metal(c)
                        signal = net_at(metal, 0, 0)
                        upper, lower = net_at(metal, 0, offset), net_at(metal, 0, -offset)
                        assert all(net is not None for net in (signal, upper, lower))
                        assert signal != upper and signal != lower
                        assert (upper == lower) == ("back" in style)
                        assert metal.count() == (2 if "back" in style else 3)

        with subtests.test("a factory spec reaches the trace and both pads"):
            length = 2000
            c = coplanar(length=length, sides=[-1, 1], cross_section=_rf_wide)
            metal = _metal(c)
            half = _rf_wide().sections[0].width / 2
            # just outside the trace, the pads' signal feed is the trace's own width
            for x in (-length / 2 - 5, length / 2 + 5):
                assert any(s == pytest.approx((-half, half), abs=1e-3) for s in column(metal, x)), x
            (_, g_lo), (s_lo, s_hi), (g_hi, _) = column(metal, 0.0)
            assert c.ports["wg2"].center[1] == pytest.approx((s_hi + g_hi) / 2, abs=1e-3)

        with subtests.test("re-exported ports keep their pathlength info"):
            c = coplanar(length=500, sides=[])
            assert c.ports["rf1"].pathlength == pytest.approx(500)
            assert c.ports["wg1"].pathlength == 0

    def test_get_electrode_length(self, subtests):
        with subtests.test("reads the span back off rf1"):
            assert get_electrode_length(coplanar(length=700, sides=[])) == pytest.approx(700)

        with subtests.test("an unstamped rf1 raises"):
            c = coplanar(length=700, sides=[]).dup()
            c.ports["rf1"].info["pathlength"] = 0.0
            with pytest.raises(ValueError, match="pathlength"):
                get_electrode_length(c)
