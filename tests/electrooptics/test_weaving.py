"""Tests for layout.electrooptics.weaving."""

from functools import partial

import pytest
import gdsfactory as gf
from gdsfactory import kdb

from layout.core.layers import Layers
from layout.devices.couplers import directional_coupler, directional_coupler_straight
from layout.electrooptics.modulators import am_bent, pm_pm
from layout.electrooptics.rf import coplanar, get_rf_crosssection
from layout.electrooptics.weaving import (
    am_bent_length,
    am_bent_qswitch_test,
    pm_pm_trap,
    q_switch,
    q_switch_length_full,
    recycler,
)
from tests.helpers import assert_has_ports, drawn_region, mid_gap_offsets, net_at

DBU = 1000.0


def _clip(region, x0, x1, y0, y1):
    """``region`` inside the (x0, y0)-(x1, y1) window, in microns."""
    box = kdb.Box(*(int(round(v * DBU)) for v in (x0, y0, x1, y1)))
    return region & kdb.Region(box)


def _um2(region):
    """Region area in square microns."""
    return region.area() / DBU**2


def _recycler_arms(recycling_length):
    """Drawn length of the delay and short arms, in microns.

    The couplers straddle y=0 and are mirror-symmetric about it, so half of
    one coupler's area falls in each half plane; the delay arm is the rest
    of the upper half and the short arm the rest of the lower one. Both are
    drawn at the coupler's port width, so area over width is the path
    length, with no arithmetic from the module involved.
    """
    coupler = directional_coupler(bend_angle=12)
    width = coupler.ports["o1"].width
    half = _um2(drawn_region(coupler, Layers.wg).merged())

    wg = drawn_region(recycler(recycling_length=recycling_length), Layers.wg).merged()
    delay = (_um2(_clip(wg, -1e5, 1e5, 0, 1e5)) - half) / width
    short = (_um2(_clip(wg, -1e5, 1e5, -1e5, 0)) - half) / width
    return delay, short


def _folded_am():
    """The ``am_bent`` the assembly builds, before it is mirrored and moved."""
    return am_bent(
        coupler_spec2=recycler,
        coplanar_spec=partial(coplanar, length=am_bent_length, sides=[1, -1]),
    )


def _trap(length, am_length=2e3):
    """A ``pm_pm_trap`` on a ``length``-long electrode, closed by the tapeout's coupler."""
    # The default coupler cannot close am_pm_pm's arms.
    return pm_pm_trap(
        coplanar_spec=partial(coplanar, length=length, waveguide_width=0.8),
        am_length=am_length,
        coupler_spec=directional_coupler_straight,
    )


@gf.cell
def _coplanar_without_pathlength(**kwargs):
    """A :func:`coplanar` whose ports carry no pathlength, hiding the electrode span."""
    c = gf.Component()
    ref = c.add_ref(coplanar(**kwargs))
    c.add_ports([p.copy(name=p.name, pathlength=0) for p in ref.ports])
    return c


class TestWeaving:
    """layout.electrooptics.weaving"""

    def test_q_switch(self, subtests):
        with subtests.test("has o1/o2 ports"):
            assert_has_ports(q_switch(), "o1", "o2")

        with subtests.test("longer length wider bbox"):
            assert q_switch(length=1500).dbbox().width() > q_switch(length=800).dbbox().width()

        with subtests.test("in/out ports inherit the coupler arm pathlength"):
            arm = directional_coupler().ports["ur"].pathlength
            c = q_switch()
            assert arm > 0
            assert c.ports["o1"].pathlength == pytest.approx(arm)
            assert c.ports["o2"].pathlength == pytest.approx(arm)

        length = 2000
        c = q_switch(length=length)
        with subtests.test("it runs its arms down the middle of the gaps"):
            assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0, 0.0], abs=1e-3)

        with subtests.test("it keeps its guides off the metal between the pads"):
            span = kdb.Region(kdb.Box(-length // 2 * 1000, -10**9, length // 2 * 1000, 10**9))
            optical = drawn_region(c, Layers.wg) + drawn_region(c, Layers.ring)
            assert (optical & drawn_region(c, Layers.metal1) & span).is_empty()

    def test_recycler(self, subtests):
        with subtests.test("has four corner ports and their o-numbers"):
            assert_has_ports(recycler(), "ul", "ll", "ur", "lr", "o1", "o2", "o3", "o4")

        with subtests.test("a recycling length too short to fold the delay arm raises"):
            with pytest.raises(ValueError, match="too short"):
                recycler(recycling_length=1.5e3)

        with subtests.test("corner ports inherit the coupler arm pathlength"):
            arm = directional_coupler(bend_angle=12).ports["ur"].pathlength
            c = recycler()
            for name in ("ul", "ll", "ur", "lr"):
                assert c.ports[name].pathlength == pytest.approx(arm)

        arms = {r: _recycler_arms(r) for r in (2.0e3, 2.8e3, 3.6e3)}
        with subtests.test("the delay arm grows one for one with recycling_length"):
            for r, (delay, _) in arms.items():
                assert delay - arms[2.0e3][0] == pytest.approx(r - 2.0e3, abs=0.05)

        with subtests.test("the short arm does not move"):
            shorts = [short for _, short in arms.values()]
            for short in shorts:
                assert short == pytest.approx(shorts[0], abs=0.05)

        with subtests.test("the loop is unbalanced in the delay arm's favor"):
            for delay, short in arms.values():
                assert delay > short

    def test_am_bent_qswitch_test(self, subtests):
        c = am_bent_qswitch_test()
        am = _folded_am()

        with subtests.test("o3/o1 are the AM's o4/o2 reflected about x=0 and moved east"):
            for name, source in [("o3", "o4"), ("o1", "o2")]:
                x, y = am.ports[source].center
                assert tuple(c.ports[name].center) == pytest.approx(
                    (am_bent_length / 2 - x, y), abs=1e-3)

        with subtests.test("both face east, so the mirror was applied"):
            for name in ("o1", "o3"):
                assert (c.ports[name].orientation + 90) % 360 < 180

        with subtests.test("o3 sits on the upper coupler and o1 on the lower one"):
            assert c.ports["o3"].center[1] > c.ports["o1"].center[1]

        with subtests.test("the electrode and its pads center on am_bent_length/2"):
            box = drawn_region(c, Layers.metal1).bbox()
            assert (box.left + box.right) / DBU == pytest.approx(am_bent_length, abs=1e-3)

        for pad_pitch in (1.35e3, 2.0e3):
            with subtests.test(f"the Q-switch hangs one pad_pitch={pad_pitch:g} below"):
                c = am_bent_qswitch_test(pad_pitch=pad_pitch)
                # A dry run of the output chain: where o2 lands, drawing nothing.
                end = (q_switch(length=q_switch_length_full).ports["o2"]
                       .bend_towards(45).bend_towards(0))
                assert tuple(c.ports["o2"].center) == pytest.approx(
                    (end.center[0] + q_switch_length_full / 2,
                     end.center[1] - pad_pitch), abs=1e-3)

        with subtests.test("the AM's ports stay put while the Q-switch drops"):
            near = am_bent_qswitch_test(pad_pitch=1.35e3)
            far = am_bent_qswitch_test(pad_pitch=2.0e3)
            assert tuple(near.ports["o3"].center) == pytest.approx(tuple(far.ports["o3"].center))
            assert near.ports["o2"].center[1] - far.ports["o2"].center[1] == pytest.approx(650)

    def test_pm_pm_trap(self, subtests):
        c = pm_pm_trap()
        metal = drawn_region(c, Layers.metal1)
        am = next(i for i in c.insts if i.cell.name.startswith("coplanar_")
                  and not i.cell.name.startswith("coplanar_pads"))
        pads = max((i for i in c.insts if i.cell.name.startswith("coplanar_pads")),
                   key=lambda i: i.dbbox().right)
        # The pads' own frame: the signal square at (-length, 0), grounds width + gap either side.
        s = pads.cell.settings
        signal_pad = pads.dcplx_trans * kdb.DPoint(-s["length"], 0)
        ground_pads = [pads.dcplx_trans * kdb.DPoint(-s["length"], y * (s["width"] + s["gap"]))
                       for y in (1, -1)]
        g = get_rf_crosssection().sections[1].offset
        mid, rail = am.dcplx_trans * kdb.DPoint(0, 0), am.dcplx_trans * kdb.DPoint(0, g)
        signal, ground = net_at(metal, mid.x, mid.y), net_at(metal, rail.x, rail.y)

        with subtests.test("the amplitude electrode's grounds reach its far pads"):
            assert ground is not None
            for point in ground_pads:
                net = net_at(metal, point.x, point.y)
                assert net is not None and net == ground

        with subtests.test("and its signal reaches the far signal pad, clear of the grounds"):
            net = net_at(metal, signal_pad.x, signal_pad.y)
            assert signal is not None and net is not None
            assert net == signal and signal != ground

        short, long = 6e3, 1.2e4
        cs, cl = _trap(short), _trap(long)
        shift = (long - short) / 2

        with subtests.test("the input coupler sits at the electrode's west end"):
            for trap, length in [(cs, short), (cl, long)]:
                assert trap.ports["o1"].center[0] == pytest.approx(-length / 2, abs=100)
            assert cs.ports["o1"].center[0] - cl.ports["o1"].center[0] == pytest.approx(shift)

        with subtests.test("the heater pads follow the west end"):
            wests = [drawn_region(trap, Layers.metal1).bbox().left / DBU for trap in (cs, cl)]
            for west, length in zip(wests, (short, long)):
                assert west == pytest.approx(-length / 2, abs=500)
            assert wests[0] - wests[1] == pytest.approx(shift)

        with subtests.test("the optical extent follows the east end"):
            easts = [drawn_region(trap, Layers.wg).bbox().right / DBU for trap in (cs, cl)]
            for east, length in zip(easts, (short, long)):
                assert east == pytest.approx(length / 2, abs=500)
            assert easts[1] - easts[0] == pytest.approx(shift)

        pad_pitch = 1.35e3
        for am_length in (2e3, 3e3):
            with subtests.test(f"the amplitude electrode is flush with the phase electrodes "
                               f"at am_length={am_length:g}"):
                metal = drawn_region(_trap(short, am_length=am_length), Layers.metal1)
                am_west = _clip(metal, -1e5, 1e5, 1.5 * pad_pitch - 60,
                                1.5 * pad_pitch + 60).bbox().left
                pm_west = _clip(metal, -1e5, 1e5, pad_pitch / 2 - 60,
                                pad_pitch / 2 + 60).bbox().left
                assert am_west == pm_west

        with subtests.test("the ports the docstring promises"):
            assert_has_ports(cs, "o1", "o2", "bypass")

        with subtests.test("bypass turns south from o2"):
            assert cs.ports["bypass"].orientation % 360 == pytest.approx(270)
            assert cs.ports["o2"].orientation % 360 == pytest.approx(180)

        with subtests.test("bypass lands where a dry run of the chain says it does"):
            end = cs.ports["o2"].extend(50).bend_south()
            assert tuple(cs.ports["bypass"].center) == pytest.approx(tuple(end.center), abs=1e-3)

        with subtests.test("its pathlength is reset, unlike the output it branches from"):
            assert cs.ports["o2"].pathlength > 0
            assert cs.ports["bypass"].pathlength == 0

        with subtests.test("an electrode without a span is refused"):
            with pytest.raises(ValueError, match="carries no pathlength"):
                pm_pm_trap(
                    coplanar_spec=partial(_coplanar_without_pathlength,
                                          length=6e3, waveguide_width=0.8),
                    am_length=2e3,
                    coupler_spec=directional_coupler_straight,
                )

        # Whatever the electrode's waveguide_width, the guide drawn at o4 is the coupler's.
        coupler_width = float(directional_coupler().ports["ul"].width)
        for width in (0.8, 2.0):
            with subtests.test(f"at waveguide_width={width} the guide meets the coupler flat"):
                spec = partial(coplanar, waveguide_width=width)
                trap = pm_pm_trap(coplanar_spec=spec)
                mouth = pm_pm(coplanar_spec=spec).ports["o4"].center
                region = drawn_region(trap, Layers.wg).merged()
                drawn = []
                for dx in (-100.5, -60.0, -20.0, -0.5):
                    x = round((mouth[0] + dx) * DBU)
                    cut = region & kdb.Region(kdb.Box(x - 1, -10**9, x + 1, 10**9))
                    spans = sorted((p.bbox().bottom / DBU, p.bbox().top / DBU) for p in cut.each())
                    near = min(spans, key=lambda t: abs((t[0] + t[1]) / 2 - mouth[1]))
                    drawn.append(near[1] - near[0])
                assert drawn == pytest.approx([coupler_width] * len(drawn), abs=0.02)
