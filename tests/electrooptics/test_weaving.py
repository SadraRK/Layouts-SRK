"""
Tests for layout.electrooptics.weaving.
"""

from functools import partial

import gdsfactory as gf
import pytest
from gdsfactory import kdb

from layout.core.layers import Layers
from layout.devices.couplers import directional_coupler, directional_coupler_straight
from layout.electrooptics.modulators import am_bent, pm_pm, recycler
from layout.electrooptics.rf import coplanar, get_rf_crosssection
from layout.electrooptics.weaving import (
    am_bent_length,
    am_bent_qswitch_test,
    pm_pm_trap,
    q_switch,
    q_switch_length_full,
)
from tests.helpers import (
    assert_has_ports,
    clip,
    drawn_region,
    merged_region,
    mid_gap_offsets,
    net_at,
)

DBU = 1000.0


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
            span = kdb.Region(kdb.Box(-length // 2 * 1000, -(10**9), length // 2 * 1000, 10**9))
            optical = drawn_region(c, Layers.wg) + drawn_region(c, Layers.ring)
            assert (optical & drawn_region(c, Layers.metal1) & span).is_empty()

    def test_am_bent_qswitch_test(self, subtests):
        c = am_bent_qswitch_test()
        am = _folded_am()

        with subtests.test("o1/o2 are the AM's o4/o2 reflected about x=0 and moved east"):
            for name, source in [("o1", "o4"), ("o2", "o2")]:
                x, y = am.ports[source].center
                assert tuple(c.ports[name].center) == pytest.approx(
                    (am_bent_length / 2 - x, y), abs=1e-3
                )

        with subtests.test("both face east, so the mirror was applied"):
            for name in ("o1", "o2"):
                assert (c.ports[name].orientation + 90) % 360 < 180

        with subtests.test("the ports run o1 to o3 top to bottom"):
            ys = [c.ports[name].center[1] for name in ("o1", "o2", "o3")]
            assert ys == sorted(ys, reverse=True)

        with subtests.test("the electrode and its pads center on am_bent_length/2"):
            box = drawn_region(c, Layers.metal1).bbox()
            assert (box.left + box.right) / DBU == pytest.approx(am_bent_length, abs=1e-3)

        for pad_pitch in (1.35e3, 2.0e3):
            with subtests.test(f"the Q-switch hangs one pad_pitch={pad_pitch:g} below"):
                c = am_bent_qswitch_test(pad_pitch=pad_pitch)
                # A dry run of the output chain: where o3 lands, drawing nothing.
                end = (
                    q_switch(length=q_switch_length_full)
                    .ports["o2"]
                    .bend_towards(45)
                    .bend_towards(0)
                )
                assert tuple(c.ports["o3"].center) == pytest.approx(
                    (end.center[0] + q_switch_length_full / 2, end.center[1] - pad_pitch), abs=1e-3
                )

        with subtests.test("the AM's ports stay put while the Q-switch drops"):
            near = am_bent_qswitch_test(pad_pitch=1.35e3)
            far = am_bent_qswitch_test(pad_pitch=2.0e3)
            assert tuple(near.ports["o1"].center) == pytest.approx(tuple(far.ports["o1"].center))
            assert near.ports["o3"].center[1] - far.ports["o3"].center[1] == pytest.approx(650)

    def test_pm_pm_trap(self, subtests):
        c = pm_pm_trap()
        metal = drawn_region(c, Layers.metal1)
        am = next(
            i
            for i in c.insts
            if i.cell.name.startswith("coplanar_") and not i.cell.name.startswith("coplanar_pads")
        )
        pads = max(
            (i for i in c.insts if i.cell.name.startswith("coplanar_pads")),
            key=lambda i: i.dbbox().right,
        )
        pad_metal = merged_region(pads.cell, Layers.metal1).transformed(pads.cplx_trans)
        g = get_rf_crosssection().sections[1].offset
        signal, *grounds = (
            net_at(metal, p.x, p.y) for p in (am.dcplx_trans * kdb.DPoint(0, y) for y in (0, g, -g))
        )

        with subtests.test("the amplitude electrode's signal and grounds each reach its far pads"):
            for net in (signal, *grounds):
                assert net is not None and not (kdb.Region(net) & pad_metal).is_empty()

        with subtests.test("every far pad belongs to one of them, the signal clear of the grounds"):
            assert (pad_metal - kdb.Region([signal, *grounds])).is_empty()
            assert signal not in grounds

        short, long = 6e3, 1.2e4
        cs, cl = _trap(short), _trap(long)
        shift = (long - short) / 2

        with subtests.test("the input coupler sits at the electrode's west end"):
            for trap, length in [(cs, short), (cl, long)]:
                assert trap.ports["o2"].center[0] == pytest.approx(-length / 2, abs=100)
            assert cs.ports["o2"].center[0] - cl.ports["o2"].center[0] == pytest.approx(shift)

        with subtests.test("the heater pads follow the west end"):
            wests = [drawn_region(trap, Layers.metal1).bbox().left / DBU for trap in (cs, cl)]
            for west, length in zip(wests, (short, long)):
                assert west == pytest.approx(-length / 2, abs=500)
            assert wests[0] - wests[1] == pytest.approx(shift)

        with subtests.test("the optical extent follows the east end"):
            easts = [drawn_region(trap, Layers.wg).bbox().right / DBU for trap in (cs, cl)]
            for east, length in zip(easts, (short, long)):
                # The crossing's input route detours a fixed distance past the east end.
                assert east == pytest.approx(length / 2 + 530, abs=10)
            assert easts[1] - easts[0] == pytest.approx(shift)

        pad_pitch = 1.35e3
        for am_length in (2e3, 3e3):
            with subtests.test(
                f"the amplitude electrode is flush with the phase electrodes "
                f"at am_length={am_length:g}"
            ):
                metal = drawn_region(_trap(short, am_length=am_length), Layers.metal1)
                am_west = (
                    clip(metal, -1e5, 1e5, 1.5 * pad_pitch - 60, 1.5 * pad_pitch + 60).bbox().left
                )
                pm_west = clip(metal, -1e5, 1e5, pad_pitch / 2 - 60, pad_pitch / 2 + 60).bbox().left
                assert am_west == pm_west

        with subtests.test("the ports the docstring promises"):
            assert_has_ports(cs, "o1", "o2", "bypass")

        with subtests.test("bypass turns south from o1"):
            assert cs.ports["bypass"].orientation % 360 == pytest.approx(270)
            assert cs.ports["o1"].orientation % 360 == pytest.approx(180)

        with subtests.test("bypass lands where a dry run of the chain says it does"):
            end = cs.ports["o1"].extend(50).bend_south()
            assert tuple(cs.ports["bypass"].center) == pytest.approx(tuple(end.center), abs=1e-3)

        with subtests.test("its pathlength is reset, unlike the output it branches from"):
            assert cs.ports["o1"].pathlength > 0
            assert cs.ports["bypass"].pathlength == 0

        with subtests.test("bypass marks a place, so it is not an optical port"):
            assert cs.ports["bypass"].port_type == "placement"

        with subtests.test("an electrode without a span is refused"):
            with pytest.raises(ValueError, match="carries no pathlength"):
                pm_pm_trap(
                    coplanar_spec=partial(
                        _coplanar_without_pathlength, length=6e3, waveguide_width=0.8
                    ),
                    am_length=2e3,
                    coupler_spec=directional_coupler_straight,
                )

        # Whatever the electrode's waveguide_width, the guide drawn at o3 is the coupler's.
        coupler_width = float(directional_coupler().ports["ul"].width)
        for width in (0.8, 2.0):
            with subtests.test(f"at waveguide_width={width} the guide meets the coupler flat"):
                spec = partial(coplanar, waveguide_width=width)
                trap = pm_pm_trap(coplanar_spec=spec)
                mouth = pm_pm(coplanar_spec=spec).ports["o3"].center
                region = drawn_region(trap, Layers.wg).merged()
                drawn = []
                for dx in (-100.5, -60.0, -20.0, -0.5):
                    x = round((mouth[0] + dx) * DBU)
                    cut = region & kdb.Region(kdb.Box(x - 1, -(10**9), x + 1, 10**9))
                    spans = sorted((p.bbox().bottom / DBU, p.bbox().top / DBU) for p in cut.each())
                    near = min(spans, key=lambda t: abs((t[0] + t[1]) / 2 - mouth[1]))
                    drawn.append(near[1] - near[0])
                assert drawn == pytest.approx([coupler_width] * len(drawn), abs=0.02)
