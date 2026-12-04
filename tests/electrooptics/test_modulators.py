"""
Tests for layout.electrooptics.modulators.
"""

import time
from functools import partial

import numpy as np
import pytest
import gdsfactory as gf
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.devices.couplers import directional_coupler, y_junction
from layout.devices.interferometers import mzi
from layout.electrooptics.modulators import am, am_bent, am_cascaded, am_pm_pm, pm_pm, recycler
from layout.electrooptics.rf import coplanar
from tests.helpers import (
    assert_has_ports,
    assert_valid_component,
    clip,
    column,
    drawn_region,
    merged_region,
    mid_gap_offsets,
)


@gf.cell
def _unstamped_electrode(length=5e3):
    """A coplanar electrode re-exported without the span on its rf1 port."""
    c = gf.Component()
    e = coplanar(length=length)
    c.add_ref(e)
    c.add_ports(e.ports, prefix="")
    c.ports["rf1"].info["pathlength"] = 0.0
    return c


def _phantom_layers():
    """Number of anonymous (-1, -1) layers in the global layout."""
    return sum(
        1
        for i in gf.kcl.layout.layer_indexes()
        if (li := gf.kcl.layout.get_info(i)).layer == -1 and li.datatype == -1
    )


def _um2(region):
    """Region area in square microns."""
    return region.area() / 1e6


def _window(fold=0):
    """x-span, in microns, of a recycler's couplers: the second sits at the origin when ``fold < 0``."""
    return (-500, 200) if fold < 0 else (-200, 500)


def _recycler_arms(unbalance_length, side=1, **kwargs):
    """Drawn length of the delay and short arms, in microns.

    The two couplers straddle y=0 and are mirror-symmetric about it, so half
    of each coupler's area falls on each side; the short arm is the rest of the
    couplers' window on the side away from the delay, and the delay arm is all
    else. Both are drawn at the coupler's port width, so area over width is
    the path length, with no arithmetic from the module involved.
    """
    coupler = directional_coupler(bend_angle=12)
    width = coupler.ports["o1"].width
    couplers = _um2(drawn_region(coupler, Layers.wg).merged())

    wg = drawn_region(
        recycler(unbalance_length=side * unbalance_length, **kwargs), Layers.wg
    ).merged()
    away = (-1e5, 0) if side > 0 else (0, 1e5)
    short = (_um2(clip(wg, *_window(kwargs.get("fold", 0)), *away)) - couplers) / width
    delay = (_um2(wg) - 2 * couplers) / width - short
    return delay, short


# Every fold the recycler draws: straight out, or sideways in one and three passes
# capped either way.
# ``side`` is the sign the unbalance_length is passed with.
FOLDS = [
    dict(side=side, fold=fold, cap_side=cap)
    for side in (1, -1)
    for fold in (-3, -1, 0, 1, 3)
    for cap in ((1,) if fold == 0 else (1, -1))
] + [dict(fold=3, lead=200)]


class TestModulators:
    """layout.electrooptics.modulators"""

    def test_am(self, subtests):
        length = 2000
        cp = partial(coplanar, length=length)
        cases = {
            "2x2-2x2": (dict(), ("o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")),
            "1x2-1x2": (dict(coupler_spec=y_junction), ("o1", "o2")),
            "1x2-2x2": (
                dict(coupler_spec=y_junction, coupler_spec2=directional_coupler),
                ("o1", "o2", "o3", "ur", "lr"),
            ),
            "2x2-1x2": (dict(coupler_spec2=y_junction), ("o1", "o2", "o3", "ll", "ul")),
        }
        for name, (kwargs, ports) in cases.items():
            c = am(coplanar_spec=cp, **kwargs)
            optical = {p.name for p in c.ports if p.port_type == "optical"}
            with subtests.test("it publishes the mzi port set", couplers=name):
                assert optical == set(ports)
                assert_has_ports(c, "rf1", "rf2")

            with subtests.test("it runs its arms down the middle of the gaps", couplers=name):
                assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0, 0.0], abs=1e-3)

            with subtests.test("it keeps its guides off the metal between the pads", couplers=name):
                span = kdb.Region(kdb.Box(-length // 2 * 1000, -(10**9), length // 2 * 1000, 10**9))
                guides = merged_region(c, Layers.wg) + merged_region(c, Layers.ring)
                assert (guides & merged_region(c, Layers.metal1) & span).is_empty()

            with subtests.test("each optical port leaves outward", couplers=name):
                for p in c.ports:
                    if p.port_type == "optical":
                        assert np.cos(np.deg2rad(p.orientation)) * p.center[0] > 0, p.name

    def test_am_cascaded(self, subtests):
        cp = partial(coplanar, length=6000)
        c = am_cascaded(coplanar_spec=cp, unbalance_length=(1e3, -2e3))
        with subtests.test("each stage's arms differ by its unbalance, signed by the arm"):
            (u1, l1), (u2, l2) = c.info["arm_lengths"]
            assert u1 - l1 == pytest.approx(1e3, abs=1e-3)
            assert u2 - l2 == pytest.approx(-2e3, abs=1e-3)

        with subtests.test("the trombones leave the electrode on their own arm's side"):
            box = c.dbbox()
            assert box.top > 500 and box.bottom < -1000

        with subtests.test("it runs its arms down the middle of the gaps in every stage"):
            for x in (-1500.0, 1500.0):
                assert mid_gap_offsets(c, x) == pytest.approx([0.0, 0.0], abs=1e-3)

        with subtests.test("it publishes the mzi port set"):
            assert_has_ports(c, "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr", "rf1", "rf2")
            ys = am_cascaded(
                coplanar_spec=cp, coupler_spec=[y_junction, directional_coupler, y_junction]
            )
            assert {p.name for p in ys.ports if p.port_type == "optical"} == {"o1", "o2"}

        with subtests.test("an unbalanced 2x2 drops in at any position"):
            tuned = partial(mzi, coupler_spec=directional_coupler, unbalance_length=20)
            assert_valid_component(
                am_cascaded(coplanar_spec=cp, coupler_spec=[tuned, directional_coupler, tuned])
            )

        with subtests.test("a coupler count off the stage count raises"):
            with pytest.raises(ValueError, match="couplers"):
                am_cascaded(coplanar_spec=cp, coupler_spec=[directional_coupler] * 2)

        with subtests.test("a 1x2 between stages raises"):
            with pytest.raises(ValueError, match="2x2"):
                am_cascaded(
                    coplanar_spec=cp,
                    coupler_spec=[directional_coupler, y_junction, directional_coupler],
                )

        with subtests.test("an unbalance inside the trombone's bends raises"):
            with pytest.raises(ValueError, match="trombone"):
                am_cascaded(coplanar_spec=cp, unbalance_length=100)

    def test_am_bent(self, subtests):
        with subtests.test("building it registers no anonymous layer"):
            # An integer layer= anywhere in the build would register a (-1, -1) layer.
            before = _phantom_layers()
            am_bent(coupler_spec2=recycler)
            assert _phantom_layers() == before

        with subtests.test("has rf ports"):
            assert_has_ports(am_bent(), "rf1", "rf2")

        with subtests.test("has optical ports"):
            assert_has_ports(am_bent(), "o1", "o2", "o3", "o4")

        with subtests.test("recycler as second coupler still builds"):
            assert_valid_component(am_bent(coupler_spec2=recycler))

        length = 2000
        c = am_bent(coplanar_spec=partial(coplanar, length=length))
        with subtests.test("it runs its arms down the middle of the gaps"):
            assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0, 0.0], abs=1e-3)

        with subtests.test("it keeps its guides off the metal between the pads"):
            span = kdb.Region(kdb.Box(-length // 2 * 1000, -(10**9), length // 2 * 1000, 10**9))
            optical = merged_region(c, Layers.wg) + merged_region(c, Layers.ring)
            assert (optical & merged_region(c, Layers.metal1) & span).is_empty()

    def test_am_pm_pm(self, subtests):
        with subtests.test("the recycler sits within 1.5 mm of the electrode's west end"):
            c = am_pm_pm()
            west = float(c.ports["rf2"].center[0])
            xs = [float(ref.dcenter[0]) for ref in c.insts if ref.cell.name.startswith("recycler")]
            assert len(xs) == 1 and west < xs[0] < west + 1500, xs

        with subtests.test("through path, loop free ends and drive ports"):
            assert_has_ports(
                am_pm_pm(), "o1", "o2", "o3", "o4", "o5", "o6", "rf1", "rf2", "rf3", "rf4"
            )

        with subtests.test("without the loop, only the through path and drives"):
            assert_has_ports(
                am_pm_pm(coupler_spec2=None), "o1", "o2", "o3", "rf1", "rf2", "rf3", "rf4"
            )

        with subtests.test("AM section adds instances"):
            assert len(am_pm_pm(am_length=500).insts) > len(am_pm_pm(am_length=0).insts)

        with subtests.test("o2 and o3 mark the electrode; the guide ends are optical"):
            types = {p.name: p.port_type for p in am_pm_pm().ports if p.name[0] == "o"}
            assert types == {
                "o1": "optical",
                "o2": "placement",
                "o3": "placement",
                "o4": "optical",
                "o5": "optical",
                "o6": "optical",
            }

        with subtests.test(
            "coupler_spec2 is the recycler, drawn at the device's distance and arm width"
        ):
            spec = partial(recycler, unbalance_length=3.5e3, fold=1)
            recs = [
                i.cell
                for i in am_pm_pm(coupler_spec2=spec).insts
                if i.cell.name.startswith("recycler")
            ]
            assert len(recs) == 1
            assert recs[0].info["unbalance_length"] == pytest.approx(3.5e3)
            assert recs[0].name == spec(distance=280, unbalance_width=2.0).name

        with subtests.test("without coupler_spec2 or an AM section, no recycler"):
            for kw in ({"coupler_spec2": None}, {"am_length": 0}):
                assert not any(i.cell.name.startswith("recycler") for i in am_pm_pm(**kw).insts)

        with subtests.test("both electrodes reference one cell"):
            names = {i.cell.name for i in am_pm_pm().insts if i.cell.name.startswith("coplanar_")}
            assert len(names) == 1, names

        with subtests.test("an electrode that publishes no span raises"):
            with pytest.raises(ValueError, match="pathlength"):
                am_pm_pm(coplanar_spec=_unstamped_electrode)

        with subtests.test("it runs its four arms down the middle of the gaps"):
            c = am_pm_pm(coplanar_spec=partial(coplanar, length=6000))
            assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0] * 4, abs=1e-3)

        with subtests.test("the waveguide layer merges into the YFAv9 five pieces"):
            assert merged_region(am_pm_pm(), Layers.wg).count() == 5

    def test_recycler(self, subtests):
        with subtests.test("has four corner ports and their o-numbers"):
            assert_has_ports(recycler(), "ul", "ll", "ur", "lr", "o1", "o2", "o3", "o4")

        with subtests.test("an unbalance length too short to fold the delay arm raises"):
            with pytest.raises(ValueError, match="too short"):
                recycler(unbalance_length=1.5e3)

        with subtests.test("corner ports inherit the coupler arm pathlength"):
            arm = directional_coupler(bend_angle=12).ports["ur"].pathlength
            c = recycler()
            for name in ("ul", "ll", "ur", "lr"):
                assert c.ports[name].pathlength == pytest.approx(arm)

        with subtests.test("larger unbalance length taller bbox"):
            assert (
                recycler(unbalance_length=3.5e3).dbbox().height()
                > recycler(unbalance_length=2.0e3).dbbox().height()
            )

        with subtests.test("distance spaces the couplers"):
            a, b = (
                recycler(distance=d).ports["o3"].center[0]
                - recycler(distance=d).ports["o1"].center[0]
                for d in (280, 300)
            )
            assert b - a == pytest.approx(20)

        with subtests.test("unbalance_width sets the delay fold, not the coupler ports"):
            c = recycler(unbalance_width=2)
            assert c.ports["o1"].width == recycler().ports["o1"].width
            assert c.dbbox().width() >= recycler().dbbox().width()

        with subtests.test("fold=1/-1 folds the delay east/west"):
            west, out, east = (recycler(fold=f).dbbox() for f in (-1, 0, 1))
            assert east.right > out.right + 500 and east.top < out.top
            assert west.left < out.left - 500 and west.top < out.top

        with subtests.test("a negative unbalance_length mirrors the loop below the couplers"):
            for fold in (-1, 0, 1):
                up, down = (
                    merged_region(recycler(unbalance_length=u, fold=fold), Layers.wg)
                    for u in (2.8e3, -2.8e3)
                )
                # Euler arcs snap to the grid a nanometer apart under mirroring.
                assert (up.transformed(kdb.Trans.M0) ^ down).sized(-5).is_empty()

        with subtests.test("lead lengthens the first pass, pulling the later ones back"):
            # The first pass grows by lead while each of the fold passes gives up lead / fold.
            short, long_ = (
                recycler(unbalance_length=8e3, fold=3, lead=l).dbbox() for l in (0, 200)
            )
            assert long_.right - short.right == pytest.approx(200 * (1 - 1 / 3), abs=1)
            assert recycler(unbalance_length=8e3, fold=3, lead=200).info[
                "unbalance_length"
            ] == pytest.approx(8e3)

        with subtests.test("a westward fold puts the second coupler at the origin"):
            a, b = recycler(fold=1), recycler(fold=-1)
            for name in ("o1", "o2", "o3", "o4"):
                assert b.ports[name].center[0] == pytest.approx(a.ports[name].center[0] - 300)

        with subtests.test("an unknown fold or cap_side raises"):
            for kw in ({"fold": 1.5}, {"cap_side": 0}):
                with pytest.raises(ValueError, match="fold"):
                    recycler(**kw)

        with subtests.test("fold stacks the sideways delay into shorter passes"):
            one, three = (recycler(unbalance_length=8e3, fold=f).dbbox() for f in (1, 3))
            assert three.width() < one.width() / 2 and three.height() > 2 * one.height()

        with subtests.test("a fold needs room for its turns"):
            with pytest.raises(ValueError, match="too short"):
                recycler(unbalance_length=1e3, fold=3)

        with subtests.test("kwargs reach the router"):
            narrow, wide = (
                _um2(drawn_region(recycler(fold=1, **kw), Layers.wg))
                for kw in ({}, {"routing_width": 2})
            )
            assert wide > narrow

        arms = {r: _recycler_arms(r) for r in (2.0e3, 2.8e3, 3.6e3)}
        with subtests.test("the delay arm grows one for one with unbalance_length"):
            for r, (delay, _) in arms.items():
                assert delay - arms[2.0e3][0] == pytest.approx(r - 2.0e3, abs=0.05)

        with subtests.test("the short arm does not move"):
            shorts = [short for _, short in arms.values()]
            for short in shorts:
                assert short == pytest.approx(shorts[0], abs=0.05)

        with subtests.test("the loop is unbalanced in the delay arm's favor"):
            for delay, short in arms.values():
                assert delay > short

    def test_recycler_pathlength(self, subtests):
        for kw in FOLDS:
            with subtests.test(**kw):
                for r in (6e3, 8e3):
                    delay, short = _recycler_arms(r, **kw)
                    assert delay - short == pytest.approx(r, abs=0.2)
                    side = kw.get("side", 1)
                    rec = recycler(
                        unbalance_length=side * r, **{k: v for k, v in kw.items() if k != "side"}
                    )
                    assert rec.info["unbalance_length"] == pytest.approx(side * r)

    def test_recycler_performance(self, subtests):
        with subtests.test(
            "the loop's waveguides keep their 20 um pitch clear outside the couplers"
        ):
            for kw in FOLDS:
                side, kw = kw.get("side", 1), {k: v for k, v in kw.items() if k != "side"}
                wg = merged_region(recycler(unbalance_length=side * 8e3, **kw), Layers.wg)
                # Outside the couplers' window, where the short arm and couplers sit.
                x0, x1 = _window(kw.get("fold", 0))
                loop = wg - kdb.Region(kdb.Box(*(int(v * 1000) for v in (x0, -30, x1, 30))))
                # Edges of the 20 um pair sit 19.2 um apart; smoothing the arcs moves them up to 0.5 um.
                assert loop.smoothed(500).space_check(18000).is_empty(), kw

        with subtests.test("each fold builds in well under a second"):
            for i, kw in enumerate(FOLDS):
                side, kw = kw.get("side", 1), {k: v for k, v in kw.items() if k != "side"}
                start = time.perf_counter()
                recycler(unbalance_length=side * (8e3 + 0.01 * i + 0.001), **kw)
                assert time.perf_counter() - start < 0.5, kw

    def test_pm_pm(self, subtests):
        with subtests.test("has o1/o3 ports"):
            assert_has_ports(pm_pm(), "o1", "o3")

        with subtests.test("o3 is the input end, so it stays optical"):
            assert {p.port_type for p in pm_pm().ports if p.name in ("o1", "o3")} == {"optical"}

        with subtests.test("the crossing follows the coplanar_spec's own length"):
            for length in (6e3, 3e4):
                c = pm_pm(coplanar_spec=partial(coplanar, length=length))
                xs = [float(i.dcenter[0]) for i in c.insts if "crossing" in i.cell.name]
                assert xs and max(xs) == pytest.approx(length / 2, abs=400)

        with subtests.test("it runs its four arms down the middle of the gaps"):
            c = pm_pm(coplanar_spec=partial(coplanar, length=6000))
            assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0] * 4, abs=1e-3)

        with subtests.test("o3 publishes the width of the guide drawn at it"):
            for width in (0.8, 2.0):
                c = pm_pm(coplanar_spec=partial(coplanar, length=6000, waveguide_width=width))
                port = c.ports["o3"]
                # o3 faces west onto its guide, so cut just east of the face.
                spans = column(
                    merged_region(c, Layers.wg) + merged_region(c, Layers.ring),
                    port.center[0] + 0.05,
                )
                near = min(spans, key=lambda s: abs(sum(s) / 2 - port.center[1]))
                assert port.width == pytest.approx(near[1] - near[0], abs=2e-3), width
