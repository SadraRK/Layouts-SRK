"""
Tests for layout.coupling.tapered.
"""

from functools import partial

import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.coupling.tapered import (
    tapered_fiber_3d,
    tapered_fiber_780,
    tapered_fiber_1550,
    tapered_fiber_coupler,
    tapered_fiber_device,
    tapered_fiber_inout,
    tapered_fiber_linear,
    tapered_fiber_test,
)
from layout.devices.couplers import directional_coupler
from tests.helpers import assert_has_ports, assert_valid_component

DBU = 0.001
BIG = 10**9
DRAWN_LAYERS = (Layers.wg, Layers.wg_doubleetch, Layers.via, Layers.fiber)


def _region(c, lay):
    """Merged drawn geometry of *c* on *lay*, in database units."""
    r = kdb.Region(c.kdb_cell.begin_shapes_rec(c.kcl.layout.layer(*tuple(lay))))
    r.merge()
    return r


def _width_at(r, x, eps=1e-3):
    """Drawn y-extent of *r* in a thin vertical cut at *x* (microns)."""
    cut = r & kdb.Region(kdb.Box(round((x - eps) / DBU), -BIG, round((x + eps) / DBU), BIG))
    if cut.is_empty():
        return 0.0
    return (cut.bbox().top - cut.bbox().bottom) * DBU


def _covers(r, x, y):
    """Whether *r* has geometry at the point ``(x, y)`` (microns)."""
    ix, iy = round(x / DBU), round(y / DBU)
    return not (r & kdb.Region(kdb.Box(ix - 1, iy - 1, ix + 1, iy + 1))).is_empty()


def _narrows_at(r, x0, x1, width):
    """Bisect for the first x in ``(x0, x1)`` where *r* is drawn narrower than *width*."""
    for _ in range(30):
        mid = (x0 + x1) / 2
        x1, x0 = (mid, x0) if _width_at(r, mid) < width - 1e-3 else (x1, mid)
    return (x0 + x1) / 2


def _bbox(r):
    """Merged bounding box in microns."""
    return r.bbox().to_dtype(DBU)


def _area(r):
    """Merged area in square microns."""
    return r.area() * DBU * DBU


def _pieces(r):
    """Merged polygons of *r*, each one connected piece."""
    return list(r.each())


def _round_windows(r):
    """Bounding boxes of the circular openings in *r*, ordered west to east."""
    found = []
    for p in _pieces(r):
        bb = p.bbox().to_dtype(DBU)
        fill = _area(kdb.Region(p)) / (bb.width() * bb.height())
        if bb.width() > 1 and abs(bb.width() - bb.height()) < 0.05 and abs(fill - np.pi / 4) < 0.01:
            found.append(bb)
    return sorted(found, key=lambda bb: bb.center().x)


def _fiber_3d(length):
    """A `tapered_fiber_3d` factory whose linear taper is *length* long."""
    return partial(tapered_fiber_3d, taper_spec=partial(tapered_fiber_linear, length=length))


class TestTaperedFiberLinear:
    """layout.coupling.tapered.tapered_fiber_linear"""

    def test_taper_profile(self, subtests):
        length, width1, width2 = 50, 0.5, 0.2
        c = tapered_fiber_linear(length=length, width1=width1, width2=width2)
        r = _region(c, Layers.wg)

        with subtests.test("returns a component with geometry and both ports"):
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2")

        with subtests.test("the whole length is taper when taper_length is unset"):
            assert _bbox(r).right - _bbox(r).left == pytest.approx(length, abs=0.01)

        with subtests.test("width falls monotonically from width1 to width2"):
            widths = [_width_at(r, x) for x in np.linspace(0.01, length - 0.01, 11)]
            assert all(b < a for a, b in zip(widths, widths[1:])), widths
            assert widths[0] == pytest.approx(width1, abs=0.01)
            assert widths[-1] == pytest.approx(width2, abs=0.01)

        with subtests.test("port widths are the widths drawn where they sit"):
            assert c.ports["o1"].width == pytest.approx(_width_at(r, 0.01), abs=0.01)
            assert c.ports["o2"].width == pytest.approx(_width_at(r, length - 0.01), abs=0.01)

        with subtests.test("o1 is the wide back end at the origin, o2 the tip"):
            assert c.ports["o1"].center == (0.0, 0.0)
            assert c.ports["o2"].center[0] == pytest.approx(length)
            assert c.ports["o1"].width > c.ports["o2"].width

        with subtests.test("nothing is drawn off the waveguide layer"):
            assert list(c.layers) == [tuple(Layers.wg)]

    def test_taper_shorter_than_length(self, subtests):
        length, taper_length, width1 = 50, 20, 0.5
        c = tapered_fiber_linear(length=length, taper_length=taper_length, width1=width1)
        r = _region(c, Layers.wg)
        junction = length - taper_length

        with subtests.test("the balance is a straight at width1 behind the taper"):
            for x in np.linspace(0.01, junction - 0.01, 5):
                assert _width_at(r, x) == pytest.approx(width1, abs=0.01)

        with subtests.test("the taper starts exactly length - taper_length in"):
            assert _narrows_at(r, 0, length, width1) == pytest.approx(junction, abs=0.1)

        with subtests.test("total extent is still length, ports still at its ends"):
            assert _bbox(r).left == pytest.approx(0, abs=0.01)
            assert _bbox(r).right == pytest.approx(length, abs=0.01)
            assert c.ports["o1"].center == (0.0, 0.0)
            assert c.ports["o2"].center[0] == pytest.approx(length)

        with subtests.test("the padding straight is one piece with the taper"):
            assert len(_pieces(r)) == 1

        with subtests.test("a longer taper eats into the straight, not into length"):
            long_taper = _region(
                tapered_fiber_linear(length=length, taper_length=40, width1=width1), Layers.wg
            )
            assert _bbox(long_taper).right - _bbox(long_taper).left == pytest.approx(
                length, abs=0.01
            )
            assert _width_at(long_taper, junction + 0.05) < _width_at(r, junction + 0.05)


class TestTaperedFiber3d:
    """layout.coupling.tapered.tapered_fiber_3d"""

    def test_release_strip(self, subtests):
        c = tapered_fiber_3d()
        wg, de = _region(c, Layers.wg), _region(c, Layers.wg_doubleetch)

        with subtests.test("the double etch covers every bit of the guide"):
            assert (wg - de).is_empty()

        with subtests.test("the strip overhangs the taper tip"):
            assert _bbox(de).right > _bbox(wg).right
            assert _bbox(de).left <= _bbox(wg).left

        with subtests.test("the strip is a single constant-width rectangle"):
            assert len(_pieces(de)) == 1
            widths = [
                _width_at(de, x)
                for x in np.linspace(_bbox(de).left + 0.01, _bbox(de).right - 0.01, 7)
            ]
            assert widths == pytest.approx([widths[0]] * len(widths), abs=0.01)
            assert widths[0] > _width_at(wg, 0.01)

        with subtests.test("o1 is pulled back off the taper, with guide drawn to it"):
            taper = tapered_fiber_linear()
            back = c.ports["o1"].center[0]
            assert back < taper.ports["o1"].center[0]
            assert _width_at(wg, back + 0.01) == pytest.approx(taper.ports["o1"].width, abs=0.01)
            assert len(_pieces(wg)) == 1

        with subtests.test("the taper is registered with its back at the origin"):
            for length in (20, 60):
                cc = _fiber_3d(length)()
                assert cc.ports["o2"].center[0] == pytest.approx(length)
                assert _bbox(_region(cc, Layers.wg)).right == pytest.approx(length, abs=0.01)

        with subtests.test("the extension behind o1 is the same for any taper"):
            backs = [_fiber_3d(length)().ports["o1"].center[0] for length in (20, 60)]
            assert backs[0] == pytest.approx(backs[1])

        with subtests.test("the overhang past the tip is the same for any taper"):
            over = [
                _bbox(_region(_fiber_3d(length)(), Layers.wg_doubleetch)).right - length
                for length in (20, 60)
            ]
            assert over[0] == pytest.approx(over[1], abs=0.01)
            assert over[0] > 0

        with subtests.test("only the guide and double-etch layers are drawn"):
            assert set(c.layers) == {tuple(Layers.wg), tuple(Layers.wg_doubleetch)}


class TestTaperedFiberCoupler:
    """layout.coupling.tapered.tapered_fiber_coupler"""

    def test_output_bend(self, subtests):
        child = tapered_fiber_3d()
        start = np.asarray(child.ports["o2"].center, float)

        with subtests.test("o2 is the taper tip bent 30 deg and run out 20 um"):
            for bend_side, bend_radius in [(1, 40), (-1, 40), (1, -40), (1, 80)]:
                c = tapered_fiber_coupler(bend_side=bend_side, bend_radius=bend_radius)
                # Analytic arc: 30 deg of radius |bend_radius| off an east-facing port.
                turn = np.radians(-bend_side * np.sign(bend_radius) * 30)
                radius = abs(bend_radius)
                arc = np.array(
                    [radius * np.sin(abs(turn)), np.sign(turn) * radius * (1 - np.cos(turn))]
                )
                expected = start + arc + 20 * np.array([np.cos(turn), np.sin(turn)])
                np.testing.assert_allclose(c.ports["o2"].center, expected, atol=0.01)
                assert c.ports["o2"].orientation % 360 == pytest.approx(np.degrees(turn) % 360)

        with subtests.test("bend_side and the sign of bend_radius each mirror the output"):
            base = tapered_fiber_coupler()
            for flipped in (
                tapered_fiber_coupler(bend_side=-1),
                tapered_fiber_coupler(bend_radius=-40),
            ):
                assert flipped.ports["o2"].center[0] == pytest.approx(base.ports["o2"].center[0])
                assert flipped.ports["o2"].center[1] == pytest.approx(-base.ports["o2"].center[1])
                assert (flipped.ports["o2"].orientation + base.ports["o2"].orientation) % 360 == (
                    pytest.approx(0)
                )

        with subtests.test("a larger radius throws the output further off axis"):
            offsets = [
                abs(tapered_fiber_coupler(bend_radius=r).ports["o2"].center[1])
                for r in (20, 40, 80)
            ]
            assert offsets[0] < offsets[1] < offsets[2]

        with subtests.test("both ports sit on drawn guide at their reported width"):
            c = tapered_fiber_coupler()
            wg = _region(c, Layers.wg)
            for name in ("o1", "o2"):
                port = c.ports[name]
                heading = np.radians(port.orientation)
                # A step back along the port's own heading must still be on the guide.
                inward = np.asarray(port.center) - 0.05 * np.array(
                    [np.cos(heading), np.sin(heading)]
                )
                assert _covers(wg, *inward), name
            assert _width_at(wg, c.ports["o1"].center[0] + 0.05) == pytest.approx(
                c.ports["o1"].width, abs=0.02
            )

    def test_fiber_footprint(self, subtests):
        angle, fiber_length = 1.5, 5e3
        c = tapered_fiber_coupler(tapered_fiber_angle=angle, tapered_fiber_length=fiber_length)
        fiber = _region(c, Layers.fiber)

        with subtests.test("the footprint is a single wedge with its tip at the origin"):
            assert len(_pieces(fiber)) == 1
            assert _bbox(fiber).left == pytest.approx(0, abs=0.01)

        with subtests.test("the wedge is straight-sided: width grows linearly from the tip"):
            for x in (500, 1000, 2000):
                assert _width_at(fiber, x) / _width_at(fiber, 100) == pytest.approx(
                    x / 100, rel=1e-3
                )

        with subtests.test("the wedge is symmetric about the waveguide axis"):
            assert (fiber ^ fiber.transformed(kdb.Trans(kdb.Trans.M0))).is_empty()

        with subtests.test("the drawn opening angle is tapered_fiber_angle"):
            for a in (1.5, 5.0):
                r = _region(tapered_fiber_coupler(tapered_fiber_angle=a), Layers.fiber)
                drawn = 2 * np.degrees(np.arctan(_width_at(r, 1000) / 2 / 1000))
                assert drawn == pytest.approx(a, rel=0.02)

        with subtests.test("the fiber reaches its full 250 um at tapered_fiber_length"):
            assert _width_at(fiber, fiber_length - 1) < 250
            assert _width_at(fiber, fiber_length + 1) == pytest.approx(250, abs=0.01)

        with subtests.test("tapered_fiber_length moves where the wedge ends"):
            far = _region(tapered_fiber_coupler(tapered_fiber_length=8e3), Layers.fiber)
            assert _width_at(far, fiber_length + 1) < 250
            assert _width_at(far, 8e3 + 1) == pytest.approx(250, abs=0.01)

    def test_alignment_ticks(self, subtests):
        c = tapered_fiber_coupler()
        wg, fiber = _region(c, Layers.wg), _region(c, Layers.fiber)
        tip = _bbox(fiber).left
        ticks = [p for p in _pieces(wg) if abs(p.bbox().to_dtype(DBU).center().x - tip) < 1]

        with subtests.test("exactly two ticks, one above and one below the axis"):
            assert len(ticks) == 2
            ys = sorted(p.bbox().to_dtype(DBU).center().y for p in ticks)
            assert ys[0] == pytest.approx(-ys[1])
            assert ys[0] < 0 < ys[1]

        with subtests.test("the ticks straddle the drawn fiber tip"):
            for p in ticks:
                bb = p.bbox().to_dtype(DBU)
                assert bb.left < tip < bb.right

    def test_glue_spots(self, subtests):
        c = tapered_fiber_coupler()
        de, via = _region(c, Layers.wg_doubleetch), _region(c, Layers.via)
        spots = _round_windows(de)

        with subtests.test("two round windows on the axis, 500 um apart"):
            assert len(spots) == 2
            for bb in spots:
                assert bb.center().y == pytest.approx(0, abs=0.01)
            assert spots[1].center().x - spots[0].center().x == pytest.approx(500, abs=0.01)
            assert spots[0].width() == pytest.approx(spots[1].width(), abs=0.01)

        with subtests.test("the oxide layer opens the same windows"):
            for p in _pieces(de):
                if p.bbox().to_dtype(DBU) in spots:
                    assert (kdb.Region(p) - via).is_empty()

        with subtests.test("the spots sit a fixed distance past the taper tip"):
            offsets = []
            for spec in (
                _fiber_3d(20),
                _fiber_3d(60),
                tapered_fiber_780.keywords["taper_spec"],
                tapered_fiber_1550.keywords["taper_spec"],
            ):
                windows = _round_windows(
                    _region(tapered_fiber_coupler(taper_spec=spec), Layers.wg_doubleetch)
                )
                tip = spec().ports["o2"].center[0]
                offsets.append([bb.center().x - tip for bb in windows])
            assert len(offsets[0]) == 2
            for other in offsets[1:]:
                assert other == pytest.approx(offsets[0], abs=0.01)

    def test_oxide_window(self, subtests):
        angle = 1.5
        c = tapered_fiber_coupler(tapered_fiber_angle=angle)
        via, fiber = _region(c, Layers.via), _region(c, Layers.fiber)

        with subtests.test("the window opens wider than the fiber it has to clear"):
            for x in (10, 100, 200, 350):
                assert _width_at(via, x) > _width_at(fiber, x), x

        with subtests.test("the window widens monotonically away from the taper"):
            widths = [_width_at(via, x) for x in (10, 50, 100, 200, 350)]
            assert all(b > a for a, b in zip(widths, widths[1:])), widths

        with subtests.test("the window is centered on the taper axis"):
            for x in (100, 350, 1000):
                cut = via & kdb.Region(kdb.Box(round(x / DBU), -BIG, round(x / DBU) + 1, BIG))
                assert cut.bbox().top == pytest.approx(-cut.bbox().bottom, abs=2), x

        with subtests.test("the window starts suspension_window_offset behind the fiber tip"):
            assert _bbox(via).left == pytest.approx(0)
            shifted = tapered_fiber_coupler(tapered_fiber_angle=angle, suspension_window_offset=40)
            assert _bbox(_region(shifted, Layers.via)).left == pytest.approx(-40)

        with subtests.test("a wider fiber angle opens a wider window"):
            wide = _region(tapered_fiber_coupler(tapered_fiber_angle=3.0), Layers.via)
            assert _width_at(wide, 350) > _width_at(via, 350)

    def test_layer_use(self, subtests):
        c = tapered_fiber_coupler()
        drawn = {lay for lay in c.layers if not _region(c, lay).is_empty()}

        with subtests.test("polygons land only on guide, double etch, oxide and fiber"):
            assert drawn == {tuple(lay) for lay in DRAWN_LAYERS}

    def test_second_build_leaves_the_first_alone(self, subtests):
        """A shared child cell must survive later components that use it."""
        # A taper length no other test builds, so this coupler owns its child cells.
        spec = _fiber_3d(37)
        first = tapered_fiber_coupler(taper_spec=spec, label="shared-a")
        before = {lay.name: _area(_region(first, lay)) for lay in DRAWN_LAYERS}

        with subtests.test("every layer starts out carrying geometry"):
            assert all(v > 0 for v in before.values()), before

        with subtests.test("building a sibling coupler"):
            tapered_fiber_coupler(taper_spec=spec, label="shared-b", bend_side=-1)
            after = {lay.name: _area(_region(first, lay)) for lay in DRAWN_LAYERS}
            assert after == pytest.approx(before)

        with subtests.test("building an assembly that flattens the coupler"):
            tapered_fiber_test(tapered_fiber_spec=partial(tapered_fiber_coupler, taper_spec=spec))
            after = {lay.name: _area(_region(first, lay)) for lay in DRAWN_LAYERS}
            assert after == pytest.approx(before)


class TestTaperedFiberAssemblies:
    """layout.coupling.tapered composites"""

    def test_tapered_fiber_test(self, subtests):
        spacing = 300
        c = tapered_fiber_test(tapered_fiber_spec=tapered_fiber_1550, spacing_y=spacing)
        wg = _region(c, Layers.wg)

        with subtests.test("it defaults to the 1550 nm coupler"):
            bare = tapered_fiber_test(spacing_y=spacing)
            for lay in DRAWN_LAYERS:
                assert (_region(bare, lay) ^ _region(c, lay)).is_empty(), lay.name

        with subtests.test("one guide runs from the lower coupler to the upper one"):
            spanning = [
                p
                for p in _pieces(wg)
                if p.bbox().to_dtype(DBU).bottom < -spacing / 2
                and p.bbox().to_dtype(DBU).top > spacing / 2
            ]
            assert len(spanning) == 1

        with subtests.test("spacing_y is the coupler-to-coupler separation"):
            heights = []
            for sp in (spacing, spacing + 400):
                bb = _bbox(
                    _region(
                        tapered_fiber_test(tapered_fiber_spec=tapered_fiber_1550, spacing_y=sp),
                        Layers.wg,
                    )
                )
                heights.append(bb.top - bb.bottom)
            assert heights[1] - heights[0] == pytest.approx(400, abs=0.01)

        with subtests.test("the two fiber footprints are mirrored about the axis"):
            fiber = _region(c, Layers.fiber)
            assert (fiber ^ fiber.transformed(kdb.Trans(kdb.Trans.M0))).is_empty()

        with subtests.test("the couplers splay by tapered_fiber_angle"):
            straight = _bbox(
                _region(
                    tapered_fiber_test(
                        tapered_fiber_spec=tapered_fiber_1550, tapered_fiber_angle=0
                    ),
                    Layers.wg,
                )
            )
            splayed = _bbox(
                _region(
                    tapered_fiber_test(
                        tapered_fiber_spec=tapered_fiber_1550, tapered_fiber_angle=20
                    ),
                    Layers.wg,
                )
            )
            assert splayed.top - splayed.bottom > straight.top - straight.bottom

    def test_tapered_fiber_inout(self, subtests):
        chip_length = 5e3
        c = tapered_fiber_inout(tapered_fiber_spec=tapered_fiber_1550, chip_length=chip_length)

        with subtests.test("it defaults to the 1550 nm coupler"):
            bare = tapered_fiber_inout(chip_length=chip_length)
            for lay in DRAWN_LAYERS:
                assert (_region(bare, lay) ^ _region(c, lay)).is_empty(), lay.name

        with subtests.test("the two halves are exact 180 deg rotations of each other"):
            for lay in DRAWN_LAYERS:
                r = _region(c, lay)
                assert not r.is_empty(), lay.name
                turned = r.transformed(kdb.Trans(2, False, 0, 0))
                assert _area(r ^ turned) < 5e-4 * _area(r), lay.name

        with subtests.test("one guide runs facet to facet through both couplers"):
            wg = _region(c, Layers.wg)
            edges = _bbox(wg)
            spanning = [
                p
                for p in _pieces(wg)
                if p.bbox().to_dtype(DBU).left == pytest.approx(edges.left, abs=0.01)
                and p.bbox().to_dtype(DBU).right == pytest.approx(edges.right, abs=0.01)
            ]
            assert len(spanning) == 1

        with subtests.test("each edge coupler straddles +-chip_length/2, its facet 500 um out"):
            for length in (chip_length, chip_length + 3e3):
                bb = _bbox(
                    _region(
                        tapered_fiber_inout(
                            tapered_fiber_spec=tapered_fiber_1550, chip_length=length
                        ),
                        Layers.wg,
                    )
                )
                assert (bb.left, bb.right) == pytest.approx(
                    (-length / 2 - 500, length / 2 + 500), abs=1e-3
                )

    def test_tapered_fiber_device_wiring(self, subtests):
        chip_length = 21e3

        with subtests.test("with one fiber the guide runs facet to facet"):
            wg = _region(tapered_fiber_device(chip_length=chip_length), Layers.wg)
            edges = _bbox(wg)
            spanning = [
                p
                for p in _pieces(wg)
                if p.bbox().to_dtype(DBU).left == pytest.approx(edges.left, abs=0.01)
                and p.bbox().to_dtype(DBU).right == pytest.approx(edges.right, abs=0.01)
            ]
            assert len(spanning) == 1

        with subtests.test("each edge coupler straddles +-chip_length/2, its facet 500 um out"):
            for length in (chip_length, chip_length + 4e3):
                for spec1 in (None, tapered_fiber_1550):
                    bb = _bbox(
                        _region(
                            tapered_fiber_device(chip_length=length, tapered_fiber_spec1=spec1),
                            Layers.wg,
                        )
                    )
                    assert (bb.left, bb.right) == pytest.approx(
                        (-length / 2 - 500, length / 2 + 500), abs=1e-3
                    ), spec1

        def plain_and_spliced(taper_same_side):
            """The two-fiber composite, without and with a directional coupler spliced in."""
            return (
                tapered_fiber_device(
                    chip_length=chip_length,
                    tapered_fiber_spec1=tapered_fiber_1550,
                    taper_same_side=taper_same_side,
                    device_spec=device_spec,
                )
                for device_spec in (None, directional_coupler)
            )

        with subtests.test("a device's spare ports get a facet each, one per side"):

            def facet_count(c, x):
                """Separate guides crossing the cleave line at *x*.

                Counted as disjoint slivers of the cleave line itself, not as whole
                polygons that reach it: two guides joined anywhere else in the device
                are one polygon but still two crossings.
                """
                strip = kdb.Region(kdb.Box(round(x / DBU) - 1, -BIG, round(x / DBU) + 1, BIG))
                return (_region(c, Layers.wg) & strip).merged().count()

            for taper_same_side in (False, True):
                plain, with_device = plain_and_spliced(taper_same_side)
                for x in (-chip_length / 2, chip_length / 2):
                    assert facet_count(with_device, x) == facet_count(plain, x) + 1, (
                        taper_same_side,
                        x,
                    )
                # Those facets are the plain ones: nothing is pushed further off the chip.
                edges = _bbox(_region(with_device, Layers.wg))
                bare = _bbox(_region(tapered_fiber_device(chip_length=chip_length), Layers.wg))
                assert edges.left == pytest.approx(bare.left)
                assert edges.right == pytest.approx(bare.right)

        with subtests.test("ports picks the spliced ports, the rest go to facets"):
            plain, default = plain_and_spliced(False)
            named = {
                names: tapered_fiber_device(
                    chip_length=chip_length,
                    tapered_fiber_spec1=tapered_fiber_1550,
                    device_spec=directional_coupler,
                    ports=names,
                )
                for names in (("o2", "o4"), ("o2", "o3"))
            }
            wg = _region(default, Layers.wg)
            assert (wg ^ _region(named["o2", "o4"], Layers.wg)).is_empty()
            assert not (wg ^ _region(named["o2", "o3"], Layers.wg)).is_empty()
            for x in (-chip_length / 2, chip_length / 2):
                assert facet_count(named["o2", "o3"], x) == facet_count(plain, x) + 1, x

            _, same_side = plain_and_spliced(True)
            explicit = tapered_fiber_device(
                chip_length=chip_length,
                tapered_fiber_spec1=tapered_fiber_1550,
                taper_same_side=True,
                device_spec=directional_coupler,
                ports=("o4", "o1"),
            )
            assert (_region(same_side, Layers.wg) ^ _region(explicit, Layers.wg)).is_empty()

        with subtests.test("the device's routes close no loops: it adds only its own holes"):

            def holes(c):
                return sum(p.holes() for p in _pieces(_region(c, Layers.wg)))

            for taper_same_side in (False, True):
                plain, with_device = plain_and_spliced(taper_same_side)
                assert holes(with_device) == holes(plain) + holes(directional_coupler()), (
                    taper_same_side
                )

        def same_side_fibers(taper_same_side):
            """Drawn fiber-footprint bounds with fiber 1 parked beside fiber 2."""
            return _bbox(
                _region(
                    tapered_fiber_device(
                        chip_length=chip_length,
                        tapered_fiber_spec1=tapered_fiber_1550,
                        taper_same_side=taper_same_side,
                    ),
                    Layers.fiber,
                )
            )

        with subtests.test("taper_same_side lifts fiber 1 by the value given"):
            near, far = same_side_fibers(300), same_side_fibers(500)
            assert far.top - near.top == pytest.approx(200, abs=0.01)
            assert far.bottom == pytest.approx(near.bottom, abs=0.01)

        with subtests.test("taper_same_side=True means 300"):
            assert same_side_fibers(True).top == pytest.approx(same_side_fibers(300).top, abs=0.01)

    def test_tapered_fiber_device_rejects_undrawable_arms(self, subtests):
        with subtests.test("ports must be a route drawn without a loop"):
            for names, same_side in (
                (("o3", "o3"), False),
                (("ur", "ul"), False),
                (("o1", "o4"), False),
                (("o2", "o3"), True),
                (("o3", "o1"), True),
            ):
                with pytest.raises(ValueError, match="ports="):
                    tapered_fiber_device(
                        tapered_fiber_spec1=tapered_fiber_1550,
                        taper_same_side=same_side,
                        device_spec=directional_coupler,
                        ports=names,
                    )

        with subtests.test("a device needs both fibers to splice between"):
            with pytest.raises(ValueError, match="tapered_fiber_spec1"):
                tapered_fiber_device(device_spec=directional_coupler)
            with pytest.raises(ValueError, match="tapered_fiber_spec2"):
                tapered_fiber_device(
                    tapered_fiber_spec1=tapered_fiber_1550,
                    tapered_fiber_spec2=None,
                    device_spec=directional_coupler,
                )

        with subtests.test("dropping fiber 1 needs fiber 2 to wire across to"):
            with pytest.raises(ValueError, match="tapered_fiber_spec2"):
                tapered_fiber_device(tapered_fiber_spec1=None, tapered_fiber_spec2=None)

        with subtests.test("taper_same_side needs a fiber 1 to put beside fiber 2"):
            with pytest.raises(ValueError, match="taper_same_side"):
                tapered_fiber_device(tapered_fiber_spec1=None, taper_same_side=True)
