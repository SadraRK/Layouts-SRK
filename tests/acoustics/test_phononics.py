"""
Tests for :mod:`layout.acoustics.phononics`.

The shield is an etch pattern: every drawn polygon is a *void* between two tethers, so
the tethers themselves are the gaps in the drawn geometry. The assertions below measure
those gaps -- their count, their pitch and where the band stops -- rather than the
component contract, because a shield whose band falls short of the run it suspends still
has the right ports.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
import pytest

from layout.acoustics.phononics import (
    get_phononic_tether_length,
    phononic_cap,
    phononic_shield,
    phononic_test,
    phononic_tether,
)
from layout.core.layers import Layers
from tests.helpers import assert_valid_component, poly_count

kdb = gf.kdb

SEGMENTS = (0.626, 0.6, 0.56, 0.54, 0.516, 0.504)
GAP = 0.25
BEAM = 0.25
TETHER_LENGTH = GAP * (len(SEGMENTS) + 1) + sum(SEGMENTS)


def _merged(component, layer=Layers.wg_doubleetch):
    """Disjoint shapes on ``layer``, after merging touching geometry."""
    region = kdb.Region(component.kdb_cell.begin_shapes_rec(gf.get_layer(layer)))
    region.merge()
    return region


def _boxes(region):
    """``(left, bottom, right, top)`` of every disjoint shape, in microns, sorted by x."""
    out = []
    for polygon in region.each():
        b = polygon.bbox()
        out.append((b.left * 1e-3, b.bottom * 1e-3, b.right * 1e-3, b.top * 1e-3))
    return sorted(out)


def _cut(region, box):
    """The shapes a thin ``kdb.DBox`` window crosses, as ``_boxes``."""
    window = kdb.Region(box.to_itype(1e-3))
    return _boxes(region & window)


def _gaps(boxes):
    """``(center, width)`` of each unetched run between consecutive voids along x."""
    return [
        ((boxes[i][2] + boxes[i + 1][0]) / 2, boxes[i + 1][0] - boxes[i][2])
        for i in range(len(boxes) - 1)
    ]


def _radii(region, center):
    """Distance of every polygon vertex from ``center``, per polygon."""
    out = []
    for polygon in region.each():
        pts = np.array([[p.x * 1e-3, p.y * 1e-3] for p in polygon.each_point_hull()])
        out.append(np.linalg.norm(pts - np.asarray(center), axis=1))
    return out


class TestPhononicTether:
    """The unit cell is a chain of square masses threaded on an overshooting beam."""

    def test_the_cell_is_as_long_as_its_gaps_and_masses(self, subtests):
        with subtests.test("the default cell closes with a gap at each end"):
            assert get_phononic_tether_length() == pytest.approx(TETHER_LENGTH, abs=1e-6)

        with subtests.test("a scalar gap is broadcast to one more than the segments"):
            spec = partial(phononic_tether, segments=(1.0, 2.0), gaps=0.5)
            assert get_phononic_tether_length(spec) == pytest.approx(4.5, abs=1e-6)

        with subtests.test("a scalar segment is broadcast to one fewer than the gaps"):
            spec = partial(phononic_tether, segments=1.0, gaps=(0.5, 0.25, 0.75))
            assert get_phononic_tether_length(spec) == pytest.approx(3.5, abs=1e-6)

        with subtests.test("no masses leaves a beam one width long"):
            for kwargs in ({"segments": None}, {"gaps": None}):
                spec = partial(phononic_tether, width=0.4, **kwargs)
                assert get_phononic_tether_length(spec) == pytest.approx(0.4, abs=1e-6)

    def test_the_masses_are_squares_centered_on_the_beam(self, subtests):
        c = phononic_tether()
        assert_valid_component(c)
        region = _merged(c)

        # Above the beam edge but inside the smallest mass, so the cut sees masses only.
        y = (BEAM / 2 + min(SEGMENTS) / 2) / 2
        masses = _cut(region, kdb.DBox(-10, y - 5e-3, 20, y + 5e-3))

        starts = GAP + np.cumsum([0.0] + [s + GAP for s in SEGMENTS[:-1]])

        with subtests.test("one mass per segment"):
            assert len(masses) == len(SEGMENTS)

        with subtests.test("each mass is its segment wide and sits on the running total"):
            for (left, _, right, _), start, segment in zip(masses, starts, SEGMENTS):
                assert left == pytest.approx(start, abs=1e-3), segment
                assert right - left == pytest.approx(segment, abs=1e-3), segment

        with subtests.test("each mass is square and straddles the beam"):
            for start, segment in zip(starts, SEGMENTS):
                x = start + segment / 2
                column = _cut(region, kdb.DBox(x - 5e-3, -10, x + 5e-3, 10))
                assert len(column) == 1, segment
                bottom, top = column[0][1], column[0][3]
                assert top - bottom == pytest.approx(segment, abs=1e-3), segment
                assert bottom + top == pytest.approx(0.0, abs=1e-3), segment

    def test_the_beam_overshoots_both_anchors(self, subtests):
        for overshoot, width in ((1.0, 0.25), (2.5, 0.4)):
            c = phononic_tether(width=width, _overshoot=overshoot)
            length = get_phononic_tether_length(
                partial(phononic_tether, width=width, _overshoot=overshoot)
            )
            box = c.dbbox()

            with subtests.test("the beam runs past each anchor", overshoot=overshoot):
                assert box.left == pytest.approx(-overshoot, abs=1e-3)
                assert box.right == pytest.approx(length + overshoot, abs=1e-3)

            with subtests.test("and is `width` thick between the masses", overshoot=overshoot):
                strip = _cut(_merged(c), kdb.DBox(-overshoot / 2, -10, -overshoot / 2 + 1e-2, 10))
                assert len(strip) == 1
                assert strip[0][3] - strip[0][1] == pytest.approx(width, abs=1e-3)

    def test_two_scalars_leave_the_cell_length_undetermined(self):
        with pytest.raises(ValueError, match="cannot both be scalars"):
            phononic_tether(segments=0.5, gaps=0.25)


class TestPhononicShieldAlongALength:
    """A number tiles the unit cell along a straight run starting at the origin."""

    def test_the_band_lands_on_the_end_of_the_run(self, subtests):
        # An exact multiple of the pitch, one just under, one just over, and a pitch
        # that never divides the run.
        for length, pitch in ((20.0, 1.0), (19.5, 1.0), (20.5, 1.0), (24.0, 1.3), (30.0, 3.0)):
            box = phononic_shield(length, pitch=pitch).dbbox()
            with subtests.test(length=length, pitch=pitch):
                # Half a beam of the end tether is inside the run at either end.
                assert box.left == pytest.approx(BEAM / 2, abs=2e-3)
                assert box.right == pytest.approx(length - BEAM / 2, abs=2e-3)

    def test_one_void_is_drawn_per_unit_cell(self, subtests):
        # 20.6 and 19.5 round the other way; 24/1.3 has a fractional part either way.
        for length, pitch in ((20.0, 1.0), (19.5, 1.0), (20.6, 1.0), (24.0, 1.3), (30.0, 3.0)):
            n = int(np.floor(length / pitch))
            with subtests.test(length=length, pitch=pitch):
                assert _merged(phononic_shield(length, pitch=pitch)).count() == 2 * n
                assert _merged(phononic_shield(length, pitch=pitch, side="left")).count() == n

    def test_no_path_is_a_hundred_micron_straight(self, subtests):
        default = _merged(phononic_shield())

        with subtests.test("as long as asking for one"):
            assert (default ^ _merged(phononic_shield(100.0))).area() == 0

        with subtests.test("and a hundred cells long"):
            assert default.count() == 2 * 100

    def test_the_voids_sit_on_the_opened_out_pitch(self, subtests):
        for length, pitch in ((20.5, 1.0), (24.0, 1.3)):
            n = int(np.floor(length / pitch))
            boxes = _boxes(_merged(phononic_shield(length, pitch=pitch, side="left")))
            gaps = _gaps(boxes)

            with subtests.test("the tethers are one beam wide", length=length, pitch=pitch):
                assert all(w == pytest.approx(BEAM, abs=2e-3) for _, w in gaps)

            with subtests.test("spaced to fit the run exactly", length=length, pitch=pitch):
                spacing = list(np.diff([center for center, _ in gaps]))
                assert spacing == pytest.approx([length / n] * len(spacing), abs=2e-3)

    def test_the_bands_leave_the_slab_opening_clear(self, subtests):
        for slab_width in (0.0, 15.0, 40.0):
            boxes = _boxes(_merged(phononic_shield(20.0, slab_width=slab_width, side="left")))
            with subtests.test(slab_width=slab_width):
                assert min(b[1] for b in boxes) == pytest.approx(slab_width / 2, abs=1e-3)
                assert max(b[3] for b in boxes) == pytest.approx(
                    slab_width / 2 + TETHER_LENGTH, abs=1e-3
                )

    def test_side_names_the_bands_against_the_direction_of_travel(self, subtests):
        with subtests.test("starboard of a run along +x is -y"):
            box = phononic_shield(20.0, side="right").dbbox()
            assert box.top == pytest.approx(-7.5, abs=1e-3)

        with subtests.test("port is +y"):
            box = phononic_shield(20.0, side="left").dbbox()
            assert box.bottom == pytest.approx(7.5, abs=1e-3)

        with subtests.test("both is the two of them, and nothing else"):
            both = _merged(phononic_shield(20.0))
            one = _merged(phononic_shield(20.0, side="left"))
            other = _merged(phononic_shield(20.0, side="right"))
            assert (both ^ (one + other)).area() == 0

    def test_a_run_that_cannot_hold_one_tether_is_refused(self, subtests):
        with subtests.test("shorter than the pitch"):
            with pytest.raises(ValueError, match="shorter than"):
                phononic_shield(0.5, pitch=1.0)

        with subtests.test("an unknown side"):
            with pytest.raises(ValueError, match="side must be"):
                phononic_shield(20.0, side="starboard")


class TestPhononicShieldAlongAPath:
    """A ``gf.Path`` extrudes the same bands along a curve."""

    def test_a_straight_path_draws_what_the_bare_length_draws(self, subtests):
        # 12.6 is the awkward one: the run is not a whole number of pitches, so the two
        # branches have to open the pitch out to the same value and start in the same place.
        for length in (12.0, 12.6):
            for side in ("both", "left", "right"):
                by_length = _merged(phononic_shield(length, side=side))
                by_path = _merged(phononic_shield(gf.path.straight(length=length), side=side))
                with subtests.test(length=length, side=side):
                    assert by_length.count() == by_path.count()
                    assert (by_length ^ by_path).area() == 0

    def test_a_curve_carries_the_same_tether_count(self, subtests):
        for radius in (30.0, 50.0, 100.0):
            path = gf.path.arc(radius=radius, angle=30)
            n = int(np.floor(path.length() / 1.0))
            with subtests.test(radius=radius):
                assert _merged(phononic_shield(path)).count() == 2 * n

    def test_a_curve_keeps_the_bands_off_the_slab_opening(self, subtests):
        radius, slab_width = 100.0, 15.0
        path = gf.path.arc(radius=radius, angle=30)
        # ``gf.path.arc`` starts at the origin heading +x and turns about (0, radius).
        radii = _radii(_merged(phononic_shield(path, slab_width=slab_width)), (0.0, radius))

        with subtests.test("nothing is drawn inside the opening"):
            lo, hi = radius - slab_width / 2 + 1e-3, radius + slab_width / 2 - 1e-3
            assert not [r for r in radii if ((r > lo) & (r < hi)).any()]

        with subtests.test("and the bands are a tether deep either side of it"):
            inner = np.concatenate([r for r in radii if r.mean() < radius])
            outer = np.concatenate([r for r in radii if r.mean() > radius])
            assert inner.min() == pytest.approx(radius - slab_width / 2 - TETHER_LENGTH, abs=1e-2)
            assert inner.max() == pytest.approx(radius - slab_width / 2, abs=1e-2)
            assert outer.min() == pytest.approx(radius + slab_width / 2, abs=1e-2)
            assert outer.max() == pytest.approx(radius + slab_width / 2 + TETHER_LENGTH, abs=1e-2)

    def test_a_usable_radius_does_not_fragment_the_etch(self, subtests):
        # ``transducers`` bends the shield on a 100 um radius; tighten it far enough and the
        # inner masses merge, breaking each void into slivers a hundredth of its area.
        for radius in (30.0, 50.0, 100.0):
            region = _merged(phononic_shield(gf.path.arc(radius=radius, angle=30)))
            smallest = min(p.area() * 1e-6 for p in region.each())
            with subtests.test(radius=radius):
                assert smallest > 0.5, f"smallest void is {smallest:.4f} um^2"

    def test_side_names_the_bands_the_same_way_on_a_curve(self, subtests):
        # Sampled where the run leaves the origin along +x, so "the +y side" and "port"
        # are the same statement however far the curve has turned by its far end.
        path = gf.path.arc(radius=1000.0, angle=1)
        window = kdb.DBox(0.5, -30, 0.51, 30)

        with subtests.test("starboard of a run along +x is -y"):
            band = _cut(_merged(phononic_shield(path, side="right")), window)
            assert [(b[1], b[3]) for b in band] == pytest.approx(
                [(-7.5 - TETHER_LENGTH, -7.5)], abs=1e-3
            )

        with subtests.test("port is +y"):
            band = _cut(_merged(phononic_shield(path, side="left")), window)
            assert [(b[1], b[3]) for b in band] == pytest.approx(
                [(7.5, 7.5 + TETHER_LENGTH)], abs=1e-3
            )


class TestPhononicShieldContinuity:
    """The two branches have to abut without doubling or dropping a tether."""

    def test_a_length_and_a_path_join_on_one_tether(self, subtests):
        first, second, pitch = 12.5, 8.5, 1.0
        c = gf.Component()
        c.add_ref(phononic_shield(first, pitch=pitch, side="left"))
        c.add_ref(phononic_shield(gf.path.straight(length=second), pitch=pitch, side="left")).move(
            (first, 0)
        )

        boxes = _boxes(_merged(c))
        n_first = int(np.floor(first / pitch))
        n_second = int(np.floor(second / pitch))

        with subtests.test("no cell is lost or doubled at the joint"):
            assert len(boxes) == n_first + n_second

        with subtests.test("every tether along the run is one beam wide"):
            widths = [w for _, w in _gaps(boxes)]
            assert widths == pytest.approx([BEAM] * len(widths), abs=2e-3)

        with subtests.test("the joint tether sits on the hand-off"):
            centers = [center for center, _ in _gaps(boxes)]
            assert min(abs(np.array(centers) - first)) == pytest.approx(0, abs=2e-3)

    def test_a_path_and_a_length_join_on_one_tether(self, subtests):
        # Square masses and a fully etched band, so only the tether placement is under test.
        shield = partial(
            phononic_shield, tether_spec=partial(phononic_tether, aspect=1), minimal=0, side="left"
        )
        second, pitch = 8.5, 1.0
        for first in (12.0, 19.5, 47.12375):
            c = gf.Component()
            c.add_ref(shield(gf.path.straight(length=first), pitch=pitch))
            c.add_ref(shield(second, pitch=pitch)).move((first, 0))

            boxes = _boxes(_merged(c))
            gaps = _gaps(boxes)
            n = int(np.floor(first / pitch)) + int(np.floor(second / pitch))

            with subtests.test("no cell is lost or doubled at the joint", first=first):
                assert len(boxes) == n

            with subtests.test("every tether along the run is one beam wide", first=first):
                assert [w for _, w in gaps] == pytest.approx([BEAM] * len(gaps), abs=2e-3)

            with subtests.test("the joint tether sits on the hand-off", first=first):
                centers = np.array([center for center, _ in gaps])
                assert min(abs(centers - first)) == pytest.approx(0, abs=2e-3)


class TestPhononicTestStructure:
    """The lithography coupon is one shield, centered."""

    def test_the_coupon_centers_the_shield_on_the_origin(self, subtests):
        length = 40.0
        c = phononic_test(length)
        box = c.dbbox()

        with subtests.test("the band spans the run, centered"):
            assert box.left == pytest.approx(-length / 2 + BEAM / 2, abs=2e-3)
            assert box.right == pytest.approx(length / 2 - BEAM / 2, abs=2e-3)

        with subtests.test("with the cell count of the shield it wraps"):
            assert _merged(c).count() == _merged(phononic_shield(length)).count()


def test_phononic_cap_is_disabled_and_draws_nothing():
    """Pins the disabled state: the only polygon in :func:`phononic_cap` is behind ``if False``.

    Re-enabling it has to be a deliberate act, and it has to bring the caller's expectations
    (:func:`phononic_test` places two of these) with it.
    """
    c = phononic_cap()
    assert isinstance(c, gf.Component)
    assert poly_count(c) == 0


class TestEveryAcceptedPitchDrawsAShield:
    """A unit cell is bounded by a tether cut at each end, so a pitch no wider than the
    beam leaves the two cuts overlapping and the cell is consumed entirely.  The
    component then returns successfully with nothing on ``wg_doubleetch`` -- no shield
    and, worse, no release etch, so the run it was asked to suspend stays anchored while
    the mask still carries the pitch in its label.
    """

    LENGTH = 100.0

    def test_a_pitch_no_wider_than_the_beam_is_refused(self, subtests):
        for pitch in (0.1, 0.2, BEAM):
            with subtests.test(f"pitch={pitch:g} cannot hold a {BEAM:g} um beam"):
                with pytest.raises(ValueError, match="tether beam"):
                    phononic_shield(self.LENGTH, pitch=pitch)

    def test_every_accepted_pitch_draws_something(self, subtests):
        for pitch in (BEAM + 0.01, 0.3, 0.5, 1.0, 2.5, 7.0):
            with subtests.test(f"pitch={pitch:g} draws a band"):
                region = _merged(phononic_shield(self.LENGTH, pitch=pitch))
                assert region.count() > 0
                assert region.area() > 0

    def test_the_limit_follows_the_tether_it_is_given(self, subtests):
        """The threshold is the spec's own beam width, not a constant: a wider tether
        needs a wider pitch, and the guard has to read it off ``tether_spec``."""
        wide = partial(phononic_tether, width=0.5)
        with subtests.test("a pitch that suits the default beam is too tight for a wide one"):
            with pytest.raises(ValueError, match="0.5 um tether beam"):
                phononic_shield(self.LENGTH, tether_spec=wide, pitch=0.4)
        with subtests.test("and a pitch wider than that beam is accepted"):
            assert _merged(phononic_shield(self.LENGTH, tether_spec=wide, pitch=0.6)).count() > 0
