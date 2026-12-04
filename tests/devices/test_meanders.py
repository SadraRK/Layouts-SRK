"""
Tests for :mod:`layout.devices.meanders`.

The module exists to deliver an exact optical length and to nest several of those inside
one another, so the assertions here measure the drawn polygons: how long the guide really
is, whether neighboring guides stay separate pieces, and where the cleave facets land.
A bundle whose arms have fused still reports every length correctly.
"""

import re

import gdsfactory as gf
import numpy as np
import pytest
from scipy.spatial import cKDTree

from layout.core.layers import Layers
from layout.devices.meanders import (
    euler_meander,
    interleaved_euler_meander_bundle,
    interleaved_width_length_euler_meander_sweep,
    meander_path,
)
from tests.helpers import assert_valid_component

kdb = gf.kdb


def _region(component, layer=Layers.wg):
    """Merged geometry on *layer*."""
    return kdb.Region(component.kdb_cell.begin_shapes_rec(gf.get_layer(layer))).merged()


def _arm_lengths(component):
    """Drawn length of every arm, less the terminal straights it reports, by width."""
    out = {}
    for inst in component.insts:
        match = re.search(r"_W(\d+p\d+)_", inst.cell.name)
        if match is None:
            continue
        width = float(match.group(1).replace("p", "."))
        region = kdb.Region(inst.cell.begin_shapes_rec(gf.get_layer(Layers.wg))).merged()
        drawn = region.area() * component.kcl.dbu**2 / width
        out[width] = drawn - float(inst.cell.info["cleave_excluded_length"])
    return out


def _drawn_widths(component):
    """Widths of the terminal facet straights, measured across them."""
    region = _region(component)
    dbu = component.kcl.dbu
    # the arms are nested in y, so cut above the highest facet start
    y = region.bbox().bottom + int(150 / dbu)
    cut = region & kdb.Region(kdb.Box(-(10**9), y - 1, 10**9, y + 1))
    return sorted(round((p.bbox().right - p.bbox().left) * dbu, 3) for p in cut.each())


class TestTheBundleKeepsItsGuidesApart:
    """The facet straights are parallel lines spaced by ``access_x_step``, so a step
    narrower than a guide fuses them. They meet edge to edge, which leaves the drawn area
    unchanged -- an area-based check sees a clean mask and only a piece count catches it.
    """

    def test_a_step_narrower_than_the_guides_is_refused(self, subtests):
        for step in (0.5, 1, 3):
            with subtests.test(f"access_x_step={step} cannot hold the widths"):
                with pytest.raises(ValueError, match="access_x_step"):
                    interleaved_euler_meander_bundle(n_meanders=8, access_x_step=step)

    def test_every_accepted_step_leaves_one_piece_per_guide(self, subtests):
        for n_meanders, step in ((4, 2.8), (8, 3.2), (8, 10)):
            with subtests.test(f"n_meanders={n_meanders} access_x_step={step}"):
                component = interleaved_euler_meander_bundle(
                    n_meanders=n_meanders, access_x_step=step
                )
                assert _region(component).count() == n_meanders

    def test_each_guide_is_drawn_at_its_own_width(self, subtests):
        """The module's product is a width sweep, so a bundle drawn entirely at one width
        is the failure that matters most -- and it changes neither the piece count nor any
        length."""
        for n_meanders in (4, 8):
            with subtests.test(f"n_meanders={n_meanders}"):
                component = interleaved_euler_meander_bundle(n_meanders=n_meanders)
                assert _drawn_widths(component) == pytest.approx(
                    sorted(component.info["widths"]), abs=1e-3
                )

    def test_the_guard_tracks_the_widths_it_is_given(self):
        """The threshold is ``max(widths) + minimum_waveguide_gap``, not a constant."""
        interleaved_euler_meander_bundle(n_meanders=2, widths=(0.5, 0.6), access_x_step=2.6)
        with pytest.raises(ValueError, match="access_x_step"):
            interleaved_euler_meander_bundle(n_meanders=2, widths=(0.5, 3.0), access_x_step=2.6)
        # just past the threshold: max(widths) + minimum_waveguide_gap = 2.7
        with pytest.raises(ValueError, match="access_x_step"):
            interleaved_euler_meander_bundle(n_meanders=2, widths=(0.5, 0.7), access_x_step=2.6)


class TestTheArmsLandOnTheirTargets:
    """``maximum_length_error`` is exact by construction -- it compares the arithmetic that
    placed the arms against the targets that arithmetic was solved from -- so the check
    that matters is an independent one: measure the drawn polygons here and hold them to
    the same targets.
    """

    def test_every_drawn_arm_matches_its_target(self, subtests):
        for target, n_turns in ((5000, 1), (9000, 3), (20000, 3)):
            with subtests.test(f"target_length={target} n_turns={n_turns}"):
                component = interleaved_euler_meander_bundle(
                    target_length=target, n_meanders=4, n_turns=n_turns
                )
                targets = dict(zip(component.info["widths"], component.info["target_lengths"]))
                for width, length in _arm_lengths(component).items():
                    assert length == pytest.approx(targets[width], abs=0.1)

    def test_staggered_targets_are_each_honored(self):
        """With ``length_step`` the arms have different targets, so a solver that used one
        target for all of them would show up here and nowhere else."""
        component = interleaved_euler_meander_bundle(n_meanders=4, length_step=250)
        targets = dict(zip(component.info["widths"], component.info["target_lengths"]))
        assert len(set(targets.values())) == 4
        for width, length in _arm_lengths(component).items():
            assert length == pytest.approx(targets[width], abs=0.1)


class TestDegenerateSampling:
    """Below three points the Euler solve divides by zero and writes a polygon at the
    signed-32-bit limit, which the component returns without complaint."""

    def test_too_few_points_is_refused(self, subtests):
        for npoints in (1, 2):
            with subtests.test(f"npoints={npoints}"):
                with pytest.raises(ValueError, match="npoints"):
                    euler_meander(npoints=npoints)

    def test_the_automatic_sampling_sentinel_is_left_alone(self, subtests):
        """gdsfactory samples the bend itself for a falsy ``npoints``; that is a finer
        curve than the default, not too coarse a one."""
        for npoints in (0, None):
            with subtests.test(f"npoints={npoints}"):
                component = euler_meander(npoints=npoints)
                assert component.dbbox().left > -1e6

    def test_three_points_still_builds(self):
        component = euler_meander(npoints=3)
        assert_valid_component(component, geometry=False)
        assert component.dbbox().left > -1e6


class TestTheSweepVariesWhatItClaims:
    """A sweep that mints distinct cell names for identical geometry is worse than none."""

    def test_the_sweep_holds_one_bundle_per_length(self, subtests):
        lengths = (5000, 7000, 9000)
        component = interleaved_width_length_euler_meander_sweep(lengths=lengths, n_meanders=3)
        with subtests.test("one bundle is placed per requested length"):
            assert len(list(component.insts)) == len(lengths)
        areas = sorted(
            kdb.Region(inst.cell.begin_shapes_rec(gf.get_layer(Layers.wg))).merged().area()
            for inst in component.insts
        )
        with subtests.test("the bundles the sweep placed differ in drawn waveguide"):
            assert len(set(areas)) == len(lengths)
        with subtests.test("and they are not stacked on one another"):
            boxes = [inst.dbbox() for inst in component.insts]
            for i, a in enumerate(boxes):
                for b in boxes[i + 1 :]:
                    assert not a.overlaps(b)


def _joined(**kwargs):
    """``meander_path`` with its pieces joined end to end into one path."""
    pieces = meander_path(**kwargs)
    return gf.Path(np.vstack([pieces[0].points, *(p.points[1:] for p in pieces[1:])]))


class TestMeanderPath:
    """The bare centerline: rows on pitch, leads off both ends, bulbs that stay apart."""

    def test_the_pieces_meet_end_to_end_and_the_rows_are_congruent(self, subtests):
        pieces = meander_path(length=1000, radius=100, n_segments=4)
        with subtests.test("a lead, rows and reversals in turn, a lead"):
            assert len(pieces) == 2 + 4 + 3
        with subtests.test("each piece starts where the last ends, heading on"):
            for a, b in zip(pieces, pieces[1:]):
                assert tuple(b.points[0]) == pytest.approx(tuple(a.points[-1]), abs=1e-9)
                assert (b.start_angle - a.end_angle + 180) % 360 - 180 == pytest.approx(0, abs=1e-3)
        with subtests.test("every row is the same straight"):
            assert {round(p.length(), 6) for p in pieces[1:-1:2]} == {1000.0}

    @staticmethod
    def _rows(path):
        """Heights of the horizontal stretches that span the row length about x = 0."""
        p = path.points
        flat = np.isclose(p[1:, 1], p[:-1, 1]) & (np.abs(p[1:, 0] - p[:-1, 0]) > 100)
        return sorted({round(float(y), 6) for y in p[1:, 1][flat]}, reverse=True)

    @pytest.mark.parametrize("pitch", [None, 300, 150])
    def test_the_rows_sit_on_pitch_and_the_leads_leave_west(self, subtests, pitch):
        path = _joined(length=1000, pitch=pitch, radius=100, n_segments=4, lead_offset=500)
        rows = self._rows(path)[1:-1]  # the two leads are flat too
        step = rows[0] - rows[1]

        with subtests.test("four rows, evenly spaced and centered on the origin"):
            assert len(rows) == 4
            assert np.diff(rows) == pytest.approx(-step)
            assert np.mean(rows) == pytest.approx(0)
            if pitch is not None:
                assert step == pytest.approx(pitch)

        with subtests.test("each lead runs back to the middle and out, heading south"):
            quarter = float(gf.path.euler(radius=100, angle=90).points[-1, 1])
            reach = 500 + quarter + 500  # lead_offset, the turn out, lead_length
            assert tuple(path.points[0]) == pytest.approx((0, rows[0] + reach))
            assert tuple(path.points[-1]) == pytest.approx((0, rows[-1] - reach))
            assert (path.start_angle % 360, path.end_angle % 360) == (270, 270)

    def test_bulbs_on_the_same_side_stay_apart(self):
        """At a pitch under the reversal height every turn is a bulb, none touching another."""
        path = _joined(length=1000, pitch=150, radius=100, n_segments=5)
        p = path.points
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        ss = np.arange(0, s[-1], 0.5)
        q = np.c_[np.interp(ss, s, p[:, 0]), np.interp(ss, s, p[:, 1])]
        pairs = cKDTree(q).query_pairs(20.0, output_type="ndarray")
        assert not np.any(np.abs(ss[pairs[:, 0]] - ss[pairs[:, 1]]) > 60)

    def test_bulbs_taller_than_two_pitches_warn(self):
        with pytest.warns(UserWarning, match="bulbs on the same side"):
            _joined(length=1000, pitch=100, radius=100, n_segments=4)

    def test_a_pitch_just_under_two_quarter_turns_still_bulbs(self):
        """Between a half turn's and two quarter turns' height the bulb bends in first."""
        step = 2 * float(gf.path.euler(radius=100, angle=90).points[-1, 1])
        path = _joined(length=1000, pitch=step - 0.01, radius=100, n_segments=3)
        assert np.diff(self._rows(path)[1:-1]) == pytest.approx(-(step - 0.01))

    def test_shifted_s_bent_leads_and_trimmed_end_rows(self, subtests):
        """Pads ``lead_shift`` off center, ``lead_sbend`` closer in, end rows cut at the leads."""
        kw = {"length": 2000, "radius": 100, "n_segments": 3, "lead_offset": 600}
        plain = _joined(**kw)
        path = _joined(**kw, end_length=1700, lead_shift=300, lead_sbend=200)

        with subtests.test("the top pad sits west, the bottom one east"):
            assert path.points[0][0] == pytest.approx(-300)
            assert path.points[-1][0] == pytest.approx(300)

        with subtests.test("the S-bends bring both pads lead_sbend closer to the rows"):
            assert path.points[0][1] == pytest.approx(plain.points[0][1] - 200)
            assert path.points[-1][1] == pytest.approx(plain.points[-1][1] + 200)

        with subtests.test("the end rows lose 300 um at their lead ends, the middle row none"):
            assert path.length() < plain.length()
            p = path.points
            flat = np.isclose(p[1:, 1], p[:-1, 1]) & (np.abs(p[1:, 0] - p[:-1, 0]) > 1000)
            spans = sorted(
                round(float(abs(b - a)), 3) for a, b in zip(p[:-1, 0][flat], p[1:, 0][flat])
            )
            assert spans[-3:] == pytest.approx([1700, 1700, 2000])

    def test_a_lead_meander_folds_the_run_into_columns_in_a_fixed_band(self, subtests):
        """Columns span the same band; their turns follow a radius that shrinks along the lead."""
        kw = {"length": 4000, "radius": 75, "n_segments": 3, "lead_offset": 1000, "lead_shift": 500}
        plain = _joined(**kw, lead_radius=100)
        radii = []

        def shrinking(s):
            radii.append(max(60.0, 200 - s / 20))
            return radii[-1]

        path = _joined(**kw, lead_radius=shrinking, lead_meander=600)

        with subtests.test("the leads end where they did and the path grows"):
            assert path.points[0][0] == pytest.approx(plain.points[0][0])
            assert path.points[-1][0] == pytest.approx(plain.points[-1][0])
            assert path.length() > plain.length() + 4 * 600

        with subtests.test("the radius each turn takes falls along the lead"):
            assert radii[0] > radii[-1]

        with subtests.test("every column turns within the band below the run"):
            p = path.points
            run = self._rows(path)[1] + 1000  # first row plus lead_offset
            below = p[(p[:, 1] < run + 1e-6) & (p[:, 1] > run - 1000 + 50) & (p[:, 0] < 2000)]
            assert below[:, 1].min() == pytest.approx(run - 600, abs=1e-3)

    def test_lead_end_hooks_each_lead_round_to_its_pad(self, subtests):
        """Past the first row 200 um, down, east to the end; the bottom lead turned half round."""
        pieces = meander_path(
            length=2000, pitch=100, radius=75, n_segments=5, lead_offset=200, lead_end=(1800, -500)
        )
        head, tail = pieces[0], pieces[-1]
        with subtests.test("the top lead starts at lead_end heading west"):
            assert tuple(head.points[0]) == pytest.approx((1800, -500), abs=1e-6)
            assert head.start_angle % 360 == pytest.approx(180)
        with subtests.test("it reaches the first row's east end straight, 200 um on"):
            assert tuple(head.points[-1]) == pytest.approx((1000, 200), abs=1e-6)
            assert head.points[-2][0] == pytest.approx(1200, abs=1e-6)
        with subtests.test("the bottom lead is the top one turned half round"):
            assert np.allclose(tail.points, -head.points[::-1])

    def test_end_pitch_spaces_only_the_end_rows(self, subtests):
        """The end rows start end_pitch out and glide in by their centers; reversals are alike."""
        kw = {"length": 1000, "pitch": 100, "radius": 75, "n_segments": 5, "end_pitch": 200}
        pieces = meander_path(**kw)
        with subtests.test("the end rows start 200 um out at their lead ends"):
            # lead, glide, straight, reversal, row 2 ... row n-1, reversal, straight, glide, lead
            assert pieces[1].points[0][1] - pieces[4].points[0][1] == pytest.approx(200)
            assert pieces[-5].points[-1][1] - pieces[-2].points[-1][1] == pytest.approx(200)
        with subtests.test("past the glides every row sits on the pitch"):
            rows = TestMeanderPath._rows(_joined(**kw))
            assert np.diff(rows[1:-1]) == pytest.approx([-100] * 4)
        with subtests.test("all four reversals are alike"):
            pieces = meander_path(**kw)
            turned = [p for p in pieces[1:-1] if abs(p.end_angle - p.start_angle) > 90]
            assert len(turned) == 4
            assert len({round(p.length(), 6) for p in turned}) == 1

    def test_lead_end_needs_an_odd_row_count(self):
        with pytest.raises(ValueError, match="must be odd"):
            meander_path(n_segments=4, lead_end=(4000, -100))

    def test_a_lead_offset_under_two_quarter_turns_is_refused(self):
        with pytest.raises(ValueError, match="lead_offset"):
            _joined(radius=100, lead_offset=100)
