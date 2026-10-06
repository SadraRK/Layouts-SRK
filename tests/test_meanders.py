"""Tests for :mod:`layout.meanders`.

The module exists to deliver an exact optical length and to nest several of those inside
one another, so the assertions here measure the drawn polygons: how long the guide really
is, whether neighboring guides stay separate pieces, and where the cleave facets land.
A bundle whose arms have fused still reports every length correctly.
"""

import re

import pytest
import gdsfactory as gf

from layout.core.layers import Layers
from layout.meanders import (
    euler_meander,
    interleaved_euler_meander_bundle,
    interleaved_width_length_euler_meander_sweep,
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
        region = kdb.Region(
            inst.cell.begin_shapes_rec(gf.get_layer(Layers.wg))).merged()
        drawn = region.area() * component.kcl.dbu ** 2 / width
        out[width] = drawn - float(inst.cell.info["cleave_excluded_length"])
    return out


def _drawn_widths(component):
    """Widths of the terminal facet straights, measured across them."""
    region = _region(component)
    dbu = component.kcl.dbu
    # the arms are nested in y, so cut above the highest facet start
    y = region.bbox().bottom + int(150 / dbu)
    cut = region & kdb.Region(kdb.Box(-10**9, y - 1, 10**9, y + 1))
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
                    n_meanders=n_meanders, access_x_step=step)
                assert _region(component).count() == n_meanders

    def test_each_guide_is_drawn_at_its_own_width(self, subtests):
        """The module's product is a width sweep, so a bundle drawn entirely at one width
        is the failure that matters most -- and it changes neither the piece count nor any
        length."""
        for n_meanders in (4, 8):
            with subtests.test(f"n_meanders={n_meanders}"):
                component = interleaved_euler_meander_bundle(n_meanders=n_meanders)
                assert _drawn_widths(component) == pytest.approx(
                    sorted(component.info["widths"]), abs=1e-3)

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
                    target_length=target, n_meanders=4, n_turns=n_turns)
                targets = dict(zip(component.info["widths"],
                                   component.info["target_lengths"]))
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
        component = interleaved_width_length_euler_meander_sweep(
            lengths=lengths, n_meanders=3)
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
                for b in boxes[i + 1:]:
                    assert not a.overlaps(b)
