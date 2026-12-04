"""
Tests for :mod:`layout.superconducting.transducers`.

The transducer is measured, not just built: the pads against the ends of the path they are
swept along, the two optical waveguides against the coplanar gap they are supposed to
thread, and the shield against the guides it is set off from. The taper is only handed to
the component as a spec, so the tests also pin that a reshaped spec drags the waveguides
along with it rather than leaving them inside the bond pad.

``transducer`` is expensive, so everything here runs on a two-row :func:`meander_path` and
leans on the ``@gf.cell`` cache to share the builds.
"""

import warnings
from functools import partial
from pathlib import Path

import gdsfactory as gf
import numpy as np
import pytest

from layout.core.layers import Layers
from layout.core.text import text
from layout.devices.couplers import directional_coupler, y_junction
from layout.devices.meanders import meander_path
from layout.superconducting.microwave import klopfenstein_taper, klopfenstein_widths
from layout.superconducting.transducers import _arc_pair, _converge, transducer
from tests.helpers import assert_has_ports, assert_valid_component

# transducer() and klopfenstein_taper() defaults, spelled out because the tests measure against them.
WIRE_WIDTH = 0.2
GROUND_WIDTH = 1.0
GROUND_GAP = 11.0
WG_WIDTH = 1.0
SLAB_WIDTH = 15.0
GAP = (GROUND_GAP - WIRE_WIDTH) / 2
PAD = (300.0, 200.0)
TAPER_LENGTH = 1000.0
TRANSITION_LENGTH = 100.0
RUN = TAPER_LENGTH + TRANSITION_LENGTH + PAD[0]
COUPLER_WIDTH = 0.8
TEXT_HEIGHT = 50.0
TAPER_CSV = Path(__file__).parents[2] / "tapeout/ichr/Klopfenstein_15um_GDS_coordinates.csv"

ROW = 1700.0
PIECES = meander_path(length=ROW, n_segments=2, lead_length=RUN, lead_radius=300, lead_offset=900)
PATH = gf.Path(np.vstack([PIECES[0].points, *(p.points[1:] for p in PIECES[1:])]))
SMALL = {"path": PIECES}

# Which pad each optical port belongs to, for a 1x2 and a 2x2 coupler.
PAIRS = {
    y_junction: {"o1": "e1", "o2": "e2"},
    directional_coupler: {"o1": "e1", "o2": "e1", "o3": "e2", "o4": "e2"},
    None: {"o1": "e1", "o2": "e1", "o3": "e2", "o4": "e2"},
}


def _region(component, layer, box=None, merge=True):
    """Flattened geometry of one layer, as a ``kdb.Region``.

    ``box`` is a micron-space ``(x1, y1, x2, y2)`` window; clipping at the shape iterator
    keeps the probes off the shield's twenty thousand tethers.
    """
    index, cell = gf.get_layer(layer), component.kdb_cell
    if box is None:
        region = gf.kdb.Region(cell.begin_shapes_rec(index))
    else:
        clip = gf.kdb.Region(gf.kdb.DBox(*box).to_itype(component.kcl.dbu))
        region = gf.kdb.Region(cell.begin_shapes_rec_touching(index, clip.bbox())) & clip
    return region.merged() if merge else region


def _area_in(component, layer, box):
    """Drawn area of ``layer`` inside a micron-space ``(x1, y1, x2, y2)`` box."""
    return _region(component, layer, box).area() * component.kcl.dbu**2


def _strip(component, layer, box):
    """``(bottom, top)`` of every disjoint shape of ``layer`` inside a narrow probe box.

    Cutting a vertical slice through the meander reads the drawn cross section straight
    off the geometry.
    """
    dbu = component.kcl.dbu
    cut = _region(component, layer, box)
    return sorted((p.bbox().to_dtype(dbu).bottom, p.bbox().to_dtype(dbu).top) for p in cut.each())


def _pad_frame(port):
    """Unit vectors out of a pad's end and to its left."""
    a = np.radians(port.orientation)
    return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])


def _pad_box(component, pad, back, across):
    """Box ``back`` = (near, far) microns inside a pad's end, ``across`` = (lo, hi) to its left."""
    port = component.ports[pad]
    out, left = _pad_frame(port)
    corners = [np.asarray(port.center) - b * out + t * left for b in back for t in across]
    return (*np.min(corners, axis=0), *np.max(corners, axis=0))


def _cut(component, layer, pad, back, half=400.0):
    """Spans of ``layer`` across a pad's axis ``back`` microns inside its end, as left offsets."""
    port = component.ports[pad]
    left = _pad_frame(port)[1]
    box = _pad_box(component, pad, (back - 0.05, back + 0.05), (-half, half))
    dbu = component.kcl.dbu
    spans = []
    for p in _region(component, layer, box).each():
        b = p.bbox().to_dtype(dbu)
        ends = [
            float(np.dot(np.subtract(q, port.center), left))
            for q in ((b.left, b.bottom), (b.right, b.top))
        ]
        spans.append(tuple(sorted(ends)))
    return sorted(spans)


def _pad_gap(component, pad):
    """Signal-to-ground gap at a pad, read off the drawn metal just inside its end."""
    spans = _cut(component, Layers.metal1, pad, 0.5)
    signal = next(i for i, (b, t) in enumerate(spans) if b < 0 < t)
    return spans[signal + 1][0] - spans[signal][1]


def _guides_at_pad(component, pad, pad_width=PAD[1], gap=GAP):
    """Probe boxes on the two gap centerlines, reaching 20 microns back inside a pad."""
    offset = pad_width / 2 + gap / 2
    return [_pad_box(component, pad, (0, 20), (o - 0.4, o + 0.4)) for o in (offset, -offset)]


class TestPortContract:
    """Two pads, and the outputs past each: one per 1x2 coupler, two per 2x2 or none."""

    @pytest.mark.parametrize("coupler_spec", list(PAIRS))
    def test_the_component_exposes_two_electrical_and_one_optical_port_per_coupler_arm(
        self, subtests, coupler_spec
    ):
        c = transducer(**SMALL, coupler_spec=coupler_spec)
        pairs = PAIRS[coupler_spec]
        assert_valid_component(c)
        assert_has_ports(c, "e1", "e2", *pairs)

        with subtests.test("the electrical ports terminate the bond pads"):
            for name in ("e1", "e2"):
                assert c.ports[name].port_type == "electrical"
                assert c.ports[name].width == pytest.approx(PAD[1])

        with subtests.test("the optical ports are the couplers' own guides, or the guides"):
            for name in pairs:
                assert c.ports[name].port_type == "optical"
                width = WG_WIDTH if coupler_spec is None else COUPLER_WIDTH
                assert c.ports[name].width == pytest.approx(width)

        with subtests.test("each output lies past its pad, to the pad's right"):
            for optical, pad in pairs.items():
                out, left = _pad_frame(c.ports[pad])
                offset = np.subtract(c.ports[optical].center, c.ports[pad].center)
                assert np.dot(offset, out) > 0
                assert np.dot(offset, left) < -PAD[1] / 2

        with subtests.test("each output turns right off its pad"):
            for optical, pad in pairs.items():
                assert c.ports[optical].orientation % 360 == pytest.approx(
                    (c.ports[pad].orientation - 90) % 360
                )


class TestWaveguidesInTheCoplanarGap:
    """The guides run down the middle of the signal-ground gap, so they clear the metal."""

    def test_the_pad_holds_the_taper_gap_by_default(self, subtests):
        c = transducer(**SMALL)
        for pad in ("e1", "e2"):
            with subtests.test(pad=pad):
                assert _pad_gap(c, pad) == pytest.approx(GAP, abs=0.01)

    def test_the_guides_are_drawn_and_the_metal_is_not_on_top_of_them(self, subtests):
        """A probe box on each gap centerline inside the pad holds waveguide and no ``metal1``."""
        c = transducer(**SMALL)
        for pad in ("e1", "e2"):
            for box in _guides_at_pad(c, pad):
                with subtests.test(pad=pad, box=box):
                    assert _area_in(c, Layers.wg, box) == pytest.approx(16.0)
                    assert _area_in(c, Layers.metal1, box) == 0.0


class TestTaperSpecTracking:
    """``taper_spec`` is measured with :func:`klopfenstein_widths` to place everything else."""

    def test_a_reshaped_pad_drags_the_waveguides_out_with_it(self, subtests):
        """A partial that widens the pad and its gap moves the gap centerline the guides follow."""
        pad, pad_gap = (600.0, 400.0), 100.0
        spec = partial(klopfenstein_taper, pad=pad, pad_gap=pad_gap)
        c = transducer(taper_spec=spec, **SMALL)
        assert_valid_component(c)

        with subtests.test("the pads are drawn at the requested width and gap"):
            for name in ("e1", "e2"):
                assert c.ports[name].width == pytest.approx(pad[1])
                assert _pad_gap(c, name) == pytest.approx(pad_gap, abs=0.01)

        with subtests.test("so no guide ends up buried in the signal pad"):
            for name in ("e1", "e2"):
                for box in _guides_at_pad(c, name, pad_width=pad[1], gap=pad_gap):
                    assert _area_in(c, Layers.wg, box) == pytest.approx(16.0)
                    assert _area_in(c, Layers.metal1, box) == 0.0


class TestSweep:
    """The cross section, tapers included, swept along whatever path is handed in."""

    def test_the_pads_sit_at_the_ends_of_the_path_facing_out(self, subtests):
        c = transducer(**SMALL)
        for name, point, facing in [
            ("e1", PATH.points[0], PATH.start_angle + 180),
            ("e2", PATH.points[-1], PATH.end_angle),
        ]:
            with subtests.test(pad=name):
                assert tuple(c.ports[name].center) == pytest.approx(tuple(point), abs=1e-3)
                assert c.ports[name].orientation % 360 == pytest.approx(facing % 360)

    def test_the_wire_is_the_path_less_its_two_tapers(self):
        assert transducer(**SMALL).info["length"] == pytest.approx(PATH.length() - 2 * RUN)

    def test_a_straight_path_is_a_straight_wire(self, subtests):
        """The wire between the tapers is one straight trace on the x axis."""
        c = transducer(path=gf.path.straight(2 * RUN + 500))
        assert_valid_component(c)
        dbu = c.kcl.dbu
        signal = _region(c, Layers.metal1, (RUN + 10, -1, RUN + 490, 1)).bbox().to_dtype(dbu)

        with subtests.test("the wire is the signal trace between the tapers"):
            assert c.info["length"] == pytest.approx(500)
            assert (signal.bottom, signal.top) == pytest.approx((-WIRE_WIDTH / 2, WIRE_WIDTH / 2))

        with subtests.test("and the pads face out along it"):
            assert tuple(c.ports["e1"].center) == pytest.approx((0.0, 0.0))
            assert tuple(c.ports["e2"].center) == pytest.approx((2 * RUN + 500, 0.0))
            assert [c.ports[n].orientation % 360 for n in ("e1", "e2")] == [180, 0]

    def test_a_taper_on_a_bend_keeps_its_guides_off_the_metal(self, subtests):
        """The first taper runs round a quarter turn; nothing optical lands on the metal."""
        path = gf.path.straight(400) + gf.path.arc(radius=600, angle=90) + gf.path.straight(2500)
        path.move((0, 0), (2000, 2000))
        c = transducer(path=path)
        assert_valid_component(c)
        dbu = c.kcl.dbu
        wg, metal = _region(c, Layers.wg), _region(c, Layers.metal1)

        with subtests.test("no guide overlaps the metal"):
            assert (wg & metal).is_empty()
        with subtests.test("and none comes within a micron of it"):
            assert wg.separation_check(metal, round(1 / dbu)).is_empty()

    def test_the_drawn_cross_section_puts_each_guide_in_the_middle_of_its_gap(self, subtests):
        """A vertical cut through both rows, read off the metal, the waveguides and the shield.

        The optical mode has to sit as far from the nanowire as from the ground, so the
        guide belongs at the center of the coplanar gap, not at either edge of it.
        """
        c = transducer(**SMALL)
        window = (499.5, -400.0, 500.5, 400.0)  # on the rows, clear of both leads
        metal = _strip(c, Layers.metal1, window)
        waveguides = _strip(c, Layers.wg, window)
        shield = _strip(c, Layers.wg_doubleetch, window)

        signal_edge = WIRE_WIDTH / 2
        ground_edge = signal_edge + GAP
        rows = [(b + t) / 2 for b, t in metal if t - b == pytest.approx(WIRE_WIDTH)]

        with subtests.test("the cut crosses both meander rows"):
            assert len(rows) == 2

        for row in rows:

            def near(spans, row=row):
                """One row's share of the cut, as offsets from the wire's centerline."""
                return sorted((b - row, t - row) for b, t in spans if abs((b + t) / 2 - row) < 30)

            with subtests.test(row=row, layer="metal1"):
                assert np.ravel(near(metal)) == pytest.approx(
                    [
                        -ground_edge - GROUND_WIDTH,
                        -ground_edge,
                        -signal_edge,
                        signal_edge,
                        ground_edge,
                        ground_edge + GROUND_WIDTH,
                    ]
                )

            with subtests.test(row=row, layer="wg"):
                guides = near(waveguides)
                assert [t - b for b, t in guides] == pytest.approx([WG_WIDTH, WG_WIDTH])
                assert [(b + t) / 2 for b, t in guides] == pytest.approx(
                    [-(signal_edge + ground_edge) / 2, (signal_edge + ground_edge) / 2]
                )

            with subtests.test(row=row, layer="wg_doubleetch"):
                assert min(min(abs(b), abs(t)) for b, t in near(shield)) == pytest.approx(
                    SLAB_WIDTH / 2, abs=1e-3
                )

    def test_the_tapers_keep_the_guides_centered_and_the_shield_set_off(self, subtests):
        """A cut halfway along each taper, checked against itself rather than known widths."""
        c = transducer(**SMALL)
        offset = SLAB_WIDTH / 2 - (WIRE_WIDTH + GAP) / 2

        for pad in ("e1", "e2"):
            back = PAD[0] + TRANSITION_LENGTH + TAPER_LENGTH / 2
            metal, guides, shield = (
                _cut(c, layer, pad, back, half=100)
                for layer in (Layers.metal1, Layers.wg, Layers.wg_doubleetch)
            )

            with subtests.test(taper=pad, check="a signal trace between two grounds"):
                assert len(metal) == 3
                assert len(guides) == 2

            ground_low, signal, ground_high = metal
            gaps = [(ground_low[1], signal[0]), (signal[1], ground_high[0])]
            with subtests.test(taper=pad, check="each guide is midway across its gap"):
                for guide, edges in zip(guides, gaps):
                    assert (guide[0] + guide[1]) / 2 == pytest.approx(sum(edges) / 2, abs=0.05)

            with subtests.test(taper=pad, check="the shield starts a fixed distance outside"):
                for guide, sign in zip(guides, (-1, 1)):
                    edge = (guide[0] + guide[1]) / 2 + sign * offset
                    nearest = min(min(abs(b - edge), abs(t - edge)) for b, t in shield)
                    assert nearest < 0.05, edge

    def test_the_shield_stops_before_the_pads(self, subtests):
        c = transducer(**SMALL)
        for pad in ("e1", "e2"):
            with subtests.test(pad=pad):
                box = _pad_box(c, pad, (0, PAD[0]), (-260, 260))
                assert _area_in(c, Layers.wg_doubleetch, box) == 0.0


class TestPieces:
    """A path handed in as pieces draws the same device, the bare-wire pieces as shared cells."""

    def test_the_pieces_draw_what_the_joined_path_draws(self, subtests):
        pieces, joined = transducer(**SMALL), transducer(path=PATH)
        for layer in (Layers.metal1, Layers.wg):
            with subtests.test(layer=layer.name, check="differences are under 10 nm wide"):
                xor = _region(pieces, layer) ^ _region(joined, layer)
                assert xor.sized(-round(0.005 / pieces.kcl.dbu)).is_empty()

    def test_shield_leads_false_leaves_the_first_and_last_pieces_bare(self, subtests):
        bare = transducer(**SMALL, shield_leads=False)
        full = transducer(**SMALL)
        lead = PIECES[0].points
        box = (*(lead.min(axis=0) + (0, 60)), *lead.max(axis=0))  # clear of the first row's shield
        with subtests.test("no shield along the leads"):
            assert _area_in(bare, Layers.wg_doubleetch, box) == 0.0
            assert _area_in(full, Layers.wg_doubleetch, box) > 0.0
        with subtests.test("the rows keep theirs"):
            x0, x1 = -ROW / 4, ROW / 4
            assert _area_in(bare, Layers.wg_doubleetch, (x0, -400, x1, 400)) == pytest.approx(
                _area_in(full, Layers.wg_doubleetch, (x0, -400, x1, 400))
            )

    def test_congruent_rows_share_one_cell(self):
        path = meander_path(
            length=ROW, n_segments=6, lead_length=RUN, lead_radius=300, lead_offset=900
        )
        c = transducer(path=path)
        rows = [
            i
            for i in c.insts
            if i.cell.name.startswith("_wire_piece") and i.cell.dbbox().width() >= ROW
        ]
        assert len(rows) >= 4
        assert len({i.cell.name for i in rows}) == 1


class TestConverge:
    """The S-bends into a coupler, one arm bowed to carry an exact extra length."""

    @pytest.mark.parametrize("extra", [0.0, 25.0, 128.0, 228.0])
    def test_the_bowed_arm_is_exactly_extra_longer_and_no_arc_is_tight(self, subtests, extra):
        step, radius = 6.55, 100.0
        run, bow = _converge(step, radius, extra)
        plain, plain_radius = _arc_pair(step, run)
        bowed = _arc_pair(bow, run / 2)[0] + _arc_pair(step + bow, run / 2)[0] if extra else plain
        with subtests.test("the extra length is the one asked for"):
            assert bowed - plain == pytest.approx(extra, abs=1e-6)
        with subtests.test("no arc is tighter than the radius"):
            assert plain_radius >= radius - 1e-6
            if extra:
                assert min(_arc_pair(bow, run / 2)[1], _arc_pair(step + bow, run / 2)[1]) >= radius


class TestTabulatedTaper:
    """The tabulated profile's jump into the pad is filleted, inside the gap."""

    def test_the_guides_stay_a_micron_clear_of_the_metal(self, subtests):
        spec = partial(klopfenstein_taper, filename=TAPER_CSV)
        x = klopfenstein_widths(filename=TAPER_CSV)[0]
        path = meander_path(length=3000, n_segments=2, lead_length=x[-1], lead_offset=600)
        c = transducer(path=path, ground_width=15, ground_gap=11.4, taper_spec=spec)
        dbu = c.kcl.dbu
        wg, metal = _region(c, Layers.wg), _region(c, Layers.metal1)

        with subtests.test("no guide overlaps the metal"):
            assert (wg & metal).is_empty()
        with subtests.test("and none comes within a micron of it, fillets included"):
            assert wg.separation_check(metal, round(1 / dbu)).is_empty()
        with subtests.test("the interferometer is one unbroken piece, coupler to coupler"):
            assert sum(1 for p in wg.each() if p.bbox().width() * dbu > 3000) == 1


class TestDieLabels:
    """The part says what it is, so a die can be traced back to what was drawn."""

    LEGEND = {"legends": ((0.0, 3000.0),)}

    def _lowest_legend(self, component):
        """Merged ``metal1`` glyphs of the bottom-most legend line above the device."""
        dbu = component.kcl.dbu
        legend_floor = round((self.LEGEND["legends"][0][1] - 500) / dbu)  # clear of the device
        glyphs = [
            p
            for p in _region(component, Layers.metal1, merge=False).each()
            if p.bbox().height() <= round(TEXT_HEIGHT / dbu) and p.bbox().bottom > legend_floor
        ]
        floor = min(p.bbox().bottom for p in glyphs)
        line = gf.kdb.Region()
        for polygon in glyphs:
            if polygon.bbox().bottom < floor + round(TEXT_HEIGHT / dbu):
                line.insert(polygon)
        return line.merged()

    def test_the_length_legend_reports_the_wire_that_was_drawn(self, subtests):
        """``l=`` is the drawn length, to the same rounding the die carries."""
        c = transducer(**SMALL, **self.LEGEND)
        drawn = self._lowest_legend(c)
        expected = _region(
            text(
                f"l={c.info['length'] / 1000:.0f}mm",
                size=TEXT_HEIGHT,
                justify="center",
                layer=Layers.metal1,
            ),
            Layers.metal1,
        )

        with subtests.test("the glyphs are the ones that legend renders to"):
            shift = drawn.bbox().center() - expected.bbox().center()
            assert (drawn ^ expected.transformed(gf.kdb.Trans(shift))).is_empty()

        with subtests.test("and a legend for a different length would not match"):
            other = _region(
                text("l=1.23mm", size=TEXT_HEIGHT, justify="center", layer=Layers.metal1),
                Layers.metal1,
            )
            shift = drawn.bbox().center() - other.bbox().center()
            assert not (drawn ^ other.transformed(gf.kdb.Trans(shift))).is_empty()

    def test_a_label_adds_one_more_legend_line_and_nothing_else(self, subtests):
        """``label`` is drawn on ``metal1`` above the rest; the device is untouched."""
        label = "Q7"
        c = transducer(label=label, **SMALL, **self.LEGEND)
        reference = transducer(**SMALL, **self.LEGEND)
        glyphs = _region(
            text(label, size=TEXT_HEIGHT, justify="center", layer=Layers.metal1), Layers.metal1
        )

        extra = _region(c, Layers.metal1) - _region(reference, Layers.metal1)

        with subtests.test("what the label adds is exactly its own glyphs"):
            shift = extra.bbox().center() - glyphs.bbox().center()
            assert (extra ^ glyphs.transformed(gf.kdb.Trans(shift))).is_empty()

        with subtests.test("and it sits above the legend lines the part always carries"):
            assert extra.bbox().bottom > self._lowest_legend(reference).bbox().top


class TestFoldWarnings:
    """Paths that would draw the cross section onto itself warn; the drawing goes ahead."""

    def test_a_taper_round_a_bend_tighter_than_its_half_width_warns(self):
        path = gf.path.arc(radius=200, angle=-90) + gf.path.straight(4000)
        path.move((0, 0), (3000, 3000))
        with pytest.warns(UserWarning, match="folds the inner edge"):
            transducer(path=path)

    def test_bulbs_closer_than_the_cross_section_warn(self):
        path = meander_path(length=2000, pitch=100, radius=100, n_segments=4, lead_length=RUN)
        with pytest.warns(UserWarning, match="onto itself"):
            transducer(path=path, ground_width=30)

    def test_the_default_meander_does_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            transducer(**SMALL)
        assert not [w for w in caught if "transducer:" in str(w.message)]


class TestImpossibleGeometries:
    """Geometries that cannot be drawn, refused up front."""

    def test_a_path_too_short_for_its_tapers_is_refused(self):
        with pytest.raises(ValueError, match="cannot hold two"):
            transducer(path=gf.path.straight(2 * RUN))

    def test_a_slab_that_lands_the_shield_on_the_guides_is_refused(self):
        with pytest.raises(ValueError, match="puts the shield on the waveguides"):
            transducer(**SMALL, slab_width=GAP + WIRE_WIDTH + WG_WIDTH)

    def test_a_tabulated_taper_must_end_on_the_wire(self, subtests, tmp_path):
        """A ``filename`` taper is drawn as is, so its narrow end has to be the wire's."""
        path = tmp_path / "profile.csv"
        path.write_text("x,width,gap,ground\n0,200,8,150\n300,200,8,150\n1000,0.2,5.4,1\n")
        spec = partial(klopfenstein_taper, filename=path)

        straight = gf.path.straight(2500)

        with subtests.test("a different ground is refused"):
            with pytest.raises(ValueError, match="does not match the wire"):
                transducer(path=straight, taper_spec=spec, ground_width=15)

        with subtests.test("a matching file builds, its pad at the start of the path"):
            c = transducer(path=straight, taper_spec=spec)
            assert_valid_component(c)
            assert c.info["length"] == pytest.approx(500)
            assert _area_in(c, Layers.metal1, (0, -1, 299, 1)) == pytest.approx(299 * 2, rel=1e-3)
