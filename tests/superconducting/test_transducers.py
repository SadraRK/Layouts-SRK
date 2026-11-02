"""
Tests for :mod:`layout.superconducting.transducers`.

The transducer is measured, not just built: the reported wire length is checked against
the drawn metal, the arms against the meander row they have to fit in, and the two optical
waveguides against the coplanar gap they are supposed to thread. The taper is only handed
to the component as a spec, so the tests also pin that a reshaped spec drags the
waveguides and the shield along with it rather than leaving them inside the bond pad.

``transducer`` is expensive, so everything here runs at ``n_segments=2`` with a short
meander and leans on the ``@gf.cell`` cache to share the builds.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
import pytest

from layout.core.layers import Layers
from layout.core.text import text
from layout.superconducting.microwave import klopfenstein_taper
from layout.superconducting.transducers import transducer
from tests.helpers import assert_has_ports, assert_valid_component

SMALL = dict(n_segments=2, meander_length=1700)

# transducer() defaults, spelled out because the tests measure against them.
WIRE_WIDTH = 0.2
GROUND_WIDTH = 1.0
GROUND_GAP = 11.0
WG_WIDTH = 1.0
PAD_GAP = 100.0
PAD = (300.0, 200.0)
TEXT_HEIGHT = 50.0

# Which pad each optical port belongs to.
PAIRS = {"o1": "e1", "o2": "e1", "o3": "e2", "o4": "e2"}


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


def _behind(port, depth=20.0, half_width=0.4):
    """Box reaching ``depth`` back along a port's axis, narrower than the waveguide."""
    forward = np.cos(np.radians(port.orientation))
    x0, x1 = (port.x - depth, port.x) if forward > 0 else (port.x, port.x + depth)
    return (x0, port.y - half_width, x1, port.y + half_width)


def _strip(component, layer, box):
    """``(bottom, top)`` of every disjoint shape of ``layer`` inside a narrow probe box.

    Cutting a vertical slice through the meander reads the drawn cross section straight
    off the geometry.
    """
    dbu = component.kcl.dbu
    cut = _region(component, layer, box)
    return sorted((p.bbox().to_dtype(dbu).bottom, p.bbox().to_dtype(dbu).top) for p in cut.each())


def _meander_traces(component):
    """The three ``metal1`` polygons extruded along the meander, wire first.

    They are the only ones spanning the full height of the serpentine; the wire is the
    thinnest of the three, so sorting the trio by area names all of them.
    """
    dbu = component.kcl.dbu
    polygons = list(_region(component, Layers.metal1, merge=False).each())
    tallest = sorted(polygons, key=lambda p: -p.bbox().height())[:3]
    return sorted(tallest, key=lambda p: p.area())


class TestPortContract:
    """Two pads and four fibers, in the pairing the component promises."""

    def test_the_component_exposes_two_electrical_and_four_optical_ports(self, subtests):
        c = transducer(**SMALL)
        assert_valid_component(c)
        assert_has_ports(c, "e1", "e2", "o1", "o2", "o3", "o4")

        with subtests.test("the electrical ports terminate the bond pads"):
            for name in ("e1", "e2"):
                assert c.ports[name].port_type == "electrical"
                assert c.ports[name].width == pytest.approx(PAD[1])

        with subtests.test("the optical ports are single waveguides"):
            for name in PAIRS:
                assert c.ports[name].port_type == "optical"
                assert c.ports[name].width == pytest.approx(WG_WIDTH)

        with subtests.test("each pad carries one waveguide either side of it"):
            for pad in ("e1", "e2"):
                offsets = sorted(
                    c.ports[o].y - c.ports[pad].y for o, p in PAIRS.items() if p == pad
                )
                assert offsets[0] == pytest.approx(-offsets[1])

        with subtests.test("a waveguide leaves the chip the same way its pad does"):
            for optical, pad in PAIRS.items():
                assert c.ports[optical].orientation % 360 == pytest.approx(
                    c.ports[pad].orientation % 360
                )
                assert c.ports[optical].x == pytest.approx(c.ports[pad].x)


class TestWaveguidesInTheCoplanarGap:
    """The guides run down the middle of the signal-ground gap, so they clear the metal."""

    def test_they_sit_at_the_center_of_the_pad_gap(self, subtests):
        """Half the pad width plus half ``pad_gap`` -- the gap centerline, not the pad edge."""
        c = transducer(**SMALL)
        expected = PAD[1] / 2 + PAD_GAP / 2

        for optical, pad in PAIRS.items():
            with subtests.test(port=optical):
                assert abs(c.ports[optical].y - c.ports[pad].y) == pytest.approx(expected)

    def test_the_guides_are_drawn_and_the_metal_is_not_on_top_of_them(self, subtests):
        """A probe box reaching back along each guide holds waveguide and no ``metal1``."""
        c = transducer(**SMALL)

        for optical in PAIRS:
            box = _behind(c.ports[optical])
            with subtests.test(port=optical):
                assert _area_in(c, Layers.wg, box) == pytest.approx(16.0)
                assert _area_in(c, Layers.metal1, box) == 0.0


class TestTaperSpecTracking:
    """``taper_spec`` is measured with :func:`klopfenstein_widths` to place everything else."""

    def test_a_reshaped_pad_drags_the_waveguides_out_with_it(self, subtests):
        """A partial that widens the pad has to move the gap centerline the guides follow."""
        pad = (600.0, 400.0)
        c = transducer(taper_spec=partial(klopfenstein_taper, pad=pad), **SMALL)
        assert_valid_component(c)

        with subtests.test("the pads are drawn at the requested width"):
            for name in ("e1", "e2"):
                assert c.ports[name].width == pytest.approx(pad[1])

        with subtests.test("and the guides move out to the new gap centerline"):
            expected = pad[1] / 2 + PAD_GAP / 2
            assert expected == pytest.approx(250.0)
            for optical, electrical in PAIRS.items():
                assert abs(c.ports[optical].y - c.ports[electrical].y) == pytest.approx(expected)

        with subtests.test("so no guide ends up buried in the signal pad"):
            for optical in PAIRS:
                box = _behind(c.ports[optical])
                assert _area_in(c, Layers.wg, box) == pytest.approx(16.0)
                assert _area_in(c, Layers.metal1, box) == 0.0

    def test_layer_leaves_the_profile_unchanged(self, subtests):
        """``layer`` draws the taper but never reaches the impedance solver."""
        c = transducer(taper_spec=partial(klopfenstein_taper, layer=(2, 0)), **SMALL)
        reference = transducer(**SMALL)
        assert_valid_component(c)

        with subtests.test("the same geometry comes out, layer for layer"):
            assert c.dbbox() == reference.dbbox()
            for layer in (Layers.metal1, Layers.wg):
                drawn = _region(c, layer, merge=False)
                expected = _region(reference, layer, merge=False)
                assert (drawn.count(), drawn.area(), drawn.bbox()) == (
                    expected.count(),
                    expected.area(),
                    expected.bbox(),
                ), layer

        with subtests.test("and the taper is still drawn on metal1"):
            assert _region(c, (2, 0)).is_empty()


class TestMeanderGeometry:
    """The drawn serpentine, measured off the metal rather than recomputed."""

    def test_each_taper_is_squeezed_into_exactly_one_meander_row(self):
        """The arms are rows of the same serpentine, so each spans ``meander_length`` in x.

        Six traces -- signal and two grounds, twice -- land on exactly that span; the only
        wider ``metal1`` is the meander extrusion itself, which carries the turns.
        """
        c = transducer(**SMALL)
        dbu = c.kcl.dbu
        spans = np.array(
            [p.bbox().to_dtype(dbu).width() for p in _region(c, Layers.metal1, merge=False).each()]
        )

        assert np.count_nonzero(np.isclose(spans, SMALL["meander_length"])) == 6
        assert np.count_nonzero(spans > SMALL["meander_length"] + 1e-9) == 3

    def test_the_drawn_cross_section_puts_each_guide_in_the_middle_of_its_gap(self, subtests):
        """A vertical cut through the meander, read off the metal, the waveguides and the shield.

        The optical mode has to sit as far from the nanowire as from the ground, so the
        guide belongs at the center of the coplanar gap, not at either edge of it.
        """
        c = transducer(**SMALL)
        window = (-0.5, -400.0, 0.5, 400.0)  # inside the rows, clear of the two arms
        metal = _strip(c, Layers.metal1, window)
        waveguides = _strip(c, Layers.wg, window)
        shield = _strip(c, Layers.wg_doubleetch, window)

        gap = (GROUND_GAP - WIRE_WIDTH) / 2
        signal_edge = WIRE_WIDTH / 2
        ground_edge = signal_edge + gap
        rows = [(b + t) / 2 for b, t in metal if t - b == pytest.approx(WIRE_WIDTH)]

        with subtests.test("the cut crosses both meander rows"):
            assert len(rows) == 2

        for row in rows:

            def near(spans, row=row):
                """One row's share of the cut, as offsets from the wire's centerline."""
                return sorted((b - row, t - row) for b, t in spans if abs((b + t) / 2 - row) < 20)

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
                # The shield breaks out at the ground's outer edge and never inside it.
                assert min(min(abs(b), abs(t)) for b, t in near(shield)) == pytest.approx(
                    ground_edge + GROUND_WIDTH
                )

    def test_the_arms_keep_the_same_cross_section_as_the_taper_opens(self, subtests):
        """A cut through an arm, checked against itself rather than against known widths.

        Wherever the taper has got to, the guides still have to sit at the middle of the
        gap and the shield on the outside of the ground.
        """
        c = transducer(**SMALL)

        for pad in ("e1", "e2"):
            port = c.ports[pad]
            # Halfway along the arm, where the taper is neither at the wire nor at the pad.
            x = port.x - np.cos(np.radians(port.orientation)) * SMALL["meander_length"] / 2
            window = (x - 0.5, port.y - 100, x + 0.5, port.y + 100)
            metal = [(b - port.y, t - port.y) for b, t in _strip(c, Layers.metal1, window)]
            guides = [(b - port.y, t - port.y) for b, t in _strip(c, Layers.wg, window)]
            shield = [(b - port.y, t - port.y) for b, t in _strip(c, Layers.wg_doubleetch, window)]

            with subtests.test(arm=pad, check="a signal trace between two grounds"):
                assert len(metal) == 3
                assert len(guides) == 2

            ground_low, signal, ground_high = metal
            with subtests.test(arm=pad, check="the cross section is symmetric about the axis"):
                assert signal[0] == pytest.approx(-signal[1], abs=0.01)
                assert ground_low == pytest.approx((-ground_high[1], -ground_high[0]), abs=0.01)

            gaps = [(ground_low[1], -signal[1]), (signal[1], ground_high[0])]
            with subtests.test(arm=pad, check="each guide is midway across its gap"):
                for guide, edges in zip(guides, gaps):
                    assert (guide[0] + guide[1]) / 2 == pytest.approx(sum(edges) / 2, abs=0.05)

            with subtests.test(arm=pad, check="the shield starts at the ground's outer edge"):
                for edge in (ground_low[0], ground_high[1]):
                    nearest = min(min(abs(b - edge), abs(t - edge)) for b, t in shield)
                    assert nearest < 0.2, edge

    def test_the_reported_length_is_the_drawn_wire(self, subtests):
        """``info["length"]`` is checked against the metal, not against the formula.

        A centered section extrudes to exactly ``width * length``, and the two ground
        sections sit at equal and opposite offsets so their curvature corrections cancel.
        """
        c = transducer(**SMALL)
        dbu = c.kcl.dbu
        wire, *grounds = _meander_traces(c)
        length = c.info["length"]

        with subtests.test("the wire polygon is the length times its width"):
            assert wire.area() * dbu**2 == pytest.approx(WIRE_WIDTH * length, rel=1e-5)

        with subtests.test("and the two grounds run alongside it"):
            assert sum(g.area() for g in grounds) * dbu**2 == pytest.approx(
                2 * GROUND_WIDTH * length, rel=1e-5
            )

        with subtests.test("the meander is much longer than one row"):
            assert length > 3 * SMALL["meander_length"]

    def test_the_meander_is_centered_on_the_origin(self, subtests):
        """An even ``n_segments`` puts both wide turns on one side; the start is offset for it."""
        for n_segments in (2, 3):
            c = transducer(**{**SMALL, "n_segments": n_segments})
            center = _meander_traces(c)[0].bbox().to_dtype(c.kcl.dbu).center()
            with subtests.test(n_segments=n_segments):
                assert (center.x, center.y) == pytest.approx((0.0, 0.0), abs=0.01)


class TestDieLabels:
    """The part says what it is, so a die can be traced back to what was drawn."""

    def _lowest_legend(self, component):
        """Merged ``metal1`` glyphs of the bottom-most legend line above the device."""
        dbu = component.kcl.dbu
        glyphs = [
            p
            for p in _region(component, Layers.metal1, merge=False).each()
            if p.bbox().height() <= round(TEXT_HEIGHT / dbu)
        ]
        floor = min(p.bbox().bottom for p in glyphs)
        line = gf.kdb.Region()
        for polygon in glyphs:
            if polygon.bbox().bottom < floor + round(TEXT_HEIGHT / dbu):
                line.insert(polygon)
        return line.merged()

    def test_the_length_legend_reports_the_wire_that_was_drawn(self, subtests):
        """``l=`` is the drawn length, to the same rounding the die carries."""
        c = transducer(**SMALL)
        drawn = self._lowest_legend(c)
        expected = _region(
            text(
                f"l={c.info['length'] / 1000:.2f}mm",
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
        c = transducer(label=label, **SMALL)
        reference = transducer(**SMALL)
        glyphs = _region(
            text(label, size=TEXT_HEIGHT, justify="center", layer=Layers.metal1), Layers.metal1
        )

        extra = _region(c, Layers.metal1) - _region(reference, Layers.metal1)

        with subtests.test("what the label adds is exactly its own glyphs"):
            shift = extra.bbox().center() - glyphs.bbox().center()
            assert (extra ^ glyphs.transformed(gf.kdb.Trans(shift))).is_empty()

        with subtests.test("and it sits above the legend lines the part always carries"):
            assert extra.bbox().bottom > self._lowest_legend(reference).bbox().top


class TestImpossibleGeometries:
    """The two ways the serpentine cannot be assembled, both refused up front."""

    def test_a_meander_shorter_than_the_taper_overhead_is_refused(self, subtests):
        """The transition and pad ride outside ``length``, so they bound ``meander_length``."""
        overhead = 100 + PAD[0]  # transition_length + pad length

        with subtests.test("the message names the overhead the taper actually carries"):
            with pytest.raises(ValueError, match=rf"{overhead:.1f} um of transition and pad"):
                transducer(n_segments=1, meander_length=overhead)

        with subtests.test("and anything shorter is refused too"):
            with pytest.raises(ValueError, match="cannot be squeezed into one meander"):
                transducer(n_segments=1, meander_length=overhead / 2)

    def test_an_end_radius_that_lands_the_arm_on_a_row_is_refused(self, subtests):
        """The turn onto an arm has to clear a whole meander row, shield included."""
        with subtests.test("too tight and the arm sits on the row below"):
            with pytest.raises(ValueError, match="onto a meander row"):
                transducer(**{**SMALL, "end_radius": 100})

        with subtests.test("the default opens out far enough"):
            assert_valid_component(transducer(**SMALL))
