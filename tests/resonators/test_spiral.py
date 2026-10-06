"""Tests for layout.resonators.spiral."""

import numpy as np
import pytest
import gdsfactory as gf
from gdsfactory import kdb

from layout.resonators.spiral import spiral_ring
from layout.core.layers import Layers
from tests.helpers import assert_valid_component


def _region(c, layer=Layers.wg):
    """Merged drawn geometry on ``layer``; ``get_polygons`` is locked on a @gf.cell."""
    return kdb.Region(c.kdb_cell.begin_shapes_rec(gf.get_layer(tuple(layer)))).merged()


def _drawn_length(c, width):
    """Centerline length of a constant-width drawn waveguide: area over width."""
    dbu = c.kcl.dbu
    return _region(c).area() * dbu * dbu / width


def _cut(c, x, region):
    """Sorted ``(ymin, ymax)`` of the material a vertical line at ``x`` crosses."""
    dbu = c.kcl.dbu
    bb = c.dbbox()
    col = int(round(x / dbu))
    slab = kdb.Region(
        kdb.Box(col, int((bb.bottom - 5) / dbu), col + 1, int((bb.top + 5) / dbu)))
    return sorted((p.bbox().bottom * dbu, p.bbox().top * dbu) for p in (region & slab).each())


def _body_cut(c, width, region=None):
    """Crossings of the vertical cut that meets the most turns square on.

    A cut that clips a bend or one of the closing routes meets the waveguide at an
    angle and reads wider than ``width``, so those cuts are dropped; a ring drawn at
    some other width leaves none at all.
    """
    region = _region(c) if region is None else region
    bb = c.dbbox()
    clean = []
    for x in np.linspace(bb.left + 0.15 * bb.width(), bb.left + 0.85 * bb.width(), 25):
        crossings = _cut(c, x, region)
        if crossings and all(abs(hi - lo - width) < 2e-3 for lo, hi in crossings):
            clean.append(crossings)
    assert clean, "no vertical cut crosses the ring as {} um of waveguide".format(width)
    return max(clean, key=len)


def _slab_bbox(c, x, region):
    """Bounding box, in microns, of the material in a thin vertical slab at ``x``."""
    dbu = c.kcl.dbu
    bb = c.dbbox()
    col = int(round(x / dbu))
    slab = kdb.Region(
        kdb.Box(col, int((bb.bottom - 5) / dbu), col + 1, int((bb.top + 5) / dbu)))
    return (region & slab).bbox().to_dtype(dbu)


def _on_metal(c, region, x, y, pad=0.05):
    """True when drawn material covers the point ``(x, y)``."""
    dbu = c.kcl.dbu
    probe = kdb.Region(kdb.Box(int((x - pad) / dbu), int((y - pad) / dbu),
                               int((x + pad) / dbu), int((y + pad) / dbu)))
    return (region & probe).area() > 0


def _bare_spiral(c, n_loops, spacing, width):
    """The plain gdsfactory spiral the ring solved its straight length for."""
    cs = gf.CrossSection(sections=[gf.Section(
        width=width, offset=0, layer=Layers.wg, port_names=("o1", "o2"))], radius=80)
    return gf.components.spiral(length=c.info["straight_length_input"],
                                spacing=spacing, cross_section=cs, n_loops=n_loops)


class TestSpiralRing:
    """layout.resonators.spiral"""

    def test_closes_into_a_single_loop(self, subtests):
        cases = (dict(n_loops=3, length_ring=20000),
                 dict(n_loops=5, length_ring=20000),
                 dict(n_loops=3, length_ring=40000, spiral_spacing=15, width_ring=1.0),
                 dict(n_loops=4, length_ring=30000, length_contact_spiral=120))
        for kwargs in cases:
            with subtests.test(**kwargs):
                c = spiral_ring(**kwargs)
                assert_valid_component(c)
                r = _region(c)
                assert r.count() == 1, "the ring is drawn in {} pieces".format(r.count())
                # A band along a closed curve is an annulus; a broken loop has no hole.
                assert next(r.each()).holes() == 1

    def test_length_matches_the_drawn_waveguide(self, subtests):
        rings = {length: spiral_ring(n_loops=3, length_ring=length,
                                     spiral_spacing=10, width_ring=1.5)
                 for length in (20000, 30000, 40000)}

        with subtests.test("the affine inversion lands on the requested length"):
            for length, c in rings.items():
                assert c.info["actual_two_spiral_length"] == pytest.approx(length, rel=1e-9)

        with subtests.test("the bookkeeping keys agree with one another"):
            for length, c in rings.items():
                assert c.info["target_two_spiral_length"] == length
                assert c.info["single_spiral_length"] == pytest.approx(
                    c.info["actual_two_spiral_length"] / 2)
                assert c.info["length"] == pytest.approx(_drawn_length(c, 1.5), rel=1e-9)
                assert c.info["length_error"] == pytest.approx(
                    c.info["actual_two_spiral_length"] - length, abs=1e-6)

        with subtests.test("and the drawn round trip is reported at any width"):
            narrow = spiral_ring(n_loops=3, length_ring=40000, spiral_spacing=15,
                                 width_ring=1.0)
            assert narrow.info["length"] == pytest.approx(
                _drawn_length(narrow, 1.0), rel=1e-9)

        drawn = {length: _drawn_length(c, 1.5) for length, c in rings.items()}

        with subtests.test("the closure runs long by an amount that does not scale"):
            over = [drawn[length] - c.info["actual_two_spiral_length"]
                    for length, c in rings.items()]
            assert min(over) > 0
            assert max(over) - min(over) < 0.1

        with subtests.test("drawn waveguide tracks length_ring one for one"):
            assert drawn[30000] - drawn[20000] == pytest.approx(10000, abs=0.1)
            assert drawn[40000] - drawn[20000] == pytest.approx(20000, abs=0.1)

    def test_turns_keep_their_width_and_spacing(self, subtests):
        for width, spacing, n_loops in ((1.5, 10, 3), (1.0, 15, 3), (0.8, 6, 7)):
            c = spiral_ring(n_loops=n_loops, length_ring=30000,
                            width_ring=width, spiral_spacing=spacing)
            crossings = _body_cut(c, width)
            gaps = [nxt[0] - cur[1] for cur, nxt in zip(crossings, crossings[1:])]

            with subtests.test("adjacent turns sit exactly spiral_spacing apart",
                               width=width, spacing=spacing):
                assert min(gaps) == pytest.approx(spacing - width, abs=2e-3)

    def test_two_spirals_stacked_with_the_contact_clearance(self, subtests):
        for clearance in (20.0, 50.0, 120.0):
            c = spiral_ring(n_loops=3, length_ring=30000,
                            length_contact_spiral=clearance)
            bare = _bare_spiral(c, 3, 10, 1.5)
            with subtests.test("height is two spirals plus the clearance",
                               clearance=clearance):
                assert c.dbbox().height() == pytest.approx(
                    2 * bare.dbbox().height() + clearance, abs=2e-3)

        for n_loops in (3, 7):
            c = spiral_ring(n_loops=n_loops, length_ring=30000)
            bare = _bare_spiral(c, n_loops, 10, 1.5)
            with subtests.test("a body cut crosses both spirals' turns", n_loops=n_loops):
                assert len(_body_cut(c, 1.5)) == 2 * len(_body_cut(bare, 1.5))

    def test_coupler_port_sits_on_the_east_face(self, subtests):
        c = spiral_ring(n_loops=3, length_ring=30000, width_ring=1.5)
        r = _region(c)
        bb = c.dbbox()
        port = c.ports["ring_coupler_center"]

        with subtests.test("placement port on the outermost drawn face"):
            assert port.center[0] == pytest.approx(bb.right, abs=2e-3)
            assert port.orientation % 360 == pytest.approx(180)
            assert port.port_type == "placement"
            assert port.width == pytest.approx(1.5)

        with subtests.test("centered across the closing turn"):
            slab = _slab_bbox(c, bb.right - 0.3, r)
            assert port.center[1] == pytest.approx((slab.top + slab.bottom) / 2, abs=2e-3)

        with subtests.test("lands on the waveguide, one width deep"):
            assert _on_metal(c, r, *port.center)
            assert _on_metal(c, r, port.center[0] - 1.0, port.center[1])
            assert not _on_metal(c, r, port.center[0] - 2.5, port.center[1])
            assert not _on_metal(c, r, port.center[0] + 1.0, port.center[1])

    def test_more_loops_fold_the_same_length_tighter(self, subtests):
        few = spiral_ring(n_loops=3, length_ring=30000)
        many = spiral_ring(n_loops=7, length_ring=30000)

        with subtests.test("the drawn waveguide is the same length"):
            assert _drawn_length(many, 1.5) == pytest.approx(_drawn_length(few, 1.5), rel=1e-2)

        with subtests.test("the footprint trades width for height"):
            assert many.dbbox().width() < 0.75 * few.dbbox().width()
            assert many.dbbox().height() > few.dbbox().height()

    def test_a_ring_shorter_than_its_turns_is_refused(self, subtests):
        with subtests.test("below the floor set by n_loops and spacing"):
            with pytest.raises(ValueError, match="too short"):
                spiral_ring(n_loops=10, length_ring=20000)

        with subtests.test("just above that floor still closes"):
            c = spiral_ring(n_loops=10, length_ring=28000)
            r = _region(c)
            assert r.count() == 1 and next(r.each()).holes() == 1
