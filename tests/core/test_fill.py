"""
Tests for layout.core.fill.
"""

import math
import re

import gdsfactory as gf
import pytest
from kfactory import kdb

from layout.core import GDS
from layout.core.fill import FILL_NAME, fill
from layout.core.layers import Layers, layer

WG, METAL = layer(Layers.wg), layer(Layers.metal1)
WG_KEEPOUT = {WG: 5, METAL: 10}
METAL_KEEPOUT = {METAL: 20, WG: 10}


def _shapes(cell, lyr, fill_only):
    """Unmerged shapes on ``lyr``: the fill alone, or every feature but the fill."""
    cell = getattr(cell, "kdb_cell", cell)
    ly = cell.layout()
    fills = [c.cell_index() for c in ly.each_cell() if re.fullmatch(FILL_NAME, c.name)]
    it = cell.begin_shapes_rec(ly.layer(*lyr))
    if fill_only:
        it.unselect_all_cells()
        it.select_cells(fills + [i for f in fills for i in ly.cell(f).called_cells()])
    else:
        it.unselect_cells(fills)
    r = kdb.Region(it)
    r.merged_semantics = False
    return r


def _outline(cell):
    """The outline layer's shapes in ``cell``, merged."""
    cell = getattr(cell, "kdb_cell", cell)
    return kdb.Region(cell.begin_shapes_rec(cell.layout().layer(*Layers.outline)))


def _violations(cell, fill_layer, keepout):
    """Fill rectangles on ``fill_layer`` closer than its keepout to a feature, or touching one."""
    fills = _shapes(cell, fill_layer, True)
    dbu = getattr(cell, "kdb_cell", cell).layout().dbu
    bad = 0
    for lyr, ko in keepout.items():
        feat = _shapes(cell, lyr, False)
        bad += fills.separation_check(feat, round(ko / dbu), False, kdb.Metrics.Euclidian).count()
        bad += fills.interacting(feat).count()
    return bad


def _chip(outline=(600, 400)):
    """A ring on wg and a bar on metal1 inside an outline, with nothing filled yet."""
    c = gf.Component()
    if outline:
        c.add_polygon([(0, 0), (outline[0], 0), outline, (0, outline[1])], layer=Layers.outline)
    ring = c << gf.components.ring(radius=60, width=1, angle_resolution=0.5, layer=WG)
    ring.move((200, 200))
    c.add_polygon([(450, 100), (510, 100), (510, 300), (450, 300)], layer=METAL)
    return c


def _sites(c, lyr):
    """Lower-left corner and size, in microns, of every fill rectangle on ``lyr``."""
    dbu = c.kcl.dbu
    return [
        (
            p.bbox().left * dbu,
            p.bbox().bottom * dbu,
            p.bbox().width() * dbu,
            p.bbox().height() * dbu,
        )
        for p in _shapes(c, lyr, True).each()
    ]


class TestFill:
    """layout.core.fill.fill"""

    def test_keepout_and_outline_hold(self, subtests):
        c = _chip()
        density = {
            WG: fill(c, WG, WG_KEEPOUT),
            METAL: fill(c, METAL, METAL_KEEPOUT, size=(20, 6), gap=20, pattern="cross"),
        }
        outline = _outline(c)
        for lyr, keepout in ((WG, WG_KEEPOUT), (METAL, METAL_KEEPOUT)):
            fills = _shapes(c, lyr, True)
            with subtests.test(f"fill on {lyr} reports its area over the outline area"):
                assert density[lyr] == pytest.approx(fills.area() / outline.area())
            with subtests.test(f"fill on {lyr} keeps its keepout from every listed layer"):
                assert fills.count() > 0
                assert _violations(c, lyr, keepout) == 0
            with subtests.test(f"fill on {lyr} lies inside the outline"):
                assert (fills - outline).is_empty()
            with subtests.test(f"fill units on {lyr} never overlap"):
                assert fills.merged().count() == fills.count()
        with subtests.test("fill reaches into the hole of the ring"):
            hole = kdb.Region(kdb.DBox(150, 150, 250, 250).to_itype(c.kcl.dbu))
            assert _shapes(c, WG, True).inside(hole).count() > 0

    def test_fill_is_not_a_feature(self, subtests):
        forward, reverse = _chip(), _chip()
        metal = {"size": (20, 20), "gap": 20, "tiling": "grid"}
        fill(forward, WG, WG_KEEPOUT)
        fill(forward, METAL, METAL_KEEPOUT, **metal)
        fill(reverse, METAL, METAL_KEEPOUT, **metal)
        fill(reverse, WG, WG_KEEPOUT)
        for lyr in (WG, METAL):
            with subtests.test(f"fill on {lyr} does not depend on the order layers are filled"):
                assert sorted(_sites(forward, lyr)) == sorted(_sites(reverse, lyr))
        before = sorted(_sites(forward, WG))
        fill(forward, WG, WG_KEEPOUT)
        with subtests.test("refilling a layer replaces its fill"):
            assert sorted(_sites(forward, WG)) == before
        with subtests.test("filling one cell leaves the fill of another intact"):
            fill(_chip(outline=(300, 300)), WG, WG_KEEPOUT)
            assert sorted(_sites(forward, WG)) == before
        c = _chip()
        marker = gf.Component(name="FILL_user_marker")
        marker.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=WG)
        (c << marker).move((350, 330))
        fill(c, WG, WG_KEEPOUT)
        with subtests.test("a user cell named like fill is still a feature"):
            fills = _shapes(c, WG, True)
            keepout = kdb.Region(kdb.DBox(345, 325, 365, 345).to_itype(c.kcl.dbu))
            assert fills.count() > 0 and fills.interacting(keepout).count() == 0

    def test_keepout_scalar_covers_every_layer_but_the_outline(self, subtests):
        for outline in (Layers.outline, None):
            c = _chip()
            fill(c, WG, 10, outline=outline)
            with subtests.test(f"a scalar keepout with outline {outline} spares the outline"):
                assert _shapes(c, WG, True).count() > 0
                assert _violations(c, WG, {WG: 10, METAL: 10}) == 0

    def test_virtual_instances_are_features(self):
        c = _chip()
        vi = c.create_vinst(gf.components.rectangle(size=(150, 1), layer=WG))
        vi.transform(kdb.DCplxTrans(1, 17, False, 60.3, 330.7))
        fill(c, WG, WG_KEEPOUT)
        c.insert_vinsts()
        assert _violations(c, WG, WG_KEEPOUT) == 0

    def test_outline_bounds_the_fill(self, subtests):
        c = _chip(outline=(400, 400))
        density = fill(c, WG, WG_KEEPOUT, angle=0)
        x_outline = round(400 / c.kcl.dbu)
        with subtests.test("an outline short of the metal bar stops the fill"):
            assert _shapes(c, WG, True).bbox().right <= x_outline
        with subtests.test("density is taken over the outline, not the bounding box"):
            outline = _outline(c)
            assert outline.area() < c.kdb_cell.bbox().area()
            assert density == pytest.approx(_shapes(c, WG, True).area() / outline.area())
        fill(c, WG, WG_KEEPOUT, outline=None)
        with subtests.test("outline None fills the bounding box past the outline shapes"):
            fills = _shapes(c, WG, True)
            assert fills.bbox().right > x_outline
            assert _violations(c, WG, WG_KEEPOUT) == 0
        fill(c, WG, {**WG_KEEPOUT, Layers.outline: 10})
        with subtests.test("an outline entry in the keepout is a margin inside the outline"):
            fills = _shapes(c, WG, True)
            inner = _outline(c).sized(-round(10 / c.kcl.dbu))
            assert fills.count() > 0
            assert (fills - inner).is_empty()
            assert not (fills - _outline(c).sized(-round(11 / c.kcl.dbu))).is_empty()
        c = _chip(outline=None)
        fill(c, WG, WG_KEEPOUT)
        with subtests.test("without outline shapes the fill spans the bounding box"):
            fills = _shapes(c, WG, True)
            assert fills.bbox().right > x_outline
            assert fills.bbox().inside(c.kdb_cell.bbox())

    def test_tilings_draw_their_lattice(self, subtests):
        w, h, gap = 5.0, 2.0, 3.0
        c = gf.Component()
        c.add_polygon([(0, 0), (200, 0), (200, 120), (0, 120)], layer=Layers.outline)
        for tiling, lyr in (("hatch", (60, 0)), ("grid", (61, 0)), ("brick", (62, 0))):
            fill(c, lyr, {}, size=(w, h), gap=gap, tiling=tiling, angle=0)
        with subtests.test("hatch alternates orientation in a checkerboard"):
            p = (w + h) / 2 + gap
            sites = _sites(c, (60, 0))
            assert {(sw, sh) for *_, sw, sh in sites} == {(w, h), (h, w)}
            for x, y, sw, sh in sites:
                i, j = (x + sw / 2) / p - 0.5, (y + sh / 2) / p - 0.5
                assert (i, j) == (pytest.approx(round(i)), pytest.approx(round(j)))
                assert (sw > sh) == ((round(i) + round(j)) % 2 == 0)
        with subtests.test("hatch neighbors sit exactly gap apart"):
            r, half = _shapes(c, (60, 0), True), round(gap / 2 / c.kcl.dbu)
            assert r.sized(half - 1).merged().count() == r.count()
            assert r.sized(half + 1).merged().count() < r.count()
        with subtests.test("grid repeats one rectangle on its pitch"):
            for x, y, sw, sh in _sites(c, (61, 0)):
                assert (sw, sh) == (w, h)
                assert x / (w + gap) == pytest.approx(round(x / (w + gap)))
                assert y / (h + gap) == pytest.approx(round(y / (h + gap)))
        with subtests.test("brick shifts every other row by half a pitch"):
            for x, y, *_ in _sites(c, (62, 0)):
                row = round(y / (h + gap))
                shift = (w + gap) / 2 * (row % 2)
                assert (x - shift) / (w + gap) == pytest.approx(round((x - shift) / (w + gap)))
        fill(c, (63, 0), {}, size=(2, 5), gap=gap, tiling="brick", pattern="cross", angle=0)
        with subtests.test("a cross is a plus of span and arm width on its bounding-box lattice"):
            crosses = list(_shapes(c, (63, 0), True).each())
            assert crosses
            for p in crosses:
                assert p.num_points() == 12
                assert p.area() * c.kcl.dbu**2 == pytest.approx(2 * 5 * 2 - 2 * 2)
                x, y = p.bbox().left * c.kcl.dbu, p.bbox().bottom * c.kcl.dbu
                row = round(y / (w + gap))
                shift = (w + gap) / 2 * (row % 2)
                assert (x - shift) / (w + gap) == pytest.approx(round((x - shift) / (w + gap)))
        fill(c, (64, 0), {}, size=(2, 5), gap=gap, tiling="hatch", pattern="cross", angle=0)
        with subtests.test("a square unit's hatch is the grid offset by half a gap"):
            p = 5 + gap
            sites = _sites(c, (64, 0))
            for x, y, sw, sh in sites:
                assert (sw, sh) == (5, 5)
                i, j = (x - gap / 2) / p, (y - gap / 2) / p
                assert (i, j) == (pytest.approx(round(i)), pytest.approx(round(j)))
            per_axis = [math.floor((side - gap / 2 - 5) / p) + 1 for side in (200, 120)]
            assert len(set(sites)) == len(sites) == per_axis[0] * per_axis[1]
        with subtests.test("an unknown tiling raises"), pytest.raises(ValueError, match="tiling"):
            fill(c, WG, {}, tiling="checker")
        with subtests.test("an unknown pattern raises"), pytest.raises(ValueError, match="pattern"):
            fill(c, WG, {}, pattern="dot")

    def test_tile_seams_neither_drop_nor_repeat_sites(self, subtests):
        a = 1250
        c = gf.Component()
        c.add_polygon([(-a, -a), (a, -a), (a, a), (-a, a)], layer=Layers.outline)
        w, h, gap = 25, 9, 12  # a pitch incommensurate with the tiles puts sites across seams
        fill(c, (60, 0), {}, size=(w, h), gap=gap, tiling="hatch", angle=0)
        fill(c, (61, 0), {}, size=(w, w), gap=gap, tiling="grid", angle=0)
        ph, pg = (w + h) / 2 + gap, w + gap
        n = range(math.floor(-a / min(ph, pg)) - 1, math.ceil(a / min(ph, pg)) + 1)
        hatch, grid = set(), set()
        for i in n:
            for j in n:
                sw, sh = (w, h) if (i + j) % 2 == 0 else (h, w)
                hatch.add(((i + 0.5) * ph - sw / 2, (j + 0.5) * ph - sh / 2, sw, sh))
                grid.add((i * pg, j * pg, w, w))
        ring = c << gf.components.ring(radius=100, width=1, angle_resolution=0.5, layer=WG)
        ring.move((250, 250))
        c.add_polygon([(-745, -900), (-740, -900), (-740, 900), (-745, 900)], layer=METAL)
        fill(c, WG, WG_KEEPOUT)
        with subtests.test("keepouts hold across tile seams"):
            assert _shapes(c, WG, True).count() > 0
            assert _violations(c, WG, WG_KEEPOUT) == 0
        for tiling, lyr, lattice in (("hatch", (60, 0), hatch), ("grid", (61, 0), grid)):
            expected = {
                s for s in lattice if -a <= min(s[:2]) and max(s[0] + s[2], s[1] + s[3]) <= a
            }
            with subtests.test(f"{tiling} fills every site inside the outline exactly once"):
                sites = [tuple(round(v, 3) for v in s) for s in _sites(c, lyr)]
                assert len(sites) == len(set(sites))
                assert set(sites) == {tuple(round(v, 3) for v in s) for s in expected}

    @pytest.mark.slow
    def test_keepout_holds_on_a_mask(self):
        path = GDS / "2608_yfa_duv.gds"
        if not path.exists():
            pytest.skip(f"{path.name} is not on disk (gds/ is gitignored)")
        ly = kdb.Layout()
        ly.read(str(path))
        keepout = {WG: 5, layer(Layers.wg_doubleetch): 5, METAL: 10}
        fill(ly.top_cell(), WG, keepout)
        assert _shapes(ly.top_cell(), WG, True).count() > 100_000
        assert _violations(ly.top_cell(), WG, keepout) == 0

    def test_fills_a_bare_klayout_cell(self):
        ly = kdb.Layout()
        top = ly.create_cell("TOP")
        top.shapes(ly.layer(*Layers.outline)).insert(kdb.Box(0, 0, 300_000, 200_000))
        top.shapes(ly.layer(*WG)).insert(kdb.Box(100_000, 50_000, 101_000, 150_000))
        density = fill(top, WG, WG_KEEPOUT)
        assert density > 0
        assert _violations(top, WG, WG_KEEPOUT) == 0

    def test_angle_turns_the_lattice(self, subtests):
        for angle, pattern in ((30, "rect"), (-17.3, "cross")):
            c = _chip()
            fill(c, WG, WG_KEEPOUT, angle=angle, pattern=pattern)
            fills = _shapes(c, WG, True)
            outline = _outline(c)
            with subtests.test(f"a {pattern} fill turned by {angle} degrees keeps its keepout"):
                assert fills.count() > 0
                assert _violations(c, WG, WG_KEEPOUT) == 0
                assert (fills - outline).is_empty()
                assert fills.merged().count() == fills.count()
            with subtests.test(f"a {pattern} fill turned by {angle} degrees is turned"):
                edge = next(next(fills.each()).each_edge())
                tilt = math.degrees(math.atan2(edge.dy(), edge.dx())) % 90
                assert tilt == pytest.approx(angle % 90, abs=0.05)
        a = 100
        quarter = []
        for angle in (0, 90):
            c = gf.Component()
            c.add_polygon([(-a, -a), (a, -a), (a, a), (-a, a)], layer=Layers.outline)
            fill(c, (60, 0), {}, tiling="grid", angle=angle)
            quarter.append({tuple(round(v, 3) for v in s) for s in _sites(c, (60, 0))})
        with subtests.test("a quarter turn turns the lattice exactly"):
            turned = {(-y - sh, x, sh, sw) for x, y, sw, sh in quarter[0]}
            assert {tuple(round(v, 3) for v in s) for s in turned} == quarter[1]
        with subtests.test("units flush with an outline at the lattice angle stay inside it"):
            for angle in (7, 13.7, 61.1):
                c = gf.Component()
                turn = kdb.DCplxTrans(1, angle, False, 0, 0)
                corners = ((0, 0), (200, 0), (200, 150), (0, 150))
                c.add_polygon([turn * kdb.DPoint(*p) for p in corners], layer=Layers.outline)
                fill(c, (60, 0), {}, size=(5, 5), gap=5, tiling="grid", angle=angle)
                outline = _outline(c)
                assert (_shapes(c, (60, 0), True) - outline).is_empty()
        c = _chip()
        fill(c, WG, WG_KEEPOUT, angle=30)
        fill(c, WG, WG_KEEPOUT)
        with subtests.test("refilling at another angle replaces the fill"):
            insts = [i for i in c.kdb_cell.each_inst() if re.fullmatch(FILL_NAME, i.cell.name)]
            fresh = _chip()
            fill(fresh, WG, WG_KEEPOUT)
            assert len(insts) == 1
            assert sorted(_sites(c, WG)) == sorted(_sites(fresh, WG))

    def test_degenerate_inputs(self, subtests):
        c = _chip()
        half = 100 * math.tan(math.radians(0.15))
        c.add_polygon([(300, 200 - half), (400, 200), (300, 200 + half)], layer=WG)
        fill(c, WG, WG_KEEPOUT, size=(1, 1), gap=0.5, tiling="grid")
        with subtests.test("a taper tip sharper than a degree keeps its keepout"):
            assert _violations(c, WG, WG_KEEPOUT) == 0
        ly = kdb.Layout()
        top = ly.create_cell("TOP")
        top.shapes(ly.layer(*Layers.outline)).insert(kdb.Box(0, 0, 200_000, 3_000))
        with subtests.test("a fill that places nothing warns"):
            with pytest.warns(UserWarning, match="no fill placed"):
                fill(top, WG, {})
        with subtests.test("a fill that places nothing leaves no orphan cells"):
            assert [c.name for c in ly.top_cells()] == ["TOP"]
        ly = kdb.Layout()
        top = ly.create_cell("TOP")
        top.shapes(ly.layer(*Layers.outline)).insert(kdb.Box(0, 0, 100_000, 100_000))
        fill(top, WG, {}, size=(5, 2.001), gap=0, angle=0)
        with subtests.test("hatch units never overlap, even at no gap"):
            fills = _shapes(top, WG, True)
            assert fills.count() > 0
            assert fills.merged().area() == fills.area()
        ly = kdb.Layout()
        top = ly.create_cell("TOP")
        top.shapes(ly.layer(*Layers.outline)).insert(kdb.Text("die", kdb.Trans()))
        top.shapes(ly.layer(*WG)).insert(kdb.Box(0, 0, 50_000, 50_000))
        with subtests.test("an outline layer holding only text falls back to the bounding box"):
            assert fill(top, WG, {}) > 0
        orders = []
        for _ in range(3):
            c = gf.Component()
            c.add_polygon([(0, 0), (2500, 0), (2500, 2500), (0, 2500)], layer=Layers.outline)
            fill(c, WG, {}, size=(20, 8), gap=20)
            container = next(
                i.cell for i in c.kdb_cell.each_inst() if i.cell.name.startswith("FILL")
            )
            orders.append([str(i.trans) for i in container.each_inst()])
        with subtests.test("the same fill places its instances in the same order"):
            assert orders[0] == orders[1] == orders[2]
