"""
Tests for layout.core.diagnostics.
"""

import pytest
from kfactory import kdb

from layout.core.diagnostics import lines_n_gaps
from layout.core.layers import Layers
from layout.core.text import text

TOL = 2e-3  # two database units


def _region(c, layer=Layers.wg):
    """Merged region of everything drawn on ``layer``, references included."""
    r = kdb.Region(c.kdb_cell.begin_shapes_rec(c.kcl.layout.layer(*tuple(layer))))
    r.merge()
    return r


def _cut_y(c, x, layer=Layers.wg):
    """Y-intervals, in microns, of the drawn material crossed by a vertical line at ``x``."""
    dbu = c.kcl.dbu
    r = _region(c, layer)
    bb = r.bbox()
    xi = round(x / dbu)
    strip = kdb.Region(kdb.Box(xi, bb.bottom - 1, xi + 1, bb.top + 1))
    return sorted((p.bbox().bottom * dbu, p.bbox().top * dbu) for p in (r & strip).each())


def _cut_x(c, y, layer=Layers.wg):
    """X-intervals, in microns, of the drawn material crossed by a horizontal line at ``y``."""
    dbu = c.kcl.dbu
    r = _region(c, layer)
    bb = r.bbox()
    yi = round(y / dbu)
    strip = kdb.Region(kdb.Box(bb.left - 1, yi, bb.right + 1, yi + 1))
    return sorted((p.bbox().left * dbu, p.bbox().right * dbu) for p in (r & strip).each())


def _voids(intervals):
    """The (width, center) of every empty span between consecutive intervals."""
    return [(b[0] - a[1], (a[1] + b[0]) / 2) for a, b in zip(intervals, intervals[1:])]


# A cut well inside the first (longest) Zeno segment, clear of the row labels.
X_CUT = -49.0


class TestLinesNGaps:
    """layout.core.diagnostics.lines_n_gaps"""

    def test_drawn_widths_match_the_request(self, subtests):
        dw, s, steps, padding = 0.02, 3.0, 6, 2.0
        c = lines_n_gaps(dw=dw, s=s, length=100.0, steps=steps, gap=0.0, padding=padding)
        cut = _cut_y(c, X_CUT)
        lines = [iv for iv in cut if iv[0] + iv[1] > 0]
        rails = [iv for iv in cut if iv[0] + iv[1] < 0]

        with subtests.test("one line per row above the axis"):
            assert len(lines) == steps

        with subtests.test("row i draws a line of width dw*i centered on i*s"):
            for i, (y0, y1) in enumerate(lines, start=1):
                assert y1 - y0 == pytest.approx(dw * i, abs=TOL)
                assert (y0 + y1) / 2 == pytest.approx(i * s, abs=TOL)

        with subtests.test("one gap per row below the axis"):
            assert len(_voids(rails)) == steps

        with subtests.test("row i draws a gap of width dw*i centered on -i*s"):
            for i, (width, center) in enumerate(reversed(_voids(rails)), start=1):
                assert width == pytest.approx(dw * i, abs=TOL)
                assert center == pytest.approx(-i * s, abs=TOL)

        with subtests.test("the outer rail is padding thick and bounds the last row"):
            y0, y1 = rails[0]
            assert y1 - y0 == pytest.approx(padding, abs=TOL)
            assert y1 == pytest.approx(-steps * (s + dw / 2), abs=TOL)

    def test_drawn_widths_increase_monotonically(self, subtests):
        dw, steps = 0.05, 8
        c = lines_n_gaps(dw=dw, s=3.0, length=100.0, steps=steps, gap=0.0, padding=2.0)
        widths = [y1 - y0 for y0, y1 in _cut_y(c, X_CUT) if y0 + y1 > 0]

        with subtests.test("strictly increasing"):
            assert all(b > a for a, b in zip(widths, widths[1:]))

        with subtests.test("an arithmetic progression of step dw"):
            for a, b in zip(widths, widths[1:]):
                assert b - a == pytest.approx(dw, abs=TOL)

        with subtests.test("the narrowest and widest rows are dw and dw*steps"):
            assert widths[0] == pytest.approx(dw, abs=TOL)
            assert widths[-1] == pytest.approx(dw * steps, abs=TOL)

    def test_steps_sets_the_feature_count(self, subtests):
        for steps in (3, 7, 11):
            c = lines_n_gaps(dw=0.02, s=3.0, length=100.0, steps=steps, gap=0.0, padding=2.0)
            cut = _cut_y(c, X_CUT)
            with subtests.test(f"steps={steps} draws {steps} lines and {steps} gaps"):
                assert len([iv for iv in cut if iv[0] + iv[1] > 0]) == steps
                assert len(_voids([iv for iv in cut if iv[0] + iv[1] < 0])) == steps

    def test_gap_widens_every_feature(self, subtests):
        dw, s, steps, gap = 0.02, 3.0, 4, 0.01  # gap <= dw, so features stay contiguous
        c = lines_n_gaps(dw=dw, s=s, length=100.0, steps=steps, gap=gap, padding=2.0)
        cut = _cut_y(c, X_CUT)

        with subtests.test("lines are dw*i + gap wide"):
            lines = [iv for iv in cut if iv[0] + iv[1] > 0]
            for i, (y0, y1) in enumerate(lines, start=1):
                assert y1 - y0 == pytest.approx(dw * i + gap, abs=TOL)

        with subtests.test("gaps are dw*i + gap wide"):
            voids = _voids([iv for iv in cut if iv[0] + iv[1] < 0])
            for i, (width, _) in enumerate(reversed(voids), start=1):
                assert width == pytest.approx(dw * i + gap, abs=TOL)

        with subtests.test("gap changes the drawing, it is not inert"):
            without = lines_n_gaps(dw=dw, s=s, length=100.0, steps=steps, gap=0.0, padding=2.0)
            assert _region(c).area() != _region(without).area()

    def test_gap_wider_than_dw_isolates_a_reference_feature(self, subtests):
        dw, s, steps, gap = 0.02, 3.0, 4, 0.05  # gap > dw switches to the isolated-feature layout
        c = lines_n_gaps(dw=dw, s=s, length=100.0, steps=steps, gap=gap, padding=2.0)
        cut = _cut_y(c, X_CUT)
        lines = [iv for iv in cut if iv[0] + iv[1] > 0]

        with subtests.test("each row becomes a pair of dw*i lines"):
            assert len(lines) == 2 * steps
            for i in range(1, steps + 1):
                for y0, y1 in lines[2 * (i - 1) : 2 * i]:
                    assert y1 - y0 == pytest.approx(dw * i, abs=TOL)

        with subtests.test("the pair is split by a gap-wide void on i*s"):
            for i in range(1, steps + 1):
                low, high = lines[2 * (i - 1) : 2 * i]
                assert high[0] - low[1] == pytest.approx(gap, abs=TOL)
                assert (low[1] + high[0]) / 2 == pytest.approx(i * s, abs=TOL)

        with subtests.test("below the axis a gap-wide line sits on every -i*s"):
            isolated = [
                (y0 + y1) / 2 for y0, y1 in cut if y0 + y1 < 0 and abs((y1 - y0) - gap) < TOL
            ]
            assert isolated == pytest.approx([-i * s for i in range(steps, 0, -1)], abs=TOL)

    def test_zeno_segment_lengths(self, subtests):
        length, s = 100.0, 3.0
        c = lines_n_gaps(dw=0.02, s=s, length=length, steps=4, gap=0.0, padding=2.0)
        segments = _cut_x(c, s)  # row 1, which carries no label at steps=4

        with subtests.test("five segments"):
            assert len(segments) == 5

        with subtests.test("the ladder starts at -length/2"):
            assert segments[0][0] == pytest.approx(-length / 2, abs=TOL)

        with subtests.test("the longest segment is length/2"):
            assert segments[0][1] - segments[0][0] == pytest.approx(length / 2, abs=TOL)

        with subtests.test("each segment is half the previous one"):
            spans = [b - a for a, b in segments]
            for a, b in zip(spans, spans[1:]):
                assert b == pytest.approx(a / 2, abs=TOL)

        with subtests.test("segments are separated by a fixed 0.5 um break"):
            assert [w for w, _ in _voids(segments)] == pytest.approx([0.5] * 4, abs=TOL)

    def test_support_ribs(self, subtests):
        s, steps = 3.0, 4
        kw = dict(dw=0.02, s=s, length=100.0, steps=steps, gap=0.0, padding=2.0)
        bare = lines_n_gaps(**kw, support=0.0)
        up = lines_n_gaps(**kw, support=1.0)
        down = lines_n_gaps(**kw, support=-1.0)

        with subtests.test("support=0 draws no ribs"):
            assert _region(bare).area() < _region(up).area()

        with subtests.test("+1 reaches up to (steps+1)*s"):
            assert up.dbbox().top == pytest.approx((steps + 1) * s, abs=TOL)
            assert up.dbbox().bottom == pytest.approx(bare.dbbox().bottom, abs=TOL)

        with subtests.test("-1 mirrors it downward"):
            assert down.dbbox().bottom == pytest.approx(-(steps + 1) * s, abs=TOL)
            assert down.dbbox().top == pytest.approx(bare.dbbox().top, abs=TOL)

        with subtests.test("one 0.5 um rib bounds each of the five segments"):
            ribs = _cut_x(up, (steps + 1) * s - 0.5)
            assert len(ribs) == 6
            assert [b - a for a, b in ribs] == pytest.approx([0.5] * 6, abs=TOL)

    def test_row_labels(self, subtests):
        dw, s, steps = 0.02, 3.0, 10
        c = lines_n_gaps(dw=dw, s=s, length=100.0, steps=steps, gap=0.0, padding=2.0)
        names = sorted(inst.cell.name for inst in c.insts)

        with subtests.test("every fifth row is labeled, above and below the axis"):
            assert len(names) == 2 * (steps // 5)

        with subtests.test("the label states the row width with the leading zero dropped"):
            want = sorted(
                text(
                    text=f"{dw * i:.2f}".removeprefix("0"), size=s, layer=Layers.wg, justify="left"
                ).name
                for i in (5, 10)
                for _ in range(2)
            )
            assert names == want

        with subtests.test("a sub-dw gap is spelled out in the label"):
            labeled = lines_n_gaps(dw=dw, s=s, length=100.0, steps=5, gap=0.01, padding=2.0)
            expected = text(
                text=f"{dw * 5:.2f} + {0.01:.3f}".removeprefix("0"),
                size=s,
                layer=Layers.wg,
                justify="left",
            ).name
            assert {inst.cell.name for inst in labeled.insts} == {expected}

        with subtests.test("the isolated-feature layout adds a legend naming the gap"):
            sep = lines_n_gaps(dw=dw, s=s, length=100.0, steps=5, gap=0.05, padding=2.0)
            legend = text(
                text=f"{0.05:.2f}=g".removeprefix("0"), size=s, layer=Layers.wg, justify="left"
            ).name
            assert legend in {inst.cell.name for inst in sep.insts}

    def test_layer_is_honored(self, subtests):
        c = lines_n_gaps(
            dw=0.02, s=3.0, length=100.0, steps=10, gap=0.0, padding=2.0, layer=Layers.heater
        )

        with subtests.test("geometry lands on the requested layer"):
            assert not _region(c, Layers.heater).is_empty()

        with subtests.test("nothing is left on the default layer"):
            assert _region(c, Layers.wg).is_empty()

        with subtests.test("labels follow the geometry layer"):
            assert [tuple(layer) for layer in c.layers] == [tuple(Layers.heater)]
