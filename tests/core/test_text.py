"""
Tests for layout.core.text.

One test class for the module; one method per public function, with detailed
sub-functionality expressed as subtests.
"""

import itertools
import string

import gdsfactory as gf
import pytest
from kfactory import kdb
from shapely.ops import unary_union

from tests.helpers import load_module, poly_count

# Load text.py by absolute path for robustness against sys.path ordering.
_text = load_module("layout/core/text.py", "layout.core.text")
text = _text.text
_char_polys = _text._char_polys

LETTERS = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
SYMBOLS = "+-=*/\\^~_.,:;'\"!?|()[]{}<>`@#$%!?<>|\\~"


def _polys(c, thick=1.6, height=12.0, width=8.0, cut=True):
    """Render one character via the un-cached core (avoids @gf.cell name collisions)."""
    return _char_polys(c, thick, height, width, cut)


def _holes(ch, cut=True):
    glyph = unary_union(_polys(ch, cut=cut))
    return sum(len(p.interiors) for p in getattr(glyph, "geoms", [glyph]))


class TestText:
    """layout.core.text"""

    def test_char_polys(self, subtests):
        with subtests.test("every letter renders"):
            for ch in LETTERS + LETTERS.upper():
                assert len(_polys(ch)) > 0, f"letter {ch!r} produced no geometry"

        with subtests.test("every digit renders"):
            for ch in DIGITS:
                assert len(_polys(ch)) > 0, f"digit {ch!r} produced no geometry"

        with subtests.test("every symbol renders"):
            for ch in SYMBOLS:
                assert len(_polys(ch)) > 0, f"symbol {ch!r} produced no geometry"

        with subtests.test("lowercase draws the uppercase glyph"):
            for ch in LETTERS:
                assert unary_union(_polys(ch)).equals(unary_union(_polys(ch.upper()))), ch

        # Typography: the counters each letterform encloses.
        holes = dict.fromkeys(string.ascii_uppercase + DIGITS, 0)
        holes.update(A=1, B=2, D=1, O=1, P=1, Q=1, R=1)
        holes.update({"0": 1, "6": 1, "8": 2, "9": 1})
        with subtests.test("uncut glyphs have their letterform's holes"):
            assert {ch: _holes(ch, cut=False) for ch in holes} == holes

        with subtests.test("the stencil cut leaves no glyph with a hole"):
            assert {ch: _holes(ch) for ch in holes if _holes(ch)} == {}

        with subtests.test("no two alphanumerics draw the same shape"):
            glyphs = {ch: unary_union(_polys(ch)) for ch in holes}
            assert [
                (a, b)
                for a, b in itertools.combinations(glyphs, 2)
                if glyphs[a].symmetric_difference(glyphs[b]).area == 0
            ] == []

        with subtests.test("unknown char returns empty list"):
            assert _polys("\x01") == []

    def test_text(self, subtests):
        # The font: glyphs 0.8 size wide, strokes and gaps 0.16 size, lines 1.32 size apart.
        def lines(justify):
            c = text("AB\nABCD\nW", size=10, position=(100, 50), justify=justify)
            region = kdb.Region(c.kdb_cell.begin_shapes_rec(c.kcl.layer(1, 0))).merged()
            dbu = c.kcl.dbu
            boxes = []
            for k in range(3):
                y = 50 - 13.2 * k
                band = kdb.Box(-(10**9), round((y - 0.1) / dbu), 10**9, round((y + 10.1) / dbu))
                bb = (region & kdb.Region(band)).bbox()
                boxes.append((bb.left * dbu, bb.right * dbu, bb.bottom * dbu, bb.top * dbu))
            return boxes

        with subtests.test("a line of n glyphs spans n w + (n - 1) s"):
            bb = text("ABCD", size=10).dbbox()
            assert (bb.left, bb.right, bb.bottom, bb.top) == pytest.approx((0, 36.8, 0, 10))

        with subtests.test("lines step down by the size plus two strokes"):
            assert [v for b in lines("left") for v in b[2:]] == pytest.approx(
                [50, 60, 36.8, 46.8, 23.6, 33.6]
            )

        with subtests.test("each justify mode aligns every line on the anchor"):
            assert [b[0] for b in lines("left")] == pytest.approx([100] * 3)
            assert [(b[0] + b[1]) / 2 for b in lines("center")] == pytest.approx([100] * 3)
            assert [b[1] for b in lines("right")] == pytest.approx([100] * 3)

        with subtests.test("new glyphs in string add geometry"):
            assert poly_count(text("ABC!?{}", size=10)) > poly_count(text("ABC", size=10))

    def test_text_scripts(self, subtests):
        """Subscript/superscript via backtick LaTeX regions -- a feature of text()."""
        with subtests.test("bare underscore is literal"):
            c = text("a_b", size=10)
            assert poly_count(c) == poly_count(text("a", size=10)) + poly_count(
                text("_", size=10)
            ) + poly_count(text("b", size=10))

        with subtests.test("dates and versions render literally"):
            for s in ("2022_11_30", "r3_1.v3"):
                c = text(s, size=10)
                assert poly_count(c) > 0 and poly_count(c) >= s.count("_")

        with subtests.test("bare caret and braces literal"):
            assert poly_count(text("x^2", size=10)) == poly_count(text("x", size=10)) + poly_count(
                text("^", size=10)
            ) + poly_count(text("2", size=10))
            assert poly_count(text("{a}", size=10)) > poly_count(text("a", size=10))

        with subtests.test("subscript sits low"):
            bb = text("`_2`", size=10).dbbox()
            assert bb.bottom == pytest.approx(0.0, abs=1e-6) and bb.top <= 5.0 + 1e-6

        with subtests.test("superscript sits high"):
            bb = text("`^2`", size=10).dbbox()
            assert bb.top == pytest.approx(10.0, abs=1e-6) and bb.bottom >= 5.0 - 1e-6

        with subtests.test("a script run is the full-size run at half scale, spacing included"):
            full = text("ABCD", size=10).dbbox()
            bb = [text(s, size=10).dbbox() for s in ("`_{ABCD}`", "`^{ABCD}`")]
            assert [v for b in bb for v in (b.left, b.right, b.bottom, b.top)] == pytest.approx(
                [0, full.right / 2, 0, 5, 0, full.right / 2, 5, 10]
            )
            right = text("A`_{BC}`", size=10, position=(100, 0), justify="right").dbbox().right
            assert right == pytest.approx(100)

        with subtests.test("single-char shorthand is narrower than two full glyphs"):
            scripted = text("`C_2`", size=10).dbbox()
            full = text("C2", size=10).dbbox()
            assert (scripted.right - scripted.left) < (full.right - full.left)

        with subtests.test("multi-char span lowers the whole group"):
            c = text("`n_{eff}`", size=10)
            assert poly_count(c) == poly_count(text("n", size=10)) + 3 * poly_count(
                text("e", size=10)
            )
            assert text("`_{eff}`", size=10).dbbox().top <= 5.0 + 1e-6

        with subtests.test("toggle returns to literal"):
            c = text("a`_2`b", size=10)
            expected = (
                poly_count(text("a", size=10))
                + poly_count(text("b", size=10))
                + poly_count(text("`_2`", size=10))
            )
            assert poly_count(c) == expected

        with subtests.test("superscript span builds and widens"):
            assert text("`10^{-3}`", size=10).dbbox().right > text("10", size=10).dbbox().right

        with subtests.test("unclosed brace does not crash"):
            assert isinstance(text("`x_{ab", size=10), gf.Component)

        with subtests.test("trailing script char does not crash"):
            assert isinstance(text("`x_", size=10), gf.Component)
            assert isinstance(text("`y^", size=10), gf.Component)

        with subtests.test("region closes at line end"):
            assert poly_count(text("`a_2\nb_c", size=10)) > 0
