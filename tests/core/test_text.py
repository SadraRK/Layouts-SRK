"""Tests for layout.core.text.

One test class for the module; one method per public function, with detailed
sub-functionality expressed as subtests.
"""

import pytest
import gdsfactory as gf

from tests.helpers import load_module, poly_count

# Load text.py by absolute path for robustness against sys.path ordering.
_text = load_module("layout/core/text.py", "layout.core.text")
text = _text.text
_char_polys = _text._char_polys

LETTERS = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
SYMBOLS = "+-=*/\\^~_.,:;'\"!?|()[]{}<>`&@#$%"
NEW_GLYPHS = "!?<>|\\~{}&_"


def _polys(c, thick=1.6, height=12.0, width=8.0):
    """Render one character via the un-cached core (avoids @gf.cell name collisions)."""
    return _char_polys(c, thick, height, width)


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

        with subtests.test("new glyphs non-empty"):
            for ch in NEW_GLYPHS:
                polys = _polys(ch)
                assert len(polys) > 0 and all(not g.is_empty for g in polys), ch

        with subtests.test("case insensitive"):
            assert len(_polys("a")) == len(_polys("A"))

        with subtests.test("unknown char returns empty list"):
            assert _polys("\x01") == []

    def test_text(self, subtests):
        with subtests.test("returns component"):
            assert isinstance(text("hello", size=10), gf.Component)

        with subtests.test("has geometry"):
            assert poly_count(text("Aa0!?{}<>|~", size=10)) > 0

        with subtests.test("new glyphs in string add geometry"):
            assert poly_count(text("ABC!?{}", size=10)) > poly_count(text("ABC", size=10))

        with subtests.test("multiline"):
            assert poly_count(text("ab{c}\n<d>!", size=8)) > 0

        with subtests.test("justify runs for all modes"):
            for justify in ("left", "center", "right"):
                assert isinstance(text("x{y}z", size=8, justify=justify), gf.Component)

    def test_text_scripts(self, subtests):
        """Subscript/superscript via backtick LaTeX regions — a feature of text()."""
        with subtests.test("bare underscore is literal"):
            c = text("a_b", size=10)
            assert poly_count(c) == poly_count(text("a", size=10)) + poly_count(text("_", size=10)) \
                + poly_count(text("b", size=10))

        with subtests.test("dates and versions render literally"):
            for s in ("2022_11_30", "r3_1.v3"):
                c = text(s, size=10)
                assert poly_count(c) > 0 and poly_count(c) >= s.count("_")

        with subtests.test("bare caret and braces literal"):
            assert poly_count(text("x^2", size=10)) == \
                poly_count(text("x", size=10)) + poly_count(text("^", size=10)) + poly_count(text("2", size=10))
            assert poly_count(text("{a}", size=10)) > poly_count(text("a", size=10))

        with subtests.test("subscript sits low"):
            bb = text("`_2`", size=10).dbbox()
            assert bb.bottom == pytest.approx(0.0, abs=1e-6) and bb.top <= 5.0 + 1e-6

        with subtests.test("superscript sits high"):
            bb = text("`^2`", size=10).dbbox()
            assert bb.top == pytest.approx(10.0, abs=1e-6) and bb.bottom >= 5.0 - 1e-6

        with subtests.test("single-char shorthand is narrower than two full glyphs"):
            scripted = text("`C_2`", size=10).dbbox()
            full = text("C2", size=10).dbbox()
            assert (scripted.right - scripted.left) < (full.right - full.left)

        with subtests.test("multi-char span lowers the whole group"):
            c = text("`n_{eff}`", size=10)
            assert poly_count(c) == poly_count(text("n", size=10)) + 3 * poly_count(text("e", size=10))
            assert text("`_{eff}`", size=10).dbbox().top <= 5.0 + 1e-6

        with subtests.test("toggle returns to literal"):
            c = text("a`_2`b", size=10)
            expected = poly_count(text("a", size=10)) + poly_count(text("b", size=10)) \
                + poly_count(text("`_2`", size=10))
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
