"""
Tests for layout.core.asml.barcode.
"""

import pytest

from layout.core.asml import code39
from layout.core.asml.barcode import asml_barcode
from tests.helpers import assert_valid_component


def _bar_area(c):
    """Total filled area across all layers (database-unit squared)."""
    total = 0.0
    for polys in c.get_polygons(by="tuple").values():
        for p in polys:
            total += abs(p.area())
    return total


class TestBarcode:
    """layout.core.asml.barcode"""

    def test_asml_barcode(self, subtests):
        with subtests.test("returns component"):
            assert_valid_component(asml_barcode("abc", layer=(1, 1)), geometry=False)

        with subtests.test("too long raises"):
            with pytest.raises(ValueError):
                asml_barcode("abcdefghijklmno", layer=(1, 1))

        with subtests.test("uppercase encodes same as lowercase"):
            assert _bar_area(asml_barcode("ABC12", layer=(1, 1))) == pytest.approx(
                _bar_area(asml_barcode("abc12", layer=(1, 1)))
            )

        with subtests.test("uppercase not collapsed to dots"):
            good = _bar_area(asml_barcode("ABC12", layer=(1, 1)))
            dotted = _bar_area(asml_barcode("...12", layer=(1, 1)))
            assert good != pytest.approx(dotted)

    def test_label_as_the_barcode_carries_it(self, subtests):
        """What the plate prints is what the operator's reticle reader hands back."""
        with subtests.test("upper cases, since Code 39 has no lower"):
            assert code39("2608harq") == "2608HARQ"

        with subtests.test("characters outside the set become dots, and say so"):
            with pytest.warns(UserWarning, match="not in the Code 39 set"):
                assert code39("2608_harq") == "2608.HARQ"

        with subtests.test("a name longer than the barcode holds is refused, not truncated"):
            with pytest.raises(ValueError, match="at most 12 characters"):
                code39("a_very_long_reticle_name")
