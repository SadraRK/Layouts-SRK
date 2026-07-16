"""Tests for layout.core.asml.barcode."""

import pytest
import gdsfactory as gf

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
            assert _bar_area(asml_barcode("ABC12", layer=(1, 1))) == \
                pytest.approx(_bar_area(asml_barcode("abc12", layer=(1, 1))))

        with subtests.test("uppercase not collapsed to dots"):
            good = _bar_area(asml_barcode("ABC12", layer=(1, 1)))
            dotted = _bar_area(asml_barcode("...12", layer=(1, 1)))
            assert good != pytest.approx(dotted)
