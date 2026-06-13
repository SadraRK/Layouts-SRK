"""Tests for layout.core.asml.barcode."""

import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.core.asml.barcode import asml_barcode


def _bar_area(c):
    """Total filled area across all layers (database-unit squared)."""
    total = 0.0
    for polys in c.get_polygons(by="tuple").values():
        for p in polys:
            total += abs(p.area())
    return total


class TestASMLBarcode:
    def test_returns_component(self):
        assert isinstance(asml_barcode("abc", layer=(1, 1)), gf.Component)

    def test_too_long_raises(self):
        with pytest.raises(ValueError):
            asml_barcode("abcdefghijklmno", layer=(1, 1))

    def test_uppercase_encodes_same_as_lowercase(self):
        # Regression: uppercase input used to be filtered to '.' before lowering,
        # so "ABC12" silently became "...12". It must now match "abc12".
        upper = _bar_area(asml_barcode("ABC12", layer=(1, 1)))
        lower = _bar_area(asml_barcode("abc12", layer=(1, 1)))
        assert upper == pytest.approx(lower)

    def test_uppercase_not_collapsed_to_dots(self):
        # "ABC12" must differ from "...12" (what the bug produced).
        good = _bar_area(asml_barcode("ABC12", layer=(1, 1)))
        dotted = _bar_area(asml_barcode("...12", layer=(1, 1)))
        assert good != pytest.approx(dotted)
