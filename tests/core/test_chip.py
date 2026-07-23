"""Tests for layout.core.chip."""

import numpy as np
import pytest
import gdsfactory as gf

from tests.helpers import assert_valid_component, load_module

chip = load_module("layout/core/chip.py", "layout.core.chip").chip


class TestChip:
    """layout.core.chip"""

    def test_chip(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(chip((100, 200)))

        with subtests.test("bounding box matches shape"):
            for shape in [(50, 50), (100, 200), (300, 150), (1, 2)]:
                bb = chip(shape).dbbox()
                np.testing.assert_allclose(bb.right - bb.left, shape[0], atol=1e-6)
                np.testing.assert_allclose(bb.top - bb.bottom, shape[1], atol=1e-6)

        with subtests.test("name=None does not raise"):
            assert isinstance(chip((100, 200), name=None), gf.Component)

        with subtests.test("name is applied to the component"):
            assert "my_chip" in chip((100, 200), name="my_chip").name
