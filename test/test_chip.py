"""Tests for layout.core.chip."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

_chip_path = Path(__file__).resolve().parent.parent / "layout" / "core" / "chip.py"
_spec = importlib.util.spec_from_file_location("layout.core.chip", _chip_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

chip = _mod.chip


class TestChipReturnType:
    def test_returns_component(self):
        assert isinstance(chip((100, 200)), gf.Component)

    def test_has_polygons(self):
        c = chip((100, 200))
        assert len(c.get_polygons()) > 0


class TestChipBoundingBox:
    def test_square_bbox(self):
        bb = chip((50, 50)).dbbox()
        np.testing.assert_allclose(bb.right - bb.left, 50.0, atol=1e-6)
        np.testing.assert_allclose(bb.top - bb.bottom, 50.0, atol=1e-6)

    def test_rectangular_bbox_width(self):
        bb = chip((100, 200)).dbbox()
        np.testing.assert_allclose(bb.right - bb.left, 100.0, atol=1e-6)

    def test_rectangular_bbox_height(self):
        bb = chip((100, 200)).dbbox()
        np.testing.assert_allclose(bb.top - bb.bottom, 200.0, atol=1e-6)

    def test_nonsquare_shape(self):
        bb = chip((300, 150)).dbbox()
        np.testing.assert_allclose(bb.right - bb.left, 300.0, atol=1e-6)
        np.testing.assert_allclose(bb.top - bb.bottom, 150.0, atol=1e-6)

    def test_small_shape(self):
        bb = chip((1, 2)).dbbox()
        np.testing.assert_allclose(bb.right - bb.left, 1.0, atol=1e-6)
        np.testing.assert_allclose(bb.top - bb.bottom, 2.0, atol=1e-6)


class TestChipNameParam:
    def test_name_none_does_not_raise(self):
        c = chip((100, 200), name=None)
        assert isinstance(c, gf.Component)

    def test_name_string_does_not_raise(self):
        # Bug: name is accepted but silently ignored.
        c = chip((100, 200), name="test_chip")
        assert isinstance(c, gf.Component)

    def test_name_not_applied_to_component(self):
        # Documents the known bug: the name kwarg is never used.
        c = chip((100, 200), name="my_chip")
        assert c.name != "my_chip"
