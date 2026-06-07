"""Tests for layout.components.gratings."""

import numpy as np
import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.components.gratings import grating
from layout.components.gratings import test_grating as make_test_grating
from layout.core.layers import Layers


# ---------------------------------------------------------------------------
# TestGrating
# ---------------------------------------------------------------------------

class TestGrating:
    def test_returns_component(self):
        c = grating()
        assert isinstance(c, gf.Component)

    def test_has_o1_port(self):
        c = grating()
        assert "o1" in c.ports

    def test_o1_port_width_matches_parameter(self):
        width = 1.2
        c = grating(width=width)
        np.testing.assert_allclose(c.ports["o1"].width, width, atol=1e-3)

    def test_has_geometry(self):
        c = grating()
        assert len(c.get_polygons()) > 0

    def test_different_period_produces_different_geometry(self):
        c1 = grating(period=0.7)
        c2 = grating(period=1.0)
        # Different periods result in different bounding box sizes
        bb1 = c1.dbbox()
        bb2 = c2.dbbox()
        assert bb1.width() != pytest.approx(bb2.width(), rel=1e-3) or \
               bb1.height() != pytest.approx(bb2.height(), rel=1e-3)

    def test_bias_period_no_error(self):
        c = grating(period=0.8, bias_period=0.05)
        assert isinstance(c, gf.Component)
        assert len(c.get_polygons()) > 0

    def test_bias_gap_no_error(self):
        c = grating(period=0.8, bias_gap=0.02)
        assert isinstance(c, gf.Component)
        assert len(c.get_polygons()) > 0


# ---------------------------------------------------------------------------
# TestTestGrating
# ---------------------------------------------------------------------------

class TestTestGrating:
    def test_device_none_returns_component(self):
        c = make_test_grating(device=None, reduce_etaloning=False)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = make_test_grating(device=None, reduce_etaloning=False)
        assert len(c.get_polygons()) > 0

    def test_label_with_string_does_not_raise(self):
        # Label is added via add_label(); just verify the call doesn't error.
        c = make_test_grating(device=None, reduce_etaloning=False, label="my_label")
        assert isinstance(c, gf.Component)

    def test_reduce_etaloning_adds_more_instances(self):
        c_etalon = make_test_grating(device=None, reduce_etaloning=True)
        c_plain = make_test_grating(device=None, reduce_etaloning=False)
        # The directional coupler and tapers add extra references
        assert len(c_etalon.insts) > len(c_plain.insts)

    def test_no_reduce_etaloning_valid_component(self):
        c = make_test_grating(device=None, reduce_etaloning=False)
        assert isinstance(c, gf.Component)
        assert len(c.get_polygons()) > 0
