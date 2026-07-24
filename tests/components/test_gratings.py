"""Tests for layout.components.gratings."""

import numpy as np
import pytest
import gdsfactory as gf

from layout.components.gratings import grating
from layout.components.gratings import test_grating as make_test_grating
from layout.core.layers import Layers
from tests.helpers import assert_has_ports, assert_valid_component


class TestGratings:
    """layout.components.gratings"""

    def test_grating(self, subtests):
        with subtests.test("returns component with geometry and o1 port"):
            c = grating()
            assert_valid_component(c)
            assert_has_ports(c, "o1")

        with subtests.test("o1 port width matches parameter"):
            np.testing.assert_allclose(grating(width=1.2).ports["o1"].width, 1.2, atol=1e-3)

        with subtests.test("different period produces different geometry"):
            bb1 = grating(period=0.7).dbbox()
            bb2 = grating(period=1.0).dbbox()
            assert bb1.width() != pytest.approx(bb2.width(), rel=1e-3) or \
                bb1.height() != pytest.approx(bb2.height(), rel=1e-3)

        with subtests.test("bias_period and bias_gap build"):
            for kw in (dict(bias_period=0.05), dict(bias_gap=0.02)):
                assert_valid_component(grating(period=0.8, **kw))

    def test_test_grating(self, subtests):
        with subtests.test("device_spec=None returns component with geometry"):
            assert_valid_component(make_test_grating(device_spec=None, reduce_etaloning=False))

        with subtests.test("label string does not raise"):
            assert isinstance(make_test_grating(device_spec=None, reduce_etaloning=False, label="my_label"), gf.Component)

        with subtests.test("reduce_etaloning adds more instances"):
            c_etalon = make_test_grating(device_spec=None, reduce_etaloning=True)
            c_plain = make_test_grating(device_spec=None, reduce_etaloning=False)
            assert len(c_etalon.insts) > len(c_plain.insts)
