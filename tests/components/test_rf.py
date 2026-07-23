"""Tests for layout.components.rf."""

import numpy as np
import pytest
import gdsfactory as gf

from layout.components.rf import (
    get_rf_cross_section,
    coplanar_waveguide,
    coplanar_pads,
    coplanar,
)
from layout.core.layers import Layers
from tests.helpers import assert_has_ports, assert_valid_component, poly_count


class TestRf:
    """layout.components.rf"""

    def test_get_rf_cross_section(self, subtests):
        with subtests.test("returns cross section with three sections"):
            xs = get_rf_cross_section()
            assert isinstance(xs, gf.CrossSection) and len(xs.sections) == 3

        with subtests.test("signal section width"):
            assert get_rf_cross_section(rf_width=60).sections[0].width == pytest.approx(60)

        with subtests.test("ground plane offset"):
            rf_width, rf_gap, rf_ground = 50, 17.7, 100
            xs = get_rf_cross_section(rf_width=rf_width, rf_gap=rf_gap, rf_ground=rf_ground)
            expected = rf_width / 2 + rf_gap + rf_ground / 2
            assert abs(xs.sections[1].offset) == pytest.approx(expected)
            assert abs(xs.sections[2].offset) == pytest.approx(expected)

        with subtests.test("larger rf_width gives larger signal section"):
            assert get_rf_cross_section(rf_width=80).sections[0].width > get_rf_cross_section(rf_width=30).sections[0].width

        with subtests.test("ground planes symmetric"):
            xs = get_rf_cross_section(rf_width=50, rf_gap=20, rf_ground=100)
            assert xs.sections[1].offset == pytest.approx(-xs.sections[2].offset)

    def test_coplanar_waveguide(self, subtests):
        with subtests.test("has wg, corner, and rf ports"):
            assert_has_ports(coplanar_waveguide(length=200),
                             "wg1", "wg2", "wg3", "wg4", "ll", "ul", "lr", "ur", "rf1", "rf2")

        with subtests.test("longer length wider bounding box"):
            assert coplanar_waveguide(length=500).dbbox().width() > coplanar_waveguide(length=200).dbbox().width()

        with subtests.test("wg ports inside inset bounds"):
            length, inset = 500, 20
            c = coplanar_waveguide(length=length, inset=inset)
            half = (length - inset * 2) / 2
            for name in ("wg1", "wg2", "wg3", "wg4"):
                assert abs(c.ports[name].center[0]) <= half + 1e-3

        with subtests.test("geometry is centered so the ports lie on the metal"):
            # Regression: the trace used to span [0, length] while every port
            # sat at +-length/2 — only coplanar()'s compensating move hid it.
            length = 500
            bb = coplanar_waveguide(length=length).dbbox()
            assert bb.left == pytest.approx(-length / 2, abs=1e-3)
            assert bb.right == pytest.approx(length / 2, abs=1e-3)

        with subtests.test("rf ports at opposite ends"):
            length = 500
            c = coplanar_waveguide(length=length)
            x1, x2 = c.ports["rf1"].center[0], c.ports["rf2"].center[0]
            np.testing.assert_allclose(abs(x1), length / 2, atol=1e-3)
            np.testing.assert_allclose(abs(x2), length / 2, atol=1e-3)
            assert x1 * x2 < 0

        with subtests.test("rf ports report the trace length; wg helpers stay 0"):
            length = 500
            c = coplanar_waveguide(length=length)
            assert c.ports["rf1"].pathlength == pytest.approx(length)
            assert c.ports["rf2"].pathlength == pytest.approx(length)
            for name in ("wg1", "wg2", "wg3", "wg4", "ll", "ul", "lr", "ur"):
                assert c.ports[name].pathlength == 0

    def test_coplanar_pads(self, subtests):
        with subtests.test("returns component with geometry and rf1 port"):
            c = coplanar_pads()
            assert_valid_component(c)
            assert_has_ports(c, "rf1")

        with subtests.test("no amp fewer instances"):
            assert len(coplanar_pads(rf_amp=None).insts) < len(coplanar_pads(rf_amp=(100, 100)).insts)

        with subtests.test("with amp more geometry"):
            assert poly_count(coplanar_pads(rf_amp=(100, 100))) > poly_count(coplanar_pads(rf_amp=None))

    def test_coplanar(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(coplanar(length=500, sides=[-1, 1]))

        with subtests.test("has wg ports"):
            assert_has_ports(coplanar(length=500, sides=[-1, 1]), "wg1", "wg2", "wg3", "wg4")

        with subtests.test("no sides => fewer instances than with pads"):
            assert len(coplanar(length=500, sides=[]).insts) < len(coplanar(length=500, sides=[-1, 1]).insts)

        with subtests.test("one side fewer instances than two"):
            assert len(coplanar(length=500, sides=[1]).insts) < len(coplanar(length=500, sides=[-1, 1]).insts)

        with subtests.test("re-exported ports keep their pathlength info"):
            c = coplanar(length=500, sides=[])
            assert c.ports["rf1"].pathlength == pytest.approx(500)
            assert c.ports["wg1"].pathlength == 0
