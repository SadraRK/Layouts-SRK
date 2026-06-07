"""Tests for layout.components.rf."""

import numpy as np
import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.components.rf import (
    get_rf_cross_section,
    coplanar_waveguide,
    coplanar_pads,
    coplanar_segmented_electrode,
    coplanar,
)
from layout.core.layers import Layers



# ---------------------------------------------------------------------------
# TestGetRFCrossSection
# ---------------------------------------------------------------------------

class TestGetRFCrossSection:
    def test_returns_cross_section(self):
        xs = get_rf_cross_section()
        assert isinstance(xs, gf.CrossSection)

    def test_has_three_sections(self):
        xs = get_rf_cross_section()
        assert len(xs.sections) == 3

    def test_signal_section_width(self):
        rf_width = 60
        xs = get_rf_cross_section(rf_width=rf_width)
        signal = xs.sections[0]
        assert signal.width == pytest.approx(rf_width)

    def test_ground_plane_offset(self):
        rf_width, rf_gap, rf_ground = 50, 17.7, 100
        xs = get_rf_cross_section(rf_width=rf_width, rf_gap=rf_gap, rf_ground=rf_ground)
        expected_offset = rf_width / 2 + rf_gap + rf_ground / 2
        # sections[1] and sections[2] are the ground planes
        assert abs(xs.sections[1].offset) == pytest.approx(expected_offset)
        assert abs(xs.sections[2].offset) == pytest.approx(expected_offset)

    def test_larger_rf_width_gives_larger_signal_section(self):
        xs_narrow = get_rf_cross_section(rf_width=30)
        xs_wide = get_rf_cross_section(rf_width=80)
        assert xs_wide.sections[0].width > xs_narrow.sections[0].width

    def test_ground_planes_symmetric(self):
        xs = get_rf_cross_section(rf_width=50, rf_gap=20, rf_ground=100)
        offset1 = xs.sections[1].offset
        offset2 = xs.sections[2].offset
        assert offset1 == pytest.approx(-offset2)


# ---------------------------------------------------------------------------
# TestCoplanarWaveguide
# ---------------------------------------------------------------------------

class TestCoplanarWaveguide:
    def test_returns_component(self):
        c = coplanar_waveguide(length=200)
        assert isinstance(c, gf.Component)

    def test_has_wg_numbered_ports(self):
        c = coplanar_waveguide(length=200)
        for name in ("wg1", "wg2", "wg3", "wg4"):
            assert name in c.ports, f"port {name!r} missing"

    def test_has_wg_label_ports(self):
        c = coplanar_waveguide(length=200)
        for name in ("ll", "ul", "lr", "ur"):
            assert name in c.ports, f"port {name!r} missing"

    def test_has_rf_ports(self):
        c = coplanar_waveguide(length=200)
        assert "rf1" in c.ports
        assert "rf2" in c.ports

    def test_longer_length_wider_bounding_box(self):
        c_short = coplanar_waveguide(length=200)
        c_long = coplanar_waveguide(length=500)
        assert c_long.dbbox().width() > c_short.dbbox().width()

    def test_wg_ports_inside_waveguide_bounds(self):
        length = 500
        inset = 20
        c = coplanar_waveguide(length=length, inset=inset)
        half = (length - inset * 2) / 2
        for name in ("wg1", "wg2", "wg3", "wg4"):
            x = c.ports[name].center[0]
            assert abs(x) <= half + 1e-3, f"port {name} x={x} outside inset bounds"

    def test_rf_ports_at_ends(self):
        length = 500
        c = coplanar_waveguide(length=length)
        # rf ports are placed at ±length/2 relative to the component origin
        x_rf1 = c.ports["rf1"].center[0]
        x_rf2 = c.ports["rf2"].center[0]
        np.testing.assert_allclose(abs(x_rf1), length / 2, atol=1e-3)
        np.testing.assert_allclose(abs(x_rf2), length / 2, atol=1e-3)
        # they should be at opposite ends
        assert x_rf1 * x_rf2 < 0


# ---------------------------------------------------------------------------
# TestCoplanarPads
# ---------------------------------------------------------------------------

class TestCoplanarPads:
    def test_returns_component(self):
        c = coplanar_pads()
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = coplanar_pads()
        assert len(c.get_polygons()) > 0

    def test_has_rf1_port(self):
        c = coplanar_pads()
        assert "rf1" in c.ports

    def test_no_amp_fewer_instances(self):
        c_no_amp = coplanar_pads(rf_amp=None)
        c_amp    = coplanar_pads(rf_amp=(100, 100))
        assert len(c_no_amp.insts) < len(c_amp.insts)

    def test_with_amp_has_more_geometry(self):
        c_no_amp = coplanar_pads(rf_amp=None)
        c_amp    = coplanar_pads(rf_amp=(100, 100))
        count = lambda c: sum(len(v) for v in c.get_polygons().values())
        assert count(c_amp) > count(c_no_amp)


# ---------------------------------------------------------------------------
# TestCoplanar
# ---------------------------------------------------------------------------

class TestCoplanar:
    def test_returns_component(self):
        c = coplanar(length=500, sides=[-1, 1])
        assert isinstance(c, gf.Component)

    def test_has_wg_ports(self):
        c = coplanar(length=500, sides=[-1, 1])
        for name in ("wg1", "wg2", "wg3", "wg4"):
            assert name in c.ports

    def test_has_geometry(self):
        c = coplanar(length=500, sides=[-1, 1])
        assert len(c.get_polygons()) > 0

    def test_no_sides_only_waveguide_geometry(self):
        c_no_pads = coplanar(length=500, sides=[])
        c_with_pads = coplanar(length=500, sides=[-1, 1])
        # More instances with pads than without
        assert len(c_no_pads.insts) < len(c_with_pads.insts)

    def test_one_side_has_fewer_instances_than_two_sides(self):
        c_right = coplanar(length=500, sides=[1])
        c_both = coplanar(length=500, sides=[-1, 1])
        assert len(c_right.insts) < len(c_both.insts)
