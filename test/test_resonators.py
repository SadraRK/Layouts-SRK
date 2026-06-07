"""Tests for layout.components.resonators."""

import pytest
import numpy as np
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.components.resonators import (
    path,
    coupler_pulley,
    nonuniform_ring_racetrack_v4,
    nonuniform_ring_racetrack_v3,
    racetrack,
    ring_point,
    TestDeepRT,
)
from layout.core.layers import Layers


class TestPath:
    def test_returns_component(self):
        assert isinstance(path(path_w=1, path_len=10), gf.Component)

    def test_horizontal_has_lr_ports(self):
        c = path(path_w=1, path_len=10, orientation=0)
        assert "l" in c.ports and "r" in c.ports

    def test_horizontal_port_orientations(self):
        c = path(path_w=1, path_len=20, orientation=0)
        assert c.ports["l"].orientation == 180
        assert c.ports["r"].orientation == 0

    def test_horizontal_bbox_width(self):
        c = path(path_w=1, path_len=20, orientation=0)
        bb = c.dbbox()
        assert abs((bb.right - bb.left) - 20) < 1

    def test_horizontal_bbox_height(self):
        c = path(path_w=2, path_len=20, orientation=0)
        bb = c.dbbox()
        assert abs((bb.top - bb.bottom) - 2) < 1

    def test_vertical_has_all_ports(self):
        c = path(path_w=1, path_len=10, orientation=90)
        for name in ["l", "r", "u", "d"]:
            assert name in c.ports

    def test_has_geometry(self):
        assert len(path(path_w=1, path_len=10).get_polygons()) > 0


class TestCouplerPulley:
    def test_returns_component(self):
        assert isinstance(coupler_pulley(width=1, radius=30, angle=20), gf.Component)

    def test_has_geometry(self):
        c = coupler_pulley(width=1, radius=30, angle=20)
        assert len(c.get_polygons()) > 0

    def test_has_base_port(self):
        c = coupler_pulley(width=1, radius=30, angle=20)
        assert "base" in c.ports

    def test_larger_radius_larger_bbox(self):
        c_small = coupler_pulley(width=1, radius=20, angle=20)
        c_large = coupler_pulley(width=1, radius=50, angle=20)
        bb_small = c_small.dbbox()
        bb_large = c_large.dbbox()
        size_small = (bb_small.right - bb_small.left) * (bb_small.top - bb_small.bottom)
        size_large = (bb_large.right - bb_large.left) * (bb_large.top - bb_large.bottom)
        assert size_large > size_small


class TestNonuniformRingRacetrackV4:
    def test_returns_component_not_tuple(self):
        result = nonuniform_ring_racetrack_v4(
            width1=1.2, width2=1.6, ring_x_len=100, taperlength=50, radius=50
        )
        # Must be a Component, NOT a tuple (TestDeepRT wrongly assumes tuple)
        assert isinstance(result, gf.Component)
        assert not isinstance(result, tuple)

    def test_has_geometry(self):
        c = nonuniform_ring_racetrack_v4(
            width1=1.2, width2=1.6, ring_x_len=100, taperlength=50, radius=50
        )
        assert len(c.get_polygons()) > 0

    def test_longer_ring_wider_bbox(self):
        c_short = nonuniform_ring_racetrack_v4(
            width1=1.2, width2=1.6, ring_x_len=50, taperlength=30, radius=40
        )
        c_long = nonuniform_ring_racetrack_v4(
            width1=1.2, width2=1.6, ring_x_len=200, taperlength=30, radius=40
        )
        bb_short = c_short.dbbox()
        bb_long = c_long.dbbox()
        assert (bb_long.right - bb_long.left) > (bb_short.right - bb_short.left)

    def test_has_ports(self):
        c = nonuniform_ring_racetrack_v4(
            width1=1.2, width2=1.6, ring_x_len=100, taperlength=50, radius=50
        )
        # Should have at least some ports
        assert len(c.ports) > 0


class TestNonuniformRingRacetrackV3:
    """
    Bug: nonuniform_ring_racetrack_v3 calls taper1.connect('o2', straight1.ports['o2'])
    but gf.components.straight() in this gf version returns a component with no ports
    when given a cross_section whose width is ignored (warning: '{'width': 1.6} ignored').
    KeyError raised on straight1.ports['o2'].  All tests xfail until bug is fixed.
    """

    @pytest.mark.xfail(raises=KeyError, strict=True,
                       reason="straight ports unavailable when cross_section ignores width "
                              "(resonators.py:206)")
    def test_returns_component(self):
        c = nonuniform_ring_racetrack_v3(
            width1=1.2, width2=1.6, ring_x_len=100, taperlength=50, radius=50
        )
        assert isinstance(c, gf.Component)

    @pytest.mark.xfail(raises=KeyError, strict=True,
                       reason="straight ports unavailable when cross_section ignores width "
                              "(resonators.py:206)")
    def test_has_geometry(self):
        c = nonuniform_ring_racetrack_v3(
            width1=1.2, width2=1.6, ring_x_len=100, taperlength=50, radius=50
        )
        assert len(c.get_polygons()) > 0

    @pytest.mark.xfail(raises=KeyError, strict=True,
                       reason="straight ports unavailable when cross_section ignores width "
                              "(resonators.py:206)")
    def test_has_ports_l_r_u_d(self):
        c = nonuniform_ring_racetrack_v3(
            width1=1.2, width2=1.6, ring_x_len=100, taperlength=50, radius=50
        )
        for name in ["l", "r", "u", "d"]:
            assert name in c.ports, f"missing port {name!r}"


class TestRacetrack:
    def test_returns_component(self):
        c = racetrack(radius=80, taper_length=50, coupler_length=20)
        assert isinstance(c, gf.Component)

    def test_has_o1_o2_ports(self):
        c = racetrack(radius=80, taper_length=50, coupler_length=20)
        assert "o1" in c.ports and "o2" in c.ports

    def test_has_geometry(self):
        c = racetrack(radius=80, taper_length=50, coupler_length=20)
        assert len(c.get_polygons()) > 0

    def test_deep_adds_via_and_doubleetch_layers(self):
        c_shallow = racetrack(radius=80, taper_length=50, coupler_length=20, deep=False)
        c_deep = racetrack(radius=80, taper_length=50, coupler_length=20, deep=True)
        shallow_layers = {tuple(l) for l in c_shallow.layers}
        deep_layers = {tuple(l) for l in c_deep.layers}
        assert tuple(Layers.via) in deep_layers
        assert tuple(Layers.wg_doubleetch) in deep_layers
        assert tuple(Layers.via) not in shallow_layers

    def test_larger_radius_larger_bbox(self):
        c_small = racetrack(radius=60, taper_length=50, coupler_length=20)
        c_large = racetrack(radius=120, taper_length=50, coupler_length=20)
        bb_small = c_small.dbbox()
        bb_large = c_large.dbbox()
        assert (bb_large.top - bb_large.bottom) > (bb_small.top - bb_small.bottom)


class TestRingPoint:
    def test_returns_component(self):
        c = ring_point(radius=80)
        assert isinstance(c, gf.Component)

    def test_has_o1_o2_ports(self):
        c = ring_point(radius=80)
        assert "o1" in c.ports and "o2" in c.ports

    def test_has_geometry(self):
        c = ring_point(radius=80)
        assert len(c.get_polygons()) > 0

    def test_larger_radius_larger_bbox(self):
        c_small = ring_point(radius=50)
        c_large = ring_point(radius=150)
        bb_small = c_small.dbbox()
        bb_large = c_large.dbbox()
        assert (bb_large.top - bb_large.bottom) > (bb_small.top - bb_small.bottom)

    def test_metal_zero_no_gold(self):
        c = ring_point(radius=80, metal=0)
        layers = {tuple(l) for l in c.layers}
        assert tuple(Layers.gold1) not in layers

    def test_metal_positive_adds_gold(self):
        c = ring_point(radius=80, metal=10)
        layers = {tuple(l) for l in c.layers}
        assert tuple(Layers.gold1) in layers


class TestTestDeepRTBug:
    def test_calls_nonexistent_v5_raises(self):
        """TestDeepRT calls nonuniform_ring_racetrack_v5 which does not exist."""
        with pytest.raises(Exception):
            TestDeepRT()
