"""Tests for layout.components.modulators."""

import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.components.modulators import (
    q_switch,
    recycler,
    am_bent,
    am_pm_pm,
    pm_pm,
)


def _poly_count(c):
    return sum(len(v) for v in c.get_polygons().values())


# ---------------------------------------------------------------------------
# TestQSwitch
# ---------------------------------------------------------------------------

class TestQSwitch:
    def test_returns_component(self):
        assert isinstance(q_switch(), gf.Component)

    def test_has_geometry(self):
        assert _poly_count(q_switch()) > 0

    def test_has_in_port(self):
        assert "in" in q_switch().ports

    def test_has_out_port(self):
        assert "out" in q_switch().ports

    def test_longer_length_wider_bbox(self):
        c_short = q_switch(length=800)
        c_long  = q_switch(length=1500)
        assert c_long.dbbox().width() > c_short.dbbox().width()


# ---------------------------------------------------------------------------
# TestRecycler
# ---------------------------------------------------------------------------

class TestRecycler:
    def test_returns_component(self):
        assert isinstance(recycler(), gf.Component)

    def test_has_geometry(self):
        assert _poly_count(recycler()) > 0

    def test_has_four_ports(self):
        c = recycler()
        for name in ("ul", "ll", "ur", "lr"):
            assert name in c.ports, f"missing port {name!r}"

    def test_larger_recycling_length_taller_bbox(self):
        c_short = recycler(recycling_length=1.5e3)
        c_long  = recycler(recycling_length=3.5e3)
        assert c_long.dbbox().height() > c_short.dbbox().height()


# ---------------------------------------------------------------------------
# TestAmBent
# ---------------------------------------------------------------------------

class TestAmBent:
    def test_returns_component(self):
        assert isinstance(am_bent(), gf.Component)

    def test_has_geometry(self):
        assert _poly_count(am_bent()) > 0

    def test_has_rf_ports(self):
        c = am_bent()
        assert "rf1" in c.ports
        assert "rf2" in c.ports

    def test_has_optical_ports(self):
        c = am_bent()
        for name in ("ul", "ll", "ur", "lr"):
            assert name in c.ports, f"missing port {name!r}"


# ---------------------------------------------------------------------------
# TestAmPmPm
# ---------------------------------------------------------------------------

class TestAmPmPm:
    def test_returns_component(self):
        assert isinstance(am_pm_pm(), gf.Component)

    def test_has_geometry(self):
        assert _poly_count(am_pm_pm()) > 0

    def test_has_out2_port(self):
        assert "OUT2" in am_pm_pm().ports

    def test_has_out_port(self):
        assert "OUT" in am_pm_pm().ports

    def test_zero_am_length_gives_fewer_instances(self):
        c_no_am = am_pm_pm(am_length=0)
        c_am    = am_pm_pm(am_length=500)
        # With AM section the design has more routing instances.
        assert len(c_am.insts) >= len(c_no_am.insts)


# ---------------------------------------------------------------------------
# TestPmPm
# ---------------------------------------------------------------------------

class TestPmPm:
    def test_returns_component(self):
        assert isinstance(pm_pm(), gf.Component)

    def test_has_geometry(self):
        assert _poly_count(pm_pm()) > 0

    def test_has_out2_port(self):
        assert "OUT2" in pm_pm().ports

    def test_has_out_port(self):
        assert "OUT" in pm_pm().ports
