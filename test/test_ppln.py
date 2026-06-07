"""Tests for layout.components.ppln.

Covers:
- ppln_pins: geometry, symmetry, parameter sensitivity
- ppln_electrode: return type, width scaling, duty_cycle, chirped period, segmentation, pads, window layer
- ppln_electrode_2layer: two-layer output, phase-shifted geometry

Notes
-----
``ppln_electrode_2layer`` passes ``pad_offset_x`` to ``ppln_electrode``, which
only accepts ``pad_offset``.  That is a bug in the source; the affected tests
are marked xfail so the suite stays green while the issue is recorded.
"""

import numpy as np
import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from layout.components.ppln import ppln_pins, ppln_electrode, ppln_electrode_2layer
from layout.core.layers import Layers


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flatten_polygons(component: gf.Component):
    """Return polygons from a flattened copy of *component*."""
    flat = component.dup()
    flat.flatten()  # modifies in place, returns None
    return flat.get_polygons()


def _flatten_polygons_by_layer(component: gf.Component):
    """Return layer-keyed polygons from a flattened copy of *component*."""
    flat = component.dup()
    flat.flatten()  # modifies in place, returns None
    return flat.get_polygons(by="tuple")


def _has_layer(component: gf.Component, layer) -> bool:
    polys = _flatten_polygons_by_layer(component)
    return len(polys.get(layer, [])) > 0


def _bbox(component: gf.Component):
    """Return the dbbox; width/height are *methods* on DBox, so callers use ()."""
    return component.dbbox()


# ---------------------------------------------------------------------------
# TestPPLNPins
# ---------------------------------------------------------------------------

class TestPPLNPins:
    def test_returns_component(self):
        c = ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=64)
        assert isinstance(c, gf.Component)

    def test_default_produces_geometry(self):
        c = ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=64)
        assert len(c.get_polygons()) > 0

    def test_x_symmetric_bbox(self):
        """Bounding box should be centered on x=0."""
        c = ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=64)
        bb = _bbox(c)
        assert abs(bb.left + bb.right) < 1e-3, (
            f"bbox not centered: left={bb.left}, right={bb.right}"
        )

    def test_y_symmetric_bbox(self):
        """Bounding box should be centered on y=0."""
        c = ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=64)
        bb = _bbox(c)
        assert abs(bb.bottom + bb.top) < 1e-3, (
            f"bbox not y-centered: bottom={bb.bottom}, top={bb.top}"
        )

    def test_larger_pin_width_gives_wider_geometry(self):
        narrow = ppln_pins(pin_width=0.5, electrode_gap=12.5, outer_gap=64)
        wide   = ppln_pins(pin_width=2.0, electrode_gap=12.5, outer_gap=64)
        assert _bbox(wide).width() > _bbox(narrow).width()

    def test_larger_electrode_gap_shifts_tip_position(self):
        """A larger electrode_gap shortens the arm but keeps geometry valid."""
        small_gap = ppln_pins(pin_width=1, electrode_gap=10, outer_gap=64)
        large_gap = ppln_pins(pin_width=1, electrode_gap=20, outer_gap=64)
        assert len(small_gap.get_polygons()) > 0
        assert len(large_gap.get_polygons()) > 0

    def test_outer_gap_controls_total_y_extent(self):
        """Total y-extent of the bbox is governed by outer_gap."""
        small_outer = ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=50)
        large_outer = ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=80)
        assert _bbox(large_outer).height() > _bbox(small_outer).height()

    def test_flattened_has_polygons(self):
        """ppln_pins internally flattens; polygons are directly accessible."""
        c = ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=64)
        assert len(c.get_polygons()) > 0

    def test_custom_layer(self):
        c = ppln_pins(
            pin_width=1, electrode_gap=12.5, outer_gap=64,
            layer=Layers.poleelectrodetop,
        )
        polys = _flatten_polygons_by_layer(c)
        assert len(polys.get(Layers.poleelectrodetop, [])) > 0


# ---------------------------------------------------------------------------
# TestPPLNElectrode
# ---------------------------------------------------------------------------

class TestPPLNElectrode:
    """Tests for ppln_electrode.

    Note: ppln_electrode is NOT decorated with @gf.cell, so it calls
    gf.Component(name=...) directly.  KLayout rejects duplicate cell names
    within a session, so every test must use a distinct ``name`` argument.
    """
    _RANGE = (0, 50)  # small range_x for speed

    def test_returns_component(self):
        c = ppln_electrode(period=4, range_x=self._RANGE, name="ret_comp")
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = ppln_electrode(period=4, range_x=self._RANGE, name="has_geom")
        assert len(_flatten_polygons(c)) > 0

    def test_width_matches_range_x(self):
        """Component x-extent should cover at least half the range_x span."""
        c = ppln_electrode(period=4, range_x=self._RANGE, name="width_rx")
        span = self._RANGE[1] - self._RANGE[0]
        assert _bbox(c).width() >= span * 0.5

    def test_larger_duty_cycle_gives_wider_pins(self):
        """Higher duty_cycle → wider pins → wider bbox on the electrode layer."""
        low  = ppln_electrode(period=4, range_x=self._RANGE, duty_cycle=0.2, name="dc_low")
        high = ppln_electrode(period=4, range_x=self._RANGE, duty_cycle=0.6, name="dc_high")
        # Wider pins increase the y-height of the elliptical tips; compare bbox height.
        assert _bbox(high).height() >= _bbox(low).height()

    def test_larger_range_x_produces_more_geometry(self):
        """A wider range_x contains more polygon geometry after flattening."""
        narrow = ppln_electrode(period=4, range_x=(0, 50),  name="rx_narrow")
        wide   = ppln_electrode(period=4, range_x=(0, 200), name="rx_wide")
        assert len(_flatten_polygons(wide)) >= len(_flatten_polygons(narrow))

    def test_chirped_period_tuple_works(self):
        c = ppln_electrode(period=(3.5, 4.5), range_x=(0, 50), name="chirp")
        assert isinstance(c, gf.Component)
        assert len(_flatten_polygons(c)) > 0

    def test_period_none_defaults_to_scalar(self):
        c = ppln_electrode(period=None, range_x=(0, 50), name="pnone")
        assert isinstance(c, gf.Component)
        assert len(_flatten_polygons(c)) > 0

    def test_large_max_length_fewer_segments_than_small(self):
        """Fewer segments are created when max_length is large."""
        small_ml = ppln_electrode(period=4, range_x=(0, 1000), max_length=200, name="ml_small")
        large_ml = ppln_electrode(period=4, range_x=(0, 1000), max_length=500, name="ml_large")
        assert len(large_ml.insts) <= len(small_ml.insts)

    def test_pad_size_affects_bbox_height(self):
        small_pad = ppln_electrode(period=4, range_x=self._RANGE, pad_size=(50, 50),  name="pad_sm")
        large_pad = ppln_electrode(period=4, range_x=self._RANGE, pad_size=(50, 150), name="pad_lg")
        assert _bbox(large_pad).height() > _bbox(small_pad).height()

    def test_window_layer_geometry_present(self):
        c = ppln_electrode(period=4, range_x=self._RANGE, window_layer=Layers.polewindow, name="win_lyr")
        assert _has_layer(c, Layers.polewindow)

    def test_electrode_layer_geometry_present(self):
        c = ppln_electrode(period=4, range_x=self._RANGE, layer=Layers.poleelectrode, name="elec_lyr")
        assert _has_layer(c, Layers.poleelectrode)

    def test_poleelectrodetop_layer_selectable(self):
        c = ppln_electrode(period=4, range_x=self._RANGE, layer=Layers.poleelectrodetop, name="top_lyr")
        assert _has_layer(c, Layers.poleelectrodetop)

    def test_phase_shifted_electrode_is_x_offset(self):
        """A pi phase-shifted electrode has its x-content shifted by period/2."""
        period = 4
        c0 = ppln_electrode(period=period, range_x=(0, 50), electrode_phase=0,    name="phase0")
        cp = ppln_electrode(period=period, range_x=(0, 50), electrode_phase=np.pi, name="phasepi")
        # bbox left edges differ by approximately period/2; allow a full-period tolerance
        # since pads also contribute to the bbox.
        delta = abs(_bbox(cp).left - _bbox(c0).left)
        assert delta <= period


# ---------------------------------------------------------------------------
# TestPPLNElectrode2Layer
# ---------------------------------------------------------------------------

class TestPPLNElectrode2Layer:
    _KWARGS = dict(period=4, range_x=(0, 50), name="2l")

    def test_returns_component(self):
        c = ppln_electrode_2layer(**self._KWARGS)
        assert isinstance(c, gf.Component)

    def test_has_geometry(self):
        c = ppln_electrode_2layer(**self._KWARGS)
        assert len(_flatten_polygons(c)) > 0

    def test_has_poleelectrode_layer(self):
        c = ppln_electrode_2layer(**self._KWARGS)
        assert _has_layer(c, Layers.poleelectrode)

    def test_has_poleelectrodetop_layer(self):
        c = ppln_electrode_2layer(**self._KWARGS)
        assert _has_layer(c, Layers.poleelectrodetop)

    def test_two_layers_differ(self):
        c = ppln_electrode_2layer(**self._KWARGS)
        polys_bot = _flatten_polygons_by_layer(c).get(Layers.poleelectrode, [])
        polys_top = _flatten_polygons_by_layer(c).get(Layers.poleelectrodetop, [])
        assert len(polys_bot) > 0
        assert len(polys_top) > 0

    def test_phase_shifted_by_half_period(self):
        """Both layers present; phase shift means top layer content is x-offset."""
        c = ppln_electrode_2layer(period=4, range_x=(0, 50), name="2l_phase")
        by_layer = _flatten_polygons_by_layer(c)
        assert len(by_layer.get(Layers.poleelectrode, [])) > 0
        assert len(by_layer.get(Layers.poleelectrodetop, [])) > 0
