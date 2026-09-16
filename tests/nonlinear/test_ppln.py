"""Tests for layout.nonlinear.ppln."""

from collections import Counter

import numpy as np
import pytest
import gdsfactory as gf

from layout.nonlinear.ppln import ppln_pins, ppln_electrode, ppln_electrode_2layer
from layout.core.layers import Layers
from tests.helpers import assert_valid_component


def _flatten_polygons(component):
    flat = component.dup()
    flat.flatten()
    return flat.get_polygons()


def _flatten_polygons_by_layer(component):
    flat = component.dup()
    flat.flatten()
    return flat.get_polygons(by="tuple")


def _has_layer(component, layer):
    # tuple(): gf-9.45 Layers.* are LayerEnums, which do not compare equal to
    # the (layer, datatype) tuple keys of get_polygons(by="tuple").
    return len(_flatten_polygons_by_layer(component).get(tuple(layer), [])) > 0


def _bbox(component):
    return component.dbbox()


def _pin_row_x(component, layer):
    """x-centers of the polygons in the densest y row -- the pin train."""
    polys = component.get_polygons(merge=False).get(gf.get_layer(layer), [])
    rows = Counter(round((p.bbox().bottom + p.bbox().top) / 2 * 1e-3, 1) for p in polys)
    y0, _ = rows.most_common(1)[0]
    return np.array(sorted((p.bbox().left + p.bbox().right) / 2 * 1e-3 for p in polys
                           if abs((p.bbox().bottom + p.bbox().top) / 2 * 1e-3 - y0) < 0.5))


def _segment_rail_and_pins(component, support_y=20):
    """Per segment, the (left, right) of its connecting rail and of its pin train."""
    for seg in component.insts:
        rails, pins = [], []
        for ref in seg.cell.insts:
            name, b = ref.cell.name, ref.dbbox()
            if "pins_" in name:
                pins.append((b.left, b.right))
            elif "rectangle" in name and abs(b.height() - support_y) < 0.01 and b.width() > 50:
                rails.append((b.left, b.right))
        if rails and pins:
            yield sorted(rails)[0], (min(p[0] for p in pins), max(p[1] for p in pins))


class TestPpln:
    """layout.nonlinear.ppln"""

    def test_ppln_pins(self, subtests):
        base = dict(pin_width=1, electrode_gap=12.5, outer_gap=64)
        with subtests.test("returns component with geometry"):
            assert_valid_component(ppln_pins(**base))

        with subtests.test("bbox centered on origin"):
            bb = _bbox(ppln_pins(**base))
            assert abs(bb.left + bb.right) < 1e-3 and abs(bb.bottom + bb.top) < 1e-3

        with subtests.test("larger pin width gives wider geometry"):
            assert _bbox(ppln_pins(pin_width=2.0, electrode_gap=12.5, outer_gap=64)).width() > \
                _bbox(ppln_pins(pin_width=0.5, electrode_gap=12.5, outer_gap=64)).width()

        with subtests.test("electrode gap variants stay valid"):
            assert len(ppln_pins(pin_width=1, electrode_gap=10, outer_gap=64).get_polygons()) > 0
            assert len(ppln_pins(pin_width=1, electrode_gap=20, outer_gap=64).get_polygons()) > 0

        with subtests.test("outer gap controls total y extent"):
            assert _bbox(ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=80)).height() > \
                _bbox(ppln_pins(pin_width=1, electrode_gap=12.5, outer_gap=50)).height()

        with subtests.test("custom layer"):
            c = ppln_pins(**base, layer=Layers.poleelectrodetop)
            assert _has_layer(c, Layers.poleelectrodetop)

    def test_ppln_electrode(self, subtests):
        # ppln_electrode is NOT @gf.cell-decorated, so each call needs a unique name.
        rng = (0, 50)
        with subtests.test("returns component with geometry"):
            c = ppln_electrode(period=4, range_x=rng, name="ret_comp")
            assert isinstance(c, gf.Component) and len(_flatten_polygons(c)) > 0

        with subtests.test("width covers at least half of range_x"):
            c = ppln_electrode(period=4, range_x=rng, name="width_rx")
            assert _bbox(c).width() >= (rng[1] - rng[0]) * 0.5

        with subtests.test("larger range_x gives wider electrode"):
            # The name is drawn as text, so equal-length names keep it out of the bbox.
            narrow = ppln_electrode(period=4, range_x=(0, 50), name="rxA")
            wide = ppln_electrode(period=4, range_x=(0, 200), name="rxB")
            assert _bbox(wide).width() > _bbox(narrow).width()

        with subtests.test("chirped period tuple works"):
            c = ppln_electrode(period=(3.5, 4.5), range_x=(0, 50), name="chirp")
            assert isinstance(c, gf.Component) and len(_flatten_polygons(c)) > 0

        with subtests.test("period=None defaults to box"):
            c = ppln_electrode(period=None, range_x=(0, 50), name="pnone")
            assert isinstance(c, gf.Component) and len(_flatten_polygons(c)) > 0

        with subtests.test("smaller max_length yields more segments"):
            small = ppln_electrode(period=4, range_x=(0, 1000), max_length=200, name="ml_small")
            large = ppln_electrode(period=4, range_x=(0, 1000), max_length=500, name="ml_large")
            assert len(large.insts) < len(small.insts)

        with subtests.test("pad size affects bbox height"):
            small = ppln_electrode(period=4, range_x=rng, pad_size=(50, 50), name="pad_sm")
            large = ppln_electrode(period=4, range_x=rng, pad_size=(50, 150), name="pad_lg")
            assert _bbox(large).height() > _bbox(small).height()

        with subtests.test("window and electrode layers present"):
            assert _has_layer(ppln_electrode(period=4, range_x=rng, window_layer=Layers.polewindow, name="win_lyr"), Layers.polewindow)
            assert _has_layer(ppln_electrode(period=4, range_x=rng, layer=Layers.poleelectrode, name="elec_lyr"), Layers.poleelectrode)
            assert _has_layer(ppln_electrode(period=4, range_x=rng, layer=Layers.poleelectrodetop, name="top_lyr"), Layers.poleelectrodetop)

        with subtests.test("pads/rails/windows follow layer= and window_layer= (not hardcoded)"):
            # Regression: add_pads hardcoded poleelectrode/polewindow, so the
            # 2-layer stack's top electrode got bottom-mask pads.
            c = ppln_electrode(period=4, range_x=rng, layer=Layers.poleelectrodetop,
                               window_layer=Layers.poleetchwindow, name="pads_follow")
            by_layer = _flatten_polygons_by_layer(c)
            assert len(by_layer.get(tuple(Layers.poleelectrodetop), [])) > 0
            assert len(by_layer.get(tuple(Layers.poleetchwindow), [])) > 0
            assert len(by_layer.get(tuple(Layers.poleelectrode), [])) == 0
            assert len(by_layer.get(tuple(Layers.polewindow), [])) == 0

        with subtests.test("center rectangles work for every period form"):
            periods = [4, (3.5, 4.5), (np.array([0.0, 50.0]), np.array([3.5, 4.5]))]
            for i, period in enumerate(periods):
                c = ppln_electrode(period=period, range_x=(0, 50), center_rect_height=5,
                                   name=f"crect{i}")
                assert len(_flatten_polygons(c)) > 0

        with subtests.test("pi phase shift offsets x content by half a period"):
            period = 4
            c0 = ppln_electrode(period=period, range_x=(0, 50), electrode_phase=0, name="phase0")
            cp = ppln_electrode(period=period, range_x=(0, 50), electrode_phase=np.pi, name="phasepi")
            assert abs(_bbox(cp).left - _bbox(c0).left) == pytest.approx(period / 2, abs=0.5)

    def test_segment_rails_span_their_pin_train(self, subtests):
        # Both segment ends follow the placed pins, which a phase shift moves off x.
        cases = {
            "chirped": dict(period=(3.5, 4.5)),
            "chirped, pi phase": dict(period=(3.5, 4.5), electrode_phase=np.pi),
            "sampled, pi phase": dict(
                period=(np.array([0.0, 1000.0]), np.array([3.5, 4.5])),
                electrode_phase=np.pi),
        }
        for tag, kw in cases.items():
            with subtests.test(period=tag):
                c = ppln_electrode(**kw, range_x=(0, 1000), max_length=200,
                                   name="rail_" + tag.replace(", ", "_").replace(" ", "_"))
                spans = list(_segment_rail_and_pins(c))
                assert len(spans) == 5
                for (rail_l, rail_r), (pin_l, pin_r) in spans:
                    assert rail_l == pytest.approx(pin_l, abs=0.002)
                    assert rail_r == pytest.approx(pin_r, abs=0.002)

    def test_2layer_interleave_tracks_the_local_period(self, subtests):
        for tag, period in (("constant", 5.0), ("chirped up", (5.0, 6.0)),
                            ("chirped down", (6.0, 4.0))):
            with subtests.test(period=tag):
                c = ppln_electrode_2layer(period=period, range_x=(0, 1000),
                                          name=f"interleave_{tag.replace(' ', '_')}")
                bottom = _pin_row_x(c, Layers.poleelectrode)
                top = _pin_row_x(c, Layers.poleelectrodetop)
                midpoints = (bottom[:-1] + bottom[1:]) / 2
                n = min(len(midpoints), len(top) - 1)
                assert n > 100
                # the top layer sits half a *local* period on, to within the 1 nm grid
                assert np.abs(top[:n] - midpoints[:n]).max() < 0.002

    def test_ppln_electrode_2layer(self, subtests):
        # Like ppln_electrode, it is NOT @gf.cell-decorated, so each call needs
        # a unique name.
        kw = dict(period=4, range_x=(0, 50))
        with subtests.test("returns component with geometry"):
            c = ppln_electrode_2layer(**kw, name="2l_ret")
            assert isinstance(c, gf.Component) and len(_flatten_polygons(c)) > 0

        with subtests.test("has both pole-electrode layers"):
            c = ppln_electrode_2layer(**kw, name="2l_layers")
            assert _has_layer(c, Layers.poleelectrode) and _has_layer(c, Layers.poleelectrodetop)

        with subtests.test("array period pair works"):
            c = ppln_electrode_2layer(period=(np.array([0.0, 50.0]), np.array([3.5, 4.5])),
                                      range_x=(0, 50), name="2l_array")
            assert len(_flatten_polygons(c)) > 0

        with subtests.test("pad_offset default matches ppln_electrode"):
            two = ppln_electrode_2layer(**kw, name="2l_off")
            one = ppln_electrode(**kw, name="1l_off")
            assert two.dbbox().height() == pytest.approx(one.dbbox().height())

        with subtests.test("duplicate name raises"):
            ppln_electrode_2layer(**kw, name="2l_dup")
            with pytest.raises(ValueError):
                ppln_electrode_2layer(**kw, name="2l_dup")
