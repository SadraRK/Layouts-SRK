"""
Tests for layout.nonlinear.ppln.
"""

from collections import Counter

import gdsfactory as gf
import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.nonlinear.ppln import ppln_electrode, ppln_electrode_2layer, ppln_pins
from tests.helpers import column, merged_region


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


def _row(component, y, layer=Layers.poleelectrode):
    """Sorted ``(left, right)`` of the material a horizontal line at ``y`` crosses."""
    cut = merged_region(component, layer) & kdb.Region(
        kdb.Box(-(10**9), round(y * 1e3), 10**9, round(y * 1e3) + 1)
    )
    return np.array(sorted((p.bbox().left * 1e-3, p.bbox().right * 1e-3) for p in cut.each()))


def _pin_row_x(component, layer):
    """x-centers of the polygons in the densest y row -- the pin train."""
    polys = component.get_polygons(merge=False).get(gf.get_layer(layer), [])
    rows = Counter(round((p.bbox().bottom + p.bbox().top) / 2 * 1e-3, 1) for p in polys)
    y0, _ = rows.most_common(1)[0]
    return np.array(
        sorted(
            (p.bbox().left + p.bbox().right) / 2 * 1e-3
            for p in polys
            if abs((p.bbox().bottom + p.bbox().top) / 2 * 1e-3 - y0) < 0.5
        )
    )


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


def _combs(component, layer=Layers.poleelectrode):
    """Separate pieces of metal on *layer*, less the 20 um name text, its only other geometry."""
    return sum(p.bbox().height() * 1e-3 > 30 for p in merged_region(component, layer).each())


class TestPpln:
    """layout.nonlinear.ppln"""

    def test_ppln_pins(self, subtests):
        base = dict(pin_width=1, electrode_gap=12.5, outer_gap=64)
        with subtests.test("bbox centered on origin"):
            bb = _bbox(ppln_pins(**base))
            assert abs(bb.left + bb.right) < 1e-3 and abs(bb.bottom + bb.top) < 1e-3

        for gap, outer, aspect in ((12.5, 64, 15), (10, 50, 1)):
            with subtests.test(f"tips {gap} um apart inside a {outer} um rail-to-rail span"):
                c = ppln_pins(
                    pin_width=1.0, electrode_gap=gap, outer_gap=outer, electrode_tip_aspect=aspect
                )
                assert column(merged_region(c, Layers.poleelectrode), 0) == pytest.approx(
                    [(-outer / 2, -gap / 2), (gap / 2, outer / 2)], abs=2e-3
                )

        with subtests.test("each arm is pin_width wide"):
            for width in (0.5, 2.0):
                arms = _row(ppln_pins(pin_width=width, electrode_gap=12.5, outer_gap=64), 31.9)
                assert arms[:, 1] - arms[:, 0] == pytest.approx([width], abs=2e-3)

        with subtests.test("tips that fill the span are refused"):
            with pytest.raises(ValueError, match="leaving no arm"):
                ppln_pins(pin_width=2, electrode_gap=12.5, outer_gap=64, electrode_tip_aspect=26)

        with subtests.test("custom layer"):
            c = ppln_pins(**base, layer=Layers.poleelectrodetop)
            assert _has_layer(c, Layers.poleelectrodetop)

    def test_ppln_electrode(self, subtests):
        # ppln_electrode is NOT @gf.cell-decorated, so each call needs a unique name.
        rng = (0, 50)
        # y = 31.9 cuts the pin arms just inside the rail at outer_gap / 2 = 32
        for period, duty in ((4.0, 0.3), (5.0, 0.5), (6.7, 0.45)):
            with subtests.test(f"pins sit {period} um apart, each {duty} of it wide"):
                arms = _row(
                    ppln_electrode(
                        period=period, range_x=(0, 200), duty_cycle=duty, name=f"pitch_{period}"
                    ),
                    31.9,
                )
                assert np.diff(arms.mean(1)) == pytest.approx(period, abs=1e-3)
                assert arms[:, 1] - arms[:, 0] == pytest.approx(round(duty * period, 2), abs=1e-3)
                assert len(arms) == np.ceil(200 / period)

        with subtests.test("a chirp runs from the first period to the last"):
            arms = _row(
                ppln_electrode(period=(4.0, 6.0), range_x=(0, 400), name="chirp_ramp"), 31.9
            )
            centers = arms.mean(1)
            pitch = np.diff(centers)
            assert pitch[0] == pytest.approx(4.0, abs=0.01)
            assert np.all(np.diff(pitch) > 0)
            # each pitch is the linear period at the pin that starts it
            assert pitch == pytest.approx(4 + 2 * centers[:-1] / 400, abs=0.01)
            # widths are rounded to 10 nm, so the duty holds to 5 nm over the shortest period
            assert (arms[:-1, 1] - arms[:-1, 0]) / pitch == pytest.approx(0.3, abs=0.005 / 4)

        with subtests.test("each segment is one comb above and one below, pads included"):
            for i, pad_offset in enumerate(((0, -15), (200, 0), (-100, -20))):
                c = ppln_electrode(
                    period=4, range_x=(0, 400), pad_offset=pad_offset, name=f"nets_{i}"
                )
                assert _combs(c) == 2, pad_offset

        with subtests.test("a pad that would leave its rail is refused, to the micron"):
            kw = dict(period=4, range_x=(0, 400), pad_size=(150, 75))
            with pytest.raises(ValueError, match="off its rail"):
                ppln_electrode(**kw, pad_offset=(0, 1), name="lift")
            # y = 40 cuts the rail (32 to 52 um), which the centered pad does not overhang
            ((left, right),) = _row(ppln_electrode(**kw, name="rail_span"), 40)
            reach = (right - left + 150) / 2
            assert _combs(ppln_electrode(**kw, pad_offset=(reach - 0.5, -15), name="reach")) == 2
            with pytest.raises(ValueError, match="off the rail"):
                ppln_electrode(**kw, pad_offset=(-reach - 0.5, -15), name="overreach")

        with subtests.test("a dict label_text is written one key=value per line"):
            c = ppln_electrode(
                period=4, range_x=(0, 50), label_text={"p": 4, "d": 0.3}, name="label_dict"
            )
            texts = [
                t.text.string
                for seg in c.insts
                for t in seg.cell.shapes(gf.get_layer((Layers.poleelectrode[0], 1))).each()
                if t.is_text()
            ]
            assert texts == ["p=4\nd=0.3"]

        with subtests.test("a label_text that is neither str nor dict is refused"):
            with pytest.raises(ValueError, match="label_text"):
                ppln_electrode(period=4, range_x=(0, 50), label_text=3, name="label_int")

        with subtests.test("a scalar range_x runs from zero"):
            arms = _row(ppln_electrode(period=4, range_x=40, name="range_scalar"), 31.9)
            assert arms.mean(1)[0] == pytest.approx(0, abs=1e-3)

        with subtests.test("a non-positive period is refused"):
            with pytest.raises(ValueError, match="positive poling period"):
                ppln_electrode(period=(0.0, 4.0), range_x=(0, 50), name="period_zero")

        with subtests.test("larger range_x gives wider electrode"):
            # The name is drawn as text, so equal-length names keep it out of the bbox.
            narrow = ppln_electrode(period=4, range_x=(0, 50), name="rxA")
            wide = ppln_electrode(period=4, range_x=(0, 200), name="rxB")
            assert _bbox(wide).width() > _bbox(narrow).width()

        with subtests.test("period=None defaults to box"):
            c = ppln_electrode(period=None, range_x=(0, 50), name="pnone")
            assert isinstance(c, gf.Component) and len(_flatten_polygons(c)) > 0

        with subtests.test("smaller max_length yields more segments"):
            small = ppln_electrode(period=4, range_x=(0, 1000), max_length=200, name="ml_small")
            large = ppln_electrode(period=4, range_x=(0, 1000), max_length=500, name="ml_large")
            assert len(large.insts) < len(small.insts)

        with subtests.test("every segment cell is placed in the electrode"):
            c = ppln_electrode(period=4, range_x=(0, 1000), max_length=200, name="ml_cells")
            built = {k.name for k in gf.kcl.each_cell() if k.name.startswith("ppln_ml_cells_")}
            assert built == {inst.cell.name for inst in c.insts}

        with subtests.test("pad size affects bbox height"):
            small = ppln_electrode(period=4, range_x=rng, pad_size=(50, 50), name="pad_sm")
            large = ppln_electrode(period=4, range_x=rng, pad_size=(50, 150), name="pad_lg")
            assert _bbox(large).height() > _bbox(small).height()

        with subtests.test("window and electrode layers present"):
            assert _has_layer(
                ppln_electrode(
                    period=4, range_x=rng, window_layer=Layers.polewindow, name="win_lyr"
                ),
                Layers.polewindow,
            )
            assert _has_layer(
                ppln_electrode(period=4, range_x=rng, layer=Layers.poleelectrode, name="elec_lyr"),
                Layers.poleelectrode,
            )
            assert _has_layer(
                ppln_electrode(
                    period=4, range_x=rng, layer=Layers.poleelectrodetop, name="top_lyr"
                ),
                Layers.poleelectrodetop,
            )

        with subtests.test("pads/rails/windows follow layer= and window_layer= (not hardcoded)"):
            c = ppln_electrode(
                period=4,
                range_x=rng,
                layer=Layers.poleelectrodetop,
                window_layer=Layers.poleetchwindow,
                name="pads_follow",
            )
            by_layer = _flatten_polygons_by_layer(c)
            assert len(by_layer.get(tuple(Layers.poleelectrodetop), [])) > 0
            assert len(by_layer.get(tuple(Layers.poleetchwindow), [])) > 0
            assert len(by_layer.get(tuple(Layers.poleelectrode), [])) == 0
            assert len(by_layer.get(tuple(Layers.polewindow), [])) == 0

        with subtests.test("center rectangles work for every period form"):
            periods = [4, (3.5, 4.5), (np.array([0.0, 50.0]), np.array([3.5, 4.5]))]
            for i, period in enumerate(periods):
                c = ppln_electrode(
                    period=period, range_x=(0, 50), center_rect_height=5, name=f"crect{i}"
                )
                assert len(_flatten_polygons(c)) > 0

        with subtests.test("pi phase shift moves every pin by half a period"):
            period = 4
            c0 = ppln_electrode(period=period, range_x=(0, 50), electrode_phase=0, name="phase0")
            cp = ppln_electrode(
                period=period, range_x=(0, 50), electrode_phase=np.pi, name="phasepi"
            )
            shift = _row(cp, 31.9).mean(1) - _row(c0, 31.9).mean(1)
            assert shift == pytest.approx(period / 2, abs=1e-3)

        # Both segment ends follow the placed pins, which a phase shift moves off x.
        cases = {
            "chirped": dict(period=(3.5, 4.5)),
            "chirped, pi phase": dict(period=(3.5, 4.5), electrode_phase=np.pi),
            "sampled, pi phase": dict(
                period=(np.array([0.0, 1000.0]), np.array([3.5, 4.5])), electrode_phase=np.pi
            ),
        }
        for tag, kw in cases.items():
            with subtests.test(f"segment rails span their pin train ({tag})"):
                c = ppln_electrode(
                    **kw,
                    range_x=(0, 1000),
                    max_length=200,
                    name="rail_" + tag.replace(", ", "_").replace(" ", "_"),
                )
                spans = list(_segment_rail_and_pins(c))
                assert len(spans) == 5
                for (rail_l, rail_r), (pin_l, pin_r) in spans:
                    assert rail_l == pytest.approx(pin_l, abs=0.002)
                    assert rail_r == pytest.approx(pin_r, abs=0.002)

    def test_ppln_electrode_2layer(self, subtests):
        # Like ppln_electrode, it is NOT @gf.cell-decorated, so each call needs
        # a unique name.
        kw = dict(period=4, range_x=(0, 50))
        with subtests.test("has both pole-electrode layers"):
            c = ppln_electrode_2layer(**kw, name="2l_layers")
            assert _has_layer(c, Layers.poleelectrode) and _has_layer(c, Layers.poleelectrodetop)

        with subtests.test("array period pair works"):
            c = ppln_electrode_2layer(
                period=(np.array([0.0, 50.0]), np.array([3.5, 4.5])),
                range_x=(0, 50),
                name="2l_array",
            )
            assert len(_flatten_polygons(c)) > 0

        with subtests.test("pad_offset default matches ppln_electrode"):
            two = ppln_electrode_2layer(**kw, name="2l_off")
            one = ppln_electrode(**kw, name="1l_off")
            assert two.dbbox().height() == pytest.approx(one.dbbox().height())

        with subtests.test("duplicate name raises"):
            ppln_electrode_2layer(**kw, name="2l_dup")
            with pytest.raises(ValueError):
                ppln_electrode_2layer(**kw, name="2l_dup")

        with subtests.test("a segment too short to reach its side-by-side pads is refused"):
            with pytest.raises(ValueError, match="off the rail"):
                ppln_electrode_2layer(period=4, range_x=(0, 19), name="2l_short")
            c = ppln_electrode_2layer(period=4, range_x=(0, 21), name="2l_reach")
            assert (_combs(c, Layers.poleelectrode), _combs(c, Layers.poleelectrodetop)) == (2, 2)

        for tag, period in (
            ("constant", 5.0),
            ("chirped up", (5.0, 6.0)),
            ("chirped down", (6.0, 4.0)),
            ("sampled", (np.array([0.0, 1000.0]), np.array([5.0, 6.0]))),
            ("sampled bow", (np.array([0.0, 500.0, 1000.0]), np.array([5.0, 5.8, 5.4]))),
        ):
            with subtests.test(f"the top layer sits half a local period on ({tag})"):
                c = ppln_electrode_2layer(
                    period=period, range_x=(0, 1000), name=f"interleave_{tag.replace(' ', '_')}"
                )
                bottom = _pin_row_x(c, Layers.poleelectrode)
                top = _pin_row_x(c, Layers.poleelectrodetop)
                midpoints = (bottom[:-1] + bottom[1:]) / 2
                n = min(len(midpoints), len(top) - 1)
                assert n > 100
                # the top layer sits half a *local* period on, to within the 1 nm grid
                assert np.abs(top[:n] - midpoints[:n]).max() < 0.002
