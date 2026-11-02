"""
Tests for layout.pdk: drawing a ribbon device, litho-biased.

Ribbons are inline dicts in the shape ``layout.pdk.element/2`` stores, so the geometry is
tested without file I/O -- the same reason test_gratings.py calls _focusing_grating_geometry
directly. The independent check against the parametric coupler goes through a file.
"""

import numpy as np
import pytest

from layout import pdk
from tests.pdk.conftest import ribbons, write_element

#: A symmetric coupler: two 0.7 um guides on a 1.35 um pitch, so the gap is 0.65 um.
COUPLER = ribbons([-0.675, 0.675], width=0.7)["ribbons"]
SINGLE = ribbons([0.0], width=0.7)["ribbons"]


def _draw(arms, **bias):
    return pdk._draw_ribbons(arms, "dc_1550nm_test", **bias)


def _measure(component, x=0.123):
    """``(widths, gap, pitch)`` of the drawn guides on a cut across the device."""
    import gdsfactory as gf

    spans = []
    for polys in component.get_polygons().values():
        for poly in polys:
            pts = np.array([[p.x, p.y] for p in poly.each_point_hull()]) * gf.kcl.dbu
            hits = [
                a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
                for a, b in zip(pts, np.roll(pts, -1, axis=0))
                if (a[0] - x) * (b[0] - x) < 0
            ]
            if len(hits) >= 2:
                spans.append((min(hits), max(hits)))
    spans.sort()
    widths = [hi - lo for lo, hi in spans]
    if len(spans) != 2:
        return widths, None, None
    return (
        widths,
        spans[1][0] - spans[0][1],
        ((spans[1][0] + spans[1][1]) - (spans[0][0] + spans[0][1])) / 2,
    )


def test_unbiased_ribbons_are_drawn_at_their_rows():
    pytest.importorskip("gdsfactory")
    c = _draw(COUPLER)
    widths, gap, pitch = _measure(c)
    assert widths == pytest.approx([0.7, 0.7])
    assert gap == pytest.approx(0.65)
    assert pitch == pytest.approx(1.35)
    assert [p.width for p in c.ports] == pytest.approx([0.7] * 8)


def test_bias_width_fattens_the_guides_and_holds_the_pitch():
    pytest.importorskip("gdsfactory")
    widths, gap, pitch = _measure(_draw(COUPLER, bias_width=0.05))
    assert widths == pytest.approx([0.75, 0.75])  # an under-etch: more metal
    assert gap == pytest.approx(0.60)  # ...taken out of the gap
    assert pitch == pytest.approx(1.35)  # ...at a fixed pitch


def test_bias_spacing_opens_the_pitch_and_holds_the_width(subtests):
    pytest.importorskip("gdsfactory")
    with subtests.test("two arms"):
        widths, gap, pitch = _measure(_draw(COUPLER, bias_spacing=0.10))
        assert widths == pytest.approx([0.7, 0.7])
        assert gap == pytest.approx(0.75)
        assert pitch == pytest.approx(1.45)

    with subtests.test("every pitch of a three- or four-arm device grows by the bias"):
        for arms in ([-1.5, 0.0, 1.5], [-3.0, -1.5, 0.0, 1.5]):
            c = _draw(ribbons(arms)["ribbons"], bias_spacing=0.2)
            west = sorted(p.center[1] for p in c.ports if p.orientation == 180)
            assert np.diff(west) == pytest.approx([1.7] * (len(arms) - 1)), arms
            assert np.mean(west) == pytest.approx(np.mean(arms)), arms


def test_the_biases_compose_as_the_parametric_coupler_does():
    """The executable form of "the same knobs": imported and hand-built must agree."""
    pytest.importorskip("gdsfactory")
    from layout.devices import couplers

    for bias_width in (-0.05, 0, 0.05):
        for bias_spacing in (-0.05, 0, 0.10):
            bias = dict(bias_width=bias_width, bias_spacing=bias_spacing)
            imported = _measure(_draw(COUPLER, **bias))
            built = _measure(couplers.directional_coupler(width=0.7, gap=0.65, length=40, **bias))
            assert imported[0] == pytest.approx(built[0], abs=1e-6), bias
            assert imported[1] == pytest.approx(built[1], abs=1e-6), bias
            assert imported[2] == pytest.approx(built[2], abs=1e-6), bias


def test_ports_report_the_biased_width():
    pytest.importorskip("gdsfactory")
    c = _draw(COUPLER, bias_width=0.05)
    assert [p.width for p in c.ports] == pytest.approx([0.75] * 8)


def test_ports_translate_with_their_arm():
    pytest.importorskip("gdsfactory")
    plain = {p.name: p.center for p in _draw(COUPLER).ports}
    moved = {p.name: p.center for p in _draw(COUPLER, bias_spacing=0.10).ports}
    for name, (x, y) in plain.items():
        assert moved[name][0] == pytest.approx(x)  # along the guide: fixed
        assert moved[name][1] == pytest.approx(y + np.sign(y) * 0.05)  # across it: half of it
    # A width bias moves nothing.
    widened = {p.name: p.center for p in _draw(COUPLER, bias_width=0.05).ports}
    for name, center in plain.items():
        assert widened[name] == pytest.approx(center)


def test_a_2x2_is_published_in_the_library_port_convention(subtests):
    pytest.importorskip("gdsfactory")
    for bias in ({}, {"bias_width": 0.05, "bias_spacing": 0.1}):
        ports = {p.name: p for p in _draw(COUPLER, **bias).ports}
        with subtests.test("o1-o4 counterclockwise from the lower left", **bias):
            for name, (sx, sy), orientation in (
                ("o1", (-1, -1), 180),
                ("o2", (-1, 1), 180),
                ("o3", (1, 1), 0),
                ("o4", (1, -1), 0),
            ):
                assert np.sign(ports[name].center) == pytest.approx([sx, sy]), name
                assert ports[name].orientation == orientation, name

        with subtests.test("each corner alias sits on its numbered port", **bias):
            for corner, name in (("ll", "o1"), ("ul", "o2"), ("ur", "o3"), ("lr", "o4")):
                assert tuple(ports[corner].center) == tuple(ports[name].center), corner


def test_pathlength_is_the_rail_polyline(subtests):
    pytest.importorskip("gdsfactory")
    arm = {"layer": "wg", "ports": ["o1", "o2"], "xyw": [[0, 0, 0.5], [3, 4, 0.5], [6, 4, 0.6]]}
    with subtests.test("every port of a guide reads its polyline length"):
        for port in _draw([arm]).ports:
            assert port.info["pathlength"] == pytest.approx(8.0)

    with subtests.test("a width bias leaves it; a spacing bias moves each guide rigidly"):
        for port in _draw(COUPLER, bias_width=0.05, bias_spacing=0.1).ports:
            assert port.info["pathlength"] == pytest.approx(20.0)


def test_a_port_is_w_rounded_to_2nm_while_the_guide_keeps_w():
    pytest.importorskip("gdsfactory")
    c = _draw(ribbons([-0.675, 0.675], width=0.7003063784360822)["ribbons"], bias_width=0.05)
    assert [p.width for p in c.ports] == pytest.approx([0.75] * 8)
    assert _measure(c)[0] == pytest.approx([0.7503063784360822] * 2, abs=1e-3)


def test_one_arm_takes_a_width_bias():
    pytest.importorskip("gdsfactory")
    widths, _, _ = _measure(_draw(SINGLE, bias_width=0.05))
    assert widths == pytest.approx([0.75])


def test_one_arm_refuses_a_spacing_bias():
    # Nothing to separate; a silent no-op would quietly drop an axis of a sweep.
    with pytest.raises(ValueError, match="two or more waveguides"):
        _draw(SINGLE, bias_spacing=0.05)


def test_bias_that_inverts_a_waveguide_raises():
    with pytest.raises(ValueError, match="would invert"):
        _draw(COUPLER, bias_width=-0.7)


def _sampled_coupler(width, gap, length, **kwargs):
    """Ribbons cut vertically through ``directional_coupler_straight``'s unbiased outline."""
    import gdsfactory as gf

    from layout.core import layers
    from layout.devices import couplers

    reference = couplers.directional_coupler_straight(width=width, gap=gap, length=length, **kwargs)
    west, east = reference.ports["o1"].center[0], reference.ports["o4"].center[0]
    x = np.unique(np.r_[np.linspace(west, east, 801), -length / 2, length / 2])
    arms = []
    index = reference.kcl.layout.layer(*layers.layer("wg"))
    for poly in gf.kdb.Region(reference.kdb_cell.begin_shapes_rec(index)).merged().each():
        a = np.array([[p.x, p.y] for p in poly.each_point_hull()]) * reference.kcl.dbu
        b = np.roll(a, -1, axis=0)
        rows = []
        for xi in x:
            cut = ((a[:, 0] - xi) * (b[:, 0] - xi) <= 0) & (a[:, 0] != b[:, 0])
            y = a[cut, 1] + (b[cut, 1] - a[cut, 1]) * (xi - a[cut, 0]) / (b[cut, 0] - a[cut, 0])
            rows.append([xi, (y.min() + y.max()) / 2, y.max() - y.min()])
        arms.append(np.asarray(rows))
    lower, upper = sorted(arms, key=lambda rows: rows[:, 1].mean())
    return {
        "ribbons": [
            {"layer": "wg", "ports": ["o1", "o4"], "xyw": lower.tolist()},
            {"layer": "wg", "ports": ["o2", "o3"], "xyw": upper.tolist()},
        ]
    }


def test_a_sampled_coupler_biases_as_directional_coupler_does(tmp_lib, subtests):
    """An independent reference for the bias algebra and the 2x2 numbering.

    The ribbons are cut from the unbiased parametric coupler, so they equal it exactly only
    where its guides run straight; that coupling section must XOR to zero under each bias.
    """
    import gdsfactory as gf

    from layout.core import layers
    from layout.devices import couplers

    shape = {"width": 0.7, "gap": 0.65, "length": 20.0, "radius": 20.0}
    write_element(tmp_lib, "dc_1550nm_sampled", _sampled_coupler(**shape))
    box = gf.kdb.Region(gf.kdb.Box(-10_000, -10_000, 10_000, 10_000))  # |x| <= length / 2

    def region(component):
        index = component.kcl.layout.layer(*layers.layer("wg"))
        return gf.kdb.Region(component.kdb_cell.begin_shapes_rec(index)).merged()

    for bias in ({}, {"bias_width": 0.02}, {"bias_spacing": 0.05}):
        loaded = pdk.load_component(tmp_lib, "dc_1550nm_sampled", **bias)
        reference = couplers.directional_coupler_straight(**shape, **bias)
        with subtests.test("the coupling section XORs to zero", **bias):
            assert ((region(loaded) ^ region(reference)) & box).is_empty()

        with subtests.test("o1-o4 and the corner aliases sit where the coupler's do", **bias):
            for name in ("o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr"):
                got, want = loaded.ports[name], reference.ports[name]
                assert got.center == pytest.approx(want.center, abs=1e-3), name
                assert got.orientation == want.orientation, name
