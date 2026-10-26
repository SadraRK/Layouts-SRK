"""
Tests for layout.pdk: rebuilding a stored device layout, litho-biased.

Payloads are inline dicts in the shape photonicspipeline writes, so the geometry is tested
without file I/O -- the same reason test_gratings.py calls _focusing_grating_geometry directly.
"""

import numpy as np
import pytest

from layout import pdk


def _ribbon(y, width, x0=-10.0, x1=10.0, n=9):
    """One straight waveguide as pp draws it: an edge out, the other edge back."""
    x = np.linspace(x0, x1, n)
    top = np.column_stack([x, np.full(n, y + width / 2)])
    bottom = np.column_stack([x, np.full(n, y - width / 2)])
    return np.vstack([top, bottom[::-1]])


def _payload(arms, width=0.7, **kw):
    """A ``device`` element payload: one CSR group on ``wg`` plus a port at each arm end."""
    polys = [_ribbon(y, width, **kw) for y in arms]
    verts = np.vstack(polys)
    offsets = np.cumsum([0] + [len(p) for p in polys])
    ports = {}
    for i, (y, poly) in enumerate(zip(arms, polys)):
        x0, x1 = poly[:, 0].min(), poly[:, 0].max()
        ports[f"o{2 * i + 1}"] = {
            "center": [x0, y],
            "width": width,
            "orientation": 180.0,
            "layer": "wg",
        }
        ports[f"o{2 * i + 2}"] = {
            "center": [x1, y],
            "width": width,
            "orientation": 0.0,
            "layer": "wg",
        }
    return {
        "__meta__": {"__schema__": "pp.pdk.element/1", "kind": "device", "wavelength": 1.55},
        "polygons": {"wg": {"vertices": verts.tolist(), "offsets": offsets.tolist()}},
        "ports": ports,
    }


#: A symmetric coupler: two 0.7 um guides on a 1.35 um pitch, so the gap is 0.65 um.
COUPLER = _payload([-0.675, 0.675], width=0.7)
SINGLE = _payload([0.0], width=0.7)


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


def test_unbiased_payload_is_drawn_verbatim():
    pytest.importorskip("gdsfactory")
    c = pdk.render_device(COUPLER)
    widths, gap, pitch = _measure(c)
    assert widths == pytest.approx([0.7, 0.7])
    assert gap == pytest.approx(0.65)
    assert pitch == pytest.approx(1.35)
    assert [p.width for p in c.ports] == pytest.approx([0.7] * 8)


def test_bias_width_fattens_the_guides_and_holds_the_pitch():
    pytest.importorskip("gdsfactory")
    widths, gap, pitch = _measure(pdk.render_device(COUPLER, bias_width=0.05))
    assert widths == pytest.approx([0.75, 0.75])  # an under-etch: more metal
    assert gap == pytest.approx(0.60)  # ...taken out of the gap
    assert pitch == pytest.approx(1.35)  # ...at a fixed pitch


def test_bias_spacing_opens_the_pitch_and_holds_the_width(subtests):
    pytest.importorskip("gdsfactory")
    with subtests.test("two arms"):
        widths, gap, pitch = _measure(pdk.render_device(COUPLER, bias_spacing=0.10))
        assert widths == pytest.approx([0.7, 0.7])
        assert gap == pytest.approx(0.75)
        assert pitch == pytest.approx(1.45)

    with subtests.test("every pitch of a three- or four-arm device grows by the bias"):
        for arms in ([-1.5, 0.0, 1.5], [-3.0, -1.5, 0.0, 1.5]):
            c = pdk.render_device(_payload(arms), bias_spacing=0.2)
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
            imported = _measure(pdk.render_device(COUPLER, **bias))
            built = _measure(couplers.directional_coupler(width=0.7, gap=0.65, length=40, **bias))
            assert imported[0] == pytest.approx(built[0], abs=1e-6), bias
            assert imported[1] == pytest.approx(built[1], abs=1e-6), bias
            assert imported[2] == pytest.approx(built[2], abs=1e-6), bias


def test_ports_report_the_biased_width():
    pytest.importorskip("gdsfactory")
    c = pdk.render_device(COUPLER, bias_width=0.05)
    assert [p.width for p in c.ports] == pytest.approx([0.75] * 8)


def test_ports_translate_with_their_arm():
    pytest.importorskip("gdsfactory")
    plain = {p.name: p.center for p in pdk.render_device(COUPLER).ports}
    moved = {p.name: p.center for p in pdk.render_device(COUPLER, bias_spacing=0.10).ports}
    for name, (x, y) in plain.items():
        assert moved[name][0] == pytest.approx(x)  # along the guide: fixed
        assert moved[name][1] == pytest.approx(y + np.sign(y) * 0.05)  # across it: half of it
    # A width bias moves nothing.
    widened = {p.name: p.center for p in pdk.render_device(COUPLER, bias_width=0.05).ports}
    for name, center in plain.items():
        assert widened[name] == pytest.approx(center)


def _with_corner_aliases(payload):
    """pp files a 2x2 coupler's corner names as ports of their own, at the same centers."""
    ports = dict(payload["ports"])
    for alias, name in (("ll", "o1"), ("lr", "o2"), ("ul", "o3"), ("ur", "o4")):
        ports[alias] = dict(ports[name])
    return dict(payload, ports=ports)


#: Corner aliases filed as ports of their own, as every committed ``dc_*`` carries them.
ALIASED = _with_corner_aliases(COUPLER)


def test_corner_aliases_are_one_arm_end_not_two():
    """Two names at one center are still one end of one waveguide, and both travel with it."""
    pytest.importorskip("gdsfactory")
    widths, gap, pitch = _measure(pdk.render_device(ALIASED, bias_spacing=0.10))
    assert widths == pytest.approx([0.7, 0.7])
    assert pitch == pytest.approx(1.45)

    moved = {p.name: p.center for p in pdk.render_device(ALIASED, bias_spacing=0.10).ports}
    assert len(moved) == 8
    assert moved["o1"][1] == pytest.approx(-0.675 - 0.05)
    for alias, name in (("ll", "o1"), ("ul", "o2"), ("ur", "o3"), ("lr", "o4")):
        # An alias left behind at its stored center would put the arm's two names 0.05 apart.
        assert moved[alias] == pytest.approx(moved[name])


def test_a_grid_of_ports_not_facing_west_and_east_keeps_its_names():
    """Four ports on a grid are a 2x2 coupler only when they face out along the guides."""
    pytest.importorskip("gdsfactory")
    payload = dict(COUPLER)
    payload["ports"] = {
        name: dict(port, orientation=90.0 if port["center"][1] > 0 else 270.0)
        for name, port in COUPLER["ports"].items()
    }
    c = pdk.render_device(payload)
    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    assert c.ports["o2"].center == pytest.approx(COUPLER["ports"]["o2"]["center"])


def test_a_rounded_port_width_still_resolves():
    """pp rounds a stored port width to about a nanometer while drawing the full-precision
    cross-section; the guard against mis-paired edges must not read that as a mis-pairing."""
    pytest.importorskip("gdsfactory")
    payload = _payload([-0.675, 0.675], width=0.7003063784360822)
    payload["ports"] = {
        name: dict(port, width=round(port["width"], 3)) for name, port in payload["ports"].items()
    }
    widths, _, _ = _measure(pdk.render_device(payload, bias_width=0.05))
    assert widths == pytest.approx([0.7503063784360822] * 2, abs=2e-3)


def test_a_port_width_the_polygon_contradicts_still_raises():
    """That tolerance is rounding-sized, not a way to switch the mis-pairing guard off."""
    payload = _payload([-0.675, 0.675], width=0.7)
    payload["ports"] = {name: dict(port, width=1.4) for name, port in payload["ports"].items()}
    with pytest.raises(ValueError, match="um wide at port"):
        pdk.render_device(payload, bias_width=0.05, element_name="dc_1550nm_mispaired")


def test_one_arm_takes_a_width_bias():
    pytest.importorskip("gdsfactory")
    widths, _, _ = _measure(pdk.render_device(SINGLE, bias_width=0.05))
    assert widths == pytest.approx([0.75])


def test_one_arm_refuses_a_spacing_bias():
    # Nothing to separate; a silent no-op would quietly drop an axis of a sweep.
    with pytest.raises(ValueError, match="two or more waveguides"):
        pdk.render_device(SINGLE, bias_spacing=0.05, element_name="dc_1550nm_lonely")


def test_bias_that_inverts_a_waveguide_raises():
    with pytest.raises(ValueError, match="would invert"):
        pdk.render_device(COUPLER, bias_width=-0.7, element_name="dc_1550nm_thin")


def test_polygon_that_is_not_a_ribbon_raises_and_names_the_element():
    """A tapered fiber coupler's ports do not sit on its outline; it must not be guessed at."""
    payload = dict(COUPLER)
    payload["ports"] = {"o1": {"center": [-99.0, 0.0], "width": 0.7, "orientation": 180.0}}
    with pytest.raises(ValueError, match="dc_1550nm_odd"):
        pdk.render_device(payload, bias_width=0.05, element_name="dc_1550nm_odd")


#: pp's newer device format: design parameters instead of polygons.
DESIGN = {
    "__meta__": {"__schema__": "pp.pdk.element/1", "kind": "device"},
    "design": {
        "a": 0.5468099823658038,
        "gap": 0.7495900176341962,
        "L_c": 6.7868903573978505,
        "R": 40.0,
        "theta_deg": 60.0,
        "trench": 0.403,
        "Dn": 0.0225,
    },
    "ports": COUPLER["ports"],
}


def test_design_block_is_drawn_at_its_designed_cross_section(subtests, monkeypatch):
    pytest.importorskip("gdsfactory")
    with subtests.test("through the loader"):
        widths, gap, _ = _measure(pdk.render_device(DESIGN, element_name="dc_1550nm_magic_f547_TE"))
        # Snapped to the even-dbu grid a drawn width must sit on; the block is full precision.
        assert widths == pytest.approx([DESIGN["design"]["a"]] * 2, abs=0.002)
        assert gap == pytest.approx(DESIGN["design"]["gap"], abs=0.002)

    with subtests.test("render_design builds without an active PDK"):
        import gdsfactory as gf

        monkeypatch.setattr(gf.pdk, "_ACTIVE_PDK", None)
        widths, gap, _ = _measure(pdk.render_design({"a": 0.6124, "gap": 0.8}))
        assert widths == pytest.approx([0.6124] * 2, abs=0.002)
        assert gap == pytest.approx(0.8, abs=0.002)


def test_design_block_takes_the_same_biases():
    pytest.importorskip("gdsfactory")
    plain, gap, pitch = _measure(pdk.render_device(DESIGN))
    widths, biased_gap, biased_pitch = _measure(
        pdk.render_device(DESIGN, bias_width=0.05, bias_spacing=0.05)
    )
    assert widths == pytest.approx([w + 0.05 for w in plain])
    assert biased_gap == pytest.approx(gap)  # +0.05 -0.05
    assert biased_pitch == pytest.approx(pitch + 0.05)


def test_design_block_without_a_cross_section_raises():
    payload = dict(DESIGN, design={"L_c": 6.8, "R": 40.0})
    with pytest.raises(ValueError, match="missing a, gap"):
        pdk.render_device(payload, element_name="dc_1550nm_magic_f547_TE")


#: A walked two-rail block: width, asymmetry and gap each change from segment to segment.
SEGMENTS = {"a": [0.8, 0.9, 1.0], "b": 0.2, "gap": [1.0, 0.8, 0.6], "L": [10.0, 20.0, 10.0]}


def test_render_segments(subtests, monkeypatch):
    pytest.importorskip("gdsfactory")
    # Segment centers sit at x = -15, 0, 15, so x = +-7.5 cuts midway between two samples.
    with subtests.test("each rail takes its walked width and the gap its walked value"):
        c = pdk.render_segments(SEGMENTS)
        for x, widths, gap in ((-7.5, [0.85, 1.05], 0.9), (7.5, [0.95, 1.15], 0.7)):
            got = _measure(c, x=x)
            assert got[0] == pytest.approx(widths) and got[1] == pytest.approx(gap), x

    with subtests.test("the biases compose as the parametric coupler's do"):
        plain = _measure(pdk.render_segments(SEGMENTS), x=-7.5)
        biased = _measure(pdk.render_segments(SEGMENTS, bias_width=0.05, bias_spacing=0.1), x=-7.5)
        assert biased[0] == pytest.approx([w + 0.05 for w in plain[0]])
        assert biased[1] == pytest.approx(plain[1] + 0.1 - 0.05)
        assert biased[2] == pytest.approx(plain[2] + 0.1)

    with subtests.test("ports follow the 2x2 corner contract at the end widths"):
        ports = {p.name: p for p in pdk.render_segments(SEGMENTS).ports}
        for name, (sx, sy), width in (
            ("o1", (-1, -1), 0.8),
            ("o2", (-1, 1), 1.0),
            ("o3", (1, 1), 1.2),
            ("o4", (1, -1), 1.0),
        ):
            assert np.sign(ports[name].center) == pytest.approx([sx, sy]), name
            assert ports[name].width == pytest.approx(width), name
        for corner, name in (("ll", "o1"), ("ul", "o2"), ("ur", "o3"), ("lr", "o4")):
            assert tuple(ports[corner].center) == tuple(ports[name].center), corner
        for port in ports.values():
            assert port.info["pathlength"] == pytest.approx(30.0, abs=1e-3), port.name

    with subtests.test("a spacing block sets the pitch directly"):
        design = {"a": 0.8, "spacing": [2.0, 2.5], "L": [10.0, 10.0]}
        assert _measure(pdk.render_segments(design), x=0.0)[2] == pytest.approx(2.25)

    with subtests.test("a block with no gap or spacing, or no positive length, raises"):
        for design in ({"a": 0.8, "L": [1.0, 1.0]}, dict(SEGMENTS, L=[10.0, 0.0, 10.0])):
            with pytest.raises(ValueError, match="dc_1550nm_walked"):
                pdk.render_segments(design, element_name="dc_1550nm_walked")

    with subtests.test("renders without an active PDK"):
        import gdsfactory as gf

        monkeypatch.setattr(gf.pdk, "_ACTIVE_PDK", None)
        assert _measure(pdk.render_segments(SEGMENTS), x=-7.5)[1] == pytest.approx(0.9)


def test_element_with_neither_polygons_nor_design_raises():
    """Drawing nothing is the worst failure a layout library can have; it must be loud."""
    payload = {
        "__meta__": {"__schema__": "pp.pdk.element/1", "kind": "device"},
        "ports": COUPLER["ports"],
    }
    for bias in ({}, {"bias_width": 0.05}):
        with pytest.raises(ValueError, match="nothing to draw"):
            pdk.render_device(payload, element_name="dc_1550nm_hollow", **bias)


def test_the_stored_offset_direction_is_preserved():
    """pp offsets most ribbons vertically but tilts them at an angled port. A bias must grow
    the guide along whatever direction the file used, not along a recomputed path normal --
    otherwise zero bias would already move committed geometry."""
    pytest.importorskip("gdsfactory")
    width, tilt = 0.7, np.deg2rad(20.0)
    half = np.array([np.sin(tilt), np.cos(tilt)]) * width / 2  # rotated, so |half| is width/2
    x = np.linspace(-10.0, 10.0, 9)
    centers = np.column_stack([x, np.zeros_like(x)])
    poly = np.vstack([centers + half, (centers - half)[::-1]])
    payload = {
        "__meta__": {"__schema__": "pp.pdk.element/1", "kind": "device"},
        "polygons": {"wg": {"vertices": poly.tolist(), "offsets": [0, len(poly)]}},
        "ports": {
            "o1": {
                "center": centers[0].tolist(),
                "width": width,
                "orientation": 180.0,
                "layer": "wg",
            },
            "o2": {
                "center": centers[-1].tolist(),
                "width": width,
                "orientation": 0.0,
                "layer": "wg",
            },
        },
    }

    biased = pdk.render_device(payload, bias_width=0.10)
    drawn = np.array(
        [[p.x, p.y] for p in next(iter(biased.get_polygons().values()))[0].each_point_hull()]
    )
    drawn = drawn * __import__("gdsfactory").kcl.dbu
    # The widened edge still lies along the stored tilt, not along the vertical. klayout
    # normalizes the winding, so compare the direction without caring which edge came first.
    offset = drawn[0] - centers[0]
    assert np.hypot(*offset) == pytest.approx((width + 0.10) / 2, abs=2e-3)
    parallel = abs(np.dot(offset / np.hypot(*offset), half / np.hypot(*half)))
    assert parallel == pytest.approx(1.0, abs=1e-3)
