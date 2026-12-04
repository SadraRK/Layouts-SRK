"""
Tests for layout.core.routing.

Unit tests for the routing primitives and strategies (one method per public
function plus the pure geometry solvers, detailed cases as subtests), the
higher-level strategy behavior over angle sweeps, and the visual-test cell
builders (``routing_test_tile`` / ``routing_test_array`` / ``routing_test_cell``
/ ``write_routing_test_gds``) that render every strategy across a 2-D port
orientation sweep for eyeballing in KLayout.

The manhattan router is orientation-specific (only cardinal ports route, and
the shape depends on port 2's quadrant), so it gets its own exotic sweeps:
position x orientation grids (``TestManhattanSweeps``) and position-sweep
visual arrays (``manhattan_test_array`` / ``manhattan_test_cell`` /
``write_manhattan_test_gds``) that move port 2 around port 1 instead of
spinning the port angles.
"""

import logging
import re
import warnings
from functools import partial

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.port import Port
from kfactory import kdb

from layout.core import routing
from layout.core.layers import Layers
from layout.core.routing import (
    _cardinal,
    _max_fillet_radius,
    _perp_ccw,
    _segments_length,
    _simulate_segments,
    _solve_aaa,
    _solve_ata,
    _solve_circular,
    _solve_manhattan_waypoints,
    _waypoints_to_segments,
    bend_east,
    bend_north,
    bend_south,
    bend_towards,
    bend_west,
    connect,
    connect_aaa,
    connect_ata,
    connect_circular,
    connect_intersection,
    connect_manhattan,
    connect_spline,
    extend,
    get_direction,
    get_intersection,
)
from tests.helpers import (
    assert_has_ports,
    assert_valid_component,
    drawn_length,
    drawn_region,
    merged_region,
    poly_count,
)

LAYER = 1  # generic WG layer index


def make_port(name="o1", center=(0.0, 0.0), width=0.5, orientation=0.0):
    return Port(name=name, center=center, width=width, orientation=orientation, layer=LAYER)


def _unit(deg):
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


def _width_at(component, layer, *, x=None, y=None):
    r"""Ribbon width measured in a 10 nm axis-aligned sliver at ``x=`` (returns
    the y-extent) or ``y=`` (returns the x-extent).

    Only meaningful where the route runs along the slice normal -- a slanted
    section measures :math:`w / \cos\theta`."""
    region = kdb.Region()
    for p in component.get_polygons().get(gf.get_layer(layer), []):
        region.insert(p)
    dbu = component.kcl.dbu
    big = 10**8
    if x is not None:
        box = kdb.Box(int(round((x - 0.005) / dbu)), -big, int(round((x + 0.005) / dbu)), big)
    else:
        box = kdb.Box(-big, int(round((y - 0.005) / dbu)), big, int(round((y + 0.005) / dbu)))
    clipped = region & kdb.Region(box)
    if clipped.is_empty():
        return 0.0
    b = clipped.bbox()
    return (b.top - b.bottom) * dbu if x is not None else (b.right - b.left) * dbu


def _taper_span(component, layer, lo, hi, w_lo, w_hi, *, axis="x", step=0.5):
    """Length (um) of the linear width transition between plateaus *w_lo* and
    *w_hi*, measured on the polygons between the 10% and 90% width crossings
    and rescaled to the full transition.

    Slices ``_width_at`` along *axis* from *lo* to *hi* (which must bracket the
    taper with a little plateau on each side).  A plateau midpoint pins only
    the taper's *center*; this measures its *length*, so a taper that silently
    ignores ``taper_length`` is caught even when its midpoint lands right.
    Returns 0.0 when no slice falls inside the transition band.
    """
    s = np.arange(lo, hi, step)
    w = np.array([_width_at(component, layer, **{axis: v}) for v in s])
    d = w_hi - w_lo  # signed: t10/t90 track the ramp direction
    t10, t90 = w_lo + 0.1 * d, w_lo + 0.9 * d
    inside = (min(t10, t90) < w) & (w < max(t10, t90))
    if not inside.any():
        return 0.0
    return (s[inside][-1] - s[inside][0]) / 0.8


def _covers_point(component, layer, point):
    """True if any polygon on *layer* contains *point* (um).

    Realizes off-grid virtual instances first (they are invisible to
    ``get_polygons`` until inserted), so the check sees exactly the geometry
    that ``write_gds`` would emit.  Point-in-polygon runs on the klayout
    polygons themselves (holes handled) -- this checks the *drawn shapes*,
    not the port chain, which is what catches misplaced-geometry bugs.
    """
    component.insert_vinsts()
    dbu = component.kcl.dbu
    pt = kdb.Point(int(round(point[0] / dbu)), int(round(point[1] / dbu)))
    return any(p.inside(pt) for p in component.get_polygons().get(gf.get_layer(layer), []))


def _assert_solution_fidelity(p0, d0, p1, d1, segments, tol=1e-6):
    """Assert *segments* run from (p0, d0) exactly onto p1, arriving against d1.

    All routers share the outward-normal port convention: the path must end at
    *p1* traveling -d1 (head-on into port 2).
    """
    pe, de = _simulate_segments(p0, d0, segments)
    np.testing.assert_allclose(pe, p1, atol=tol)
    np.testing.assert_allclose(de, -np.asarray(d1, float), atol=1e-9)


def _circular_segments(arcs):
    return [("arc", a.angle_deg, a.radius) for a in arcs]


def _ata_segments(result):
    arc1, straight, arc2 = result
    return [
        ("arc", arc1.angle_deg, arc1.radius),
        ("straight", straight),
        ("arc", arc2.angle_deg, arc2.radius),
    ]


# Visual-test cell builders.
# routing_test_array sweeps port 1's orientation across columns (x) and port 2's
# across rows (y); routing_test_cell places one array per strategy side by side;
# write_routing_test_gds writes the meta cell to a .gds.

ROUTING_STRATEGIES = ("intersection", "spline", "circular", "ata", "aaa", "manhattan")
DEFAULT_ANGLES = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)

# Marker layers, kept as tuples (not bare ints) to avoid the gdsfactory
# phantom-layer leak guarded by test_no_phantom_layer_leak.
PORT1_LAYER = (1, 0)
PORT2_LAYER = (2, 0)
EXPECTED_FAIL_LAYER = (3, 0)  # outline box: strategy legitimately cannot route the pair
UNEXPECTED_FAIL_LAYER = (4, 0)  # outline box: failure outside the strategy's expected set
CROSSING_LAYER = (5, 0)  # outline box: the drawn waveguide crosses itself

# (exception type, message regex) pairs that are *expected* failures per
# strategy -- the topologies each strategy documents it cannot route.  Anything
# else is an unexpected failure (a bug): boxed on UNEXPECTED_FAIL_LAYER and
# logged as an error.  intersection falls back to ata for everything its
# single fillet cannot express (so only coincident ports fail); spline cannot
# fillet true hairpin reversals; circular has exactly the back-to-back
# collinear pair; aaa needs its tangent circles within 4r of each other;
# ata solves everything; manhattan requires both orientations on the 90 deg
# grid and enough room for a usable (width-scale) fillet.
EXPECTED_FAILURES = {
    "intersection": ((ValueError, "coincident"),),
    "spline": ((ValueError, "back-to-back|coincident|hairpin"),),
    "circular": ((ValueError, "no two-equal-arc solution|coincident"),),
    "ata": (),
    "aaa": ((ValueError, "no three-arc solution|coincident"),),
    "manhattan": ((ValueError, "90 deg grid|coincident|too cramped"),),
}


def _classify_failure(strategy, exc) -> bool:
    """True when *exc* is an expected failure for *strategy* (EXPECTED_FAILURES)."""
    return any(
        isinstance(exc, exc_type) and re.search(pattern, str(exc))
        for exc_type, pattern in EXPECTED_FAILURES.get(strategy, ())
    )


def _draw_outline_box(component, size, layer, frame=3.0):
    """Hollow square outline of side *size* centered on the origin."""
    h = size / 2.0
    component.add_polygon([(-h, -h), (h, -h), (h, -h + frame), (-h, -h + frame)], layer=layer)
    component.add_polygon([(-h, h - frame), (h, h - frame), (h, h), (-h, h)], layer=layer)
    component.add_polygon([(-h, -h), (-h + frame, -h), (-h + frame, h), (-h, h)], layer=layer)
    component.add_polygon([(h - frame, -h), (h, -h), (h, h), (h - frame, h)], layer=layer)


def _self_crossing(component, layer) -> bool:
    """True when the merged waveguide region on *layer* encloses holes.

    A simple (non-crossing) route ribbon merges to hole-free polygons; a
    ribbon that crosses itself encloses interior area, which survives the
    merge as polygon holes.
    """
    return any(p.holes() > 0 for p in merged_region(component, layer).each())


def count_outline_boxes(component, layer) -> int:
    """Number of outline boxes on *layer* (each box merges 4 strips -> 1 ring)."""
    region = kdb.Region()
    for p in component.get_polygons().get(gf.get_layer(layer), []):
        region.insert(p)
    return sum(1 for _ in region.merged().each())


def _draw_port_arrow(component, port, size, layer):
    """Draw a filled triangle at *port* pointing along its orientation.

    The arrow half-base scales with the port width (clamped to a visible
    minimum), so a wider port reads as a wider marker.
    """
    center = np.array(port.center, dtype=float)
    forward = get_direction(port)
    side = _perp_ccw(forward)
    half_base = max(size * 0.45, port.width * 0.6)
    tip = center + forward * size
    base_l = center - forward * size * 0.3 + side * half_base
    base_r = center - forward * size * 0.3 - side * half_base
    component.add_polygon([tuple(tip), tuple(base_l), tuple(base_r)], layer=layer)


def _width_policy_label(width1, width2, bend_width, routing_width, taper_length):
    """One-line summary of the active width policy, for an array subtitle."""
    parts = [f"w={width1:g}->{width2:g}" if width1 != width2 else f"w={width1:g}"]
    if bend_width is not None:
        parts.append(f"bend={bend_width:g}")
    if routing_width is not None:
        parts.append(f"route={routing_width:g}")
    parts.append(f"taper={taper_length:g}" if taper_length is not None else "taper=curve")
    return "  ".join(parts)


@gf.cell
def routing_test_tile(
    strategy="intersection",
    angle1=0.0,
    angle2=180.0,
    separation=200.0,
    offset=None,
    width=0.5,
    width1=None,
    width2=None,
    routing_radius=100.0,
    bend_width=None,
    routing_width=None,
    taper_length=100.0,
    marker_size=20.0,
    box_size=None,
    layer=Layers.wg,
):
    """One sweep tile: two ports *separation* apart, routed via :func:`connect`.

    Port 1 sits at ``(-separation/2, 0)`` facing *angle1* (width *width1* or
    *width*); port 2 at ``(+separation/2, 0)`` facing *angle2* (width *width2* or
    *width*).  *offset*, when given as ``(dx, dy)``, overrides *separation* and
    places the ports at ``-offset/2`` and ``+offset/2`` instead -- used by the
    position sweeps (:func:`manhattan_test_array`), where the relative placement
    rather than the orientation is the swept variable. *strategy* is the
    ``connect`` method; *bend_width* / *routing_width* / *taper_length* exercise
    the three-width pipeline (unequal *width1*/*width2* show the port/along-path
    tapering). Ports are drawn as arrow markers (port 1 on :data:`PORT1_LAYER`,
    port 2 on :data:`PORT2_LAYER`).

    Failures are classified against :data:`EXPECTED_FAILURES` and flagged with a
    hollow outline box around the tile: expected failures (topologies the
    strategy documents it cannot route) on :data:`EXPECTED_FAIL_LAYER` with a
    warning; unexpected ones on :data:`UNEXPECTED_FAIL_LAYER` with an
    error-level log entry.  A successfully drawn waveguide that crosses itself
    is boxed on :data:`CROSSING_LAYER` and warned about.  The two input ports
    are exposed as ``o1`` and ``o2``.
    """
    c = gf.Component()
    layer_index = gf.get_layer(layer)
    w1 = width if width1 is None else width1
    w2 = width if width2 is None else width2
    dx, dy = (separation, 0.0) if offset is None else offset
    port1 = Port(
        name="o1", center=(-dx / 2, -dy / 2), width=w1, orientation=angle1, layer=layer_index
    )
    port2 = Port(
        name="o2", center=(dx / 2, dy / 2), width=w2, orientation=angle2, layer=layer_index
    )

    routed = None
    failure = None  # (expected: bool, reason: str)
    try:
        # The tile re-emits classified warnings below; the routers' own
        # warnings (ata fallback, kinks, radius reduction) would only
        # duplicate them across a sweep.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            routed = connect(
                port1,
                port2,
                method=strategy,
                radius=routing_radius,
                bend_width=bend_width,
                routing_width=routing_width,
                taper_length=taper_length,
            )
    except Exception as e:  # noqa: BLE001 -- the tile classifies every failure.
        failure = (_classify_failure(strategy, e), f"{type(e).__name__}: {e}")

    if routed is not None:
        if poly_count(routed) > 0:
            c.add_ref(routed)
        else:
            failure = (False, "route returned no geometry and no exception")

    # Keep the box smaller than the sweep pitch (routing_test_array caps it),
    # or adjacent failing tiles' outlines would merge into one blob.
    if box_size is None:
        box_size = max(abs(dx), abs(dy)) + 4 * marker_size
    place = f"sep={separation:g}" if offset is None else f"off=({dx:g}, {dy:g})"
    if failure is not None:
        expected, reason = failure
        _draw_outline_box(c, box_size, EXPECTED_FAIL_LAYER if expected else UNEXPECTED_FAIL_LAYER)
        msg = (
            f"routing_test_tile[{strategy}, a1={angle1:g}, a2={angle2:g}, "
            f"{place}]: "
            f"{'expected' if expected else 'UNEXPECTED'} failure: {reason}"
        )
        if expected:
            warnings.warn(msg, stacklevel=2)
        else:
            logging.getLogger(__name__).error(msg)
    elif routed is not None and _self_crossing(routed, layer):
        _draw_outline_box(c, box_size, CROSSING_LAYER)
        warnings.warn(
            f"routing_test_tile[{strategy}, a1={angle1:g}, a2={angle2:g}, "
            f"{place}]: waveguide crosses itself",
            stacklevel=2,
        )

    _draw_port_arrow(c, port1, marker_size, PORT1_LAYER)
    _draw_port_arrow(c, port2, marker_size, PORT2_LAYER)

    c.add_port(name="o1", port=port1)
    c.add_port(name="o2", port=port2)
    return c


@gf.cell
def routing_test_array(
    strategy="intersection",
    angles1=DEFAULT_ANGLES,
    angles2=DEFAULT_ANGLES,
    separation=200.0,
    pitch=600.0,
    width=0.5,
    width1=None,
    width2=None,
    routing_radius=100.0,
    bend_width=None,
    routing_width=None,
    taper_length=100.0,
    marker_size=20.0,
    layer=Layers.wg,
    label_layer=Layers.label,
    label_size=30.0,
):
    """Grid of :func:`routing_test_tile` for a single *strategy*.

    Columns (x) sweep port 1's orientation over *angles1*; rows (y) sweep
    port 2's orientation over *angles2*. Column/row headers label the swept
    angles; the strategy name and a width-policy subtitle are titled across the
    top. The lower-left tile is centered on the origin.
    """
    c = gf.Component()
    nx, ny = len(angles1), len(angles2)

    # Cap the failure/crossing outline below the pitch so neighboring flagged
    # tiles keep distinct (countable) boxes.
    box_size = min(separation + 4 * marker_size, 0.85 * pitch)

    for i, a1 in enumerate(angles1):
        for j, a2 in enumerate(angles2):
            tile = routing_test_tile(
                strategy=strategy,
                angle1=a1,
                angle2=a2,
                separation=separation,
                width=width,
                width1=width1,
                width2=width2,
                routing_radius=routing_radius,
                bend_width=bend_width,
                routing_width=routing_width,
                taper_length=taper_length,
                marker_size=marker_size,
                box_size=box_size,
                layer=layer,
            )
            c.add_ref(tile).move((i * pitch, j * pitch))

    def text(s, pos, size, rotation=0.0):
        ref = c.add_ref(gf.components.text(text=s, size=size, layer=label_layer, justify="center"))
        if rotation:
            ref.rotate(rotation)
        ref.move(pos)
        return ref

    for i, a1 in enumerate(angles1):
        text(f"{a1:g}", (i * pitch, -pitch * 0.55), label_size)
    for j, a2 in enumerate(angles2):
        text(f"{a2:g}", (-pitch * 0.55, j * pitch), label_size)
    text("port1 angle (deg)", ((nx - 1) * pitch / 2, -pitch * 0.95), label_size)
    text("port2 angle (deg)", (-pitch * 0.95, (ny - 1) * pitch / 2), label_size, rotation=90)
    cx = (nx - 1) * pitch / 2
    text(strategy, (cx, (ny - 1) * pitch + pitch * 0.75), label_size * 2)
    policy = _width_policy_label(
        width if width1 is None else width1,
        width if width2 is None else width2,
        bend_width,
        routing_width,
        taper_length,
    )
    text(policy, (cx, (ny - 1) * pitch + pitch * 0.3), label_size)
    return c


@gf.cell
def routing_test_cell(
    strategies=ROUTING_STRATEGIES,
    angles1=DEFAULT_ANGLES,
    angles2=DEFAULT_ANGLES,
    separation=200.0,
    pitch=600.0,
    width=0.5,
    width1=None,
    width2=None,
    routing_radius=100.0,
    bend_width=None,
    routing_width=None,
    taper_length=100.0,
    marker_size=20.0,
    column_gap=600.0,
    layer=Layers.wg,
    label_layer=Layers.label,
    label_size=30.0,
):
    """Meta cell: one :func:`routing_test_array` per strategy, side by side.

    Every strategy is swept over the identical *angles1* x *angles2* grid so the
    arrays can be compared directly, laid out left to right with *column_gap*
    between them.
    """
    c = gf.Component()
    x = 0.0
    for strategy in strategies:
        arr = routing_test_array(
            strategy=strategy,
            angles1=angles1,
            angles2=angles2,
            separation=separation,
            pitch=pitch,
            width=width,
            width1=width1,
            width2=width2,
            routing_radius=routing_radius,
            bend_width=bend_width,
            routing_width=routing_width,
            taper_length=taper_length,
            marker_size=marker_size,
            layer=layer,
            label_layer=label_layer,
            label_size=label_size,
        )
        ref = c.add_ref(arr)
        bb = ref.dbbox()
        ref.movex(x - bb.left)
        x += (bb.right - bb.left) + column_gap
    return c


def write_routing_test_gds(filename="routing_test.gds", **kwargs):
    """Build :func:`routing_test_cell` and write it to *filename*; return it.

    Extra keyword arguments are forwarded to :func:`routing_test_cell`.
    """
    c = routing_test_cell(**kwargs)
    c.write_gds(filename)
    return c


# Manhattan position sweeps: the manhattan router is orientation-specific
# (only cardinal ports route, and the shape depends on which quadrant port 2
# occupies), so instead of sweeping angles at a fixed separation these arrays
# sweep port 2's *position* around port 1 for each cardinal orientation pair
# -- near/far, all four quadrants, and the on-axis degeneracies.

CARDINAL_ANGLES = (0.0, 90.0, 180.0, 270.0)
MANHATTAN_OFFSETS = (-450.0, -150.0, 0.0, 150.0, 450.0)


@gf.cell
def manhattan_test_array(
    angle1=0.0,
    angle2=180.0,
    offsets_x=MANHATTAN_OFFSETS,
    offsets_y=MANHATTAN_OFFSETS,
    pitch=1200.0,
    width=0.5,
    routing_radius=100.0,
    marker_size=20.0,
    layer=Layers.wg,
    label_layer=Layers.label,
    label_size=30.0,
):
    """Position-sweep grid of manhattan :func:`routing_test_tile` for one
    orientation pair.

    Columns (x) sweep port 2's x-offset from port 1 over *offsets_x*; rows
    (y) sweep its y-offset over *offsets_y* -- both orientations stay fixed at
    *angle1*/*angle2*.  The ``(0, 0)`` tile (coincident ports) draws its
    expected-failure box; everything else must route.  Column/row headers
    label the offsets; the orientation pair is titled across the top.
    """
    c = gf.Component()
    nx, ny = len(offsets_x), len(offsets_y)
    box_size = 0.85 * pitch

    for i, dx in enumerate(offsets_x):
        for j, dy in enumerate(offsets_y):
            tile = routing_test_tile(
                strategy="manhattan",
                angle1=angle1,
                angle2=angle2,
                offset=(dx, dy),
                width=width,
                routing_radius=routing_radius,
                marker_size=marker_size,
                box_size=box_size,
                layer=layer,
            )
            c.add_ref(tile).move((i * pitch, j * pitch))

    def text(s, pos, size, rotation=0.0):
        ref = c.add_ref(gf.components.text(text=s, size=size, layer=label_layer, justify="center"))
        if rotation:
            ref.rotate(rotation)
        ref.move(pos)
        return ref

    for i, dx in enumerate(offsets_x):
        text(f"{dx:g}", (i * pitch, -pitch * 0.55), label_size)
    for j, dy in enumerate(offsets_y):
        text(f"{dy:g}", (-pitch * 0.55, j * pitch), label_size)
    text("port2 dx (um)", ((nx - 1) * pitch / 2, -pitch * 0.95), label_size)
    text("port2 dy (um)", (-pitch * 0.95, (ny - 1) * pitch / 2), label_size, rotation=90)
    cx = (nx - 1) * pitch / 2
    text(
        f"manhattan {angle1:g} deg -> {angle2:g} deg",
        (cx, (ny - 1) * pitch + pitch * 0.75),
        label_size * 2,
    )
    return c


@gf.cell
def manhattan_test_cell(
    angles1=(0.0,),
    angles2=CARDINAL_ANGLES,
    offsets_x=MANHATTAN_OFFSETS,
    offsets_y=MANHATTAN_OFFSETS,
    pitch=1200.0,
    column_gap=1200.0,
    **kwargs,
):
    """Meta cell: one :func:`manhattan_test_array` per orientation pair.

    Every pair from *angles1* x *angles2* gets its own position-sweep array,
    laid out left to right with *column_gap* between them.  The default
    keeps port 1 facing east (the solver canonicalizes port 1's frame, so
    other port-1 orientations exercise only the frame rotation) and sweeps
    all four port-2 orientations.
    """
    c = gf.Component()
    x = 0.0
    for a1 in angles1:
        for a2 in angles2:
            arr = manhattan_test_array(
                angle1=a1,
                angle2=a2,
                offsets_x=offsets_x,
                offsets_y=offsets_y,
                pitch=pitch,
                **kwargs,
            )
            ref = c.add_ref(arr)
            bb = ref.dbbox()
            ref.movex(x - bb.left)
            x += (bb.right - bb.left) + column_gap
    return c


def write_manhattan_test_gds(filename="manhattan_test.gds", **kwargs):
    """Build :func:`manhattan_test_cell` and write it to *filename*; return it.

    Extra keyword arguments are forwarded to :func:`manhattan_test_cell`.
    """
    c = manhattan_test_cell(**kwargs)
    c.write_gds(filename)
    return c


class TestRouting:
    """layout.core.routing"""

    def test_get_vector(self, subtests):
        with subtests.test("cardinal directions"):
            np.testing.assert_allclose(get_direction(make_port(orientation=0)), [1, 0], atol=1e-10)
            np.testing.assert_allclose(get_direction(make_port(orientation=90)), [0, 1], atol=1e-10)
            np.testing.assert_allclose(
                get_direction(make_port(orientation=180)), [-1, 0], atol=1e-10
            )
            np.testing.assert_allclose(
                get_direction(make_port(orientation=270)), [0, -1], atol=1e-10
            )

        with subtests.test("unit length for all angles"):
            for angle in [0, 30, 45, 90, 135, 180, 225, 270, 315]:
                assert (
                    abs(np.linalg.norm(get_direction(make_port(orientation=angle))) - 1.0) < 1e-10
                )

        with subtests.test("diagonal"):
            np.testing.assert_allclose(
                get_direction(make_port(orientation=45)),
                [np.sqrt(2) / 2, np.sqrt(2) / 2],
                atol=1e-10,
            )

    def test_get_intersection(self, subtests):
        with subtests.test("perpendicular"):
            pt = get_intersection(
                make_port(center=(0, 0), orientation=0), make_port(center=(5, -3), orientation=90)
            )
            np.testing.assert_allclose(pt, [5, 0], atol=1e-9)

        with subtests.test("diagonal"):
            pt = get_intersection(
                make_port(center=(0, 0), orientation=45), make_port(center=(10, 0), orientation=135)
            )
            np.testing.assert_allclose(pt, [5, 5], atol=1e-9)

        with subtests.test("parallel returns none"):
            assert (
                get_intersection(
                    make_port(center=(0, 0), orientation=0), make_port(center=(0, 5), orientation=0)
                )
                is None
            )

        with subtests.test("antiparallel returns none"):
            assert (
                get_intersection(
                    make_port(center=(0, 0), orientation=0),
                    make_port(center=(0, 5), orientation=180),
                )
                is None
            )

        with subtests.test("result lies on both lines"):
            p1 = make_port(center=(1, 2), orientation=30)
            p2 = make_port(center=(7, 5), orientation=120)
            pt = get_intersection(p1, p2)
            assert pt is not None
            v1 = get_direction(p1)
            np.testing.assert_allclose(
                np.array(p1.center) + np.dot(pt - np.array(p1.center), v1) * v1, pt, atol=1e-6
            )
            v2 = get_direction(p2)
            np.testing.assert_allclose(
                np.array(p2.center) + np.dot(pt - np.array(p2.center), v2) * v2, pt, atol=1e-6
            )

        with subtests.test("symmetric"):
            p1 = make_port(center=(0, 0), orientation=30)
            p2 = make_port(center=(5, 3), orientation=120)
            np.testing.assert_allclose(
                get_intersection(p1, p2), get_intersection(p2, p1), atol=1e-9
            )

    def test_extend(self, subtests):
        with subtests.test("center moves along orientation"):
            np.testing.assert_allclose(
                extend(make_port(center=(0, 0), orientation=0), 10).center, [10, 0], atol=1e-9
            )
            np.testing.assert_allclose(
                extend(make_port(center=(0, 0), orientation=90), 15).center, [0, 15], atol=1e-9
            )
            np.testing.assert_allclose(
                extend(make_port(center=(1, 2), orientation=45), np.sqrt(2)).center,
                [2, 3],
                atol=1e-9,
            )

        with subtests.test("negative distance moves backwards"):
            np.testing.assert_allclose(
                extend(make_port(center=(5, 0), orientation=0), -5).center, [0, 0], atol=1e-9
            )

        with subtests.test("zero distance unchanged"):
            p = make_port(center=(3, 4), orientation=60)
            np.testing.assert_allclose(extend(p, 0).center, p.center, atol=1e-9)

        with subtests.test("orientation preserved"):
            p = make_port(orientation=37)
            assert extend(p, 10).orientation == p.orientation

        with subtests.test("width preserved by default"):
            assert extend(make_port(width=1.5), 10).width == pytest.approx(1.5)

        with subtests.test("new width applied"):
            assert extend(make_port(width=0.5), 10, new_width=2.0).width == pytest.approx(2.0)

        with subtests.test("name preserved"):
            assert extend(make_port(name="myport"), 10).name == "myport"

        with subtests.test("pathlength accumulates on the returned port"):
            p = extend(make_port(), 25)
            assert p.pathlength == pytest.approx(25)
            assert extend(p, 30).pathlength == pytest.approx(55)

        with subtests.test("pathlength is non-negative for backwards extend"):
            assert extend(make_port(), -50).pathlength == pytest.approx(50)

        with subtests.test("cross_section with new_width draws a taper, not a uniform straight"):
            c = gf.Component()
            xs = gf.cross_section.cross_section(width=0.5, layer=LAYER)
            p = extend(
                make_port(width=0.5), 50, new_width=2.0, add_to_component=c, cross_section=xs
            )
            assert p.width == pytest.approx(2.0)
            bb = c.dbbox()
            # geometry must reach the returned port's width at the wide end
            assert (bb.top - bb.bottom) == pytest.approx(2.0, abs=0.01)

    def test_bend_towards(self, subtests):
        with subtests.test("same orientation is a no-op copy (value semantics, no aliasing)"):
            p = make_port(orientation=0)
            r = bend_towards(p, orientation=0)
            assert r is not p
            np.testing.assert_allclose(r.center, p.center)
            assert r.orientation == pytest.approx(p.orientation)
            p2 = make_port(orientation=90)
            r2 = bend_towards(p2, orientation=90 + 360)
            assert r2 is not p2 and r2.orientation == pytest.approx(90)

        with subtests.test("reaches target orientation"):
            for src, dst in [(0, 90), (90, 0), (0, 270), (0, 180)]:
                r = bend_towards(make_port(orientation=src, width=0.5), orientation=dst)
                np.testing.assert_allclose(np.mod(r.orientation, 360), dst % 360, atol=0.5)

        with subtests.test("name preserved"):
            assert (
                bend_towards(make_port(name="sig", orientation=0, width=0.5), orientation=90).name
                == "sig"
            )

        with subtests.test("scalar bend duck-types as a bend radius"):
            small = bend_towards(make_port(width=0.5), orientation=90, bend=100.0)
            large = bend_towards(make_port(width=0.5), orientation=90, bend=300.0)
            assert np.linalg.norm(np.array(large.center)) > 2 * np.linalg.norm(
                np.array(small.center)
            )

        with subtests.test("records nonzero arc length"):
            p = bend_towards(make_port(orientation=0, width=0.5), orientation=90)
            assert p.pathlength > 100

        with subtests.test("pathlength scales with angle"):
            pl90 = bend_towards(make_port(orientation=0, width=0.5), orientation=90).pathlength
            pl180 = bend_towards(make_port(orientation=0, width=0.5), orientation=180).pathlength
            assert pl180 > pl90

        with subtests.test("direction_override changes turn direction"):
            p = make_port(orientation=0, width=0.5)
            left = bend_towards(p, orientation=90, direction_override=+1)
            right = bend_towards(p, orientation=90, direction_override=-1)
            np.testing.assert_allclose(np.mod(left.orientation, 360), 90, atol=0.5)
            np.testing.assert_allclose(np.mod(right.orientation, 360), 90, atol=0.5)
            assert not np.allclose(left.center, right.center)
            # +1 turns CCW into the upper half-plane; -1 loops CW through the lower one.
            assert left.center[1] > 0
            assert right.center[1] < 0

        with subtests.test("forced long-way turn stays within the bend envelope"):
            # A +90 target with direction_override=-1 is a -270 turn.  A
            # single euler floorplan is invalid beyond 180 deg (balloons,
            # then mirrors), so the turn must be realized as chained
            # sub-bends that still leave the port through its face.
            c = gf.Component()
            p = make_port(orientation=0, width=0.5)
            placed = bend_towards(
                p, orientation=90, direction_override=-1, bend=80.0, add_to_component=c
            )
            np.testing.assert_allclose(np.mod(placed.orientation, 360), 90, atol=1e-6)
            # The CW -270 loop at r=80 exits at exactly (-80, -80).
            np.testing.assert_allclose(placed.center, (-80.0, -80.0), atol=1e-6)
            c.flatten()
            bb = c.dbbox()
            assert max(bb.right - bb.left, bb.top - bb.bottom) < 5 * 80.0
            assert _covers_point(c, LAYER, (1.0, 0.0))
            dry = bend_towards(p, orientation=90, direction_override=-1, bend=80.0)
            np.testing.assert_allclose(dry.center, placed.center, atol=1e-9)

        with subtests.test("no geometry when already at orientation"):
            p = make_port(orientation=45)
            r = bend_towards(p, orientation=45)
            np.testing.assert_allclose(r.center, p.center, atol=1e-9)

        with subtests.test("float drift below tolerance is a no-op, not a sliver bend"):
            p = make_port(orientation=45.0 + 1e-9)
            r = bend_towards(p, orientation=45.0)
            np.testing.assert_allclose(r.center, p.center, atol=1e-12)
            assert r.orientation == pytest.approx(p.orientation)

        with subtests.test("dry run does not leak cells into the layout registry"):
            bend_towards(make_port(orientation=0, width=0.5), orientation=90)  # warm bend cache
            n0 = len(gf.kcl.kcells)
            for _ in range(5):
                bend_towards(make_port(orientation=0, width=0.5), orientation=90)
            assert len(gf.kcl.kcells) == n0

        with subtests.test("dry-run port equals placed port"):
            for tgt, override in [(90, 0), (270, 0), (37.5, 0), (90, -1)]:
                p = make_port(orientation=0, width=0.5)
                dry = bend_towards(p, orientation=tgt, direction_override=override)
                c = gf.Component()
                placed = bend_towards(
                    p, orientation=tgt, direction_override=override, add_to_component=c
                )
                np.testing.assert_allclose(dry.center, placed.center, atol=1e-9)
                assert abs((dry.orientation - placed.orientation + 180) % 360 - 180) < 1e-9

    def test_bend_west(self):
        np.testing.assert_allclose(
            np.mod(bend_west(make_port(orientation=0, width=0.5)).orientation, 360), 180, atol=0.5
        )

    def test_bend_east(self, subtests):
        with subtests.test("turns to east"):
            np.testing.assert_allclose(
                np.mod(bend_east(make_port(orientation=180, width=0.5)).orientation, 360),
                0,
                atol=0.5,
            )
        with subtests.test("already east is noop"):
            p = make_port(orientation=0)
            r = bend_east(p)
            np.testing.assert_allclose(r.center, p.center)
            assert r.orientation == pytest.approx(0)

    def test_bend_north(self):
        np.testing.assert_allclose(
            np.mod(bend_north(make_port(orientation=0, width=0.5)).orientation, 360), 90, atol=0.5
        )

    def test_bend_south(self):
        np.testing.assert_allclose(
            np.mod(bend_south(make_port(orientation=0, width=0.5)).orientation, 360), 270, atol=0.5
        )

    def test_connect_spline(self, subtests):
        def opposing():
            return (
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(center=(200, 0), orientation=180, width=0.5),
            )

        with subtests.test("returns component with geometry"):
            r = connect_spline(*opposing())
            assert isinstance(r, gf.Component) and len(r.get_polygons()) > 0

        with subtests.test("bbox spans both ports"):
            bb = connect_spline(*opposing()).dbbox()
            assert bb.left <= 0.5 and bb.right >= 199.5

        with subtests.test("straight route stays near axis"):
            bb = connect_spline(*opposing()).dbbox()
            assert (bb.top - bb.bottom) < 5

        with subtests.test("arrives head-on against port2 orientation"):
            # Outward-normal convention: the route must plug INTO port 2, so
            # the extruded path's end port faces along the travel direction,
            # i.e. opposite port2.orientation.
            r = connect_spline(
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(center=(400, 100), orientation=150, width=0.5),
            )
            np.testing.assert_allclose(r.ports["o2"].center, (400, 100), atol=1e-3)
            assert abs((r.ports["o2"].orientation - 330) % 360) < 0.5

        with subtests.test("parallel ports produce valid route given room"):
            # Head-on arrival at a same-facing port is a hairpin; it needs
            # separation and a small smoothing radius.
            r = connect_spline(
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(center=(600, 300), orientation=0, width=0.5),
                radius=30,
            )
            assert isinstance(r, gf.Component) and len(r.get_polygons()) > 0

        with subtests.test("tight parallel ports fit with an auto-reduced radius"):
            # The default radius (200) does not fit this control polygon, so the spline shrinks the fillet and warns.
            with pytest.warns(UserWarning, match="reduced"):
                r = connect_spline(
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(200, 50), orientation=0, width=0.5),
                )
            assert isinstance(r, gf.Component) and len(r.get_polygons()) > 0

        with subtests.test("hairpin reversal raises instead of an unfillable corner"):
            # Same-direction collinear ports need a loop; the 4-point control
            # polygon reverses on itself and no fillet radius exists.
            with pytest.raises(ValueError, match="hairpin"):
                connect_spline(
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(200, 0), orientation=0, width=0.5),
                )

        with subtests.test("tiny radius still routes an open pair (arm floor)"):
            # The control arms are floored at a few waveguide widths, so a
            # small radius request cannot starve a wide-open perpendicular
            # pair of corner room.
            c = connect_spline(
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(name="o2", center=(300, 300), orientation=90, width=0.5),
                radius=0.3,
            )
            assert len(c.get_polygons()) > 0

        with subtests.test("control arms scale with radius (larger radius sweeps wider)"):
            # A parallel-offset pair overshoots beyond port2 by roughly the
            # arm length before turning back, so the bbox grows with radius.
            def right_edge(r):
                c = connect_spline(
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(600, 300), orientation=0, width=0.5),
                    radius=r,
                )
                return c.dbbox().right

            assert right_edge(120) > right_edge(30) + 30

        with subtests.test("perpendicular ports produce valid route"):
            r = connect_spline(
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(center=(600, 600), orientation=90, width=0.5),
                radius=40,
            )
            assert isinstance(r, gf.Component) and len(r.get_polygons()) > 0

        with subtests.test("with no radius it bends as connect's spline does, at 200"):
            p1 = make_port(center=(0, 0), orientation=0, width=0.5)
            p2 = make_port(center=(600, 600), orientation=90, width=0.5)
            length = connect_spline(p1, p2).info["length"]
            assert length == pytest.approx(
                connect(p1, p2, method="spline").info["length"], abs=1e-3
            )
            assert length == pytest.approx(
                connect_spline(p1, p2, radius=200).info["length"], abs=1e-3
            )

        with subtests.test("back-to-back collinear ports raise instead of a phantom straight"):
            with pytest.raises(ValueError, match="back-to-back"):
                connect_spline(
                    make_port(center=(0, 0), orientation=180, width=0.5),
                    make_port(center=(200, 0), orientation=0, width=0.5),
                )

        with subtests.test("coincident ports raise"):
            with pytest.raises(ValueError, match="coincident"):
                connect_spline(
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(0, 0), orientation=90, width=0.5),
                )

        with subtests.test("small lateral offset draws but warns about the kink"):
            with pytest.warns(UserWarning, match="kink"):
                connect_spline(
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(400, 0.5), orientation=180, width=0.5),
                )

    def test__arc_path(self, subtests):
        """An euler arc below the PDK's bend sampling collapses to nothing in
        ``gf.path.euler``, so ``_arc_path`` draws it as the circular arc of the same angle."""
        for angle in (0.142733, 0.374581, 0.382081):
            with subtests.test(f"a {angle:g} deg arc keeps its length"):
                euler = gf.path.euler(radius=100, angle=angle, use_eff=True)
                drawn = routing._arc_path(100, angle, p=0.5)
                assert euler.length() == pytest.approx(0.0, abs=1e-9)
                assert drawn.length() == pytest.approx(
                    gf.path.arc(radius=100, angle=angle).length(), rel=1e-6
                )
        for angle in (0.5, 5.0, 45.0, 90.0):
            with subtests.test(f"a {angle:g} deg arc keeps the euler profile"):
                euler = gf.path.euler(radius=100, angle=angle, use_eff=True)
                assert routing._arc_path(100, angle, p=0.5).length() == pytest.approx(
                    euler.length(), rel=1e-9
                )

    def test_perp_ccw(self, subtests):
        with subtests.test("rotates 90 ccw"):
            np.testing.assert_allclose(_perp_ccw(np.array([1.0, 0.0])), [0.0, 1.0])
            np.testing.assert_allclose(_perp_ccw(np.array([0.0, 1.0])), [-1.0, 0.0])
        with subtests.test("length preserved"):
            v = np.array([3.0, 4.0])
            assert np.linalg.norm(_perp_ccw(v)) == pytest.approx(np.linalg.norm(v))

    def test_solve_circular(self, subtests):
        def solve(d0, d1, p0=(0.0, 0.0), p1=(100.0, 100.0), **kw):
            return _solve_circular(
                np.array(p0, float), _unit(d0), np.array(p1, float), _unit(d1), **kw
            )

        with subtests.test("returns two arcs"):
            arcs = solve(0, 90)
            assert arcs is not None and len(arcs) == 2

        with subtests.test("solution lands on target, arriving against d1"):
            arcs = solve(0, 90)
            _assert_solution_fidelity(
                np.array([0.0, 0.0]),
                _unit(0),
                np.array([100.0, 100.0]),
                _unit(90),
                _circular_segments(arcs),
            )

        with subtests.test("both arcs same radius"):
            arcs = solve(0, 90)
            assert abs(arcs[0].radius - arcs[1].radius) < 1e-6

        with subtests.test("radius always positive"):
            for case in [(0, 90), (0, 180), (0, 45), (0, 135), (0, 0)]:
                arcs = solve(*case)
                if arcs is not None:
                    assert all(a.radius > 0 for a in arcs)

        with subtests.test("biarc turns in opposite senses (or degenerates to one arc)"):
            # Equal-radius arcs join at an external tangency, which reverses
            # the turn sense: a same-sense pair only occurs when the second
            # arc vanishes (single-circle solution).
            for d0, d1, p1 in [(0, 90, (100, 100)), (0, 0, (100, 200)), (0, 135, (0, 100))]:
                arcs = solve(d0, d1, p1=p1)
                if arcs is not None and all(abs(a.angle_deg) > 1e-9 for a in arcs):
                    assert np.sign(arcs[0].angle_deg) == -np.sign(arcs[1].angle_deg)

        with subtests.test("fidelity across an angle sweep"):
            sweep = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
            p0, p1 = np.array([-300.0, 0.0]), np.array([300.0, 0.0])
            n_solved = 0
            for a1 in sweep:
                for a2 in sweep:
                    arcs = _solve_circular(p0, _unit(a1), p1, _unit(a2))
                    if arcs is None:
                        continue
                    n_solved += 1
                    _assert_solution_fidelity(
                        p0, _unit(a1), p1, _unit(a2), _circular_segments(arcs)
                    )
            assert n_solved >= 60  # only facing/back-to-back collinear pairs may be None

        with subtests.test("collinear facing returns none (straight line)"):
            assert (
                _solve_circular(np.array([0.0, 0.0]), _unit(0), np.array([100.0, 0.0]), _unit(180))
                is None
            )

        with subtests.test("back-to-back collinear has no solution"):
            assert (
                _solve_circular(np.array([0.0, 0.0]), _unit(180), np.array([100.0, 0.0]), _unit(0))
                is None
            )

        with subtests.test("min_radius filters small solutions"):
            r = solve(0, 90)[0].radius
            assert (
                _solve_circular(
                    np.array([0.0, 0.0]),
                    _unit(0),
                    np.array([100.0, 100.0]),
                    _unit(90),
                    min_radius=r * 10,
                )
                is None
            )

        with subtests.test("opposing lateral offset returns arcs"):
            arcs = solve(0, 180, p0=(0, 0), p1=(0, 100))
            assert arcs is not None and len(arcs) == 2
            _assert_solution_fidelity(
                np.array([0.0, 0.0]),
                _unit(0),
                np.array([0.0, 100.0]),
                _unit(180),
                _circular_segments(arcs),
            )

    def test_solve_ata(self, subtests):
        def solve(d0, d1, p0=(0.0, 0.0), p1=(200.0, 200.0), r=50.0):
            return _solve_ata(np.array(p0, float), _unit(d0), np.array(p1, float), _unit(d1), r)

        with subtests.test("returns tuple of three"):
            res = solve(0, 90)
            assert res is not None and len(res) == 3

        with subtests.test("straight length nonnegative"):
            for case in [(0, 90), (0, 180), (0, 0), (0, 45)]:
                res = solve(*case)
                if res is not None:
                    assert res[1] >= -1e-9

        with subtests.test("radius preserved"):
            arc1, _, arc2 = solve(0, 90)
            assert abs(arc1.radius - 50.0) < 1e-6 and abs(arc2.radius - 50.0) < 1e-6

        with subtests.test("collinear opposing is straight only"):
            arc1, straight_len, arc2 = _solve_ata(
                np.array([0.0, 0.0]), _unit(0), np.array([200.0, 0.0]), _unit(180), 50.0
            )
            assert abs(arc1.angle_deg) < 1e-6 and abs(arc2.angle_deg) < 1e-6
            assert abs(straight_len - 200.0) < 0.1

        with subtests.test("smaller radius shorter total arc"):
            p0, p1 = np.array([0.0, 0.0]), np.array([200.0, 100.0])

            def arc_portion(r):
                arc1, _, arc2 = _solve_ata(p0, _unit(0), p1, _unit(180), r)
                return r * np.deg2rad(abs(arc1.angle_deg) + abs(arc2.angle_deg))

            assert arc_portion(30) <= arc_portion(80) + 1.0

        with subtests.test("90deg turn lands on target"):
            res = solve(0, 90)
            _assert_solution_fidelity(
                np.array([0.0, 0.0]),
                _unit(0),
                np.array([200.0, 200.0]),
                _unit(90),
                _ata_segments(res),
            )

        with subtests.test("same direction gives finite arcs"):
            arc1, _, arc2 = solve(0, 0, p0=(0, 0), p1=(200, 100))
            assert np.isfinite(arc1.angle_deg) and np.isfinite(arc2.angle_deg)

        with subtests.test("fidelity across an angle sweep"):
            sweep = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
            p0, p1 = np.array([-300.0, 0.0]), np.array([300.0, 0.0])
            for a1 in sweep:
                for a2 in sweep:
                    res = _solve_ata(p0, _unit(a1), p1, _unit(a2), 100.0)
                    assert res is not None, (a1, a2)
                    _assert_solution_fidelity(p0, _unit(a1), p1, _unit(a2), _ata_segments(res))

    def test_solvers_no_unexpected_none(self):
        # Dense random fuzz (positions + orientations) over the pure geometry
        # solvers, beyond the lattice the fidelity sweeps above walk: ata must
        # return a CSC path for every non-coincident pair, and circular may
        # return None *only* for the documented degenerate biarcs (facing or
        # back-to-back collinear).  A None a random pose hits but the 8x8 grid
        # steps over would be a silent routing gap.
        rng = np.random.default_rng(0)
        n, bad_ata, bad_circ = 2000, 0, 0
        for _ in range(n):
            p0, p1 = rng.uniform(-500, 500, 2), rng.uniform(-500, 500, 2)
            D = p1 - p0
            dist = np.hypot(*D)
            if dist < 5.0:
                continue
            d0, d1 = _unit(rng.uniform(0, 360)), _unit(rng.uniform(0, 360))
            if _solve_ata(p0, d0, p1, d1, 50.0) is None:
                bad_ata += 1
            if _solve_circular(p0, d0, p1, d1) is None:
                antiparallel = np.dot(d0 + d1, d0 + d1) < 1e-6
                facing = antiparallel and 1.0 - np.dot(D / dist, d0) < 1e-6
                back2back = antiparallel and 1.0 + np.dot(D / dist, d0) < 1e-6
                bad_circ += not (facing or back2back)
        assert bad_ata == 0, f"{bad_ata}/{n} ata configs returned None"
        assert bad_circ == 0, f"{bad_circ}/{n} circular configs returned unexpected None"

    def test_solve_aaa(self, subtests):
        def solve(d0, d1, p0=(-40.0, 0.0), p1=(40.0, 0.0), r=100.0):
            return _solve_aaa(np.array(p0, float), _unit(d0), np.array(p1, float), _unit(d1), r)

        with subtests.test("returns three arcs at the requested radius"):
            arcs = solve(90, 90)
            assert arcs is not None and len(arcs) == 3
            assert all(abs(a.radius - 100.0) < 1e-9 for a in arcs)

        with subtests.test("solution lands on target, arriving against d1"):
            _assert_solution_fidelity(
                np.array([-40.0, 0.0]),
                _unit(90),
                np.array([40.0, 0.0]),
                _unit(90),
                _circular_segments(solve(90, 90)),
            )

        with subtests.test("outer arcs share a sense; the middle arc opposes it"):
            arcs = solve(90, 90)
            assert np.sign(arcs[0].angle_deg) == np.sign(arcs[2].angle_deg)
            assert np.sign(arcs[1].angle_deg) == -np.sign(arcs[0].angle_deg)

        with subtests.test("prefers the pushed-apart tangent circles"):
            # For two north-facing ports the far pair is the CCW/CCW one, so
            # the chosen solution starts with a CCW (positive) outer arc.
            assert solve(90, 90)[0].angle_deg > 0

        with subtests.test("none when the tangent circles exceed 4r"):
            assert solve(90, 90, p0=(-300.0, 0.0), p1=(300.0, 0.0), r=50.0) is None

        with subtests.test("collinear facing returns none (straight line)"):
            assert solve(0, 180) is None

        with subtests.test("fidelity across an angle sweep"):
            sweep = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
            p0, p1 = np.array([-60.0, 0.0]), np.array([60.0, 0.0])
            n_solved = 0
            for a1 in sweep:
                for a2 in sweep:
                    arcs = _solve_aaa(p0, _unit(a1), p1, _unit(a2), 100.0)
                    if arcs is None:
                        continue
                    n_solved += 1
                    _assert_solution_fidelity(
                        p0, _unit(a1), p1, _unit(a2), _circular_segments(arcs)
                    )
            # at this separation only the facing-collinear pair degenerates
            assert n_solved == len(sweep) ** 2 - 1

    def test_connect_aaa(self, subtests):
        def ports(c0, o0, c1, o1, w0=0.5, w1=0.5):
            return (
                make_port(center=c0, orientation=o0, width=w0),
                make_port(name="o2", center=c1, orientation=o1, width=w1),
            )

        with subtests.test("returns component with geometry"):
            c = connect_aaa(*ports((-40, 0), 90, (40, 0), 90), radius=100)
            assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0

        with subtests.test("loop-free where the ata CSC path self-intersects"):
            # The same pair makes connect_ata's wrap-around gate fire (it
            # reroutes through connect_aaa); the direct aaa route is loop-free.
            p1, p2 = ports((-40, 0), 90, (40, 0), 90)
            assert not _self_crossing(connect_aaa(p1, p2, radius=100), LAYER)
            with pytest.warns(UserWarning, match="connect_aaa"):
                connect_ata(p1, p2, radius=100)

        with subtests.test("lands on port2"):
            c = connect_aaa(*ports((-40, 0), 90, (40, 0), 90), radius=100)
            np.testing.assert_allclose(c.ports["o2"].center, (40, 0), atol=0.005)

        with subtests.test("opposing collinear draws a straight"):
            c = connect_aaa(*ports((0, 0), 0, (200, 0), 180), radius=100)
            bb = c.dbbox()
            assert bb.left <= 1.0 and bb.right >= 199.0

        with subtests.test("far ports raise (no middle circle)"):
            with pytest.raises(ValueError, match="three-arc"):
                connect_aaa(*ports((-300, 0), 90, (300, 0), 90), radius=50)

        with subtests.test("unequal widths taper along the path"):
            with pytest.warns(UserWarning, match="taper"):
                c = connect_aaa(*ports((-40, 0), 90, (40, 0), 90, w0=1.0, w1=3.0), radius=100)
            assert c.ports["o2"].width == pytest.approx(3.0)

    def test_connect_circular(self, subtests):
        def ports(c0, o0, c1, o1):
            return make_port(center=c0, orientation=o0), make_port(center=c1, orientation=o1)

        with subtests.test("returns component with geometry"):
            c = connect_circular(*ports((0, 0), 0, (100, 100), 90))
            assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0

        with subtests.test("opposing collinear"):
            c = connect_circular(*ports((0, 0), 0, (200, 0), 180))
            assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0

        with subtests.test("bbox covers ports"):
            bb = connect_circular(*ports((0, 0), 0, (200, 0), 180)).dbbox()
            assert bb.left <= 1.0 and bb.right >= 199.0

        with subtests.test("perpendicular and same-direction"):
            assert len(connect_circular(*ports((0, 0), 0, (200, 200), 90)).get_polygons()) > 0
            assert len(connect_circular(*ports((0, 0), 0, (100, 200), 0)).get_polygons()) > 0

        with subtests.test("with cross_section"):
            c = connect_circular(*ports((0, 0), 0, (200, 200), 90), cross_section="strip")
            assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0

        with subtests.test("warns when the solved radius is below the expected radius"):
            # The biarc radius is set by the geometry; expected_radius= is an
            # expectation, not a knob.
            with pytest.warns(UserWarning, match="smaller"):
                connect_circular(*ports((0, 0), 0, (100, 100), 90), expected_radius=1000.0)
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                connect_circular(*ports((0, 0), 0, (100, 100), 90), expected_radius=1.0)
            assert not any("smaller" in str(w.message) for w in rec)

        with subtests.test("connect(radius=) reaches circular as the expectation"):
            with pytest.warns(UserWarning, match="smaller"):
                connect(
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(100, 100), orientation=90, width=0.5),
                    method="circular",
                    radius=1000.0,
                )

        with subtests.test("accepts an arbitrary bend factory"):
            # bend_default is bend_circular, so a geometry diff cannot prove
            # the factory was honored; count its invocations.
            calls = []

            def counting_bend(**kwargs):
                calls.append(kwargs)
                return gf.components.bend_circular(**kwargs)

            custom = connect_circular(*ports((0, 0), 0, (200, 200), 90), bend=counting_bend)
            assert poly_count(custom) > 0
            assert calls  # bend factory is actually used

    def test_connect_ata(self, subtests):
        def ports(c0, o0, c1, o1):
            return make_port(center=c0, orientation=o0), make_port(center=c1, orientation=o1)

        with subtests.test("returns component with geometry"):
            c = connect_ata(*ports((0, 0), 0, (200, 200), 90), radius=50)
            assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0

        with subtests.test("opposing collinear"):
            c = connect_ata(*ports((0, 0), 0, (200, 0), 180), radius=50)
            assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0

        with subtests.test("perpendicular, same-direction, 45deg"):
            assert len(connect_ata(*ports((0, 0), 0, (200, 200), 90), radius=50).get_polygons()) > 0
            assert len(connect_ata(*ports((0, 0), 0, (200, 100), 0), radius=50).get_polygons()) > 0
            assert len(connect_ata(*ports((0, 0), 0, (200, 200), 45), radius=50).get_polygons()) > 0

        with subtests.test("bbox covers ports"):
            bb = connect_ata(*ports((0, 0), 0, (200, 0), 180), radius=50).dbbox()
            assert bb.left <= 1.0 and bb.right >= 199.0

        with subtests.test("accepts an arbitrary bend factory"):
            # bend_default is bend_circular, so a geometry diff cannot prove
            # the factory was honored; count its invocations.
            calls = []

            def counting_bend(**kwargs):
                calls.append(kwargs)
                return gf.components.bend_circular(**kwargs)

            custom = connect_ata(*ports((0, 0), 0, (200, 200), 90), radius=50, bend=counting_bend)
            assert poly_count(custom) > 0
            assert calls  # bend factory is actually used

        with subtests.test("routing_width with taper_length=None does not crash"):
            # equal widths + routing_width + taper_length=None must not hit `2*None`
            c = connect_ata(
                *ports((-400, 0), 0, (400, 0), 180), radius=80, routing_width=3.0, taper_length=None
            )
            assert poly_count(c) > 0

        with subtests.test("electrical ports route (type mismatch tolerated like bend_towards)"):
            e1 = Port(
                name="o1",
                center=(0, 0),
                width=10.0,
                orientation=0,
                layer=LAYER,
                port_type="electrical",
            )
            e2 = Port(
                name="o2",
                center=(300, 200),
                width=10.0,
                orientation=90,
                layer=LAYER,
                port_type="electrical",
            )
            assert poly_count(connect_ata(e1, e2, radius=100)) > 0

        with subtests.test("close-quarters wrap-around falls back to connect_aaa"):
            # Ports closer than 2*radius whose CSC path sweeps behind both
            # ports: rerouted as three arcs, loop-free, still landing exactly.
            with pytest.warns(UserWarning, match="connect_aaa"):
                c = connect_ata(*ports((-40, 0), 90, (40, 0), 90), radius=100)
            assert not _self_crossing(c, LAYER)
            np.testing.assert_allclose(c.ports["o2"].center, (40, 0), atol=0.005)

        with subtests.test("no fallback when ports are farther than 2*radius"):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                connect_ata(*ports((-150, 0), 90, (150, 0), 90), radius=100)
            assert not any("connect_aaa" in str(w.message) for w in rec)

        with subtests.test("the fallback never trades a clean path for a crossing one"):
            # East-facing port 40 um from a north-facing one: the CSC sweeps
            # behind both ports (gate condition) but is a simple loop; the
            # replacement must not self-cross either (crossing-aware aaa
            # candidates + the gate's no-worsening guard).
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c = connect_ata(*ports((-20, 0), 0, (20, 0), 90), radius=100)
            assert not _self_crossing(c, LAYER)

        with subtests.test("coincident rotated ports: ata draws a loop-back, others raise"):
            # A Dubins CSC from a pose back to the same point at a new
            # heading exists, so ata legitimately draws it; the biarc and
            # CCC constructions degenerate and must raise.
            c = connect_ata(*ports((0, 0), 0, (0, 0), 90), radius=100)
            assert poly_count(c) > 0 and c.info["length"] > 0
            for build in (
                lambda: connect_circular(*ports((0, 0), 0, (0, 0), 90)),
                lambda: connect_aaa(*ports((0, 0), 0, (0, 0), 90), radius=100),
            ):
                with pytest.raises(ValueError, match="coincident"):
                    build()

    def test_solve_manhattan_waypoints(self, subtests):
        R, LEAD = 50.0, 50.0

        def solve(p0, a1, p1, a2, radius=R, lead=LEAD):
            return _solve_manhattan_waypoints(
                np.array(p0, float), _cardinal(a1), np.array(p1, float), _cardinal(a2), radius, lead
            )

        def fitted_segments(wps, radius=R):
            r_fit = _max_fillet_radius(wps)
            return _waypoints_to_segments(wps, min(radius, 0.95 * r_fit))

        with subtests.test("cardinal snapping"):
            assert _cardinal(0) == 0 and _cardinal(90) == 1
            assert _cardinal(180) == 2 and _cardinal(270) == 3
            assert _cardinal(-90) == 3 and _cardinal(450.0005) == 1
            assert _cardinal(45) is None and _cardinal(90.1) is None

        with subtests.test("facing collinear is a bare straight"):
            wps = solve((0, 0), 0, (300, 0), 180)
            assert len(wps) == 2
            np.testing.assert_allclose(wps[-1], (300, 0), atol=1e-9)

        with subtests.test("legs axis-aligned, corners 90 deg, arcs +-90 at r"):
            for a1 in (0, 90, 180, 270):
                for a2 in (0, 90, 180, 270):
                    for off in [(400, 150), (-200, 300), (60, -60), (0, 250), (-30, 0), (150, 30)]:
                        wps = solve((0, 0), a1, off, a2)
                        vecs = np.diff(wps, axis=0)
                        assert (np.minimum(np.abs(vecs[:, 0]), np.abs(vecs[:, 1])) < 1e-9).all(), (
                            a1,
                            a2,
                            off,
                        )
                        for u, v in zip(vecs[:-1], vecs[1:]):
                            assert abs(float(u @ v)) < 1e-9  # proper corner
                        for seg in fitted_segments(wps):
                            if seg[0] == "arc":
                                assert abs(seg[1]) == pytest.approx(90.0)

        with subtests.test("fidelity across an offset x orientation sweep"):
            # The exotic sweep the angle grids above cannot express: the
            # manhattan shape depends on port2's quadrant, so the *position*
            # is swept -- all four quadrants, on-axis lines, near and far --
            # at every cardinal orientation pair.
            offsets = (-300.0, -60.0, 0.0, 60.0, 300.0)
            n_solved = 0
            for a1 in (0, 90, 180, 270):
                for a2 in (0, 90, 180, 270):
                    for dx in offsets:
                        for dy in offsets:
                            if dx == 0 and dy == 0:
                                continue
                            p0, p1 = np.zeros(2), np.array([dx, dy])
                            wps = solve(p0, a1, p1, a2)
                            segs = fitted_segments(wps)
                            _assert_solution_fidelity(p0, _unit(a1), p1, _unit(a2), segs)
                            n_solved += 1
            assert n_solved == 16 * 24  # every non-coincident pair solves

        with subtests.test("quadrant rule: route stays on port2's side"):
            # Perpendicular arrival with port2 straight above/below port1:
            # the hook must not re-cross port1's axis, and mirrors with the
            # target's half-plane.
            up = solve((0, 0), 0, (0, 200), 270)  # port2 above, faces S
            assert (up[1:, 1] >= -1e-9).all()
            down = solve((0, 0), 0, (0, -200), 90)  # mirrored quadrant
            assert (down[1:, 1] <= 1e-9).all()
            np.testing.assert_allclose(up[:, 1], -down[:, 1], atol=1e-9)

        with subtests.test("jog sits a lead from port1; port2 keeps the long straight"):
            wps = solve((0, 0), 0, (800, 300), 180)
            assert wps[1][0] == pytest.approx(LEAD)  # first turn at lead
            assert wps[-1][0] - wps[-2][0] == pytest.approx(800 - LEAD)
            staggered = solve((0, 0), 0, (800, 300), 180, lead=200)
            assert staggered[1][0] == pytest.approx(200)

    def test_connect_manhattan(self, subtests):
        def ports(c0, o0, c1, o1, w0=0.5, w1=0.5):
            return (
                make_port(center=c0, orientation=o0, width=w0),
                make_port(name="o2", center=c1, orientation=o1, width=w1),
            )

        with subtests.test("returns component with geometry"):
            c = connect_manhattan(*ports((0, 0), 0, (300, 300), 270), radius=50)
            assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0

        with subtests.test("lands on port2, arriving head-on"):
            c = connect_manhattan(*ports((0, 0), 0, (300, 300), 270), radius=50)
            np.testing.assert_allclose(c.ports["o2"].center, (300, 300), atol=0.005)
            # geometry just ahead of the south-facing port: head-on arrival
            assert _covers_point(c, LAYER, (300.0, 299.25))

        with subtests.test("collinear facing draws a straight"):
            c = connect_manhattan(*ports((0, 0), 0, (300, 0), 180), radius=50)
            bb = c.dbbox()
            assert bb.left <= 1.0 and bb.right >= 299.0
            assert (bb.top - bb.bottom) < 2.0
            assert c.info["length"] == pytest.approx(300, abs=0.01)

        with subtests.test("off-grid orientation raises"):
            for o0, o1 in ((45, 180), (0, 135)):
                with pytest.raises(ValueError, match="90 deg grid"):
                    connect_manhattan(*ports((0, 0), o0, (300, 0), o1), radius=50)

        with subtests.test("coincident ports raise"):
            with pytest.raises(ValueError, match="coincident"):
                connect_manhattan(*ports((0, 0), 0, (0, 0), 90), radius=50)

        with subtests.test("sub-width offset is too cramped and raises"):
            # A 0.4 um jog cannot host a fillet wider than the 0.5 um guide.
            with pytest.raises(ValueError, match="too cramped"):
                connect_manhattan(*ports((0, 0), 0, (150, 0.4), 180), radius=50)

        with subtests.test("tight offset shrinks the fillet and warns"):
            with pytest.warns(UserWarning, match="reduced"):
                c = connect_manhattan(*ports((0, 0), 0, (150, 20), 180), radius=50)
            np.testing.assert_allclose(c.ports["o2"].center, (150, 20), atol=0.005)

        with subtests.test("jogs near port1; the long straight lands on port2"):
            c = connect_manhattan(*ports((0, 0), 0, (800, 300), 180), radius=100)
            assert _covers_point(c, LAYER, (100.0, 150.0))  # jog at lead
            assert not _covers_point(c, LAYER, (700.0, 150.0))  # not at port2

        with subtests.test("lead= staggers the jog channel"):
            c = connect_manhattan(*ports((0, 0), 0, (800, 300), 180), radius=100, lead=300)
            assert _covers_point(c, LAYER, (300.0, 150.0))
            assert not _covers_point(c, LAYER, (100.0, 150.0))

        with subtests.test("routing_width widens every long straight"):
            c = connect_manhattan(
                *ports((0, 0), 0, (800, 0), 180), radius=50, routing_width=3.0, taper_length=100
            )
            # wide plateau in the middle, taper midpoints at both ends
            assert _width_at(c, LAYER, x=400) == pytest.approx(3.0, abs=0.05)
            assert _width_at(c, LAYER, x=50) == pytest.approx(1.75, abs=0.05)
            assert _width_at(c, LAYER, x=750) == pytest.approx(1.75, abs=0.05)

        with subtests.test("unequal widths taper along the path (warns)"):
            with pytest.warns(UserWarning, match="taper"):
                c = connect_manhattan(*ports((0, 0), 0, (400, 300), 270, w0=0.5, w1=2.0), radius=50)
            assert c.ports["o2"].width == pytest.approx(2.0)

        with subtests.test("o2 continues the pathlength chain"):
            start = extend(make_port(center=(0, 0), orientation=0, width=0.5), 50)
            c = connect_manhattan(
                start,
                make_port(name="o2", center=(400, 300), orientation=270, width=0.5),
                radius=50,
            )
            assert c.ports["o2"].pathlength == pytest.approx(50 + c.info["length"])

        with subtests.test("electrical ports route (type mismatch tolerated)"):
            e1 = Port(
                name="o1",
                center=(0, 0),
                width=10.0,
                orientation=0,
                layer=LAYER,
                port_type="electrical",
            )
            e2 = Port(
                name="o2",
                center=(300, 200),
                width=10.0,
                orientation=90,
                layer=LAYER,
                port_type="electrical",
            )
            assert poly_count(connect_manhattan(e1, e2, radius=50)) > 0

        with subtests.test("accepts an arbitrary bend factory"):
            default = connect_manhattan(*ports((0, 0), 0, (300, 300), 270), radius=50)
            custom = connect_manhattan(
                *ports((0, 0), 0, (300, 300), 270),
                radius=50,
                bend=partial(gf.components.bend_circular, allow_min_radius_violation=True),
            )
            assert poly_count(default) > 0 and poly_count(custom) > 0

        with subtests.test("connect() dispatches with the three-width pipeline"):
            c = connect(
                make_port(center=(-400, 0), orientation=0, width=2.0),
                make_port(name="o2", center=(400, 0), orientation=180, width=2.0),
                method="manhattan",
                radius=100,
                bend_width=0.8,
                routing_width=3.0,
                taper_length=80.0,
            )
            for x, w in [(-399.9, 2.0), (-320.0, 0.8), (0, 3.0), (320.0, 0.8), (399.9, 2.0)]:
                assert _width_at(c, LAYER, x=x) == pytest.approx(w, abs=0.05), x


class TestRoutingStrategies:
    """Higher-level behavior of the four strategies across port-pair sweeps."""

    # Solvable port pairs (generous spacing so even the fixed-radius spline
    # fits): (center1, orientation1, center2, orientation2).
    TURNS = [
        ((-300.0, 0.0), 0.0, (300.0, 0.0), 180.0),  # collinear opposing -> straight
        ((-300.0, 0.0), 0.0, (300.0, 0.0), 90.0),  # right angle
        ((-300.0, 0.0), 0.0, (300.0, 400.0), 90.0),  # offset right angle
        ((-400.0, 0.0), 0.0, (400.0, 200.0), 135.0),  # obtuse turn
    ]
    SWEEP = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)

    @staticmethod
    def _covers(bb, pt, tol=2.0):
        return bb.left - tol <= pt[0] <= bb.right + tol and bb.bottom - tol <= pt[1] <= bb.top + tol

    def test_connect_intersection(self, subtests):
        with subtests.test("collinear opposing draws a straight spanning both ports"):
            c = gf.Component()
            ret = connect_intersection(
                c,
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(center=(300, 0), orientation=180, width=0.5),
            )
            assert_valid_component(c)
            bb = c.dbbox()
            assert bb.left <= 1 and bb.right >= 299
            assert ret == pytest.approx(300, abs=1)  # returns the route length

        with subtests.test("routing_width applies whichever port is wider"):
            # The taper lands against the bend or against the thin port depending
            # on which leg is longer; routing_width must survive either way.
            def area(w1, w2, l1, l2, rw):
                c = gf.Component()
                connect_intersection(
                    c,
                    make_port(center=(-l1, 0), orientation=0, width=w1),
                    make_port(center=(0, l2), orientation=270, width=w2),
                    radius=50,
                    routing_width=rw,
                )
                return sum(abs(p.area()) for ps in c.get_polygons().values() for p in ps)

            widened = {
                area(w1, w2, l1, l2, 3.0)
                for w1, w2 in ((1.0, 2.0), (2.0, 1.0))
                for l1, l2 in ((900.0, 400.0), (400.0, 900.0))
            }
            assert len(widened) == 1, widened
            assert widened.pop() > area(1.0, 2.0, 900.0, 400.0, None)

        with subtests.test("routing_width still tapers down into the bend"):
            # A short opposite leg puts the width taper against the bend, which
            # leaves its port facing back down the long leg.
            def leg(l1, l2):
                c = gf.Component()
                connect_intersection(
                    c,
                    make_port(center=(-l1, 0), orientation=0, width=2.0),
                    make_port(center=(0, l2), orientation=270, width=1.0),
                    radius=50,
                    routing_width=3.0,
                )
                return c

            # The bend runs at the thin width when the taper sits against it,
            # at the wide one when it sits against the thin port.
            for (l1, l2), bend_width in (((900.0, 140.0), 1.0), ((900.0, 400.0), 2.0)):
                c = leg(l1, l2)
                assert _width_at(c, LAYER, x=-300.0) == pytest.approx(3.0, abs=0.05)
                assert _width_at(c, LAYER, x=-51.0) == pytest.approx(bend_width, abs=0.05)

        with subtests.test("right-angle turn produces geometry"):
            # Port 2 faces south (270): the route arrives traveling north,
            # head-on into the port, with the fillet corner at (300, 0).
            c = gf.Component()
            connect_intersection(
                c,
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(center=(300, 300), orientation=270, width=0.5),
            )
            assert_valid_component(c)

        with subtests.test("rays that only intersect behind a port fall back to ata"):
            # Port 2 facing north (90): its ray runs away from the corner, so
            # there is no forward intersection to fillet -- the route is drawn
            # by connect_ata instead, with a warning.
            c = gf.Component()
            p2 = make_port(name="o2", center=(300, 300), orientation=90, width=0.5)
            with pytest.warns(UserWarning, match="falling back"):
                ret = connect_intersection(
                    c, make_port(center=(0, 0), orientation=0, width=0.5), p2
                )
            assert ret > 0
            assert_valid_component(c)
            assert _covers_point(c, LAYER, (1.0, 0.0))
            assert _covers_point(c, LAYER, (300.0, 301.0))  # head-on arrival

        with subtests.test("bend that does not fit falls back to ata at the bend radius"):
            c = gf.Component()
            with pytest.warns(UserWarning, match="falling back.*radius 100"):
                ret = connect_intersection(
                    c,
                    make_port(center=(-100, 0), orientation=30, width=0.5),
                    make_port(center=(100, 0), orientation=60, width=0.5),
                    bend=100.0,
                )
            assert ret > 0
            assert_valid_component(c)
            # no incomplete-route marker rectangle anymore
            assert not c.get_polygons().get(gf.get_layer((200, 0)))

        with subtests.test("same-orientation collinear falls back to an ata loop"):
            c = gf.Component()
            with pytest.warns(UserWarning, match="falling back"):
                ret = connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(300, 0), orientation=0, width=0.5),
                )
            assert ret > 0
            assert_valid_component(c)

        with subtests.test("differing widths taper without error"):
            c = gf.Component()
            connect_intersection(
                c,
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(center=(400, 300), orientation=270, width=2.0),
                taper_length=50,
            )
            assert_valid_component(c)

        with subtests.test("anti-parallel offset ports (S-bend) fall back to ata"):
            c = gf.Component()
            with pytest.warns(UserWarning, match="falling back"):
                ret = connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(300, 200), orientation=180, width=0.5),
                )
            assert ret > 0
            assert_valid_component(c)

        with subtests.test("coincident ports raise (no fallback can route them)"):
            c = gf.Component()
            with pytest.raises(ValueError, match="coincident"):
                connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(0, 0), orientation=90, width=0.5),
                )

        with subtests.test("back-to-back collinear ports fall back, not a silent straight"):
            # Both ports face away from each other, so the route must loop out of both faces.
            c = gf.Component()
            with pytest.warns(UserWarning, match="falling back"):
                connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=180, width=0.5),
                    make_port(center=(300, 0), orientation=0, width=0.5),
                )
            assert _covers_point(c, LAYER, (-1.0, 0.0))
            assert _covers_point(c, LAYER, (301.0, 0.0))

        with subtests.test("small lateral offset draws the quad but warns about the kink"):
            c = gf.Component()
            with pytest.warns(UserWarning, match="kink"):
                connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(400, 0.5), orientation=180, width=0.5),
                )
            assert_valid_component(c)

        with subtests.test("exactly collinear ports do not warn"):
            c = gf.Component()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(400, 0), orientation=180, width=0.5),
                )

        with subtests.test("large lateral offset falls back instead of a kinked quad"):
            # 40 um over a 400 um span would kink each port by 5.7 deg.
            c = gf.Component()
            with pytest.warns(UserWarning, match="falling back"):
                connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(400, 40), orientation=180, width=0.5),
                )
            assert_valid_component(c)

        with subtests.test("taper lands at the bend when only the long leg has room (wide port1)"):
            # min(L1, L2) <= taper_length + L_bend < max(L1, L2): the taper sits on the long leg.
            c = gf.Component()
            connect_intersection(
                c,
                make_port(center=(0, 0), orientation=0, width=2.0),
                make_port(name="o2", center=(400, 150), orientation=270, width=0.5),
                taper_length=100,
                bend=100.0,
            )
            assert_valid_component(c)
            assert _covers_point(c, LAYER, (1.0, 0.0))
            assert _covers_point(c, LAYER, (400.0, 149.0))

        with subtests.test("taper lands at the bend when only the long leg has room (wide port2)"):
            c = gf.Component()
            connect_intersection(
                c,
                make_port(center=(0, 0), orientation=0, width=0.5),
                make_port(name="o2", center=(150, 400), orientation=270, width=2.0),
                taper_length=100,
                bend=100.0,
            )
            assert_valid_component(c)
            assert _covers_point(c, LAYER, (1.0, 0.0))
            assert _covers_point(c, LAYER, (150.0, 399.0))
            # The leftover straight into wide port2 runs at the full 2.0 um.
            assert _covers_point(c, LAYER, (150.8, 210.0))

        with subtests.test("collinear routing_width without room falls back, no bowtie"):
            # Two 100 um tapers cannot fit a 150 um span, so ata routes it without widening.
            c = gf.Component()
            with pytest.warns(UserWarning, match="falling back"):
                connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(150, 0), orientation=180, width=0.5),
                    routing_width=3.0,
                    taper_length=100,
                )
            assert_valid_component(c)

    def test_strategies_anchor_at_start(self, subtests):
        # circular/ata/spline place o1 at port1, so geometry always reaches it.
        # radius=50: small enough that the spline's head-on approach fits every
        # TURNS case (it needs slack around the arrival hairpin).
        for strategy in ("circular", "ata", "spline"):
            with subtests.test(strategy=strategy):
                for c1, o1, c2, o2 in self.TURNS:
                    comp = connect(
                        make_port(center=c1, orientation=o1, width=0.5),
                        make_port(center=c2, orientation=o2, width=0.5),
                        method=strategy,
                        radius=50,
                    )
                    assert self._covers(comp.dbbox(), c1), (strategy, c1, o1, c2, o2)

    def test_spline_connects_both_ports(self, subtests):
        # connect_spline() builds an explicit p1..p2 spline, so its bbox spans both ends.
        for c1, o1, c2, o2 in self.TURNS:
            with subtests.test(case=(c1, o1, c2, o2)):
                comp = connect_spline(
                    make_port(center=c1, orientation=o1, width=0.5),
                    make_port(center=c2, orientation=o2, width=0.5),
                    radius=50,
                )
                bb = comp.dbbox()
                assert self._covers(bb, c1) and self._covers(bb, c2)

    def test_sweep_robustness(self, subtests):
        # Across the full angle x angle sweep every strategy returns a Component
        # or raises a known exception -- never junk. ata always succeeds and
        # intersection falls back to it; circular raises only for the one
        # genuinely unsolvable pair (back-to-back collinear: a1=180, a2=0 with
        # these port positions); spline raises only for hairpin topologies;
        # manhattan routes exactly the all-cardinal pairs.
        total = len(self.SWEEP) ** 2
        for strategy in ROUTING_STRATEGIES:
            n_returned = n_raise = n_geom = 0
            for a1 in self.SWEEP:
                for a2 in self.SWEEP:
                    p1 = make_port(center=(-300, 0), orientation=a1, width=0.5)
                    p2 = make_port(center=(300, 0), orientation=a2, width=0.5)
                    try:
                        comp = connect(p1, p2, method=strategy, radius=100)
                        assert isinstance(comp, gf.Component)
                        n_returned += 1
                        if poly_count(comp) > 0:
                            n_geom += 1
                    except Exception:  # noqa: BLE001 -- counted; the subtest asserts the count.
                        n_raise += 1
            with subtests.test(strategy=strategy):
                assert n_returned + n_raise == total
                if strategy in ("ata", "intersection"):
                    # ata solves everything; intersection falls back to ata.
                    assert n_raise == 0 and n_geom == total
                elif strategy == "circular":
                    assert n_raise == 1 and n_geom == total - 1
                elif strategy == "spline":
                    # only the hairpin/back-to-back topologies raise
                    assert n_raise == 3 and n_geom == total - 3
                elif strategy == "manhattan":
                    # routes every all-cardinal pair; off-grid angles raise
                    n_grid = sum(1 for a in self.SWEEP if a % 90 == 0) ** 2
                    assert n_geom == n_grid and n_raise == total - n_grid
                else:  # aaa: feasible only when tangent circles are within 4r
                    assert n_geom == n_returned

    @pytest.mark.slow
    def test_routes_depart_and_arrive_at_ports(self, subtests):
        # The realized polygons must contain a probe point just ahead of each
        # port along its outward normal -- the route leaves port1 through its
        # face and plugs head-on into port2 -- or the router must raise.
        # Port-chain checks cannot see this: a bend cell whose polygons do
        # not match its own ports (e.g. an euler floorplan beyond 180 deg,
        # drawn ballooned or mirrored) or a wrong-topology fill (back-to-back
        # "straight") lands the port chain perfectly while the drawn
        # geometry is broken.
        for strategy in ROUTING_STRATEGIES:
            with subtests.test(strategy=strategy):
                n_checked = 0
                for sep in (80.0, 300.0):
                    for a1 in self.SWEEP:
                        for a2 in self.SWEEP:
                            p1 = make_port(center=(-sep / 2, 0), orientation=a1, width=0.5)
                            p2 = make_port(
                                name="o2", center=(sep / 2, 0), orientation=a2, width=0.5
                            )
                            try:
                                with warnings.catch_warnings():
                                    warnings.simplefilter("ignore")
                                    c = connect(p1, p2, method=strategy, radius=50)
                            except (ValueError, NotImplementedError, RuntimeError):
                                continue
                            for port in (p1, p2):
                                probe = np.array(port.center) + 0.75 * get_direction(port)
                                assert _covers_point(c, LAYER, probe), (
                                    strategy,
                                    sep,
                                    a1,
                                    a2,
                                    tuple(np.round(probe, 3)),
                                )
                            n_checked += 1
                assert n_checked >= 20  # the sweep must actually exercise routes

        rng = np.random.default_rng(0)
        pairs = []
        for k in range(40):
            cardinal = k % 4 == 0  # so manhattan has routes to draw
            o1, o2 = (
                float(rng.choice([0, 90, 180, 270])) if cardinal else float(rng.uniform(0, 360))
                for _ in range(2)
            )
            pairs.append((o1, tuple(round(float(v), 3) for v in rng.uniform(-900, 900, 2)), o2))
        pairs.append((180.0, (-140.839, -129.123), 0.0))  # a 1 -> 2 um entry taper closes a loop
        policies = {
            "equal widths": ((1.0, 1.0), {}),
            "unequal widths": ((1.0, 2.0), {}),
            "a bend width": ((2.0, 2.0), {"bend_width": 1.0}),
            "a routing width": ((1.0, 1.0), {"routing_width": 3.0}),
        }
        closed = ("equal widths", "a routing width")  # the policies without entry tapers
        for strategy in ROUTING_STRATEGIES:
            routed, broken, holed, misreported, long, adrift = 0, [], [], [], [], []
            for policy, ((w1, w2), kw) in policies.items():
                for o1, c2, o2 in pairs:
                    p1 = make_port(center=(0, 0), orientation=o1, width=w1)
                    p2 = make_port(name="o2", center=c2, orientation=o2, width=w2)
                    case = (policy, o1, c2, o2)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        try:
                            c = connect(p1, p2, method=strategy, radius=100, **kw)
                        except (ValueError, NotImplementedError, RuntimeError):
                            continue
                        path = connect(
                            p1, p2, method=strategy, radius=100, add_to_component=False, **kw
                        )
                    routed += 1
                    region = merged_region(c, LAYER)
                    hole = any(p.holes() for p in region.each())
                    if policy in closed:
                        if region.count() != 1:
                            broken.append(case)
                        if hole:
                            holed.append(case)
                    if hole != any("crosses itself" in str(w.message) for w in caught):
                        misreported.append(case)
                    if abs(path.length() - c.info["length"]) > 5e-3:
                        long.append(case)
                    ends = np.asarray(path.points, float)[[0, -1]]
                    if not np.allclose(ends, [p1.center, c2], atol=1e-6):
                        adrift.append(case)
            with subtests.test("every route merges into one piece", strategy=strategy):
                assert routed >= 20  # the sweep must actually exercise routes
                assert broken == []
            with subtests.test("no route encloses a hole", strategy=strategy):
                assert holed == []
            with subtests.test(
                "a route warns that it crosses itself exactly when it encloses a hole",
                strategy=strategy,
            ):
                assert misreported == []
            with subtests.test("the path return has the drawn length", strategy=strategy):
                assert long == []
            with subtests.test("the path return spans the ports", strategy=strategy):
                assert adrift == []

    @pytest.mark.slow
    def test_realized_length_matches_solver(self, subtests):
        # info["length"] of the realized route must track the arc/straight
        # length the solver verified: an arc-floorplan euler is at most
        # ~1.37x its arc (the ratio peaks at 180 deg), so a large overshoot
        # means the bend factory left the floorplan (an euler use_eff bend
        # beyond 180 deg balloons up to 16x) and an undershoot means a bend
        # collapsed (a near-360 deg euler shrinks to microns).
        for method in ("circular", "ata", "aaa"):
            with subtests.test(method=method):
                n_checked = 0
                for sep in (80.0, 300.0):
                    p0, p1 = np.array([-sep / 2, 0.0]), np.array([sep / 2, 0.0])
                    for a1 in self.SWEEP:
                        for a2 in self.SWEEP:
                            port1 = make_port(center=tuple(p0), orientation=a1, width=0.5)
                            port2 = make_port(
                                name="o2", center=tuple(p1), orientation=a2, width=0.5
                            )
                            if method == "circular":
                                arcs = _solve_circular(p0, _unit(a1), p1, _unit(a2))
                                if arcs is None:
                                    continue
                                solver_len = _segments_length(_circular_segments(arcs))
                                c = connect_circular(port1, port2)
                            elif method == "aaa":
                                arcs = _solve_aaa(p0, _unit(a1), p1, _unit(a2), 100.0)
                                if arcs is None:
                                    continue
                                solver_len = _segments_length(_circular_segments(arcs))
                                c = connect_aaa(port1, port2, radius=100)
                            else:
                                res = _solve_ata(p0, _unit(a1), p1, _unit(a2), 100.0)
                                if res is None:
                                    continue
                                solver_len = _segments_length(_ata_segments(res))
                                with warnings.catch_warnings(record=True) as rec:
                                    warnings.simplefilter("always")
                                    c = connect_ata(port1, port2, radius=100)
                                if any("connect_aaa" in str(w.message) for w in rec):
                                    continue  # rerouted through aaa, so the CSC length does not apply
                            realized = float(c.info["length"])
                            assert (
                                0.99 * solver_len - 0.01 <= realized <= 1.45 * solver_len + 0.01
                            ), (method, sep, a1, a2, solver_len, realized)
                            n_checked += 1
                assert n_checked >= 90  # the sweep must actually exercise routes

    def test_arc_routers_land_on_port2(self, subtests):
        # The placed route's o2 must coincide with port2 for every solvable pair.
        builders = {
            "circular": lambda a, b: connect_circular(a, b),
            "ata": lambda a, b: connect_ata(a, b, radius=100),
            "aaa": lambda a, b: connect_aaa(a, b, radius=100),
        }
        for method, build in builders.items():
            with subtests.test(method=method):
                worst = 0.0
                for a1 in self.SWEEP:
                    for a2 in self.SWEEP:
                        p1 = make_port(center=(-300, 0), orientation=a1, width=0.5)
                        p2 = make_port(name="o2", center=(300, 0), orientation=a2, width=0.5)
                        try:
                            c = build(p1, p2)
                        except ValueError:
                            continue  # unsolvable pair for this method
                        err = float(
                            np.linalg.norm(np.array(c.ports["o2"].center) - np.array([300, 0]))
                        )
                        worst = max(worst, err)
                assert worst < 0.005, f"worst endpoint miss {worst} um"

        # The ata solver emits two sub-degree arcs for this pair, where an euler bend collapses.
        port1 = make_port(center=(0.0, 0.0), orientation=300.6199, width=2.0)
        port2 = make_port(name="o2", center=(203.588, -349.155), orientation=120.6274, width=2.0)
        with subtests.test("a pair with sub-degree arcs lands on port2"):
            route = connect_ata(port1, port2, radius=100)
            assert route.ports["o2"].dcenter == pytest.approx(port2.center, abs=5e-3)
        with subtests.test("and draws waveguide there"):
            region = drawn_region(route, LAYER)
            dbu = route.kcl.dbu
            probe = kdb.Box(
                *(
                    round(v / dbu)
                    for v in (
                        port2.center[0] - 0.003,
                        port2.center[1] - 0.003,
                        port2.center[0] + 0.003,
                        port2.center[1] + 0.003,
                    )
                )
            )
            assert (region & kdb.Region(probe)).area() > 0

        with subtests.test("no randomized ata route ends short"):
            rng = np.random.default_rng(7)
            misses = []
            for _ in range(200):
                p1 = make_port(center=(0.0, 0.0), orientation=float(rng.uniform(0, 360)), width=2.0)
                p2 = make_port(
                    name="o2",
                    center=tuple(float(v) for v in rng.uniform(-400, 400, 2)),
                    orientation=float(rng.uniform(0, 360)),
                    width=2.0,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    end = connect_ata(p1, p2, radius=100).ports["o2"].dcenter
                misses.append(float(np.hypot(*(np.asarray(end, float) - np.asarray(p2.center)))))
            assert max(misses) == pytest.approx(0.0, abs=5e-3)


class TestManhattanSweeps:
    """connect_manhattan across position sweeps and pitch fans.

    The manhattan router is orientation-specific: its shape depends on which
    quadrant port 2 occupies relative to port 1, not just on the angle pair,
    so the usual fixed-separation angle sweeps cannot exercise it.  These
    sweeps move port 2 around port 1 -- all four quadrants, the on-axis
    degeneracies, cramped and roomy separations -- at every cardinal
    orientation pair, and check the pitch-fan consistency policy (parallel
    routes with varying pitch must never cross).
    """

    CARDINALS = (0.0, 90.0, 180.0, 270.0)
    OFFSETS = (-300.0, -60.0, 0.0, 60.0, 300.0)

    @staticmethod
    def _region(component, layer):
        component.insert_vinsts()
        region = kdb.Region()
        for p in component.get_polygons().get(gf.get_layer(layer), []):
            region.insert(p)
        return region.merged()

    @pytest.mark.slow
    def test_position_orientation_sweep(self, subtests):
        # Every non-coincident cardinal pair must route, land on port2
        # within grid snap, leave/arrive head-on through the port faces, and
        # never self-cross -- including the cramped 60 um cases, which shrink
        # the fillet below the requested radius instead of failing.
        for a1 in self.CARDINALS:
            with subtests.test(angle1=a1):
                n_checked = 0
                for a2 in self.CARDINALS:
                    for dx in self.OFFSETS:
                        for dy in self.OFFSETS:
                            if dx == 0 and dy == 0:
                                continue
                            p1 = make_port(center=(0, 0), orientation=a1, width=0.5)
                            p2 = make_port(name="o2", center=(dx, dy), orientation=a2, width=0.5)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                c = connect_manhattan(p1, p2, radius=50)
                            case = (a1, a2, dx, dy)
                            err = float(
                                np.linalg.norm(np.array(c.ports["o2"].center) - np.array([dx, dy]))
                            )
                            assert err < 0.005, case
                            for port in (p1, p2):
                                probe = np.array(port.center) + 0.75 * get_direction(port)
                                assert _covers_point(c, LAYER, probe), case
                            assert not _self_crossing(c, LAYER), case
                            n_checked += 1
                assert n_checked == len(self.CARDINALS) * 24

    def test_pitch_fans_do_not_cross(self, subtests):
        # The consistency policy: a fan of facing pairs whose pitch changes
        # between start and end (expanding or contracting) must produce
        # pairwise disjoint routes -- same-side routes all jog at the same
        # lead station and stay confined to their own corridor.
        for pitch1, pitch2 in ((100.0, 150.0), (150.0, 100.0), (60.0, 100.0), (100.0, 60.0)):
            with subtests.test(pitch1=pitch1, pitch2=pitch2):
                regions = []
                for i in (-2, -1, 1, 2):
                    p1 = make_port(center=(0, i * pitch1), orientation=0, width=0.5)
                    p2 = make_port(name="o2", center=(1000, i * pitch2), orientation=180, width=0.5)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        c = connect_manhattan(p1, p2, radius=100)
                    regions.append(self._region(c, LAYER))
                for i in range(len(regions)):
                    for j in range(i + 1, len(regions)):
                        overlap = regions[i] & regions[j]
                        assert overlap.is_empty(), (i, j, overlap.area())

    def test_quadrant_choice_is_mirror_symmetric(self):
        # The two directions the first port can turn resolve by port2's
        # half-plane: mirrored pairs must draw mirrored routes.
        up = connect_manhattan(
            make_port(center=(0, 0), orientation=0, width=0.5),
            make_port(name="o2", center=(0, 300), orientation=270, width=0.5),
            radius=50,
        )
        down = connect_manhattan(
            make_port(center=(0, 0), orientation=0, width=0.5),
            make_port(name="o2", center=(0, -300), orientation=90, width=0.5),
            radius=50,
        )
        bb_up, bb_down = up.dbbox(), down.dbbox()
        assert bb_up.top == pytest.approx(-bb_down.bottom, abs=0.01)
        assert bb_up.bottom == pytest.approx(-bb_down.top, abs=0.01)
        # the hook stays in port2's half-plane: it never dips below port1
        assert bb_up.bottom > -1.0 and bb_down.top < 1.0


class TestRoutingTestCells:
    """Visual-test cell builders: tile / array / meta cell + GDS writer."""

    SMALL = (0.0, 90.0, 180.0)
    FULL = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)

    @staticmethod
    def _has_layer(component, layer):
        return gf.get_layer(layer) in component.get_polygons()

    @staticmethod
    def _layer_polys(component, layer):
        return component.get_polygons().get(gf.get_layer(layer), [])

    def test_routing_test_tile(self, subtests):
        with subtests.test("valid route: geometry, ports, no failure/crossing box"):
            t = routing_test_tile(strategy="circular", angle1=0, angle2=90, separation=300)
            assert_valid_component(t)
            assert_has_ports(t, "o1", "o2")
            for flag in (EXPECTED_FAIL_LAYER, UNEXPECTED_FAIL_LAYER, CROSSING_LAYER):
                assert not self._has_layer(t, flag)

        with subtests.test("exposes ports at the swept positions/orientation"):
            t = routing_test_tile(strategy="circular", angle1=0, angle2=90, separation=300)
            np.testing.assert_allclose(t.ports["o1"].center, (-150, 0), atol=1e-6)
            np.testing.assert_allclose(t.ports["o2"].center, (150, 0), atol=1e-6)
            assert t.ports["o2"].orientation % 360 == 90

        with subtests.test("both port arrows are drawn"):
            t = routing_test_tile(strategy="spline", angle1=0, angle2=180, separation=600)
            assert self._has_layer(t, PORT1_LAYER) and self._has_layer(t, PORT2_LAYER)

        with subtests.test("expected failure draws an outline box and warns, not a crash"):
            # circular's single documented unroutable pair: back-to-back
            # collinear ports.
            with pytest.warns(UserWarning, match="expected failure"):
                t = routing_test_tile(strategy="circular", angle1=180, angle2=0, separation=300)
            assert_valid_component(t)
            assert count_outline_boxes(t, EXPECTED_FAIL_LAYER) == 1
            assert not self._has_layer(t, UNEXPECTED_FAIL_LAYER)

        with subtests.test("intersection tiles fall back to ata instead of failing"):
            # Same-orientation ports: the single fillet cannot route them, but
            # the ata fallback draws the loop -- no failure box, real geometry.
            t = routing_test_tile(strategy="intersection", angle1=0, angle2=0, separation=300)
            assert_valid_component(t)
            assert not self._has_layer(t, EXPECTED_FAIL_LAYER)
            assert not self._has_layer(t, UNEXPECTED_FAIL_LAYER)

        with subtests.test("self-crossing waveguide is boxed on CROSSING_LAYER and warned"):
            # ata dodges the (45, 135, sep 60) figure-eight via its
            # crossing-aware aaa fallback, so use a pair whose aaa route
            # legitimately keeps its documented self-crossing fallback (every
            # verified CCC candidate crosses at this tight radius); it gets
            # flagged, not hidden.
            with pytest.warns(UserWarning, match="crosses itself"):
                t = routing_test_tile(
                    strategy="aaa", angle1=150, angle2=75, separation=70, routing_radius=50.0
                )
            assert count_outline_boxes(t, CROSSING_LAYER) == 1
            assert not self._has_layer(t, EXPECTED_FAIL_LAYER)
            assert not self._has_layer(t, UNEXPECTED_FAIL_LAYER)

        with subtests.test("every strategy builds a turning tile"):
            for strategy in ROUTING_STRATEGIES:
                assert_valid_component(
                    routing_test_tile(strategy=strategy, angle1=0, angle2=90, separation=600)
                )

    def test_unexpected_failure_boxed_and_logged(self, monkeypatch, caplog):
        # A failure outside the strategy's EXPECTED_FAILURES set must be boxed
        # on UNEXPECTED_FAIL_LAYER and logged at error level (ata expects no
        # failures at all, so any exception is unexpected).
        import tests.core.test_routing as tr

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(tr, "connect", boom)
        with caplog.at_level(logging.ERROR):
            t = routing_test_tile(strategy="ata", angle1=7.0, angle2=193.0, separation=222.0)
        assert count_outline_boxes(t, UNEXPECTED_FAIL_LAYER) == 1
        assert not self._has_layer(t, EXPECTED_FAIL_LAYER)
        assert any(
            "UNEXPECTED failure" in r.message and "boom" in r.message for r in caplog.records
        )

    @pytest.mark.slow
    def test_routing_test_array(self, subtests):
        with subtests.test("geometry and bbox span the full nx*ny grid"):
            arr = routing_test_array(strategy="circular", angles1=self.SMALL, angles2=self.SMALL)
            assert_valid_component(arr)
            bb = arr.dbbox()
            assert (bb.right - bb.left) > (len(self.SMALL) - 1) * 600
            assert (bb.top - bb.bottom) > (len(self.SMALL) - 1) * 600

        with subtests.test("one tile (one port marker) per angle combination"):
            arr = routing_test_array(strategy="ata", angles1=self.SMALL, angles2=self.SMALL)
            # PORT2_LAYER is unique to the tiles; PORT1 shares layer 1 with labels.
            assert len(self._layer_polys(arr, PORT2_LAYER)) == len(self.SMALL) ** 2

        with subtests.test("headers/titles drawn on the label layer"):
            arr = routing_test_array(strategy="ata", angles1=self.SMALL, angles2=self.SMALL)
            assert self._has_layer(arr, Layers.label)

        with subtests.test("expected failures: only circular's back-to-back pair on the grid"):
            # ata solves everything and intersection falls back to ata, so
            # both fully route the grid; circular has exactly one unsolvable
            # pair: back-to-back collinear ports (a1=180, a2=0).
            arr = routing_test_array(strategy="ata", angles1=self.FULL, angles2=self.FULL)
            assert count_outline_boxes(arr, EXPECTED_FAIL_LAYER) == 0
            arr = routing_test_array(strategy="intersection", angles1=self.FULL, angles2=self.FULL)
            assert count_outline_boxes(arr, EXPECTED_FAIL_LAYER) == 0
            arr = routing_test_array(strategy="circular", angles1=self.FULL, angles2=self.FULL)
            assert count_outline_boxes(arr, EXPECTED_FAIL_LAYER) == 1

        with subtests.test("no strategy fails unexpectedly on the standard grid"):
            for strategy in ROUTING_STRATEGIES:
                arr = routing_test_array(strategy=strategy, angles1=self.FULL, angles2=self.FULL)
                assert count_outline_boxes(arr, UNEXPECTED_FAIL_LAYER) == 0, strategy

        with subtests.test("all strategies build an array"):
            for strategy in ROUTING_STRATEGIES:
                assert_valid_component(
                    routing_test_array(strategy=strategy, angles1=self.SMALL, angles2=self.SMALL)
                )

    def test_spline_failures_are_only_hairpin_topologies(self):
        # Only the scale-invariant hairpin topologies fail, so the count does not grow as ports close.
        def n_err(sep):
            arr = routing_test_array(
                strategy="spline", angles1=self.FULL, angles2=self.FULL, separation=sep
            )
            return count_outline_boxes(arr, EXPECTED_FAIL_LAYER)

        n200, n600 = n_err(200), n_err(600)
        assert 0 < n600 <= n200 <= 6

    def test_routing_test_cell(self, subtests):
        with subtests.test("meta cell has geometry"):
            assert_valid_component(routing_test_cell(angles1=self.SMALL, angles2=self.SMALL))

        with subtests.test("arrays laid out side by side (wider than tall)"):
            bb = routing_test_cell(angles1=self.SMALL, angles2=self.SMALL).dbbox()
            assert (bb.right - bb.left) > (bb.top - bb.bottom)

        with subtests.test("subset of strategies builds"):
            cell = routing_test_cell(
                strategies=("intersection", "circular"), angles1=self.SMALL, angles2=self.SMALL
            )
            assert_valid_component(cell)

    def test_write_routing_test_gds(self, tmp_path, subtests):
        out = tmp_path / "routing_test.gds"
        cell = write_routing_test_gds(str(out), angles1=self.SMALL, angles2=self.SMALL)

        with subtests.test("returns the built component"):
            assert_valid_component(cell)

        with subtests.test("writes a non-empty gds file"):
            assert out.exists() and out.stat().st_size > 0

        with subtests.test("gds round-trips back to a component"):
            assert isinstance(gf.import_gds(str(out)), gf.Component)

    MANHATTAN_OFFS = (-300.0, 0.0, 300.0)

    def test_manhattan_test_array(self, subtests):
        with subtests.test("position-sweep grid builds with markers and headers"):
            arr = manhattan_test_array(
                angle1=0,
                angle2=180,
                offsets_x=self.MANHATTAN_OFFS,
                offsets_y=self.MANHATTAN_OFFS,
                pitch=800.0,
            )
            assert_valid_component(arr)
            assert self._has_layer(arr, Layers.label)
            # one tile (one port-2 marker) per offset combination
            assert len(self._layer_polys(arr, PORT2_LAYER)) == len(self.MANHATTAN_OFFS) ** 2

        with subtests.test("only the coincident (0, 0) tile fails, expectedly"):
            for a2 in CARDINAL_ANGLES:
                arr = manhattan_test_array(
                    angle1=0,
                    angle2=a2,
                    offsets_x=self.MANHATTAN_OFFS,
                    offsets_y=self.MANHATTAN_OFFS,
                    pitch=800.0,
                )
                assert count_outline_boxes(arr, EXPECTED_FAIL_LAYER) == 1, a2
                assert count_outline_boxes(arr, UNEXPECTED_FAIL_LAYER) == 0, a2
                assert count_outline_boxes(arr, CROSSING_LAYER) == 0, a2

    def test_manhattan_test_cell_and_gds(self, tmp_path, subtests):
        with subtests.test("meta cell lays orientation-pair arrays side by side"):
            cell = manhattan_test_cell(
                angles2=(0.0, 180.0),
                offsets_x=self.MANHATTAN_OFFS,
                offsets_y=self.MANHATTAN_OFFS,
                pitch=800.0,
            )
            assert_valid_component(cell)
            bb = cell.dbbox()
            assert (bb.right - bb.left) > (bb.top - bb.bottom)

        with subtests.test("writes a non-empty gds file"):
            out = tmp_path / "manhattan_test.gds"
            cell = write_manhattan_test_gds(
                str(out),
                angles2=(0.0, 180.0),
                offsets_x=self.MANHATTAN_OFFS,
                offsets_y=self.MANHATTAN_OFFS,
                pitch=800.0,
            )
            assert_valid_component(cell)
            assert out.exists() and out.stat().st_size > 0


class TestConnect:
    """Unified connect() dispatcher and the three-width (port/bend/routing) pipeline."""

    @staticmethod
    def _covers(bb, pt, tol=2.0):
        return bb.left - tol <= pt[0] <= bb.right + tol and bb.bottom - tol <= pt[1] <= bb.top + tol

    @staticmethod
    def _bodies(component):
        layout = component.kcl.layout
        return {
            layout.cell(i).name
            for i in component.called_cells()
            if layout.cell(i).name.startswith("route")
        }

    def test_routes_share_one_body(self, subtests):
        def fan(method, n, angle=0.0, dx=400.0, dy=400.0, a2=270.0):
            c = gf.Component()
            for i in range(n):
                x = i * 2000.0
                connect(
                    make_port(center=(x, 0.0), orientation=angle, width=1.0),
                    make_port(center=(x + dx, dy), orientation=a2 + angle, width=1.0),
                    method=method,
                    radius=60.0,
                    add_to_component=c,
                )
            return c

        for method in ("ata", "aaa", "circular", "manhattan"):
            with subtests.test(method):
                # aaa has no three-arc solution for the wide pair; use a tight one.
                c = fan(method, 8, dx=70.0, dy=0.0, a2=75.0) if method == "aaa" else fan(method, 8)
                assert len(self._bodies(c)) == 1, method

        with subtests.test("off-grid start orientation"):
            assert len(self._bodies(fan("ata", 8, angle=37.0))) == 1

        with subtests.test("the intersection fallback shares like the ata it falls back to"):
            # Parallel same-facing ports have no forward ray crossing.
            with pytest.warns(UserWarning, match="falling back to connect_ata"):
                c = fan("intersection", 8, a2=0.0)
            assert len(self._bodies(c)) == 1

        with subtests.test("solver last-bit noise shares a body, a real offset splits it"):

            def pair(delta):
                c = gf.Component()
                for j, d in enumerate((0.0, delta)):
                    connect(
                        make_port(center=(0.0, j * 3000.0), orientation=0, width=1.0),
                        make_port(
                            center=(400.0 + d, j * 3000.0 + 400.0), orientation=270, width=1.0
                        ),
                        method="ata",
                        radius=60.0,
                        add_to_component=c,
                    )
                return len(self._bodies(c))

            assert pair(1e-12) == 1
            assert pair(1e-3) == 2

    def test_dispatch(self, subtests):
        # Port 2 faces south (270) so the pair is routable by every method,
        # including connect_intersection's single fillet bend (forward ray intersection).
        p1 = make_port(center=(-300, 0), orientation=0, width=0.5)
        p2 = make_port(center=(300, 300), orientation=270, width=0.5)

        with subtests.test("each method builds geometry with o1/o2 ports"):
            # radius=50: small enough for the spline's head-on arrival to fit.
            for method in ("intersection", "ata", "circular", "spline", "manhattan", "linear"):
                c = connect(p1, p2, method=method, radius=50)
                assert_valid_component(c)
                assert_has_ports(c, "o1", "o2")

        with subtests.test("smooth routers anchor at port1"):
            for method in ("ata", "circular", "spline"):
                assert self._covers(connect(p1, p2, method=method, radius=50).dbbox(), (-300, 0)), (
                    method
                )

        with subtests.test("unknown method raises ValueError"):
            with pytest.raises(ValueError, match="unknown method"):
                connect(p1, p2, method="nope")

        with subtests.test("nonpositive bend_width rejected"):
            with pytest.raises(ValueError, match="bend_width"):
                connect(p1, p2, method="ata", bend_width=0.0, radius=100)

        with subtests.test("cross_section honored (no warn, draws cladding) for every method"):

            def layers(c):
                return set(c.get_polygons().keys())

            def wg_bbox(c):
                # Core-WG-layer (port layer) bounds; a flipped/backwards segment
                # shifts these by hundreds of um.
                pts = [
                    pt
                    for polys in c.get_polygons().get(gf.get_layer(LAYER), [])
                    for pt in polys.each_point_hull()
                ]
                return (
                    min(p.x for p in pts),
                    min(p.y for p in pts),
                    max(p.x for p in pts),
                    max(p.y for p in pts),
                )

            for method in ("intersection", "spline", "linear", "ata", "circular", "manhattan"):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    rib = connect(p1, p2, method=method, radius=50, cross_section="rib")
                plain = connect(p1, p2, method=method, radius=50)
                assert not any("only supported" in str(x.message) for x in w), method
                assert_valid_component(rib)
                # 'rib' adds a slab layer the bare port-layer route does not draw.
                assert layers(rib) - layers(plain), method
                # cross-section must not move/flip any segment: the core WG
                # footprint tracks the plain route (nm units; 5 um tolerance).
                assert np.allclose(wg_bbox(rib), wg_bbox(plain), atol=5000), method

        host = gf.Component()
        with subtests.test("a port's cross-section binding does not restyle the route"):

            def areas(c):
                return {k: round(sum(p.area() for p in v)) for k, v in c.get_polygons().items()}

            for method in ("intersection", "ata", "manhattan"):
                for w1 in (0.5, 1.0):
                    q1 = make_port(center=(-300, 0), orientation=0, width=w1)
                    bound = connect(
                        q1.bind(host, cross_section="rib"), p2, method=method, radius=50
                    )
                    plain = connect(q1, p2, method=method, radius=50)
                    assert areas(bound) == areas(plain), (method, w1)

        with subtests.test("a port's bend binding sets the radius of connect_intersection"):
            bound = connect_intersection(gf.Component(), p1.bind(host, bend=50), p2)
            assert bound == pytest.approx(
                connect_intersection(gf.Component(), p1, p2, radius=50), abs=1e-3
            )
            assert bound != pytest.approx(connect_intersection(gf.Component(), p1, p2), abs=1e-3)

        with subtests.test("a port's component binding receives nothing from connect"):
            connect(p1.bind(host), p2, method="ata", radius=50, bend_width=0.3)
            assert poly_count(host) == 0

        with subtests.test("deprecated method alias 'route0' still dispatches"):
            c = connect(p1, p2, method="route0", radius=50)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2")

    def test_port_taper_to_bend_width(self, subtests):
        wide1 = make_port(center=(-300, 0), orientation=0, width=2.0)
        wide2 = make_port(center=(300, 300), orientation=90, width=2.0)

        with subtests.test("entry tapers follow cross_section (not bare port-layer quads)"):
            xs = gf.cross_section.cross_section(width=2.0, layer=(2, 0))
            c = connect(
                wide1,
                wide2,
                method="circular",
                radius=100,
                bend_width=0.8,
                taper_length=80,
                cross_section=xs,
            )
            polys = c.get_polygons()
            assert len(polys.get(gf.get_layer((2, 0)), [])) > 0
            assert len(polys.get(LAYER, [])) == 0

        with subtests.test("tapering ports to the bend width narrows the body"):
            plain = connect(wide1, wide2, method="circular", radius=100)
            tapered = connect(
                wide1, wide2, method="circular", radius=100, bend_width=0.8, taper_length=80
            )
            assert poly_count(tapered) > 0

            def area(comp):
                return sum(p.area() for polys in comp.get_polygons().values() for p in polys)

            # The 0.8 um body is much narrower than the plain 2.0 um route,
            # so the taper-to-bend-width pipeline visibly took effect.
            # (connect() flattens+merges its output, so polygon *counts* do
            # not distinguish the two.)
            assert area(tapered) < 0.7 * area(plain)

        with subtests.test("no-op when ports already at the bend width"):
            same = connect(
                make_port(center=(-300, 0), orientation=0, width=0.8),
                make_port(center=(300, 300), orientation=90, width=0.8),
                method="circular",
                radius=100,
                bend_width=0.8,
            )
            assert_valid_component(same)

    def test_routing_width_widens_straight(self, subtests):
        # On a long collinear span, routing_width widens the straight. connect_intersection and
        # ata both have a straight to widen.
        p1 = make_port(center=(-400, 0), orientation=0, width=2.0)
        p2 = make_port(center=(400, 0), orientation=180, width=2.0)
        for method in ("intersection", "ata"):
            with subtests.test(method=method):
                narrow = connect(p1, p2, method=method, bend_width=0.8, taper_length=80, radius=100)
                wide = connect(
                    p1,
                    p2,
                    method=method,
                    bend_width=0.8,
                    routing_width=3.0,
                    taper_length=80,
                    radius=100,
                )
                hw = wide.dbbox().top - wide.dbbox().bottom
                hn = narrow.dbbox().top - narrow.dbbox().bottom
                assert hw == pytest.approx(3.0, abs=0.2)
                assert hw > hn

    def test_width_policy_profile(self, subtests):
        # Measure the drawn ribbon at slices along axis-aligned routes: the
        # width must match every stage of the port/bend/routing policy, and
        # the tapers must be taper_length long.  Plateau positions and taper
        # midpoints pin the taper length -- a full-span blend, a missing
        # plateau, or a mislabeled taper end moves them decisively.
        with subtests.test("three-width collinear profile (ports 2.0, bends 0.8, straight 3.0)"):
            c = connect(
                make_port(center=(-400, 0), orientation=0, width=2.0),
                make_port(name="o2", center=(400, 0), orientation=180, width=2.0),
                method="intersection",
                radius=100,
                bend_width=0.8,
                routing_width=3.0,
                taper_length=80.0,
            )
            for x, w in [
                (-399.9, 2.0),
                (-360, 1.4),
                (-320.0, 0.8),
                (-280, 1.9),
                (-239, 3.0),
                (0, 3.0),
                (239, 3.0),
                (280, 1.9),
                (320.0, 0.8),
                (360, 1.4),
                (399.9, 2.0),
            ]:
                assert _width_at(c, LAYER, x=x) == pytest.approx(w, abs=0.05), x

        with subtests.test("unequal ports: straight taper down to the smaller width"):
            c = connect(
                make_port(center=(-400, 0), orientation=0, width=1.0),
                make_port(name="o2", center=(400, 0), orientation=180, width=3.0),
                method="ata",
                radius=100,
                taper_length=100.0,
            )
            for x, w in [(-399.9, 1.0), (0, 1.0), (299, 1.0), (350, 2.0), (399.9, 3.0)]:
                assert _width_at(c, LAYER, x=x) == pytest.approx(w, abs=0.05), x

        with subtests.test(
            "direct collinear unequal widths honor taper_length (no full-span blend)"
        ):
            c = gf.Component()
            connect_intersection(
                c,
                make_port(center=(-200, 0), orientation=0, width=0.5),
                make_port(name="o2", center=(200, 0), orientation=180, width=2.0),
                taper_length=100,
            )
            for x, w in [(-199.9, 0.5), (-150, 1.25), (-99, 2.0), (0, 2.0), (199.9, 2.0)]:
                assert _width_at(c, LAYER, x=x) == pytest.approx(w, abs=0.05), x

        with subtests.test("corner taper at the thin port: body runs wide (both orders)"):
            # Room on both legs: the taper sits at whichever port is thinner
            # and the rest of the route runs at the wider width.
            for w1, w2 in ((2.0, 0.5), (0.5, 2.0)):
                c = gf.Component()
                connect_intersection(
                    c,
                    make_port(center=(0, 0), orientation=0, width=w1),
                    make_port(name="o2", center=(400, 300), orientation=270, width=w2),
                    taper_length=100,
                    bend=100.0,
                )
                assert _width_at(c, LAYER, x=200) == pytest.approx(2.0, abs=0.05), (w1, w2)
                taper_mid = (50, None) if w1 < w2 else (None, 250)
                x, y = taper_mid
                kw = {"x": x} if x is not None else {"y": y}
                assert _width_at(c, LAYER, **kw) == pytest.approx(1.25, abs=0.05), (w1, w2)

        with subtests.test("taper_length=None tapers along the whole path"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c = connect(
                    make_port(center=(-400, 0), orientation=0, width=1.0),
                    make_port(name="o2", center=(400, 0), orientation=180, width=3.0),
                    method="ata",
                    radius=100,
                    taper_length=None,
                )
            for x, w in [(-399.9, 1.0), (0, 2.0), (399.9, 3.0)]:
                assert _width_at(c, LAYER, x=x) == pytest.approx(w, abs=0.05), x

        with subtests.test("bend width carried through a corner (area identity)"):
            # The ata body runs diagonally, so slices can't measure it; the
            # merged area must equal two port tapers plus a uniformly
            # 0.8-wide body over the remaining centerline length.
            c = connect(
                make_port(center=(-300, 0), orientation=0, width=2.0),
                make_port(name="o2", center=(300, 300), orientation=270, width=2.0),
                method="ata",
                radius=100,
                bend_width=0.8,
                taper_length=80.0,
            )
            dbu = c.kcl.dbu
            area = sum(p.area() for p in c.get_polygons().get(gf.get_layer(LAYER), [])) * dbu * dbu
            expected = 2 * 80 * (2.0 + 0.8) / 2 + (float(c.info["length"]) - 160) * 0.8
            assert area == pytest.approx(expected, rel=0.02)

    def test_taper_lengths(self, subtests):
        # The straight-taper features draw each width transition exactly
        # *taper_length* long.  test_width_policy_profile pins plateau
        # positions and taper midpoints (the width *profile*); this measures
        # the taper *length* on the polygons (via the 10%->90% crossings), so
        # a taper drawn at a wrong length with a right-placed midpoint fails.
        T_TOL = 3.0  # um: the 10/90-crossing rescale + 0.5 um slice step

        with subtests.test("three-width collinear: port + routing tapers are taper_length"):
            # ports 2.0 -> taper(80) -> bend 0.8 -> taper(80) -> routing 3.0,
            # mirrored back down.  Checked for both straight-body strategies.
            for method in ("intersection", "ata"):
                c = connect(
                    make_port(center=(-400, 0), orientation=0, width=2.0),
                    make_port(name="o2", center=(400, 0), orientation=180, width=2.0),
                    method=method,
                    radius=100,
                    bend_width=0.8,
                    routing_width=3.0,
                    taper_length=80.0,
                )
                for x, w in [(-399.9, 2.0), (-320, 0.8), (0, 3.0), (320, 0.8), (399.9, 2.0)]:
                    assert _width_at(c, LAYER, x=x) == pytest.approx(w, abs=0.05), (method, x)
                assert _taper_span(c, LAYER, -401, -318, 2.0, 0.8) == pytest.approx(
                    80, abs=T_TOL
                ), method
                assert _taper_span(c, LAYER, -322, -238, 0.8, 3.0) == pytest.approx(
                    80, abs=T_TOL
                ), method
                assert _taper_span(c, LAYER, 238, 322, 3.0, 0.8) == pytest.approx(80, abs=T_TOL), (
                    method
                )
                assert _taper_span(c, LAYER, 318, 401, 0.8, 2.0) == pytest.approx(80, abs=T_TOL), (
                    method
                )

        with subtests.test("unequal ports: the common-width taper is taper_length"):
            c = connect(
                make_port(center=(-400, 0), orientation=0, width=1.0),
                make_port(name="o2", center=(400, 0), orientation=180, width=3.0),
                method="ata",
                radius=100,
                taper_length=100.0,
            )
            assert _taper_span(c, LAYER, 295, 401, 1.0, 3.0) == pytest.approx(100, abs=T_TOL)

        with subtests.test(
            "direct collinear unequal widths: one taper_length taper at the thin port"
        ):
            c = gf.Component()
            connect_intersection(
                c,
                make_port(center=(-200, 0), orientation=0, width=0.5),
                make_port(name="o2", center=(200, 0), orientation=180, width=2.0),
                taper_length=100,
            )
            assert _taper_span(c, LAYER, -201, -95, 0.5, 2.0) == pytest.approx(100, abs=T_TOL)

        with subtests.test(
            "intersection corner routing_width: both legs widen, tapers taper_length"
        ):
            # L-shaped route (port1 east, port2 south): routing_width widens
            # each straight leg to 3.0 and tapers back to the 0.8 bend width
            # before the fillet, up-taper on leg1 and down-taper into port2.
            c = connect(
                make_port(center=(-400, 0), orientation=0, width=0.8),
                make_port(name="o2", center=(400, 300), orientation=270, width=0.8),
                method="intersection",
                radius=100,
                routing_width=3.0,
                taper_length=80.0,
            )
            assert _width_at(c, LAYER, x=0) == pytest.approx(3.0, abs=0.05)  # leg1 widened
            assert _width_at(c, LAYER, x=305) == pytest.approx(
                0.8, abs=0.05
            )  # back down before the bend
            assert _width_at(c, LAYER, y=200) == pytest.approx(3.0, abs=0.05)  # leg2 widened
            assert _taper_span(c, LAYER, -401, -318, 0.8, 3.0) == pytest.approx(80, abs=T_TOL)
            assert _taper_span(c, LAYER, 218, 301, 3.0, 0.8, axis="y") == pytest.approx(
                80, abs=T_TOL
            )

        with subtests.test("intersection corner: taper at the thin port is taper_length"):
            c = gf.Component()
            connect_intersection(
                c,
                make_port(center=(0, 0), orientation=0, width=2.0),
                make_port(name="o2", center=(400, 300), orientation=270, width=0.5),
                taper_length=100,
                bend=100.0,
            )
            assert _taper_span(c, LAYER, 195, 301, 2.0, 0.5, axis="y") == pytest.approx(
                100, abs=T_TOL
            )

    def test_routing_width_warns_for_circular_and_spline(self, subtests):
        # circular (abutting arcs) and spline have no straight to widen.
        for method in ("circular", "spline"):
            with subtests.test(method=method):
                with pytest.warns(UserWarning, match="no straight"):
                    connect(
                        make_port(center=(-300, 0), orientation=0, width=0.8),
                        make_port(center=(300, 0), orientation=180, width=0.8),
                        method=method,
                        routing_width=3.0,
                        radius=100,
                    )

    def test_unequal_widths_taper_along_path(self, subtests):
        # Differing port widths: the arc/spline routers warn and taper the width
        # along the path so the route arrives at port2's width (here 1.0 -> 3.0).
        cases = {
            "ata": lambda: connect_ata(
                make_port(center=(-200, 0), orientation=0, width=1.0),
                make_port(center=(200, 200), orientation=90, width=3.0),
                radius=80,
            ),
            "circular": lambda: connect_circular(
                make_port(center=(-200, 0), orientation=0, width=1.0),
                make_port(center=(200, 200), orientation=90, width=3.0),
            ),
            "spline": lambda: connect_spline(
                make_port(center=(-300, 0), orientation=0, width=1.0),
                make_port(center=(300, 0), orientation=180, width=3.0),
            ),
        }
        for method, fn in cases.items():
            with subtests.test(method=method):
                with pytest.warns(UserWarning, match="taper"):
                    c = fn()
                assert_valid_component(c)
                assert c.ports["o2"].width == pytest.approx(3.0)
        with subtests.test("spline collinear tapers to the mean at mid-path"):
            # The along-path taper is linear in width, so the collinear
            # midpoint sits at the mean of the two port widths (1.0, 3.0).
            with pytest.warns(UserWarning, match="taper"):
                c = connect_spline(
                    make_port(center=(-400, 0), orientation=0, width=1.0),
                    make_port(name="o2", center=(400, 0), orientation=180, width=3.0),
                )
            assert _width_at(c, LAYER, x=0) == pytest.approx(2.0, abs=0.05)

    def test_unequal_widths_straight_taper_default(self, subtests):
        # connect() defaults to a straight taper down to the smaller width before
        # bending (taper_length set) -- no along-curve warning; taper_length=None
        # opts into the along-curve taper (warns).
        p1 = make_port(center=(-400, 0), orientation=0, width=1.0)
        p2 = make_port(center=(400, 400), orientation=90, width=4.0)
        # radius=40: fits the spline's head-on arrival for this geometry too.
        for method in ("ata", "circular", "spline"):
            with subtests.test(method=method):
                with warnings.catch_warnings(record=True) as rec:
                    warnings.simplefilter("always")
                    straight = connect(p1, p2, method=method, radius=40)
                assert_valid_component(straight)
                assert not any("taper" in str(w.message) for w in rec)

                with pytest.warns(UserWarning, match="taper"):
                    curve = connect(p1, p2, method=method, taper_length=None, radius=40)
                assert_valid_component(curve)

    def test_taper_length_none_guard(self, subtests):
        # taper_length=None (along-curve) is incompatible with the straight-taper
        # features bend_width and routing_width.
        p1 = make_port(center=(-300, 0), orientation=0, width=2.0)
        p2 = make_port(center=(300, 0), orientation=180, width=2.0)
        for kw in (dict(bend_width=0.8), dict(routing_width=3.0)):
            with subtests.test(**kw):
                with pytest.raises(ValueError, match="taper_length=None"):
                    connect(p1, p2, method="ata", taper_length=None, radius=100, **kw)
            with subtests.test("the path return refuses it too", **kw):
                with pytest.raises(ValueError, match="taper_length=None"):
                    connect(
                        p1,
                        p2,
                        method="ata",
                        taper_length=None,
                        radius=100,
                        add_to_component=False,
                        **kw,
                    )

    def test_pathlength_accumulated(self, subtests):
        # Circular bends give closed-form lengths; a 1 um wide route's drawn area is its length.
        R, a, b, s, theta = 60.0, 150.0, 220.0, 180.0, np.deg2rad(45)
        start = make_port(center=(0, 0), orientation=0, width=1.0)
        corner = make_port(center=(a + R, R + b), orientation=270, width=1.0)
        s_bend = make_port(
            center=(
                2 * R * np.sin(theta) + s * np.cos(theta),
                2 * R * (1 - np.cos(theta)) + s * np.sin(theta),
            ),
            orientation=180,
            width=1.0,
        )
        arcs = make_port(
            center=(2 * R * np.sin(theta), 2 * R * (1 - np.cos(theta))), orientation=180, width=1.0
        )
        cases = {
            "an intersection L corner is a + b + pi R/2": (
                corner,
                a + b + np.pi * R / 2,
                dict(method="intersection", radius=R),
            ),
            "a manhattan L corner is a + b + pi R/2": (
                corner,
                a + b + np.pi * R / 2,
                dict(method="manhattan", radius=R),
            ),
            "an ata S-bend is 2 R theta + s": (
                s_bend,
                2 * R * theta + s,
                dict(method="ata", radius=R),
            ),
            "a circular S-bend is 2 R theta": (arcs, 2 * R * theta, dict(method="circular")),
        }
        for label, (end, length, kw) in cases.items():
            with subtests.test(label):
                c = connect(start, end, bend=routing.bend_circular, **kw)
                path = connect(start, end, bend=routing.bend_circular, add_to_component=False, **kw)
                assert c.info["length"] == pytest.approx(length, abs=5e-3)
                assert path.length() == pytest.approx(length, abs=5e-3)
                assert drawn_length(c, LAYER, 1.0) == pytest.approx(length, abs=0.05)

        with subtests.test("every router draws a facing pair as a straight of the span"):
            facing = make_port(center=(437.5, 0), orientation=180, width=1.0)
            for method in (
                "intersection",
                "ata",
                "aaa",
                "circular",
                "spline",
                "manhattan",
                "linear",
            ):
                c = connect(start, facing, method=method)
                assert c.info["length"] == pytest.approx(437.5, abs=5e-3), method
                assert drawn_length(c, LAYER, 1.0) == pytest.approx(437.5, abs=0.05), method

        with subtests.test("router o2 ports carry the accumulated pathlength"):
            # A chained port with 50 um already accumulated: every router's
            # o2 must continue the chain with the route length on top,
            # matching the extend/bend_towards/route_to convention.
            start = extend(make_port(center=(-400, 0), orientation=0, width=0.5), 50)
            assert start.pathlength == pytest.approx(50)
            p2 = make_port(name="o2", center=(300, 0), orientation=180, width=0.5)
            builders = {
                "connect_ata": lambda: connect_ata(start, p2, radius=50),
                "connect_aaa": lambda: connect_aaa(start, p2, radius=50),
                "connect_circular": lambda: connect_circular(start, p2),
                "connect_spline": lambda: connect_spline(start, p2, radius=50),
                "connect": lambda: connect(start, p2, method="intersection", radius=50),
            }
            for name, build in builders.items():
                c = build()
                assert c.ports["o2"].pathlength == pytest.approx(50 + c.info["length"]), name

        with subtests.test("o2 pathlength survives the non-straight paths too"):
            # A corner through _place_arcs' uniform branch and the tapering
            # branch (unequal widths).
            p1 = make_port(center=(0, 0), orientation=0, width=0.5)
            c = connect_ata(
                p1, make_port(name="o2", center=(200, 200), orientation=90, width=0.5), radius=50
            )
            assert c.ports["o2"].pathlength == pytest.approx(c.info["length"])
            with pytest.warns(UserWarning, match="taper"):
                c = connect_ata(
                    p1,
                    make_port(name="o2", center=(200, 200), orientation=90, width=2.0),
                    radius=50,
                )
            assert c.ports["o2"].pathlength == pytest.approx(c.info["length"])

    def test_bend_radius_defaults_to_the_factory(self, subtests):
        p1 = make_port(center=(0, 0), orientation=0, width=0.5)
        p2 = make_port(center=(300, 300), orientation=270, width=0.5)
        baked = partial(gf.components.bend_euler_all_angle, radius=50)
        # aaa has no three-arc solution for the corner pair; a U-turn has one at both radii.
        u_turn = make_port(center=(0, 150), orientation=0, width=0.5)
        for method, end in (("ata", p2), ("intersection", p2), ("manhattan", p2), ("aaa", u_turn)):
            with subtests.test(f"{method} draws at the factory's radius"):
                assert connect(p1, end, method=method, bend=baked).info["length"] == pytest.approx(
                    connect(p1, end, method=method, radius=50).info["length"], abs=1e-3
                )
        with subtests.test("the path return uses it too"):
            assert connect(p1, p2, method="ata", bend=baked, add_to_component=False).length() == (
                pytest.approx(connect(p1, p2, method="ata", radius=50).info["length"], abs=1e-2)
            )
        with subtests.test("an explicit radius still wins"):
            assert connect(p1, p2, method="ata", bend=baked, radius=80).info["length"] == (
                pytest.approx(connect(p1, p2, method="ata", radius=80).info["length"], abs=1e-3)
            )
        with subtests.test("spline ignores the factory, radius included"):
            with pytest.warns(UserWarning, match="bend is ignored"):
                spline = connect(p1, p2, method="spline", bend=baked)
            assert spline.info["length"] == pytest.approx(
                connect(p1, p2, method="spline").info["length"], abs=1e-3
            )
        with subtests.test("with no radius anywhere, every route bends at the one default, 200"):
            # An unforced quarter turn from the origin ends at (R, R).
            radius = bend_towards(p1, orientation=90).center[0]
            assert radius == pytest.approx(200)
            for method in ("intersection", "ata", "manhattan"):
                assert connect(p1, p2, method=method).info["length"] == pytest.approx(
                    connect(p1, p2, method=method, radius=radius).info["length"], abs=1e-3
                )
            assert connect_intersection(gf.Component(), p1, p2) == pytest.approx(
                connect(p1, p2).info["length"], abs=1e-3
            )

    def test_path_return(self, subtests):
        """``add_to_component=False`` budgets lengths, so it must describe the route ``connect``
        would draw, entry tapers included."""

        def pair(width1, width2, end=(150.0, 150.0), orientation=270):
            return (
                make_port(center=(0, 0), orientation=0, width=width1),
                make_port(name="o2", center=end, orientation=orientation, width=width2),
            )

        methods = ("intersection", "ata", "manhattan", "circular", "spline")
        cases = {
            "equal widths": (pair(2.0, 2.0), {}, methods + ("linear",)),
            "unequal widths": (pair(2.0, 0.5), {}, methods),
            "a bend width": (
                pair(2.0, 2.0, (600.0, 500.0), 180),
                {"bend_width": 1.0},
                ("intersection", "ata", "manhattan"),
            ),
            "an euler bend's own p": (
                pair(2.0, 2.0),
                {"bend": partial(routing.bend_euler, p=0.3)},
                ("intersection", "ata", "manhattan", "circular"),
            ),
        }
        for label, ((port1, port2), kw, names) in cases.items():
            for method in names:
                with subtests.test(f"the path has the drawn length with {label}", method=method):
                    drawn = connect(port1, port2, method=method, radius=100, **kw)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        path = connect(
                            port1, port2, method=method, radius=100, add_to_component=False, **kw
                        )
                    assert isinstance(path, gf.Path)
                    assert path.length() == pytest.approx(drawn.info["length"], abs=5e-3)

        with subtests.test("the path spans the two ports"):
            port1, port2 = pair(2.0, 0.5)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                path = connect(port1, port2, method="ata", radius=100, add_to_component=False)
            points = np.asarray(path.points, float)[[0, -1]]
            assert points == pytest.approx(np.array([port1.center, port2.center]), abs=1e-6)

        p1 = make_port(center=(-300, 0), orientation=0, width=0.5)
        p2 = make_port(center=(300, 300), orientation=270, width=0.5)
        with subtests.test("router-specific options reach the path return"):
            path = connect(
                p1, p2, method="spline", radius=50, add_to_component=False, smoothing=gf.path.smooth
            )
            assert isinstance(path, gf.Path)
            path = connect(p1, p2, method="circular", add_to_component=False, min_radius=1.0)
            assert isinstance(path, gf.Path)

        with subtests.test("width params are ignored (with a warning) for a path return"):
            for kw in ({"cross_section": "rib"}, {"routing_width": 2.0}):
                with pytest.warns(UserWarning, match="ignored for a path return"):
                    path = connect(p1, p2, method="ata", radius=50, add_to_component=False, **kw)
                assert isinstance(path, gf.Path)

        with subtests.test("bend_width shapes the path return, so it is not called ignored"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                path = connect(
                    p1, p2, method="ata", radius=50, add_to_component=False, bend_width=0.4
                )
            drawn = connect(p1, p2, method="ata", radius=50, bend_width=0.4)
            assert path.length() == pytest.approx(drawn.info["length"], rel=1e-3)

    def test_diagonal_joints_do_not_crack(self, subtests):
        def pieces(c):
            return merged_region(c, LAYER).count()

        cases = {
            "ata": lambda: connect_ata(
                make_port(center=(0, 0), orientation=0, width=1.0),
                make_port(center=(800, 700), orientation=180, width=1.0),
                radius=100,
            ),
            "ata with bend_width": lambda: connect(
                make_port(center=(0, 0), orientation=0, width=2.0),
                make_port(center=(800, 700), orientation=180, width=2.0),
                method="ata",
                bend_width=1.0,
            ),
            "ata with bend_width at off-cardinal headings": lambda: connect(
                make_port(center=(0, 0), orientation=30, width=2.0),
                make_port(center=(721.719, 325.877), orientation=45, width=2.0),
                method="ata",
                radius=100,
                bend_width=1.0,
            ),
            "ata with routing_width": lambda: connect(
                make_port(center=(0, 0), orientation=0, width=1.0),
                make_port(center=(1292.2, 1362.6), orientation=270, width=1.0),
                method="ata",
                routing_width=3.0,
            ),
            "ata from off-grid ports": lambda: connect(
                make_port(center=(0.0051, 0.0073), orientation=270, width=1.0),
                make_port(center=(218.5525, 1017.0005), orientation=211.1, width=1.0),
                method="ata",
            ),
            "intersection from off-grid ports": lambda: connect(
                make_port(center=(0.0029, 0.0031), orientation=0, width=1.0),
                make_port(center=(1020.3171, 464.1182), orientation=300, width=1.0),
                method="intersection",
            ),
        }
        for name, build in cases.items():
            with subtests.test(f"{name} merges into one piece"):
                assert pieces(build()) == 1

    def test_cross_section_spec_with_bend_width(self, subtests):
        # A CrossSection (or spec) plus bend_width must not choke on `.copy()`;
        # use a cross-section on the ports' layer to avoid a layer mismatch.
        xs = gf.cross_section.cross_section(width=2.0, layer=gf.get_layer(LAYER))
        with subtests.test("CrossSection object + bend_width"):
            c = connect(
                make_port(center=(-300, 0), orientation=0, width=2.0),
                make_port(center=(300, 0), orientation=180, width=2.0),
                method="ata",
                radius=100,
                cross_section=xs,
                bend_width=0.5,
            )
            assert_valid_component(c)
        with subtests.test("no bend_width passes the spec through"):
            c = connect(
                make_port(center=(-300, 0), orientation=0, width=2.0),
                make_port(center=(300, 200), orientation=90, width=2.0),
                method="circular",
                cross_section=xs,
            )
            assert_valid_component(c)
