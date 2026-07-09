"""Tests for layout.core.routing.

Unit tests for the routing primitives and strategies (one method per public
function plus the pure geometry solvers, detailed cases as subtests), the
higher-level strategy behaviour over angle sweeps, and the visual-test cell
builders (``routing_test_tile`` / ``routing_test_array`` / ``routing_test_cell``
/ ``write_routing_test_gds``) that render every strategy across a 2-D port
orientation sweep for eyeballing in KLayout.
"""

import warnings

import numpy as np
import pytest
import gdsfactory as gf
from functools import partial

from gdsfactory.port import Port

from layout.core.layers import Layers
from layout.core.routing import (
    route0, extend, bend_towards, bend_west, bend_east, bend_north, bend_south,
    bend_by, get_intersection, get_direction, route, connect, connect_circular, connect_ata,
    _perp_ccw, _solve_circular, _solve_ata, _simulate_segments,
)
from test.helpers import poly_count, assert_valid_component, assert_has_ports

LAYER = 1  # generic WG layer index


def make_port(name="o1", center=(0.0, 0.0), width=0.5, orientation=0.0):
    return Port(name=name, center=center, width=width, orientation=orientation, layer=LAYER)


def _unit(deg):
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


def _assert_solution_fidelity(p0, d0, p1, d1, segments, tol=1e-6):
    """Assert *segments* run from (p0, d0) exactly onto p1, arriving against d1.

    All routers share the outward-normal port convention: the path must end at
    *p1* traveling −d1 (head-on into port 2).
    """
    pe, de = _simulate_segments(p0, d0, segments)
    np.testing.assert_allclose(pe, p1, atol=tol)
    np.testing.assert_allclose(de, -np.asarray(d1, float), atol=1e-9)


def _circular_segments(arcs):
    return [("arc", a.angle_deg, a.radius) for a in arcs]


def _ata_segments(result):
    arc1, straight, arc2 = result
    return [("arc", arc1.angle_deg, arc1.radius), ("straight", straight),
            ("arc", arc2.angle_deg, arc2.radius)]


# Visual-test cell builders (helpers, formerly layout/core/routing_demo.py).
# routing_test_array sweeps port 1's orientation across columns (x) and port 2's
# across rows (y); routing_test_cell places one array per strategy side by side;
# write_routing_test_gds writes the meta cell to a .gds.

ROUTING_STRATEGIES = ("route0", "spline", "circular", "ata")
DEFAULT_ANGLES = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)

# Marker layers, kept as tuples (not bare ints) to avoid the gdsfactory
# phantom-layer leak guarded by test_no_phantom_layer_leak.
PORT1_LAYER = (1, 0)
PORT2_LAYER = (2, 0)
ERROR_LAYER = (3, 0)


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
    strategy="route0",
    angle1=0.0,
    angle2=180.0,
    separation=200.0,
    width=0.5,
    width1=None,
    width2=None,
    routing_radius=100.0,
    bend_width=None,
    routing_width=None,
    taper_length=100.0,
    marker_size=20.0,
    layer=Layers.wg,
):
    """One sweep tile: two ports *separation* apart, routed via :func:`connect`.

    Port 1 sits at ``(-separation/2, 0)`` facing *angle1* (width *width1* or
    *width*); port 2 at ``(+separation/2, 0)`` facing *angle2* (width *width2* or
    *width*). *strategy* is the ``connect`` method; *bend_width* / *routing_width*
    / *taper_length* exercise the three-width pipeline (unequal *width1*/*width2*
    show the port/along-path tapering). Ports are drawn as arrow markers (port 1
    on :data:`PORT1_LAYER`, port 2 on :data:`PORT2_LAYER`); a failed/empty route
    draws an :data:`ERROR_LAYER` square so the sweep stays a regular grid. The two
    input ports are exposed as ``o1`` and ``o2``.
    """
    c = gf.Component()
    layer_index = gf.get_layer(layer)
    w1 = width if width1 is None else width1
    w2 = width if width2 is None else width2
    port1 = Port(name="o1", center=(-separation / 2, 0.0), width=w1,
                 orientation=angle1, layer=layer_index)
    port2 = Port(name="o2", center=(separation / 2, 0.0), width=w2,
                 orientation=angle2, layer=layer_index)

    drawn = False
    try:
        routed = connect(port1, port2, method=strategy, radius=routing_radius,
                         bend_width=bend_width, routing_width=routing_width,
                         taper_length=taper_length)
        if poly_count(routed) > 0:
            c.add_ref(routed)
            drawn = True
    except Exception:
        drawn = False

    if not drawn:
        c.add_ref(gf.components.rectangle(
            size=(marker_size, marker_size), centered=True, layer=ERROR_LAYER))

    _draw_port_arrow(c, port1, marker_size, PORT1_LAYER)
    _draw_port_arrow(c, port2, marker_size, PORT2_LAYER)

    c.add_port(name="o1", port=port1)
    c.add_port(name="o2", port=port2)
    return c


@gf.cell
def routing_test_array(
    strategy="route0",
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

    for i, a1 in enumerate(angles1):
        for j, a2 in enumerate(angles2):
            tile = routing_test_tile(
                strategy=strategy, angle1=a1, angle2=a2, separation=separation,
                width=width, width1=width1, width2=width2,
                routing_radius=routing_radius, bend_width=bend_width,
                routing_width=routing_width, taper_length=taper_length,
                marker_size=marker_size, layer=layer)
            c.add_ref(tile).move((i * pitch, j * pitch))

    def text(s, pos, size, rotation=0.0):
        ref = c.add_ref(gf.components.text(
            text=s, size=size, layer=label_layer, justify="center"))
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
    policy = _width_policy_label(width if width1 is None else width1,
                                 width if width2 is None else width2,
                                 bend_width, routing_width, taper_length)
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

    Every strategy is swept over the identical *angles1* × *angles2* grid so the
    arrays can be compared directly, laid out left to right with *column_gap*
    between them.
    """
    c = gf.Component()
    x = 0.0
    for strategy in strategies:
        arr = routing_test_array(
            strategy=strategy, angles1=angles1, angles2=angles2,
            separation=separation, pitch=pitch, width=width,
            width1=width1, width2=width2, routing_radius=routing_radius,
            bend_width=bend_width, routing_width=routing_width,
            taper_length=taper_length, marker_size=marker_size,
            layer=layer, label_layer=label_layer, label_size=label_size)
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


class TestRouting:
    """layout.core.routing"""

    def test_get_vector(self, subtests):
        with subtests.test("cardinal directions"):
            np.testing.assert_allclose(get_direction(make_port(orientation=0)), [1, 0], atol=1e-10)
            np.testing.assert_allclose(get_direction(make_port(orientation=90)), [0, 1], atol=1e-10)
            np.testing.assert_allclose(get_direction(make_port(orientation=180)), [-1, 0], atol=1e-10)
            np.testing.assert_allclose(get_direction(make_port(orientation=270)), [0, -1], atol=1e-10)

        with subtests.test("unit length for all angles"):
            for angle in [0, 30, 45, 90, 135, 180, 225, 270, 315]:
                assert abs(np.linalg.norm(get_direction(make_port(orientation=angle))) - 1.0) < 1e-10

        with subtests.test("diagonal"):
            np.testing.assert_allclose(get_direction(make_port(orientation=45)),
                                       [np.sqrt(2) / 2, np.sqrt(2) / 2], atol=1e-10)

    def test_get_intersection(self, subtests):
        with subtests.test("perpendicular"):
            pt = get_intersection(make_port(center=(0, 0), orientation=0),
                                  make_port(center=(5, -3), orientation=90))
            np.testing.assert_allclose(pt, [5, 0], atol=1e-9)

        with subtests.test("diagonal"):
            pt = get_intersection(make_port(center=(0, 0), orientation=45),
                                  make_port(center=(10, 0), orientation=135))
            np.testing.assert_allclose(pt, [5, 5], atol=1e-9)

        with subtests.test("parallel returns none"):
            assert get_intersection(make_port(center=(0, 0), orientation=0),
                                    make_port(center=(0, 5), orientation=0)) is None

        with subtests.test("antiparallel returns none"):
            assert get_intersection(make_port(center=(0, 0), orientation=0),
                                    make_port(center=(0, 5), orientation=180)) is None

        with subtests.test("result lies on both lines"):
            p1 = make_port(center=(1, 2), orientation=30)
            p2 = make_port(center=(7, 5), orientation=120)
            pt = get_intersection(p1, p2)
            assert pt is not None
            v1 = get_direction(p1)
            np.testing.assert_allclose(
                np.array(p1.center) + np.dot(pt - np.array(p1.center), v1) * v1, pt, atol=1e-6)
            v2 = get_direction(p2)
            np.testing.assert_allclose(
                np.array(p2.center) + np.dot(pt - np.array(p2.center), v2) * v2, pt, atol=1e-6)

        with subtests.test("symmetric"):
            p1 = make_port(center=(0, 0), orientation=30)
            p2 = make_port(center=(5, 3), orientation=120)
            np.testing.assert_allclose(get_intersection(p1, p2), get_intersection(p2, p1), atol=1e-9)

    def test_extend(self, subtests):
        with subtests.test("center moves along orientation"):
            np.testing.assert_allclose(extend(make_port(center=(0, 0), orientation=0), 10).center, [10, 0], atol=1e-9)
            np.testing.assert_allclose(extend(make_port(center=(0, 0), orientation=90), 15).center, [0, 15], atol=1e-9)
            np.testing.assert_allclose(extend(make_port(center=(1, 2), orientation=45), np.sqrt(2)).center, [2, 3], atol=1e-9)

        with subtests.test("negative distance moves backwards"):
            np.testing.assert_allclose(extend(make_port(center=(5, 0), orientation=0), -5).center, [0, 0], atol=1e-9)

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

        with subtests.test("pathlength appended and accumulated"):
            pl = []
            extend(make_port(), 25, pathlength_list=pl)
            assert pl == [25]
            extend(make_port(), 30, pathlength_list=pl)
            assert pl == [25, 30]

        with subtests.test("pathlength is non-negative for backwards extend"):
            pl = []
            extend(make_port(), -50, pathlength_list=pl)
            assert pl == [50]

        with subtests.test("pathlength none does not raise"):
            extend(make_port(), 10, pathlength_list=None)

        with subtests.test("cross_section with new_width draws a taper, not a uniform straight"):
            c = gf.Component()
            xs = gf.cross_section.cross_section(width=0.5, layer=LAYER)
            p = extend(make_port(width=0.5), 50, new_width=2.0,
                       add_to_component=c, cross_section=xs)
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
            assert bend_towards(make_port(name="sig", orientation=0, width=0.5), orientation=90).name == "sig"

        with subtests.test("scalar bend duck-types as a bend radius"):
            small = bend_towards(make_port(width=0.5), orientation=90, bend=100.0)
            large = bend_towards(make_port(width=0.5), orientation=90, bend=300.0)
            assert np.linalg.norm(np.array(large.center)) > 2 * np.linalg.norm(np.array(small.center))

        with subtests.test("records nonzero arc length"):
            pl = []
            bend_towards(make_port(orientation=0, width=0.5), orientation=90, pathlength_list=pl)
            assert len(pl) == 1 and pl[0] > 100

        with subtests.test("pathlength scales with angle"):
            pl90, pl180 = [], []
            bend_towards(make_port(orientation=0, width=0.5), orientation=90, pathlength_list=pl90)
            bend_towards(make_port(orientation=0, width=0.5), orientation=180, pathlength_list=pl180)
            assert pl180[0] > pl90[0]

        with subtests.test("direction_override changes turn direction"):
            p = make_port(orientation=0, width=0.5)
            left = bend_towards(p, orientation=90, direction_override=+1)
            right = bend_towards(p, orientation=90, direction_override=-1)
            np.testing.assert_allclose(np.mod(left.orientation, 360), 90, atol=0.5)
            np.testing.assert_allclose(np.mod(right.orientation, 360), 90, atol=0.5)
            assert not np.allclose(left.center, right.center)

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
                placed = bend_towards(p, orientation=tgt, direction_override=override,
                                      add_to_component=c)
                np.testing.assert_allclose(dry.center, placed.center, atol=1e-9)
                assert abs((dry.orientation - placed.orientation + 180) % 360 - 180) < 1e-9

    def test_bend_west(self):
        np.testing.assert_allclose(np.mod(bend_west(make_port(orientation=0, width=0.5)).orientation, 360), 180, atol=0.5)

    def test_bend_east(self, subtests):
        with subtests.test("turns to east"):
            np.testing.assert_allclose(np.mod(bend_east(make_port(orientation=180, width=0.5)).orientation, 360), 0, atol=0.5)
        with subtests.test("already east is noop"):
            p = make_port(orientation=0)
            r = bend_east(p)
            np.testing.assert_allclose(r.center, p.center)
            assert r.orientation == pytest.approx(0)

    def test_bend_north(self):
        np.testing.assert_allclose(np.mod(bend_north(make_port(orientation=0, width=0.5)).orientation, 360), 90, atol=0.5)

    def test_bend_south(self):
        np.testing.assert_allclose(np.mod(bend_south(make_port(orientation=0, width=0.5)).orientation, 360), 270, atol=0.5)

    def test_bend_by(self, subtests):
        with subtests.test("positive turns left"):
            np.testing.assert_allclose(np.mod(bend_by(make_port(orientation=45, width=0.5), angle=90).orientation, 360), 135, atol=0.5)
        with subtests.test("negative turns right"):
            np.testing.assert_allclose(np.mod(bend_by(make_port(orientation=90, width=0.5), angle=-90).orientation, 360), 0, atol=0.5)
        with subtests.test("zero is noop"):
            p = make_port(orientation=30)
            r = bend_by(p, angle=0)
            np.testing.assert_allclose(r.center, p.center)
            assert r.orientation == pytest.approx(30)

    def test_route(self, subtests):
        def opposing():
            return (make_port(center=(0, 0), orientation=0, width=0.5),
                    make_port(center=(200, 0), orientation=180, width=0.5))

        with subtests.test("returns component with geometry"):
            r = route(*opposing())
            assert isinstance(r, gf.Component) and len(r.get_polygons()) > 0

        with subtests.test("bbox spans both ports"):
            bb = route(*opposing()).dbbox()
            assert bb.left <= 0.5 and bb.right >= 199.5

        with subtests.test("straight route stays near axis"):
            bb = route(*opposing()).dbbox()
            assert (bb.top - bb.bottom) < 5

        with subtests.test("arrives head-on against port2 orientation"):
            # Outward-normal convention: the route must plug INTO port 2, so
            # the extruded path's end port faces along the travel direction,
            # i.e. opposite port2.orientation.
            r = route(make_port(center=(0, 0), orientation=0, width=0.5),
                      make_port(center=(400, 100), orientation=150, width=0.5))
            np.testing.assert_allclose(r.ports["o2"].center, (400, 100), atol=1e-3)
            assert abs((r.ports["o2"].orientation - 330) % 360) < 0.5

        with subtests.test("parallel ports produce valid route given room"):
            # Head-on arrival at a same-facing port is a hairpin; it needs
            # separation and a small smoothing radius.
            r = route(make_port(center=(0, 0), orientation=0, width=0.5),
                      make_port(center=(600, 300), orientation=0, width=0.5),
                      radius=30)
            assert isinstance(r, gf.Component) and len(r.get_polygons()) > 0

        with subtests.test("tight parallel ports raise instead of routing through the component"):
            with pytest.raises(ValueError):
                route(make_port(center=(0, 0), orientation=0, width=0.5),
                      make_port(center=(200, 50), orientation=0, width=0.5))

        with subtests.test("perpendicular ports produce valid route"):
            r = route(make_port(center=(0, 0), orientation=0, width=0.5),
                      make_port(center=(600, 600), orientation=90, width=0.5),
                      radius=40)
            assert isinstance(r, gf.Component) and len(r.get_polygons()) > 0

    def test_perp_ccw(self, subtests):
        with subtests.test("rotates 90 ccw"):
            np.testing.assert_allclose(_perp_ccw(np.array([1.0, 0.0])), [0.0, 1.0])
            np.testing.assert_allclose(_perp_ccw(np.array([0.0, 1.0])), [-1.0, 0.0])
        with subtests.test("length preserved"):
            v = np.array([3.0, 4.0])
            assert np.linalg.norm(_perp_ccw(v)) == pytest.approx(np.linalg.norm(v))

    def test_solve_circular(self, subtests):
        def solve(d0, d1, p0=(0.0, 0.0), p1=(100.0, 100.0), **kw):
            return _solve_circular(np.array(p0, float), _unit(d0), np.array(p1, float), _unit(d1), **kw)

        with subtests.test("returns two arcs"):
            arcs = solve(0, 90)
            assert arcs is not None and len(arcs) == 2

        with subtests.test("solution lands on target, arriving against d1"):
            arcs = solve(0, 90)
            _assert_solution_fidelity(np.array([0.0, 0.0]), _unit(0),
                                      np.array([100.0, 100.0]), _unit(90),
                                      _circular_segments(arcs))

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
                    _assert_solution_fidelity(p0, _unit(a1), p1, _unit(a2),
                                              _circular_segments(arcs))
            assert n_solved >= 60  # only facing/back-to-back collinear pairs may be None

        with subtests.test("collinear facing returns none (straight line)"):
            assert _solve_circular(np.array([0.0, 0.0]), _unit(0), np.array([100.0, 0.0]), _unit(180)) is None

        with subtests.test("back-to-back collinear has no solution"):
            assert _solve_circular(np.array([0.0, 0.0]), _unit(180), np.array([100.0, 0.0]), _unit(0)) is None

        with subtests.test("min_radius filters small solutions"):
            r = solve(0, 90)[0].radius
            assert _solve_circular(np.array([0.0, 0.0]), _unit(0), np.array([100.0, 100.0]), _unit(90),
                                   min_radius=r * 10) is None

        with subtests.test("opposing lateral offset returns arcs"):
            arcs = solve(0, 180, p0=(0, 0), p1=(0, 100))
            assert arcs is not None and len(arcs) == 2
            _assert_solution_fidelity(np.array([0.0, 0.0]), _unit(0),
                                      np.array([0.0, 100.0]), _unit(180),
                                      _circular_segments(arcs))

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
                np.array([0.0, 0.0]), _unit(0), np.array([200.0, 0.0]), _unit(180), 50.0)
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
            _assert_solution_fidelity(np.array([0.0, 0.0]), _unit(0),
                                      np.array([200.0, 200.0]), _unit(90),
                                      _ata_segments(res))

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
                    _assert_solution_fidelity(p0, _unit(a1), p1, _unit(a2),
                                              _ata_segments(res))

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

        with subtests.test("accepts an arbitrary bend factory"):
            default = connect_circular(*ports((0, 0), 0, (200, 200), 90))
            custom = connect_circular(*ports((0, 0), 0, (200, 200), 90),
                                      bend=partial(gf.components.bend_circular, allow_min_radius_violation=True))
            assert poly_count(default) > 0 and poly_count(custom) > 0
            assert abs(default.dbbox().top - custom.dbbox().top) > 1  # bend is actually used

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
            default = connect_ata(*ports((0, 0), 0, (200, 200), 90), radius=50)
            custom = connect_ata(*ports((0, 0), 0, (200, 200), 90), radius=50,
                                 bend=partial(gf.components.bend_circular, allow_min_radius_violation=True))
            assert poly_count(default) > 0 and poly_count(custom) > 0
            assert abs(default.dbbox().top - custom.dbbox().top) > 1  # bend is actually used

        with subtests.test("routing_width with taper_length=None does not crash"):
            # equal widths + routing_width + taper_length=None must not hit `2*None`
            c = connect_ata(*ports((-400, 0), 0, (400, 0), 180), radius=80,
                            routing_width=3.0, taper_length=None)
            assert poly_count(c) > 0


class TestRoutingStrategies:
    """Higher-level behaviour of the four strategies across port-pair sweeps."""

    # Solvable port pairs (generous spacing so even the fixed-radius spline
    # fits): (center1, orientation1, center2, orientation2).
    TURNS = [
        ((-300.0, 0.0), 0.0, (300.0, 0.0), 180.0),    # collinear opposing -> straight
        ((-300.0, 0.0), 0.0, (300.0, 0.0), 90.0),     # right angle
        ((-300.0, 0.0), 0.0, (300.0, 400.0), 90.0),   # offset right angle
        ((-400.0, 0.0), 0.0, (400.0, 200.0), 135.0),  # obtuse turn
    ]
    SWEEP = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)

    @staticmethod
    def _covers(bb, pt, tol=2.0):
        return (bb.left - tol <= pt[0] <= bb.right + tol and
                bb.bottom - tol <= pt[1] <= bb.top + tol)

    def test_route0(self, subtests):
        with subtests.test("collinear opposing draws a straight spanning both ports"):
            c = gf.Component()
            pl = []
            ret = route0(c, make_port(center=(0, 0), orientation=0, width=0.5),
                         make_port(center=(300, 0), orientation=180, width=0.5),
                         pathlength_list=pl)
            assert_valid_component(c)
            bb = c.dbbox()
            assert bb.left <= 1 and bb.right >= 299
            assert pl and abs(pl[0] - 300) < 1
            assert ret == pytest.approx(pl[0])  # route0 also returns the length

        with subtests.test("right-angle turn produces geometry"):
            c = gf.Component()
            route0(c, make_port(center=(0, 0), orientation=0, width=0.5),
                   make_port(center=(300, 300), orientation=90, width=0.5))
            assert_valid_component(c)

        with subtests.test("same-orientation collinear is unsupported"):
            c = gf.Component()
            with pytest.raises(NotImplementedError):
                route0(c, make_port(center=(0, 0), orientation=0, width=0.5),
                       make_port(center=(300, 0), orientation=0, width=0.5))

        with subtests.test("differing widths taper without error"):
            c = gf.Component()
            route0(c, make_port(center=(0, 0), orientation=0, width=0.5),
                   make_port(center=(400, 300), orientation=90, width=2.0),
                   taper_length=50)
            assert_valid_component(c)

        with subtests.test("anti-parallel offset ports (S-bend) raise, not silent empty"):
            c = gf.Component()
            with pytest.raises(NotImplementedError, match="S-bend"):
                route0(c, make_port(center=(0, 0), orientation=0, width=0.5),
                       make_port(center=(300, 200), orientation=180, width=0.5))

        with subtests.test("coincident ports raise"):
            c = gf.Component()
            with pytest.raises(ValueError, match="coincident"):
                route0(c, make_port(center=(0, 0), orientation=0, width=0.5),
                       make_port(center=(0, 0), orientation=90, width=0.5))

    def test_strategies_anchor_at_start(self, subtests):
        # circular/ata/spline place o1 at port1, so geometry always reaches it.
        # radius=50: small enough that the spline's head-on approach fits every
        # TURNS case (it needs slack around the arrival hairpin).
        for strategy in ("circular", "ata", "spline"):
            with subtests.test(strategy=strategy):
                for c1, o1, c2, o2 in self.TURNS:
                    comp = connect(make_port(center=c1, orientation=o1, width=0.5),
                                   make_port(center=c2, orientation=o2, width=0.5),
                                   method=strategy, radius=50)
                    assert self._covers(comp.dbbox(), c1), (strategy, c1, o1, c2, o2)

    def test_spline_connects_both_ports(self, subtests):
        # route() builds an explicit p1..p2 spline, so its bbox spans both ends.
        for c1, o1, c2, o2 in self.TURNS:
            with subtests.test(case=(c1, o1, c2, o2)):
                comp = route(make_port(center=c1, orientation=o1, width=0.5),
                             make_port(center=c2, orientation=o2, width=0.5),
                             radius=50)
                bb = comp.dbbox()
                assert self._covers(bb, c1) and self._covers(bb, c2)

    def test_sweep_robustness(self, subtests):
        # Across the full angle x angle sweep every strategy returns a Component
        # or raises a known exception — never junk. ata always succeeds;
        # circular raises only for the one genuinely unsolvable pair
        # (back-to-back collinear: a1=180, a2=0 with these port positions).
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
                    except Exception:
                        n_raise += 1
            with subtests.test(strategy=strategy):
                assert n_returned + n_raise == total
                if strategy == "ata":
                    assert n_raise == 0 and n_geom == total
                elif strategy == "circular":
                    assert n_raise == 1 and n_geom == total - 1
                else:
                    assert n_geom > 0

    def test_arc_routers_land_on_port2(self, subtests):
        # The placed route's o2 must coincide with port2 (within grid snap)
        # for every solvable pair — the strongest end-to-end contract.
        # Was catastrophically violated before the solver rewrite (mm-scale
        # misses that only showed up in the GDS).
        for method in ("circular", "ata"):
            with subtests.test(method=method):
                worst = 0.0
                for a1 in self.SWEEP:
                    for a2 in self.SWEEP:
                        p1 = make_port(center=(-300, 0), orientation=a1, width=0.5)
                        p2 = make_port(name="o2", center=(300, 0), orientation=a2, width=0.5)
                        try:
                            if method == "circular":
                                c = connect_circular(p1, p2)
                            else:
                                c = connect_ata(p1, p2, radius=100)
                        except ValueError:
                            continue  # unsolvable pair (circular back-to-back)
                        err = float(np.linalg.norm(
                            np.array(c.ports["o2"].center) - np.array([300, 0])))
                        worst = max(worst, err)
                assert worst < 0.005, f"worst endpoint miss {worst} um"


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
        with subtests.test("valid route: geometry, ports, no error marker"):
            t = routing_test_tile(strategy="circular", angle1=0, angle2=90, separation=300)
            assert_valid_component(t)
            assert_has_ports(t, "o1", "o2")
            assert not self._has_layer(t, ERROR_LAYER)

        with subtests.test("exposes ports at the swept positions/orientation"):
            t = routing_test_tile(strategy="circular", angle1=0, angle2=90, separation=300)
            np.testing.assert_allclose(t.ports["o1"].center, (-150, 0), atol=1e-6)
            np.testing.assert_allclose(t.ports["o2"].center, (150, 0), atol=1e-6)
            assert t.ports["o2"].orientation % 360 == 90

        with subtests.test("both port arrows are drawn"):
            t = routing_test_tile(strategy="spline", angle1=0, angle2=180, separation=600)
            assert self._has_layer(t, PORT1_LAYER) and self._has_layer(t, PORT2_LAYER)

        with subtests.test("unsupported combo draws an error marker, not a crash"):
            # route0 raises NotImplementedError for collinear same-orientation ports.
            t = routing_test_tile(strategy="route0", angle1=0, angle2=0, separation=300)
            assert_valid_component(t)
            assert self._has_layer(t, ERROR_LAYER)

        with subtests.test("every strategy builds a turning tile"):
            for strategy in ROUTING_STRATEGIES:
                assert_valid_component(
                    routing_test_tile(strategy=strategy, angle1=0, angle2=90, separation=600))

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

        with subtests.test("ata never errors; circular only back-to-back; route0 more"):
            arr = routing_test_array(strategy="ata", angles1=self.FULL, angles2=self.FULL)
            assert len(self._layer_polys(arr, ERROR_LAYER)) == 0
            # circular has exactly one unsolvable pair on this grid:
            # back-to-back collinear ports (a1=180, a2=0).
            arr = routing_test_array(strategy="circular", angles1=self.FULL, angles2=self.FULL)
            assert len(self._layer_polys(arr, ERROR_LAYER)) == 1
            arr0 = routing_test_array(strategy="route0", angles1=self.FULL, angles2=self.FULL)
            n_err = len(self._layer_polys(arr0, ERROR_LAYER))
            assert 0 < n_err < len(self.FULL) ** 2

        with subtests.test("all strategies build an array"):
            for strategy in ROUTING_STRATEGIES:
                assert_valid_component(
                    routing_test_array(strategy=strategy, angles1=self.SMALL, angles2=self.SMALL))

    def test_spline_errors_decrease_with_separation(self):
        # The fixed-radius spline can't fit tight turns; more room => fewer errors.
        def n_err(sep):
            arr = routing_test_array(strategy="spline", angles1=self.FULL,
                                     angles2=self.FULL, separation=sep)
            return len(self._layer_polys(arr, ERROR_LAYER))
        assert n_err(600) < n_err(200)

    def test_routing_test_cell(self, subtests):
        with subtests.test("meta cell has geometry"):
            assert_valid_component(routing_test_cell(angles1=self.SMALL, angles2=self.SMALL))

        with subtests.test("arrays laid out side by side (wider than tall)"):
            bb = routing_test_cell(angles1=self.SMALL, angles2=self.SMALL).dbbox()
            assert (bb.right - bb.left) > (bb.top - bb.bottom)

        with subtests.test("subset of strategies builds"):
            cell = routing_test_cell(strategies=("route0", "circular"),
                                     angles1=self.SMALL, angles2=self.SMALL)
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


class TestConnect:
    """Unified connect() dispatcher and the three-width (port/bend/routing) pipeline."""

    @staticmethod
    def _covers(bb, pt, tol=2.0):
        return (bb.left - tol <= pt[0] <= bb.right + tol and
                bb.bottom - tol <= pt[1] <= bb.top + tol)

    def test_dispatch(self, subtests):
        p1 = make_port(center=(-300, 0), orientation=0, width=0.5)
        p2 = make_port(center=(300, 300), orientation=90, width=0.5)

        with subtests.test("each method builds geometry with o1/o2 ports"):
            # radius=50: small enough for the spline's head-on arrival to fit.
            for method in ("route0", "ata", "circular", "spline"):
                c = connect(p1, p2, method=method, radius=50)
                assert_valid_component(c)
                assert_has_ports(c, "o1", "o2")

        with subtests.test("smooth routers anchor at port1"):
            # route0's single-bend fallback can bail to a marker for some
            # geometries; the arc/spline routers always start at port1.
            for method in ("ata", "circular", "spline"):
                assert self._covers(connect(p1, p2, method=method, radius=50).dbbox(),
                                    (-300, 0)), method

        with subtests.test("unknown method raises KeyError"):
            with pytest.raises(KeyError):
                connect(p1, p2, method="nope")

    def test_port_taper_to_bend_width(self, subtests):
        wide1 = make_port(center=(-300, 0), orientation=0, width=2.0)
        wide2 = make_port(center=(300, 300), orientation=90, width=2.0)

        with subtests.test("tapering ports to the bend width adds geometry"):
            plain = connect(wide1, wide2, method="circular", radius=100)
            tapered = connect(wide1, wide2, method="circular", radius=100,
                              bend_width=0.8, taper_length=80)
            assert poly_count(tapered) > poly_count(plain)

        with subtests.test("no-op when ports already at the bend width"):
            same = connect(make_port(center=(-300, 0), orientation=0, width=0.8),
                           make_port(center=(300, 300), orientation=90, width=0.8),
                           method="circular", radius=100, bend_width=0.8)
            assert_valid_component(same)

    def test_routing_width_widens_straight(self, subtests):
        # On a long collinear span, routing_width widens the straight. route0 and
        # ata both have a straight to widen.
        p1 = make_port(center=(-400, 0), orientation=0, width=2.0)
        p2 = make_port(center=(400, 0), orientation=180, width=2.0)
        for method in ("route0", "ata"):
            with subtests.test(method=method):
                narrow = connect(p1, p2, method=method, bend_width=0.8, taper_length=80, radius=100)
                wide = connect(p1, p2, method=method, bend_width=0.8, routing_width=3.0,
                               taper_length=80, radius=100)
                hw = wide.dbbox().top - wide.dbbox().bottom
                hn = narrow.dbbox().top - narrow.dbbox().bottom
                assert hw == pytest.approx(3.0, abs=0.2)
                assert hw > hn

    def test_routing_width_warns_for_circular_and_spline(self, subtests):
        # circular (abutting arcs) and spline have no straight to widen.
        for method in ("circular", "spline"):
            with subtests.test(method=method):
                with pytest.warns(UserWarning, match="no straight"):
                    connect(make_port(center=(-300, 0), orientation=0, width=0.8),
                            make_port(center=(300, 0), orientation=180, width=0.8),
                            method=method, routing_width=3.0, radius=100)

    def test_unequal_widths_taper_along_path(self, subtests):
        # Differing port widths: the arc/spline routers warn and taper the width
        # along the path so the route arrives at port2's width (here 1.0 -> 3.0).
        cases = {
            "ata": lambda: connect_ata(make_port(center=(-200, 0), orientation=0, width=1.0),
                                       make_port(center=(200, 200), orientation=90, width=3.0), radius=80),
            "circular": lambda: connect_circular(make_port(center=(-200, 0), orientation=0, width=1.0),
                                                 make_port(center=(200, 200), orientation=90, width=3.0)),
            "spline": lambda: route(make_port(center=(-300, 0), orientation=0, width=1.0),
                                    make_port(center=(300, 0), orientation=180, width=3.0)),
        }
        for method, fn in cases.items():
            with subtests.test(method=method):
                with pytest.warns(UserWarning, match="taper"):
                    c = fn()
                assert_valid_component(c)
                assert c.ports["o2"].width == pytest.approx(3.0)

    def test_unequal_widths_straight_taper_default(self, subtests):
        # connect() defaults to a straight taper down to the smaller width before
        # bending (taper_length set) — no along-curve warning; taper_length=None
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

    def test_bend_forwarded_to_methods(self):
        # connect forwards an arbitrary bend factory to ata/circular.
        for method in ("ata", "circular"):
            c = connect(make_port(center=(0, 0), orientation=0, width=0.5),
                        make_port(center=(200, 200), orientation=90, width=0.5),
                        method=method, radius=60,
                        bend=partial(gf.components.bend_circular, allow_min_radius_violation=True))
            assert_valid_component(c)

    def test_pathlength_accumulated(self, subtests):
        with subtests.test("route0 accumulates length"):
            pl = []
            connect(make_port(center=(-300, 0), orientation=0, width=0.8),
                    make_port(center=(300, 0), orientation=180, width=0.8),
                    method="route0", pathlength_list=pl)
            assert len(pl) == 1 and pl[0] > 0

        with subtests.test("spline body length is counted, not just tapers"):
            pl = []
            connect(make_port(center=(-300, 0), orientation=0, width=0.5),
                    make_port(center=(300, 0), orientation=180, width=0.5),
                    method="spline", pathlength_list=pl)
            assert pl[0] == pytest.approx(600, abs=20)

        with subtests.test("connect stamps info['length']"):
            pl = []
            c = connect(make_port(center=(-300, 0), orientation=0, width=0.5),
                        make_port(center=(300, 300), orientation=90, width=0.5),
                        method="ata", radius=100, pathlength_list=pl)
            assert c.info["length"] == pytest.approx(pl[0])
            assert c.info["length"] > 600  # at least the port separation

        with subtests.test("arc routers stamp info['length']"):
            c = connect_ata(make_port(center=(0, 0), orientation=0, width=0.5),
                            make_port(center=(200, 200), orientation=90, width=0.5), radius=50)
            assert c.info["length"] > 280  # >= straight-line separation

    def test_cross_section_spec_with_bend_width(self, subtests):
        # A CrossSection (or spec) plus bend_width must not choke on `.copy()`;
        # use a cross-section on the ports' layer to avoid a layer mismatch.
        xs = gf.cross_section.cross_section(width=2.0, layer=gf.get_layer(LAYER))
        with subtests.test("CrossSection object + bend_width"):
            c = connect(make_port(center=(-300, 0), orientation=0, width=2.0),
                        make_port(center=(300, 0), orientation=180, width=2.0),
                        method="ata", radius=100, cross_section=xs, bend_width=0.5)
            assert_valid_component(c)
        with subtests.test("no bend_width passes the spec through"):
            c = connect(make_port(center=(-300, 0), orientation=0, width=2.0),
                        make_port(center=(300, 200), orientation=90, width=2.0),
                        method="circular", cross_section=xs)
            assert_valid_component(c)
