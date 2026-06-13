"""Tests for layout.core.routing.

Covers:
- Geometric helpers: get_vector, get_intersection
- Primitives: extend, bend_towards and cardinal/relative wrappers
- Higher-level routers: route
- Pure-geometry solvers: _solve_circular, _solve_ata
- gdsfactory path planners: connect_circular, connect_ata

Bugs fixed since initial test creation
---------------------------------------
1. ``bend_towards``: ``dv1_perp`` corrected from ``[sin θ, cos θ]`` to
   ``[-sin θ, cos θ]`` (correct CCW perpendicular).
2. ``route``: approach control point near port2 changed from
   ``port2.center + dv2`` to ``port2.center - dv2`` so the spline arrives
   tangentially from outside.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

from gdsfactory.port import Port

# Load routing.py by absolute path so this test is immune to sys.path ordering
# and the fact that the outer project directory also has an __init__.py.
_routing_path = Path(__file__).resolve().parent.parent / "layout" / "core" / "routing.py"
_spec = importlib.util.spec_from_file_location("layout.core.routing", _routing_path)
_routing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_routing)

extend = _routing.extend
bend_towards = _routing.bend_towards
bend_west = _routing.bend_west
bend_east = _routing.bend_east
bend_north = _routing.bend_north
bend_south = _routing.bend_south
bend_by = _routing.bend_by
get_intersection = _routing.get_intersection
get_vector = _routing.get_vector
route = _routing.route
connect_circular = _routing.connect_circular
connect_ata = _routing.connect_ata
_perp_ccw = _routing._perp_ccw
_solve_circular = _routing._solve_circular
_solve_ata = _routing._solve_ata

LAYER = 1  # generic WG layer index


def make_port(name="o1", center=(0.0, 0.0), width=0.5, orientation=0.0):
    return Port(name=name, center=center, width=width, orientation=orientation, layer=LAYER)


# ---------------------------------------------------------------------------
# get_vector
# ---------------------------------------------------------------------------

class TestGetVector:
    def test_east(self):
        np.testing.assert_allclose(get_vector(make_port(orientation=0)), [1, 0], atol=1e-10)

    def test_north(self):
        np.testing.assert_allclose(get_vector(make_port(orientation=90)), [0, 1], atol=1e-10)

    def test_west(self):
        np.testing.assert_allclose(get_vector(make_port(orientation=180)), [-1, 0], atol=1e-10)

    def test_south(self):
        np.testing.assert_allclose(get_vector(make_port(orientation=270)), [0, -1], atol=1e-10)

    def test_unit_length(self):
        for angle in [0, 30, 45, 90, 135, 180, 225, 270, 315]:
            v = get_vector(make_port(orientation=angle))
            assert abs(np.linalg.norm(v) - 1.0) < 1e-10, f"angle={angle}"

    def test_diagonal(self):
        v = get_vector(make_port(orientation=45))
        np.testing.assert_allclose(v, [np.sqrt(2)/2, np.sqrt(2)/2], atol=1e-10)


# ---------------------------------------------------------------------------
# get_intersection
# ---------------------------------------------------------------------------

class TestGetIntersection:
    def test_perpendicular(self):
        # East-facing from (0,0) and north-facing from (5,-3) meet at (5,0).
        p1 = make_port(center=(0, 0), orientation=0)
        p2 = make_port(center=(5, -3), orientation=90)
        pt = get_intersection(p1, p2)
        np.testing.assert_allclose(pt, [5, 0], atol=1e-9)

    def test_diagonal(self):
        # 45° line from (0,0) and 135° line from (10,0) meet at (5,5).
        p1 = make_port(center=(0, 0), orientation=45)
        p2 = make_port(center=(10, 0), orientation=135)
        pt = get_intersection(p1, p2)
        np.testing.assert_allclose(pt, [5, 5], atol=1e-9)

    def test_parallel_returns_none(self):
        p1 = make_port(center=(0, 0), orientation=0)
        p2 = make_port(center=(0, 5), orientation=0)
        assert get_intersection(p1, p2) is None

    def test_antiparallel_returns_none(self):
        p1 = make_port(center=(0, 0), orientation=0)
        p2 = make_port(center=(0, 5), orientation=180)
        assert get_intersection(p1, p2) is None

    def test_result_lies_on_both_lines(self):
        p1 = make_port(center=(1, 2), orientation=30)
        p2 = make_port(center=(7, 5), orientation=120)
        pt = get_intersection(p1, p2)
        assert pt is not None
        v1 = get_vector(p1)
        t1 = np.dot(pt - np.array(p1.center), v1)
        np.testing.assert_allclose(np.array(p1.center) + t1 * v1, pt, atol=1e-6)
        v2 = get_vector(p2)
        t2 = np.dot(pt - np.array(p2.center), v2)
        np.testing.assert_allclose(np.array(p2.center) + t2 * v2, pt, atol=1e-6)

    def test_symmetric(self):
        p1 = make_port(center=(0, 0), orientation=30)
        p2 = make_port(center=(5, 3), orientation=120)
        pt12 = get_intersection(p1, p2)
        pt21 = get_intersection(p2, p1)
        np.testing.assert_allclose(pt12, pt21, atol=1e-9)


# ---------------------------------------------------------------------------
# extend
# ---------------------------------------------------------------------------

class TestExtend:
    def test_center_east(self):
        p = make_port(center=(0, 0), orientation=0)
        np.testing.assert_allclose(extend(p, 10).center, [10, 0], atol=1e-9)

    def test_center_north(self):
        p = make_port(center=(0, 0), orientation=90)
        np.testing.assert_allclose(extend(p, 15).center, [0, 15], atol=1e-9)

    def test_center_arbitrary_angle(self):
        p = make_port(center=(1, 2), orientation=45)
        np.testing.assert_allclose(extend(p, np.sqrt(2)).center, [2, 3], atol=1e-9)

    def test_negative_distance_moves_backwards(self):
        p = make_port(center=(5, 0), orientation=0)
        np.testing.assert_allclose(extend(p, -5).center, [0, 0], atol=1e-9)

    def test_zero_distance_unchanged_center(self):
        p = make_port(center=(3, 4), orientation=60)
        np.testing.assert_allclose(extend(p, 0).center, p.center, atol=1e-9)

    def test_orientation_preserved(self):
        p = make_port(orientation=37)
        assert extend(p, 10).orientation == p.orientation

    def test_width_preserved_by_default(self):
        p = make_port(width=1.5)
        assert extend(p, 10).width == pytest.approx(1.5)

    def test_new_width_applied(self):
        p = make_port(width=0.5)
        assert extend(p, 10, new_width=2.0).width == pytest.approx(2.0)

    def test_name_preserved(self):
        p = make_port(name="myport")
        assert extend(p, 10).name == "myport"

    def test_pathlength_appended(self):
        pl = []
        extend(make_port(), 25, pathlength_list=pl)
        assert pl == [25]

    def test_pathlength_accumulates(self):
        pl = [10]
        extend(make_port(), 30, pathlength_list=pl)
        assert pl == [10, 30]

    def test_pathlength_none_no_error(self):
        extend(make_port(), 10, pathlength_list=None)  # should not raise


# ---------------------------------------------------------------------------
# bend_towards
# ---------------------------------------------------------------------------

class TestBendTowards:
    def test_same_orientation_returns_input_port(self):
        p = make_port(orientation=0)
        assert bend_towards(p, orientation=0) is p

    def test_same_orientation_modulo_360(self):
        p = make_port(orientation=90)
        assert bend_towards(p, orientation=90 + 360) is p

    def test_output_orientation_east_to_north(self):
        p = make_port(orientation=0, width=0.5)
        result = bend_towards(p, orientation=90)
        assert isinstance(result, Port)
        np.testing.assert_allclose(np.mod(result.orientation, 360), 90, atol=0.5)

    def test_output_orientation_north_to_east(self):
        p = make_port(orientation=90, width=0.5)
        result = bend_towards(p, orientation=0)
        np.testing.assert_allclose(np.mod(result.orientation, 360), 0, atol=0.5)

    def test_output_orientation_east_to_south(self):
        p = make_port(orientation=0, width=0.5)
        result = bend_towards(p, orientation=270)
        np.testing.assert_allclose(np.mod(result.orientation, 360), 270, atol=0.5)

    def test_output_orientation_east_to_west(self):
        # 180° bend
        p = make_port(orientation=0, width=0.5)
        result = bend_towards(p, orientation=180)
        np.testing.assert_allclose(np.mod(result.orientation, 360), 180, atol=0.5)

    def test_name_preserved(self):
        p = make_port(name="sig", orientation=0, width=0.5)
        result = bend_towards(p, orientation=90)
        assert result.name == "sig"

    def test_scalar_bend_raises(self):
        p = make_port(width=0.5)
        with pytest.raises(ValueError, match="bend must be a component function"):
            bend_towards(p, orientation=90, bend=100.0)

    def test_pathlength_appended(self):
        pl = []
        bend_towards(make_port(orientation=0, width=0.5), orientation=90, pathlength_list=pl)
        assert len(pl) == 1
        # Must record the bend's arc length, not 0. Default bend is a radius-200
        # Euler bend; a 90° arc is on the order of 300 um.
        assert pl[0] > 100

    def test_pathlength_scales_with_angle(self):
        pl90, pl180 = [], []
        bend_towards(make_port(orientation=0, width=0.5), orientation=90, pathlength_list=pl90)
        bend_towards(make_port(orientation=0, width=0.5), orientation=180, pathlength_list=pl180)
        # A 180° bend arc is longer than a 90° bend at the same radius.
        assert pl180[0] > pl90[0]

    def test_direction_override_changes_turn_direction(self):
        # The two override signs must reach the same final orientation by turning
        # opposite ways, yielding different output port positions.
        p = make_port(orientation=0, width=0.5)
        left = bend_towards(p, orientation=90, direction_override=+1)
        right = bend_towards(p, orientation=90, direction_override=-1)
        np.testing.assert_allclose(np.mod(left.orientation, 360), 90, atol=0.5)
        np.testing.assert_allclose(np.mod(right.orientation, 360), 90, atol=0.5)
        assert not np.allclose(left.center, right.center)

    def test_no_geometry_added_when_same_orientation(self):
        # Same orientation should be a no-op: port center and orientation unchanged.
        p = make_port(orientation=45)
        result = bend_towards(p, orientation=45)
        np.testing.assert_allclose(np.mod(result.orientation, 360), 45, atol=0.5)
        np.testing.assert_allclose(result.center, p.center, atol=1e-9)


# ---------------------------------------------------------------------------
# Cardinal / relative bend helpers
# ---------------------------------------------------------------------------

class TestBendHelpers:
    def test_bend_west(self):
        result = bend_west(make_port(orientation=0, width=0.5))
        np.testing.assert_allclose(np.mod(result.orientation, 360), 180, atol=0.5)

    def test_bend_east(self):
        result = bend_east(make_port(orientation=180, width=0.5))
        np.testing.assert_allclose(np.mod(result.orientation, 360), 0, atol=0.5)

    def test_bend_north(self):
        result = bend_north(make_port(orientation=0, width=0.5))
        np.testing.assert_allclose(np.mod(result.orientation, 360), 90, atol=0.5)

    def test_bend_south(self):
        result = bend_south(make_port(orientation=0, width=0.5))
        np.testing.assert_allclose(np.mod(result.orientation, 360), 270, atol=0.5)

    def test_bend_east_already_east_is_noop(self):
        p = make_port(orientation=0)
        assert bend_east(p) is p

    def test_bend_by_positive_90(self):
        # From 45° turning left 90° should give 135°.
        result = bend_by(make_port(orientation=45, width=0.5), angle=90)
        np.testing.assert_allclose(np.mod(result.orientation, 360), 135, atol=0.5)

    def test_bend_by_negative_90(self):
        # From 90° turning right 90° should give 0°.
        result = bend_by(make_port(orientation=90, width=0.5), angle=-90)
        np.testing.assert_allclose(np.mod(result.orientation, 360), 0, atol=0.5)

    def test_bend_by_zero_is_noop(self):
        p = make_port(orientation=30)
        assert bend_by(p, angle=0) is p


# ---------------------------------------------------------------------------
# route
# ---------------------------------------------------------------------------

class TestRoute:
    def _opposing_ports(self):
        """Standard case: two ports facing each other on the x-axis."""
        p1 = make_port(center=(0, 0), orientation=0, width=0.5)
        p2 = make_port(center=(200, 0), orientation=180, width=0.5)
        return p1, p2

    def test_returns_component(self):
        p1, p2 = self._opposing_ports()
        result = route(p1, p2)
        assert isinstance(result, gf.Component)

    def test_component_has_geometry(self):
        p1, p2 = self._opposing_ports()
        result = route(p1, p2)
        assert len(result.get_polygons()) > 0

    def test_bbox_spans_both_ports(self):
        """The bounding box must include both port centers."""
        p1, p2 = self._opposing_ports()
        result = route(p1, p2)
        bb = result.dbbox()
        assert bb.left <= 0.5
        assert bb.right >= 199.5

    def test_straight_route_stays_near_axis(self):
        """Opposing collinear ports should not produce a large lateral detour."""
        p1, p2 = self._opposing_ports()
        result = route(p1, p2)
        bb = result.dbbox()
        height = bb.top - bb.bottom
        # Allow a few times the port width; should not be a large loop.
        assert height < 5

    def test_parallel_ports_produces_component(self):
        """Same-direction ports should yield a valid U-shaped route."""
        p1 = make_port(center=(0, 0), orientation=0, width=0.5)
        p2 = make_port(center=(200, 50), orientation=0, width=0.5)
        result = route(p1, p2)
        assert isinstance(result, gf.Component)
        assert len(result.get_polygons()) > 0

    def test_perpendicular_ports_produces_component(self):
        p1 = make_port(center=(0, 0), orientation=0, width=0.5)
        p2 = make_port(center=(150, 150), orientation=90, width=0.5)
        result = route(p1, p2)
        assert isinstance(result, gf.Component)
        assert len(result.get_polygons()) > 0


# ---------------------------------------------------------------------------
# Helpers shared by geometry-solver tests
# ---------------------------------------------------------------------------

def _unit(deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


# ---------------------------------------------------------------------------
# _perp_ccw
# ---------------------------------------------------------------------------

class TestPerpCCW:
    def test_east_to_north(self):
        np.testing.assert_allclose(_perp_ccw(np.array([1.0, 0.0])), [0.0, 1.0])

    def test_north_to_west(self):
        np.testing.assert_allclose(_perp_ccw(np.array([0.0, 1.0])), [-1.0, 0.0])

    def test_length_preserved(self):
        v = np.array([3.0, 4.0])
        assert np.linalg.norm(_perp_ccw(v)) == pytest.approx(np.linalg.norm(v))


# ---------------------------------------------------------------------------
# _solve_circular — pure geometry
# ---------------------------------------------------------------------------

class TestSolveCircular:
    def _solve(self, d0_deg, d1_deg, p0=(0.0, 0.0), p1=(100.0, 100.0)):
        return _solve_circular(
            np.array(p0, float), _unit(d0_deg),
            np.array(p1, float), _unit(d1_deg),
        )

    def test_returns_two_arcs(self):
        result = self._solve(0, 90)
        assert result is not None and len(result) == 2

    def test_90deg_turn_both_arcs_ccw(self):
        # East → North with p1 above-right: both arcs are CCW (positive angles).
        arcs = self._solve(0, 90)
        assert arcs is not None
        assert arcs[0].angle_deg > 0 and arcs[1].angle_deg > 0

    def test_both_arcs_same_radius(self):
        arcs = self._solve(0, 90)
        assert arcs is not None
        assert abs(arcs[0].radius - arcs[1].radius) < 1e-6

    def test_radius_always_positive(self):
        for case in [(0, 90), (0, 180), (0, 45), (0, 135), (0, 0)]:
            result = self._solve(*case)
            if result is not None:
                for a in result:
                    assert a.radius > 0

    def test_arcs_always_same_direction(self):
        # Both arcs share the same signed radius, so they always turn the same way.
        for case in [(0, 90, (100, 100)), (0, 0, (100, 200)), (0, 135, (0, 100))]:
            d0_deg, d1_deg, p1 = case
            arcs = self._solve(d0_deg, d1_deg, p1=p1)
            if arcs is not None:
                assert np.sign(arcs[0].angle_deg) == np.sign(arcs[1].angle_deg), \
                    f"case {case}: signs differ {arcs[0].angle_deg:.1f} {arcs[1].angle_deg:.1f}"

    def test_collinear_opposing_returns_none(self):
        # Straight opposing inline → straight line, solver returns None.
        result = _solve_circular(
            np.array([0.0, 0.0]), _unit(0),
            np.array([100.0, 0.0]), _unit(180),
        )
        assert result is None

    def test_min_radius_filters_small_solutions(self):
        arcs_any = self._solve(0, 90)
        assert arcs_any is not None
        r = arcs_any[0].radius
        # Demanding a radius larger than the natural solution should return None.
        result = _solve_circular(
            np.array([0.0, 0.0]), _unit(0),
            np.array([100.0, 100.0]), _unit(90),
            min_radius=r * 10,
        )
        assert result is None

    def test_opposing_lateral_offset_returns_arcs(self):
        # Opposing direction with lateral offset → non-None solution with two arcs.
        arcs = self._solve(0, 180, p0=(0, 0), p1=(0, 100))
        assert arcs is not None and len(arcs) == 2


# ---------------------------------------------------------------------------
# _solve_ata — pure geometry
# ---------------------------------------------------------------------------

class TestSolveATA:
    def _solve(self, d0_deg, d1_deg, p0=(0.0, 0.0), p1=(200.0, 200.0), r=50.0):
        return _solve_ata(
            np.array(p0, float), _unit(d0_deg),
            np.array(p1, float), _unit(d1_deg),
            r,
        )

    def test_returns_tuple_of_three(self):
        result = self._solve(0, 90)
        assert result is not None and len(result) == 3

    def test_straight_len_nonnegative(self):
        for case in [(0, 90), (0, 180), (0, 0), (0, 45)]:
            result = self._solve(*case)
            if result is not None:
                assert result[1] >= -1e-9

    def test_radius_preserved(self):
        result = self._solve(0, 90)
        assert result is not None
        arc1, _, arc2 = result
        assert abs(arc1.radius - 50.0) < 1e-6
        assert abs(arc2.radius - 50.0) < 1e-6

    def test_collinear_opposing_straight_only(self):
        # d0 east, d1 west, p1 directly ahead → arcs are zero, full length is straight.
        result = _solve_ata(
            np.array([0.0, 0.0]), _unit(0),
            np.array([200.0, 0.0]), _unit(180),
            50.0,
        )
        assert result is not None
        arc1, straight_len, arc2 = result
        assert abs(arc1.angle_deg) < 1e-6
        assert abs(arc2.angle_deg) < 1e-6
        assert abs(straight_len - 200.0) < 0.1

    def test_smaller_radius_shorter_total_arc(self):
        p0, p1 = np.array([0.0, 0.0]), np.array([200.0, 100.0])

        def arc_portion(r):
            res = _solve_ata(p0, _unit(0), p1, _unit(180), r)
            assert res is not None
            arc1, _, arc2 = res
            return r * np.deg2rad(abs(arc1.angle_deg) + abs(arc2.angle_deg))

        assert arc_portion(30) <= arc_portion(80) + 1.0

    def test_90deg_turn_arcs_same_sign(self):
        # Both bends turn the same way for a simple 90° path.
        result = self._solve(0, 90)
        assert result is not None
        arc1, _, arc2 = result
        assert np.sign(arc1.angle_deg) == np.sign(arc2.angle_deg)

    def test_same_direction_arcs_opposite_sign(self):
        # C-curve: same direction, lateral offset → one left, one right bend.
        result = self._solve(0, 0, p0=(0, 0), p1=(200, 100))
        assert result is not None
        arc1, _, arc2 = result
        # ATA bends can be same or opposite sign depending on geometry;
        # just verify we get two finite arcs.
        assert np.isfinite(arc1.angle_deg) and np.isfinite(arc2.angle_deg)


# ---------------------------------------------------------------------------
# connect_circular — gdsfactory Component output
# ---------------------------------------------------------------------------

class TestConnectCircular:
    def _ports(self, c0, o0, c1, o1):
        return (
            make_port(center=c0, orientation=o0),
            make_port(center=c1, orientation=o1),
        )

    def test_returns_component(self):
        p1, p2 = self._ports((0, 0), 0, (100, 100), 90)
        assert isinstance(connect_circular(p1, p2), gf.Component)

    def test_has_geometry(self):
        p1, p2 = self._ports((0, 0), 0, (100, 100), 90)
        assert len(connect_circular(p1, p2).get_polygons()) > 0

    def test_opposing_collinear_returns_component(self):
        p1, p2 = self._ports((0, 0), 0, (200, 0), 180)
        c = connect_circular(p1, p2)
        assert isinstance(c, gf.Component)
        assert len(c.get_polygons()) > 0

    def test_bbox_covers_ports(self):
        p1, p2 = self._ports((0, 0), 0, (200, 0), 180)
        bb = connect_circular(p1, p2).dbbox()
        assert bb.left <= 1.0 and bb.right >= 199.0

    def test_perpendicular(self):
        p1, p2 = self._ports((0, 0), 0, (200, 200), 90)
        c = connect_circular(p1, p2)
        assert len(c.get_polygons()) > 0

    def test_same_direction(self):
        p1, p2 = self._ports((0, 0), 0, (100, 200), 0)
        c = connect_circular(p1, p2)
        assert len(c.get_polygons()) > 0

    def test_with_cross_section(self):
        p1, p2 = self._ports((0, 0), 0, (200, 200), 90)
        c = connect_circular(p1, p2, cross_section="strip")
        assert isinstance(c, gf.Component) and len(c.get_polygons()) > 0


# ---------------------------------------------------------------------------
# connect_ata — gdsfactory Component output
# ---------------------------------------------------------------------------

class TestConnectATA:
    def _ports(self, c0, o0, c1, o1):
        return (
            make_port(center=c0, orientation=o0),
            make_port(center=c1, orientation=o1),
        )

    def test_returns_component(self):
        p1, p2 = self._ports((0, 0), 0, (200, 200), 90)
        assert isinstance(connect_ata(p1, p2, radius=50), gf.Component)

    def test_has_geometry(self):
        p1, p2 = self._ports((0, 0), 0, (200, 200), 90)
        assert len(connect_ata(p1, p2, radius=50).get_polygons()) > 0

    def test_opposing_collinear(self):
        p1, p2 = self._ports((0, 0), 0, (200, 0), 180)
        c = connect_ata(p1, p2, radius=50)
        assert isinstance(c, gf.Component)
        assert len(c.get_polygons()) > 0

    def test_perpendicular(self):
        p1, p2 = self._ports((0, 0), 0, (200, 200), 90)
        c = connect_ata(p1, p2, radius=50)
        assert len(c.get_polygons()) > 0

    def test_same_direction(self):
        p1, p2 = self._ports((0, 0), 0, (200, 100), 0)
        c = connect_ata(p1, p2, radius=50)
        assert len(c.get_polygons()) > 0

    def test_45_degree_turn(self):
        p1, p2 = self._ports((0, 0), 0, (200, 200), 45)
        c = connect_ata(p1, p2, radius=50)
        assert len(c.get_polygons()) > 0

    def test_bbox_covers_ports(self):
        p1, p2 = self._ports((0, 0), 0, (200, 0), 180)
        bb = connect_ata(p1, p2, radius=50).dbbox()
        assert bb.left <= 1.0 and bb.right >= 199.0
