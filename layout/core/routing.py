"""
Routers connecting gdsfactory ports with waveguides.

* ``route0`` — single angle-matched Euler bend (adds geometry to a component).
* ``route`` — smooth spline.
* ``connect_circular`` — two equal-radius arcs (ported from pGDS CIRCULAR).
* ``connect_ata`` — arc-tangent-arc at a fixed radius; shortest of the four
  left/right combinations (ported from pGDS::connectThickenShortestDistance).
* ``connect`` — unified entry point dispatching to the above with a shared
  three-width policy (port / bend / routing widths); see its docstring.

All routers share the gdsfactory port convention: orientations are *outward*
normals, so a route leaves ``port1`` along ``port1.orientation`` and arrives
at ``port2`` traveling against ``port2.orientation`` (head-on into the port,
as if the two ports faced each other).

Arc geometry is solved by ``_solve_circular`` / ``_solve_ata`` (pure NumPy);
every solver candidate is verified by forward simulation
(``_simulate_segments``) before being returned, and is then realized by
``_place_arcs``; unequal widths are tapered along the path with
``gf.path.extrude_transition``.

The port-level helpers (``extend``, ``bend_towards`` and its wrappers,
``get_direction``, ``get_intersection``, ``flip``, …) live in
:mod:`layout.core.ports` — also available as methods on every ``gf.Port`` —
and are re-exported here for backwards compatibility.
"""
import warnings
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.port import Port
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

from layout.core.ports import (  # noqa: F401  (re-exported public API)
    extend, extend_to, bend_towards, bend_to, bend_west, bend_east,
    bend_north, bend_south, bend_by, get_direction, get_intersection, flipped,
    translated, measure, copy as _port_copy,
)

# Old private names, kept for backwards compatibility.
_port_flipped = flipped


def _port_with_width(port, width):
    """Legacy internal shorthand for ``copy(port, width=width)``."""
    return _port_copy(port, width=width)



smoothing = gf.path.smooth


def route0(
    component : gf.Component,
    port1 : Port,
    port2 : Port,
    taper_length : float = 100,
    routing_width=None,   # Choose larger
    pathlength_list: list = None,
    **kwargs,
):
    """Route between *port1* and *port2* using a single bend, adding geometry to *component*.

    Handles three topologies:

    * **Collinear opposing ports** — a straight quad fill is used with no bend.
    * **Non-collinear ports** — a single Euler bend is inserted at the
      geometric midpoint so the route arrives at *port2* head-on.
    * **Same-orientation ports** — raises ``NotImplementedError``.

    Optional width tapering is performed when *port1* and *port2* have
    different widths, or when *routing_width* requests an intermediate width.

    Parameters
    ----------
    component : gf.Component
        Component to add all routing geometry to.
    port1 : Port
        Starting port.
    port2 : Port
        Ending port.
    taper_length : float
        Length of each linear width taper when the port widths differ.
    routing_width : float, optional
        Intermediate routing width.  When provided, tapers from both ports
        to this width before the connecting segment.
    pathlength_list : list, optional
        If provided, the total route path length is appended.
    **kwargs
        Forwarded to `bend_towards`.

    Returns
    -------
    float or None
        Total route path length, or ``None`` when the route could not be
        completed (bend-does-not-fit marker branch).
    """
    distance = 0

    dport = np.array(port2.center) - np.array(port1.center)
    dport_norm = np.linalg.norm(dport)
    if dport_norm < 1e-9:
        raise ValueError("route0: port1 and port2 are coincident")
    dport /= dport_norm

    colinear = (
        np.abs(dport.dot(get_direction(port1))) > 0.99 and
        np.abs(dport.dot(get_direction(port2))) > 0.99
    )

    if (
        np.isclose(np.mod(port1.orientation, 360), np.mod(180+port2.orientation, 360))
        and colinear
    ):

        distance = np.linalg.norm(np.array(port2.center) - np.array(port1.center))

        if routing_width is not None:
            if routing_width != port1.width:
                port1 = extend(
                    port1,
                    distance=taper_length,
                    new_width=routing_width,
                    add_to_component=component
                )
            if routing_width != port2.width:
                port2 = extend(
                    port2,
                    distance=taper_length,
                    new_width=routing_width,
                    add_to_component=component
                )

        gf.routing.route_quad(component, port1, port2, layer=port1.layer)

        if pathlength_list is not None:
            pathlength_list.append(distance)

        return float(distance)
    if np.isclose(port1.orientation, port2.orientation):
        raise NotImplementedError("NotImplemented")

    kwargs.pop("add_to_component", None)
    # Dry probe to find where the bend would land.  Strip any bound drawing
    # target first — the probe must never draw a phantom bend into a
    # bind()'ed component (the bend binding is kept so the probe geometry
    # matches the bend placed for real below).
    probe = _port_copy(port1)
    probe.info["bind_component"] = ""
    port12 = bend_towards(probe, orientation=180+port2.orientation, **kwargs)
    bend_intersection = get_intersection(port1, port12)

    if bend_intersection is None:
        # port1 already faces 180° from port2 but the ports are laterally
        # offset: a single bend cannot make an S — fail loudly instead of
        # silently drawing nothing.
        raise NotImplementedError(
            "route0: anti-parallel offset ports need an S-bend, which a single "
            "bend cannot make; use connect(..., method='ata' or 'circular')"
        )

    L_bend = np.sum(get_direction(port1) * (bend_intersection - port1.center))

    if L_bend < 0:
        raise ValueError("Cannot bend backwards! Something went wrong.")

    intersection = get_intersection(port1, port2)

    if intersection is None:
        raise RuntimeError("TODO")

    L1 = np.sum(get_direction(port1) * (intersection - port1.center))
    L2 = np.sum(get_direction(port2) * (intersection - port2.center))


    if min(L1, L2) < L_bend:
        # The bend does not fit between the ports: draw the bend and a marker
        # rectangle at the intersection so the failure is visible in the GDS,
        # and warn so it is visible in the log.
        warnings.warn(
            f"route0: bend does not fit (L1={L1:.1f}, L2={L2:.1f}, "
            f"L_bend={L_bend:.1f}); drawing bend + marker only, route is incomplete",
            stacklevel=2,
        )
        component.add_ref(gf.components.rectangle(
            size=(50,50),
            centered=True,
            layer=(200, 0)   # tuple, NOT int 200: an int layer makes gdsfactory leak
                             # phantom (-1,-1) layers that later slow every flatten/text
        )).move(intersection)
        bend_towards(port1, orientation=180+port2.orientation, add_to_component=component, **kwargs)
        return None  # incomplete route: no meaningful length

    port1_bend =  port1.copy()
    port1_bend.center = port1.center + (L1 - L_bend) * get_direction(port1)
    port1_bend0 = port1_bend.copy()
    port2_bend = port2.copy()
    port2_bend.center = port2.center + (L2 - L_bend) * get_direction(port2)

    if port1.width != port2.width:
        if max(L1, L2) < taper_length + L_bend:
            raise ValueError(f"Cannot taper! Not enough length. {(L1, L2, taper_length)}")

        taper = gf.components.taper(
            length=taper_length,
            width1=min(port1.width, port2.width),   # o1 is the small end
            width2=max(port1.width, port2.width),   # o2 is the large end
            layer=port1.layer
        )
        t1 = component.add_ref(taper)

        if min(L1, L2) > taper_length + L_bend:
            # If we have a choice, taper the thinner side at the beginning.
            if port1.width < port2.width:
                t1.connect("o1", port1)
                port1 = t1.ports["o2"].copy()   # The new beginning port is the end of the taper.
                w = port1.width
                port1_bend0 = _port_with_width(port1_bend0, w)
                port1_bend  = _port_with_width(port1_bend, w)
                port2_bend  = _port_with_width(port2_bend, w)
            else:
                t1.connect("o1", port2)
                port2 = t1.ports["o2"].copy()   # The new beginning port is the end of the taper.
                w = port2.width
                port1_bend0 = _port_with_width(port1_bend0, w)
                port1_bend  = _port_with_width(port1_bend, w)
                port2_bend  = _port_with_width(port2_bend, w)
        else:
            # Otherwise, we must taper the longer length. We put the taper at the bend.
            if L1 > L2:
                # Tapering L1
                if port1.width > port2.width:
                    # Connect the small end to the bend.
                    t1.connect("o1", _port_flipped(port1_bend))
                    port1_bend = t1.ports["o2"].copy()
                    port1_bend0 = _port_with_width(port1_bend0, port2.width)  # Bend is small
                else:
                    # Connect the small end to the start.
                    t1.connect("o1", port1)
                    port1 = t1.ports["o2"].copy()
                    w = port2.width
                    port1_bend0 = _port_with_width(port1_bend0, w)
                    port1_bend  = _port_with_width(port1_bend, w)
                    port2_bend  = _port_with_width(port2_bend, w)  # Bend is large
            else:
                if port2.width > port1.width:
                    # Connect the small end to the bend.
                    t1.connect("o1", _port_flipped(port2_bend))
                    port2_bend = t1.ports["o2"].copy()
                    w = port1.width
                    port1_bend0 = _port_with_width(port1_bend0, w)
                    port1_bend  = _port_with_width(port1_bend, w)
                    port2_bend  = _port_with_width(port2_bend, w)  # Bend is small
                else:
                    # Connect the small end to the start.
                    t1.connect("o1", port2)
                    port2 = t1.ports["o2"].copy()
                    w = port2.width
                    port1_bend0 = _port_with_width(port1_bend0, w)
                    port1_bend  = _port_with_width(port1_bend, w)
                    port2_bend  = _port_with_width(port2_bend, w)  # Bend is large

    bend_distance = []

    bend_towards(
        port1_bend0,
        orientation=180+port2.orientation,
        add_to_component=component,
        pathlength_list=bend_distance,
        **kwargs
    )
    distance += bend_distance[0]
    distance += (L1 + L2 - 2*L_bend)

    if pathlength_list is not None:
        pathlength_list.append(distance)

    if port1.width == port2.width and routing_width is not None:
        if L1 > 2*taper_length + L_bend:
            port1 = extend(port1, distance=taper_length, new_width=routing_width, add_to_component=component)
            port1_bend = extend(port1_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)
        if L2 > 2*taper_length + L_bend:
            port2 = extend(port2, distance=taper_length, new_width=routing_width, add_to_component=component)
            port2_bend = extend(port2_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)

    gf.routing.route_quad(component, port1, port1_bend, layer=port1.layer)
    gf.routing.route_quad(component, port2_bend, port2, layer=port2.layer)

    return float(distance)

def route(
    port1 : Port,
    port2 : Port,
    smoothing=smoothing,
    radius: float = 100.0,
    pathlength_list: list = None,
):
    """Create a smooth spline waveguide component connecting *port1* to *port2*.

    Builds a four-point control polygon whose tangents at each end match the
    port normals, then calls *smoothing* (``gf.path.smooth`` by default)
    to produce a path with continuous curvature.  The path is extruded at
    *port1*'s width and layer; if the two ports differ in width the width is
    tapered smoothly along the spline (a warning is emitted).

    Both orientations are outward port normals (the gdsfactory convention,
    matching `route0` / `connect_circular` / `connect_ata`): the path leaves
    *port1* along ``port1.orientation`` and arrives at *port2* traveling
    *against* ``port2.orientation``, plugging head-on into the port.  The
    approach control point is therefore placed on the ``+port2.orientation``
    side, outside the destination component.

    Parameters
    ----------
    port1 : Port
        Starting port.  The route exits in the direction of
        ``port1.orientation``.
    port2 : Port
        Ending port.  The route arrives head-on against
        ``port2.orientation``.
    smoothing : callable
        Path-smoothing function with the signature
        ``smoothing(points, radius) -> gf.Path``.  Defaults to
        ``gf.path.smooth``.
    radius : float
        Corner radius handed to *smoothing*.

    Returns
    -------
    gf.Component
        Extruded waveguide component.
    """
    R = radius

    p1 = np.array(port1.center, dtype=float)
    p2 = np.array(port2.center, dtype=float)
    d1 = get_direction(port1)
    d2 = get_direction(port2)

    D = p2 - p1
    dist = np.linalg.norm(D)

    # Collinear facing: d1 = -d2 and p1,p2 lie on the d1 ray → straight path.
    collinear_opposing = (
        np.dot(d1 + d2, d1 + d2) < 1e-6
        and dist > 1e-9
        and abs(D[0] * d1[1] - D[1] * d1[0]) / dist < 0.01
    )

    if collinear_opposing or dist < 1e-9:
        path = smoothing(points=[p1, p2], radius=R)
    else:
        # arm = dist/3 keeps both control-polygon bends gentle enough that
        # smooth() can always fit the chosen radius R.  c2 sits on the
        # *outward* side of port2 so the spline arrives against the port
        # normal (head-on into the port), not through the component.
        arm = dist / 3.0
        c1 = p1 + arm * d1
        c2 = p2 + arm * d2
        path = smoothing(points=[p1, c1, c2, p2], radius=R, bend=gf.path.arc)

    if pathlength_list is not None:
        pathlength_list.append(float(path.length()))

    tapering, _ = _decide_widths(port1.width, port2.width, None, what="spline")
    if not tapering:
        return gf.path.extrude(path, width=port1.width, layer=port1.layer)

    transition = gf.path.transition(
        gf.cross_section.cross_section(width=port1.width, layer=port1.layer),
        gf.cross_section.cross_section(width=port2.width, layer=port1.layer),
        width_type="linear",
    )
    return gf.path.extrude_transition(path, transition)


# Path planners: pure-geometry solvers + gdsfactory drawing helpers.
# Ported from pGDS/primitives.cpp

from dataclasses import dataclass


@dataclass
class _Arc:
    """Parameters for a single circular arc segment."""
    angle_deg: float  # signed: positive = CCW, negative = CW
    radius: float     # always positive


# Pure-geometry helpers (no gdsfactory)

def _perp_ccw(v: np.ndarray) -> np.ndarray:
    """90° CCW rotation: [x, y] → [−y, x]."""
    return np.array([-v[1], v[0]])


def _rotate2d(v: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a 2D vector by *angle* radians CCW."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([v[0]*c - v[1]*s, v[0]*s + v[1]*c])


def _directed_angle_deg(u: np.ndarray, v: np.ndarray, ccw: bool) -> float:
    """Directed angle in degrees from vector *u* to vector *v* in a fixed sense.

    Returns a value in [0, 360) when *ccw* and in (−360, 0] otherwise;
    0 when the vectors coincide.  Unlike an arccos + cross-product-side
    heuristic this is unambiguous for every configuration.
    """
    a0 = np.arctan2(u[1], u[0])
    a1 = np.arctan2(v[1], v[0])
    if ccw:
        return float(np.degrees(np.mod(a1 - a0, 2.0 * np.pi)))
    return -float(np.degrees(np.mod(a0 - a1, 2.0 * np.pi)))


def _simulate_segments(p: np.ndarray, d: np.ndarray, segments) -> "tuple[np.ndarray, np.ndarray]":
    """Forward-simulate ``("arc", angle_deg, radius)`` / ``("straight", length)``
    segments from point *p* with unit direction *d*; return the end point and
    end direction.  This is the exact geometry `_place_arcs` realizes, so a
    solver candidate that simulates onto the target is guaranteed to place
    correctly (for endpoint-faithful bends such as arcs or eulers with
    ``with_arc_floorplan=True``)."""
    p = np.asarray(p, float).copy()
    d = np.asarray(d, float).copy()
    for seg in segments:
        if seg[0] == "arc":
            _, angle_deg, radius = seg
            if abs(angle_deg) < 1e-12:
                continue
            s = 1.0 if angle_deg > 0 else -1.0
            c = p + s * radius * _perp_ccw(d)
            th = np.deg2rad(angle_deg)
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            p = c + rot @ (p - c)
            d = rot @ d
        else:
            p = p + d * seg[1]
    return p, d


def _verified(p0, d0, segments, p1, e1, scale) -> bool:
    """True if *segments* run from (p0, d0) to (p1, e1) within tolerance."""
    pe, de = _simulate_segments(p0, d0, segments)
    return (np.linalg.norm(pe - p1) <= 1e-6 * max(scale, 1.0)
            and np.linalg.norm(de - e1) <= 1e-9)


def _segments_length(segments) -> float:
    return sum(abs(np.deg2rad(s[1])) * s[2] if s[0] == "arc" else s[1] for s in segments)


def _solve_circular(
    p0: np.ndarray,
    d0: np.ndarray,
    p1: np.ndarray,
    d1: np.ndarray,
    min_radius: float = 0.0,
) -> "list[_Arc] | None":
    """Solve for the two equal-radius arc path between two directed points.

    Contract: the path starts at *p0* traveling along *d0* and ends at *p1*
    traveling along **−d1** (both directions are outward port normals, so the
    route plugs head-on into the destination port, matching `route0`).

    A smooth equal-radius biarc joins two externally tangent circles, so the
    two arcs always turn in *opposite* senses (an S-curve); a same-sense pair
    only occurs as the degenerate single-circle case (second arc 0°).  For
    each first-arc sense the radius follows from |c0 − c1|² = 4r², a quadratic
    in r.  Every candidate is verified by forward simulation
    (`_simulate_segments`) before being considered — only candidates that
    provably land on the target are returned, shortest first.

    Returns a list of two ``_Arc`` specs, or ``None`` when the geometry
    degenerates to a straight line (collinear facing ports) or no solution
    exists above *min_radius* (e.g. back-to-back collinear ports).
    """
    e1 = -np.asarray(d1, float)  # arrival travel direction
    D = p1 - p0
    dist = float(np.linalg.norm(D))
    if dist < 1e-12:
        return None
    if np.dot(d0 + d1, d0 + d1) < 1e-6 and 1.0 - np.dot(D / dist, d0) < 1e-6:
        return None  # collinear facing → straight line

    candidates = []
    w = p0 - p1
    for s0 in (1.0, -1.0):
        # Opposite-sense biarc: |c0 - c1| = 2r with c0/c1 offset by the senses.
        s1 = -s0
        u = s0 * _perp_ccw(d0) - s1 * _perp_ccw(e1)
        a_c = float(u @ u) - 4.0
        b_c = 2.0 * float(u @ w)
        c_c = float(w @ w)
        roots: "list[float]" = []
        if abs(a_c) < 1e-12:
            if abs(b_c) > 1e-12:
                roots = [-c_c / b_c]
        else:
            disc = b_c * b_c - 4.0 * a_c * c_c
            if disc >= 0.0:
                sq = np.sqrt(disc)
                roots = [(-b_c + sq) / (2 * a_c), (-b_c - sq) / (2 * a_c)]
        for r in roots:
            if r <= 1e-9 or (min_radius > 0.0 and r < min_radius):
                continue
            c0 = p0 + s0 * r * _perp_ccw(d0)
            c1 = p1 + s1 * r * _perp_ccw(e1)
            m = 0.5 * (c0 + c1)
            a1 = _directed_angle_deg(p0 - c0, m - c0, s0 > 0)
            a2 = _directed_angle_deg(m - c1, p1 - c1, s1 > 0)
            candidates.append([("arc", a1, r), ("arc", a2, r)])

        # Same-sense degenerate: both ports on one circle → a single arc.
        u1 = s0 * (_perp_ccw(d0) - _perp_ccw(e1))
        uu = float(u1 @ u1)
        if uu > 1e-12:
            r = -float(u1 @ w) / uu
            if (r > 1e-9 and np.linalg.norm(w + r * u1) < 1e-6 * max(dist, 1.0)
                    and not (min_radius > 0.0 and r < min_radius)):
                c0 = p0 + s0 * r * _perp_ccw(d0)
                a1 = _directed_angle_deg(p0 - c0, p1 - c0, s0 > 0)
                candidates.append([("arc", a1, r), ("arc", 0.0, r)])

    best, best_len = None, np.inf
    for segs in candidates:
        if not _verified(p0, d0, segs, p1, e1, dist):
            continue
        length = _segments_length(segs)
        if length < best_len:
            best_len = length
            best = [_Arc(a, r) for _, a, r in segs]
    return best


def _solve_ata(
    p0: np.ndarray,
    d0: np.ndarray,
    p1: np.ndarray,
    d1: np.ndarray,
    radius: float,
) -> "tuple[_Arc, float, _Arc] | None":
    """Solve for the shortest arc-straight-arc (Dubins CSC) path at a fixed radius.

    Contract: the path starts at *p0* traveling along *d0* and ends at *p1*
    traveling along **−d1** (outward port normals; the route plugs head-on
    into the destination port, matching `route0` and `_solve_circular`).

    All four turn-sense combinations are evaluated: same-sense pairs (LSL/RSR)
    connect along the outer tangent (length |c1 − c0|); opposite-sense pairs
    (LSR/RSL) along the inner tangent (length sqrt(|c1 − c0|² − 4r²), which
    requires |c1 − c0| ≥ 2r).  Every candidate is verified by forward
    simulation before being considered, and the shortest verified path is
    returned as ``(arc1, straight_length, arc2)``, or ``None`` if nothing
    verifies (degenerate inputs such as coincident ports).
    """
    r = float(radius)
    e1 = -np.asarray(d1, float)  # arrival travel direction
    scale = max(float(np.linalg.norm(p1 - p0)), r)

    candidates = []
    for s0 in (1.0, -1.0):
        for s1 in (1.0, -1.0):
            c0 = p0 + s0 * r * _perp_ccw(d0)
            c1 = p1 + s1 * r * _perp_ccw(e1)
            L = c1 - c0
            L_len = float(np.linalg.norm(L))
            if L_len < 1e-9:
                if s0 == s1:  # same circle → single arc, no straight
                    a1 = _directed_angle_deg(p0 - c0, p1 - c0, s0 > 0)
                    candidates.append([("arc", a1, r), ("straight", 0.0), ("arc", 0.0, r)])
                continue
            L_unit = L / L_len
            if s0 == s1:
                # Outer tangent: straight runs parallel to the center line.
                tangent_dirs = [L_unit]
            else:
                # Inner tangent: crosses between the circles.
                if L_len < 2.0 * r - 1e-9:
                    continue
                phi = float(np.arcsin(np.clip(2.0 * r / L_len, -1.0, 1.0)))
                tangent_dirs = [_rotate2d(L_unit, phi), _rotate2d(L_unit, -phi)]
            for t in tangent_dirs:
                tp0 = c0 - s0 * r * _perp_ccw(t)   # leave circle 0 traveling t
                tp1 = c1 - s1 * r * _perp_ccw(t)   # enter circle 1 traveling t
                seg = tp1 - tp0
                seg_len = float(np.linalg.norm(seg))
                if seg_len > 1e-9:
                    if float(seg @ t) < 0:
                        continue  # tangent points ordered against travel
                    if abs(seg[0] * t[1] - seg[1] * t[0]) > 1e-6 * seg_len:
                        continue  # wrong inner-tangent branch
                a1 = _directed_angle_deg(p0 - c0, tp0 - c0, s0 > 0)
                a2 = _directed_angle_deg(tp1 - c1, p1 - c1, s1 > 0)
                candidates.append([("arc", a1, r), ("straight", seg_len), ("arc", a2, r)])

    best, best_len = None, np.inf
    for segs in candidates:
        if not _verified(p0, d0, segs, p1, e1, scale):
            continue
        length = _segments_length(segs)
        if length < best_len:
            best_len = length
            best = (_Arc(segs[0][1], r), segs[1][1], _Arc(segs[2][1], r))
    return best


def _is_facing_collinear(p0, d0, p1, d1) -> bool:
    """True when the ports face each other along one line (or coincide), so a
    plain straight is the exact route."""
    D = p1 - p0
    dist = float(np.linalg.norm(D))
    if dist < 1e-9:
        return True
    return bool(np.dot(d0 + d1, d0 + d1) < 1e-6 and 1.0 - np.dot(D / dist, d0) < 1e-6)


def _warn_if_route_misses(component, port2, *, what, tol=0.005):
    """Warn when the placed route's ``o2`` does not land on *port2*.

    Guards against bend factories whose endpoints deviate from the solved
    arc floorplan (e.g. ``bend_euler(..., with_arc_floorplan=False)``) and
    against solver regressions; 5 nm covers grid-snap accumulation.
    """
    err = float(np.linalg.norm(np.array(component.ports["o2"].center) - np.array(port2.center)))
    if err > tol:
        warnings.warn(
            f"{what}: route ends {err:.4f} um away from port2 "
            f"{tuple(np.round(port2.center, 4))}; the bend factory may not "
            "match the solved arc floorplan",
            stacklevel=3,
        )


# gdsfactory drawing helpers

def _decide_widths(width1, width2, routing_width, *, what):
    """Shared width/taper decision used by the arc and spline routers.

    Returns ``(tapering, routing_width)``.  When the two end widths differ the
    route must be tapered along its whole length: *tapering* is ``True``, a
    warning is emitted, and *routing_width* is dropped (a port-to-port taper and
    a wide-straight section cannot be combined).  When they match, *tapering* is
    ``False`` and *routing_width* is returned unchanged.
    """
    tapering = not np.isclose(width1, width2)
    if tapering:
        warnings.warn(
            f"{what}: port widths differ ({width1:g} != {width2:g}); "
            "tapering the width along the path",
            stacklevel=3,
        )
        routing_width = None
    return tapering, routing_width


def _centerline_path(arcs: "list[_Arc]", straight_len: float) -> gf.Path:
    """Concatenate the solved arcs + optional straight into one centerline Path.

    Euler arcs use ``use_eff=True`` so their effective radius matches the
    arc-floorplan bend the solvers assume.  Used for the tapering case, where the
    whole path is extruded with a width transition.
    """
    segs: list[gf.Path] = []
    for i, arc in enumerate(arcs):
        if abs(arc.angle_deg) > 1e-9:
            segs.append(gf.path.euler(radius=arc.radius, angle=arc.angle_deg, use_eff=True))
        if i == 0 and straight_len > 1e-9:
            segs.append(gf.path.straight(straight_len))
    if not segs:
        return gf.path.straight(max(straight_len, 1e-6))
    path = segs[0]
    for s in segs[1:]:
        path = path + s
    return path


def _place_arcs(
    arcs: "list[_Arc]",
    straight_len: float,
    port1: Port,
    bend,
    *,
    width1: float,
    width2: float,
    routing_width: float = None,
    taper_length: float = 100.0,
    cross_section: CrossSectionSpec = None,
    layer=None,
    pathlength_list: list = None,
    what: str = "route",
) -> gf.Component:
    """Realize a solved arc/straight centerline with a width policy.

    Two modes, chosen by `_decide_widths`:

    * **uniform** (``width1 == width2``) — place each `_Arc` from the *bend*
      factory (so any bend may be used) chained with ``connect`` from *port1*;
      the straight is widened to *routing_width* (up-taper / flat / down-taper)
      when it is longer than ``2*taper_length``.
    * **tapering** (``width1 != width2``) — extrude the whole centerline with a
      ``gf.path.transition`` so the width runs smoothly from *width1* to *width2*
      along the arc(s)/straight (warns; *routing_width* is ignored).

    Returns a component anchored at *port1*, exposing ``o1`` (= port1) and ``o2``
    (route end).  The total centerline length is appended to *pathlength_list*.
    """
    tapering, routing_width = _decide_widths(width1, width2, routing_width, what=what)

    resolved = gf.get_cross_section(cross_section) if cross_section is not None else None

    def make_cs(w):
        return resolved.copy(width=w) if resolved is not None else gf.cross_section.cross_section(width=w, layer=layer)

    # --- tapering: one transition over the whole path (gdsfactory primitive) ---
    if tapering:
        path = _centerline_path(arcs, straight_len)
        transition = gf.path.transition(make_cs(width1), make_cs(width2), width_type="linear")
        c = gf.Component()
        ref = c.add_ref(gf.path.extrude_transition(path, transition))
        ref.connect("o1", port1)
        end_port = ref.ports["o2"].copy()
        c.flatten()
        c.add_port("o1", port=port1)
        c.add_port("o2", port=end_port)
        c.info["length"] = float(path.length())
        if pathlength_list is not None:
            pathlength_list.append(float(path.length()))
        return c

    # --- uniform width: place bend components (+ optional routing-width straight) ---
    wb = width1
    c = gf.Component()
    cursor = port1
    total = 0.0

    def chain(comp, off_grid=False):
        nonlocal cursor
        ref = c.add_ref_off_grid(comp) if off_grid else c.add_ref(comp)
        ref.connect("o1", cursor)
        cursor = ref.ports["o2"]
        return ref

    def place_bend(arc):
        nonlocal total
        if abs(arc.angle_deg) < 1e-6:
            return
        comp = gf.get_component(bend, angle=arc.angle_deg, radius=arc.radius, cross_section=make_cs(wb))
        chain(comp, off_grid=True)
        try:
            total += float(comp.info.length)
        except (AttributeError, TypeError, KeyError):
            total += abs(np.deg2rad(arc.angle_deg)) * arc.radius

    def taper(w_a, w_b, length):
        return gf.path.extrude_transition(
            gf.path.straight(length), gf.path.transition(make_cs(w_a), make_cs(w_b), width_type="linear"))

    def straight(length, w):
        return gf.path.extrude(gf.path.straight(length), cross_section=make_cs(w))

    def place_straight(length):
        nonlocal total
        if length <= 1e-9:
            return
        if (routing_width is not None and taper_length is not None
                and not np.isclose(routing_width, wb) and length > 2 * taper_length):
            chain(taper(wb, routing_width, taper_length))
            chain(straight(length - 2 * taper_length, routing_width))
            chain(taper(routing_width, wb, taper_length))
        else:
            chain(straight(length, wb))
        total += length

    if arcs:
        for i, arc in enumerate(arcs):
            place_bend(arc)
            if i == 0:
                place_straight(straight_len)
    else:
        place_straight(straight_len)

    # All-angle bends are placed as off-grid virtual instances that get_polygons /
    # dbbox don't see; flatten realizes them as ordinary polygons (matching the
    # old extruded-path behavior) so the route is measurable and self-contained.
    end_port = cursor.copy()
    c.flatten()
    c.add_port("o1", port=port1)
    c.add_port("o2", port=end_port)
    c.info["length"] = float(total)
    if pathlength_list is not None:
        pathlength_list.append(total)
    return c


# Public path-planner API

def connect_circular(
    port1: Port,
    port2: Port,
    cross_section: CrossSectionSpec = None,
    min_radius: float = 0.0,
    bend=gf.components.bend_euler_all_angle,
    pathlength_list: list = None,
) -> gf.Component:
    """Route *port1* to *port2* using two equal-radius arcs of *bend*.

    ``_solve_circular`` computes the shared radius so the path departs *port1*
    and arrives at *port2* with matching tangent directions.  Each arc is
    realized by placing a *bend* component at the solved angle/radius (see
    `_place_arcs`), so any bend factory may be used.  When the ports are
    collinear and opposing a straight waveguide is used instead.

    If the two ports have different widths the route width is tapered smoothly
    along the arcs (a warning is emitted), so the route still arrives at
    *port2*'s width.  (For a wide routing-width section use ``connect_ata`` or
    ``route0``, which have a straight to widen.)

    Parameters
    ----------
    port1, port2 : Port
        Departure and arrival ports.
    cross_section : CrossSectionSpec, optional
        Cross-section for the arcs.  ``None`` inherits width and layer from *port1*.
    min_radius : float
        Reject arc solutions with |R| below this value.
    bend : callable
        Bend factory called as ``bend(angle=, radius=, ...)``.
        Defaults to ``gf.components.bend_euler_all_angle``.
    pathlength_list : list, optional
        If provided, the route centerline length is appended.

    Returns
    -------
    gf.Component
    """
    p0 = np.array(port1.center, float)
    d0 = get_direction(port1)
    p1 = np.array(port2.center, float)
    d1 = get_direction(port2)

    arcs = _solve_circular(p0, d0, p1, d1, min_radius)
    straight_len = 0.0
    if arcs is None:
        # None is only a straight line for collinear *facing* ports (or
        # coincident ports); anything else means no two-arc solution exists
        # (e.g. back-to-back collinear ports) and must not be silently drawn.
        if not _is_facing_collinear(p0, d0, p1, d1):
            raise ValueError(
                "connect_circular: no two-equal-arc solution for these ports "
                f"(port1 at {tuple(np.round(p0, 3))} facing {port1.orientation:g}°, "
                f"port2 at {tuple(np.round(p1, 3))} facing {port2.orientation:g}°); "
                "try connect_ata / connect(..., method='ata')"
            )
        straight_len = float(np.linalg.norm(p1 - p0))

    c = _place_arcs(
        arcs or [], straight_len, port1, bend,
        width1=port1.width, width2=port2.width,
        cross_section=cross_section, layer=port1.layer,
        pathlength_list=pathlength_list, what="circular",
    )
    _warn_if_route_misses(c, port2, what="circular")
    return c


def connect_ata(
    port1: Port,
    port2: Port,
    radius: float,
    cross_section: CrossSectionSpec = None,
    bend=gf.components.bend_euler_all_angle,
    routing_width: float = None,
    taper_length: float = 100.0,
    pathlength_list: list = None,
) -> gf.Component:
    """Route *port1* to *port2* via arc-tangent-arc at a fixed bend *radius*.

    ``_solve_ata`` evaluates all four left/right combinations and selects the
    shortest path.  The two arcs (with an optional straight between them) are
    realized by placing *bend* components at the solved angles (see
    `_place_arcs`), so any bend factory may be used.

    Width policy (same as `route0`): when *routing_width* is given and the two
    ports share a width, the middle straight is widened to it (taper / flat /
    taper).  When the ports have different widths the width is tapered smoothly
    along the path instead (a warning is emitted).

    Parameters
    ----------
    port1, port2 : Port
        Departure and arrival ports.
    radius : float
        Bend radius for both arcs.
    cross_section : CrossSectionSpec, optional
        Cross-section for the arcs/straight.  ``None`` inherits width and layer
        from *port1*.
    bend : callable
        Bend factory called as ``bend(angle=, radius=, ...)``.
        Defaults to ``gf.components.bend_euler_all_angle``.
    routing_width : float, optional
        Width of the widened middle straight (requires equal port widths).
    taper_length : float
        Length of each width taper.
    pathlength_list : list, optional
        If provided, the route centerline length is appended.

    Returns
    -------
    gf.Component
    """
    p0 = np.array(port1.center, float)
    d0 = get_direction(port1)
    p1 = np.array(port2.center, float)
    d1 = get_direction(port2)

    result = _solve_ata(p0, d0, p1, d1, radius)

    if result is None:
        if not _is_facing_collinear(p0, d0, p1, d1):
            raise ValueError(
                "connect_ata: no arc-straight-arc solution for these ports "
                f"(port1 at {tuple(np.round(p0, 3))} facing {port1.orientation:g}°, "
                f"port2 at {tuple(np.round(p1, 3))} facing {port2.orientation:g}°) "
                f"at radius {radius:g}"
            )
        arcs, straight_len = [], float(np.linalg.norm(p1 - p0))
    else:
        arc1, straight_len, arc2 = result
        arcs = [arc1, arc2]

    c = _place_arcs(
        arcs, straight_len, port1, bend,
        width1=port1.width, width2=port2.width,
        routing_width=routing_width, taper_length=taper_length,
        cross_section=cross_section, layer=port1.layer,
        pathlength_list=pathlength_list, what="ata",
    )
    _warn_if_route_misses(c, port2, what="ata")
    return c


def _taper_to_width(port, target_width, taper_length, component, pathlength_list=None):
    """Taper *port* to *target_width* over *taper_length*, returning the inner port.

    No-op (returns *port* unchanged) when *target_width* is ``None`` or already
    equal.  Otherwise draws the taper into *component* via `extend` and returns
    the new port, which sits *taper_length* ahead and carries *target_width*.
    """
    if target_width is None or np.isclose(target_width, port.width):
        return port
    return extend(port, distance=taper_length, new_width=target_width,
                  add_to_component=component, pathlength_list=pathlength_list)


def _taper_to_common_width(port1, port2, taper_length, component, pathlength_list=None):
    """Bring two unequal-width ports to a common (smaller) width with a straight taper.

    The wider port is tapered down to ``min(width)`` over *taper_length* (drawn
    into *component*) so the route between the returned inner ports runs at a
    single, uniform width and the bends stay straight-tapered rather than
    width-varying.  No-op (ports returned unchanged) when the widths already
    match or *taper_length* is ``None`` — then the caller routes the differing
    widths directly and the width is tapered along the curve instead.
    """
    if taper_length is None or np.isclose(port1.width, port2.width):
        return port1, port2
    w = min(port1.width, port2.width)
    return (_taper_to_width(port1, w, taper_length, component, pathlength_list),
            _taper_to_width(port2, w, taper_length, component, pathlength_list))


def connect(
    port1: Port,
    port2: Port,
    method: str = "route0",
    bend=gf.components.bend_euler_all_angle,
    bend_width: float = None,
    routing_width: float = None,
    taper_length: float = 100.0,
    radius: float = 100.0,
    cross_section: CrossSectionSpec = None,
    add_to_component: "gf.Component | None" = None,
    pathlength_list: list = None,
) -> gf.Component:
    """Unified router: connect two ports with up to three waveguide widths.

    A thin dispatcher over the existing routers (`route0`, `connect_ata`,
    `connect_circular`, `route`) that adds a uniform width policy:

    * **port widths** — each port is tapered to *bend_width* over *taper_length*
      before routing, so the body runs at a single-mode bend width regardless of
      the ports' widths;
    * **bend width** — *bend_width* (single mode), carried through every bend;
    * **routing width** — *routing_width* widens a long straight (``route0`` and
      ``"ata"``).  ``"circular"`` (abutting arcs) and ``"spline"`` have no
      straight, so it is ignored there with a warning.

    When *bend_width* is ``None`` and the two ports differ in width, the width is
    matched with a straight taper down to the smaller width before routing (when
    *taper_length* is set), so the bends run uniform.  Pass ``taper_length=None``
    to taper the width along the arc/spline curve instead (with a warning).

    Parameters
    ----------
    port1, port2 : Port
        Endpoints.
    method : str
        ``"route0"`` | ``"ata"`` | ``"circular"`` | ``"spline"``.
    bend : callable
        Bend factory forwarded to the chosen router.
    bend_width : float, optional
        Single-mode width through bends; ``None`` keeps the port widths.
    routing_width : float, optional
        Wide width on long straights (``route0`` and ``ata``).
    taper_length : float or None
        Straight-taper length for the port/width tapers.  ``None`` skips straight
        tapers and tapers unequal widths along the arc/spline curve instead.
    radius : float
        Bend radius (``ata`` and ``route0``) / smoothing radius (``spline``).
    cross_section : CrossSectionSpec, optional
        Base cross-section; its width is replaced by *bend_width* for the body.
    add_to_component : gf.Component, optional
        If provided, the finished route is referenced into this component
        (the route Component is still returned).
    pathlength_list : list, optional
        If provided, the total route length (tapers + body) is appended.

    Returns
    -------
    gf.Component
        Geometry anchored at *port1*, exposing ``o1``/``o2`` at the original ports.
    """
    if method not in ("route0", "ata", "circular", "spline"):
        raise KeyError(f"unknown method {method!r}; expected route0/ata/circular/spline")
    if taper_length is None and (bend_width is not None or routing_width is not None):
        raise ValueError(
            "taper_length=None (taper along the curve) cannot be combined with "
            "bend_width or routing_width, which both need straight tapers"
        )

    c = gf.Component()
    pl: list = []

    p1 = _taper_to_width(port1, bend_width, taper_length, c, pl)
    p2 = _taper_to_width(port2, bend_width, taper_length, c, pl)

    # Without a forced bend width, match unequal port widths with a straight
    # taper down to the smaller width before routing (taper_length set), so the
    # bends run uniform; taper_length=None instead tapers along the curve.
    if bend_width is None:
        p1, p2 = _taper_to_common_width(p1, p2, taper_length, c, pl)

    bend_cs = cross_section
    if cross_section is not None and bend_width:
        # Resolve specs (e.g. "strip") to a CrossSection before overriding width.
        bend_cs = gf.get_cross_section(cross_section).copy(width=bend_width)

    # routing_width widens a long straight, so it only applies where there is one
    # (route0 and ata); circular (two abutting arcs) and spline have none.
    if routing_width is not None and method in ("circular", "spline"):
        warnings.warn(
            f"routing_width has no straight to widen for method={method!r}; ignored",
            stacklevel=2,
        )

    if method == "route0":
        # route0 always uses straight tapers (no along-curve mode), so fall back
        # to its default length when taper_length is None.
        route0(c, p1, p2, routing_width=routing_width,
               taper_length=100.0 if taper_length is None else taper_length,
               bend=partial(bend, radius=radius), pathlength_list=pl)
    elif method == "ata":
        c.add_ref(connect_ata(p1, p2, radius=radius, cross_section=bend_cs, bend=bend,
                              routing_width=routing_width, taper_length=taper_length, pathlength_list=pl))
    elif method == "circular":
        c.add_ref(connect_circular(p1, p2, cross_section=bend_cs, bend=bend, pathlength_list=pl))
    elif method == "spline":
        c.add_ref(route(p1, p2, radius=radius, pathlength_list=pl))

    c.add_port("o1", port=port1)
    c.add_port("o2", port=port2)
    c.info["length"] = float(sum(pl))
    if pathlength_list is not None:
        pathlength_list.append(float(sum(pl)))
    if add_to_component is not None:
        add_to_component.add_ref(c)
    return c
