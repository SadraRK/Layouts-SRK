"""
Utility functions for routing waveguides between gdsfactory ports.

Provides geometric helpers (get_vector, get_intersection), single-step
routing primitives (extend, bend_towards and its cardinal/relative wrappers),
and two higher-level routers (route0 for angle-matched routes, route for
smooth spline routes).

Higher-level path planners (accept gdsfactory Ports, return gf.Component):

* ``connect_circular`` — two equal-radius circular arcs sharing a common
  tangent point (ported from pGDS/primitives.cpp CIRCULAR case).
* ``connect_ata`` — arc-tangent-arc with a fixed bend radius; evaluates all
  four left/right combinations and returns the shortest path (ported from
  pGDS::connectThickenShortestDistance geometry).

Path geometry is solved by private helpers ``_solve_circular`` /
``_solve_ata`` (pure NumPy, no gdsfactory dependency) and then realized with
``_place_bend`` / ``_place_straight``.
"""
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.port import Port
from gdsfactory.typings import ComponentSpec, CrossSectionSpec


def _port_with_width(port, width):
    """Return a new Port identical to *port* but with *width* replaced."""
    return Port(
        name=port.name,
        center=port.center,
        width=width,
        orientation=port.orientation,
        layer=port.layer,
    )


def _port_flipped(port):
    """Return a copy of *port* with orientation rotated 180°."""
    p = port.copy()
    p.orientation = (p.orientation + 180) % 360
    return p


def extend(
    port: Port,
    distance: float = 10,
    new_width: float = None,
    add_to_component: "gf.Component | None" = None,
    cross_section: CrossSectionSpec = None,
    pathlength_list: list = None,
) -> Port:
    """Return a new port displaced from *port* by *distance* along its orientation.

    The new port center is ``port.center + distance * [cos(θ), sin(θ)]`` where
    θ is ``port.orientation`` in degrees.  Negative *distance* moves the port
    backwards (against its orientation).  Orientation and layer are preserved.

    Parameters
    ----------
    port : Port
        Source port to extend from.
    distance : float
        Displacement along the port orientation.
    new_width : float, optional
        Width of the returned port.  Defaults to ``port.width``.
    add_to_component : gf.Component, optional
        If provided, a straight waveguide segment connecting the two port
        positions is added to this component.
    cross_section : CrossSectionSpec, optional
        Cross-section used when drawing into *add_to_component*.  When
        ``None`` a simple filled quad is used.
    pathlength_list : list, optional
        If provided, *distance* is appended so callers can accumulate total
        path length.

    Returns
    -------
    Port
        A new port at the extended position.
    """
    dv = distance * np.array([np.cos(np.deg2rad(port.orientation)), np.sin(np.deg2rad(port.orientation))])
    # new_port = port.copy()
    # new_port.center = port.center + dv
    if new_width is None:
        new_width = port.width
    #     # new_port.width = new_width
    #     new_port.set_width(new_width)
    #     new_port.

    new_port = Port(
        name=port.name,
        center=port.center + dv,
        width=new_width,
        orientation=port.orientation,
        layer=port.layer,
    )

    if add_to_component is not None:
        # old_port_rotated = port.copy()
        new_port_rotated = new_port.copy()
        # new_port_rotated.rotate(180)
        # old_port_rotated.rotate(180)
        if cross_section is None:
            gf.routing.route_quad(add_to_component, port, new_port_rotated, layer=new_port.layer)
        else:
            # cross_section.
            path = gf.path.Path([port.center, new_port.center])
            extruded = gf.path.extrude(path, cross_section=cross_section)
            r = add_to_component.add_ref(extruded)
            r.connect("o1", port)
            # add_to_component.add_ref(gf.routing.route_quad(port, new_port_rotated, cross_section=cross_section))

    if pathlength_list is not None:
        pathlength_list.append(distance)

    return new_port

def bend_towards(
    port: Port,
    orientation: float = 0,
    bend=partial(gf.components.bend_euler_all_angle, radius=200),
    direction_override: int = 0,
    add_to_component: "gf.Component | None" = None,
    cross_section: CrossSectionSpec = None,
    pathlength_list: list = None,
) -> "Port | gf.Component":
    """Bend a port to face *orientation* and return the output port.

    Inserts a bend component into *add_to_component* (creating a temporary
    ``gf.Component`` if none is provided) and returns the output port after
    the bend.  The output port preserves the input port's name.

    If the port already faces *orientation* (modulo 360°) the input port is
    returned unchanged and no geometry is added.

    Parameters
    ----------
    port : Port
        Input port before the bend.
    orientation : float
        Target orientation in degrees (0 = east, 90 = north, 180 = west,
        270 = south).
    bend : callable
        Factory that produces a bend component when called with ``angle``,
        ``width`` / ``cross_section``, and ``layer``.  Passing a scalar
        raises ``ValueError``.
    direction_override : int
        When non-zero, forces the turn direction (+1 left / CCW, -1 right /
        CW) instead of computing it automatically from *orientation*.
    add_to_component : gf.Component, optional
        Component to add the bend geometry to.  If ``None`` a new
        ``gf.Component`` is created internally.
    cross_section : CrossSectionSpec, optional
        Cross-section for the bend.  When ``None`` the port's ``width`` and
        ``layer`` are used directly.
    pathlength_list : list, optional
        If provided, the arc length of the bend is appended.

    Returns
    -------
    Port
        Output port after the bend, with the same name as the input port.

    Raises
    ------
    ValueError
        If *bend* is a scalar rather than a component factory.
    """
    # print(port.name, port.orientation, "->", orientation)
    dv1_perp = np.array([-np.sin(np.deg2rad(port.orientation)), np.cos(np.deg2rad(port.orientation))])
    if direction_override:
        direction = direction_override
    else:
        dv2 = np.array([np.cos(np.deg2rad(orientation)), np.sin(np.deg2rad(orientation))])
        direction = -1 if (np.sum(dv1_perp * dv2) > 0) else 1

    if np.mod(orientation, 360) == np.mod(port.orientation, 360):
        return port

    if np.isscalar(bend):
        raise ValueError("bend must be a component function")
        # Calculate the new position of the port after bending
        bend_center = port.center + direction * bend * dv1_perp
        new_position = bend_center + direction * bend * np.flip(dv2)

        new_port = port.copy()
        new_port.center = new_position
        new_port.orientation = orientation
    else:
        angle = np.mod(180 + port.orientation - orientation, 360) - 180

        # if direction != np.sign(angle):
        #     angle = -angle

        if cross_section is None:
            extruded = gf.get_component(bend, angle=angle, width=port.width, layer=port.layer)
        else:
            extruded = gf.get_component(bend, angle=angle, cross_section=cross_section)

        # extruded.get_polygons()
        # print(extruded.get_polygons().keys())

        # distance = extruded.get_polygons()[1]/2 - port.width
        distance = 0

        if add_to_component is None:
            add_to_component = gf.Component()
            # add_to_component.add_port(
            #     port.
            # )

        if add_to_component is not None:
            # print(angle, bend, add_to_component)
            b = add_to_component.add_ref_off_grid(
                extruded
                # gf.get_component(bend, angle=angle, width=port.width, layer=port.layer)
            )
            b.connect("o2", port)
            new_port = b.ports["o1"].copy()
            new_port.name = port.name
            # new_port.center = b.ports["o2"].center

            # add_to_component.add_ref(gf.components.rectangle(
            #     size=(50,50),
            #     centered=True,
            #     layer=100
            # )).move(port.center)
            # add_to_component.add_ref(gf.components.rectangle(
            #     size=(50,50),
            #     centered=True,
            #     layer=101
            # )).move(new_port.center)

            # intersection = get_intersection(port, new_port)
            # if intersection is not None:
            #     add_to_component.add_ref(gf.components.rectangle(
            #         size=(50,50),
            #         centered=True,
            #         layer=102
            #     )).move(intersection)

        if pathlength_list is not None:
            pathlength_list.append(distance)

    return new_port

def bend_west(port: Port, **kwargs) -> Port:
    """Bend *port* to face west (180°). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=180, **kwargs)

def bend_east(port: Port, **kwargs) -> Port:
    """Bend *port* to face east (0°). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=0, **kwargs)

def bend_north(port: Port, **kwargs) -> Port:
    """Bend *port* to face north (90°). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=90, **kwargs)

def bend_south(port: Port, **kwargs) -> Port:
    """Bend *port* to face south (270°). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=-90, **kwargs)

def bend_by(port: Port, angle: float = 90, **kwargs) -> Port:
    """Bend *port* by a relative *angle* (degrees, CCW positive).

    Parameters
    ----------
    port : Port
        Input port.
    angle : float
        Signed turning angle in degrees.  Positive values turn CCW (left),
        negative values turn CW (right).
    **kwargs
        Forwarded to `bend_towards`.

    Returns
    -------
    Port
        Output port after the relative bend.
    """
    return bend_towards(port, orientation=port.orientation + angle, **kwargs)

smoothing = gf.path.smooth

def get_intersection(
    port1 : Port,
    port2 : Port,
):
    """Return the point where the two ports' center lines intersect.

    Each port defines a ray starting at its center and going in the direction
    of its orientation.  The intersection of the two infinite lines through
    those rays is returned.

    Parameters
    ----------
    port1 : Port
        First port.
    port2 : Port
        Second port.

    Returns
    -------
    numpy.ndarray or None
        ``(x, y)`` intersection point, or ``None`` if the lines are parallel
        (determinant smaller than 1e-6).
    """
    x1, y1 = port1.center
    x2, y2 = port2.center
    theta1 = np.deg2rad(port1.orientation)
    theta2 = np.deg2rad(port2.orientation)

    # Line 1: (x1, y1) + t1 * (cos(theta1), sin(theta1))
    # Line 2: (x2, y2) + t2 * (cos(theta2), sin(theta2))

    A = np.array([
        [np.cos(theta1), -np.cos(theta2)],
        [np.sin(theta1), -np.sin(theta2)]
    ])
    b = np.array([x2 - x1, y2 - y1])

    if np.abs(np.linalg.det(A)) < 1e-6:
        return None

    t = np.linalg.solve(A, b)
    t1 = t[0]
    intersection_point = port1.center + t1 * np.array([np.cos(theta1), np.sin(theta1)])

    return intersection_point

def get_vector(port: Port) -> np.ndarray:
    """Return the unit direction vector for *port*'s orientation.

    Parameters
    ----------
    port : Port
        Port whose orientation is used.

    Returns
    -------
    numpy.ndarray
        ``[cos(θ), sin(θ)]`` where θ is ``port.orientation`` in degrees.
    """
    return np.array([np.cos(np.deg2rad(port.orientation)), np.sin(np.deg2rad(port.orientation))])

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
    """
    distance = 0

    # dport = get_vector(port2) - get_vector(port1)
    dport = np.array(port2.center) - np.array(port1.center)
    dport /= np.linalg.norm(dport)

    colinear = (
        np.abs(dport.dot(get_vector(port1))) > 0.99 and
        np.abs(dport.dot(get_vector(port2))) > 0.99
    )

    # print("ROUTE0")
    # print(port1)
    # print(port2)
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

    # if port1.width == port2.width and routing_width is not None:
    #     if L1 > 2*taper_length + L_bend:
    #         port1 = extend(port1, distance=taper_length, new_width=routing_width, add_to_component=component)
    #         port1_bend = extend(port1_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)
        # component.add_ref(gf.routing.route_quad(port1, port2, layer=port1.layer))
        gf.routing.route_quad(component, port1, port2, layer=port1.layer)


        if pathlength_list is not None:
            pathlength_list.append(distance)

        return
    if np.isclose(port1.orientation, port2.orientation):
        raise NotImplementedError("NotImplemented")

    # if routing_width is not None:
    #     if routing_width != port1.width:
    #         port1 = extend(
    #             port1,
    #             distance=taper_length,
    #             new_width=routing_width,
    #             add_to_component=component
    #         )
    #     if routing_width != port2.width:
    #         port2 = extend(
    #             port1,
    #             distance=taper_length,
    #             new_width=routing_width,
    #             add_to_component=component
    #         )

    kwargs.pop("add_to_component", None)
    port12 = bend_towards(port1, orientation=180+port2.orientation, **kwargs) # , add_to_component=component
    # print(port1.orientation, 180+port2.orientation)
    bend_intersection = get_intersection(port1, port12)
    # print(bend_intersection)

    if bend_intersection is None:
        return


    L_bend = np.sum(get_vector(port1) * (bend_intersection - port1.center))

    if L_bend < 0:
        raise ValueError("Cannot bend backwards! Something went wrong.")

    intersection = get_intersection(port1, port2)

    if intersection is None:
        raise RuntimeError("TODO")

    L1 = np.sum(get_vector(port1) * (intersection - port1.center))
    L2 = np.sum(get_vector(port2) * (intersection - port2.center))


    if min(L1, L2) < L_bend:
        # print(port1.name, port2.name, L1, L2, L_bend)
        component.add_ref(gf.components.rectangle(
            size=(50,50),
            centered=True,
            layer=200
        )).move(intersection)
        port12 = bend_towards(port1, orientation=180+port2.orientation, add_to_component=component, **kwargs) #
        return
        # raise ValueError(f"Cannot bend backwards! Something went wrong. {(L1, L2,
        # L_bend)}")

    port1_bend =  port1.copy()
    port1_bend.center = port1.center + (L1 - L_bend) * get_vector(port1)
    port1_bend0 = port1_bend.copy()
    port2_bend = port2.copy()
    port2_bend.center = port2.center + (L2 - L_bend) * get_vector(port2)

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

    # print(distance, L1, L2)

    # print("DISTANCE", distance)

    if pathlength_list is not None:
        pathlength_list.append(distance)

    if port1.width == port2.width and routing_width is not None:
        if L1 > 2*taper_length + L_bend:
            port1 = extend(port1, distance=taper_length, new_width=routing_width, add_to_component=component)
            port1_bend = extend(port1_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)
        if L2 > 2*taper_length + L_bend:
            port2 = extend(port2, distance=taper_length, new_width=routing_width, add_to_component=component)
            port2_bend = extend(port2_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)

    # component.add_ref(gf.routing.route_quad(port1, port1_bend, layer=port1.layer))
    # component.add_ref(gf.routing.route_quad(port2_bend, port2, layer=port2.layer))
    gf.routing.route_quad(component, port1, port1_bend, layer=port1.layer)
    gf.routing.route_quad(component, port2_bend, port2, layer=port2.layer)

def route(
    port1 : Port,
    port2 : Port,
    smoothing=smoothing,
):
    """Create a smooth spline waveguide component connecting *port1* to *port2*.

    Builds a four-point control polygon whose tangents at each end match the
    port orientations, then calls *smoothing* (``gf.path.smooth`` by default)
    to produce a path with continuous curvature.  The resulting path is
    extruded using *port1*'s width and layer.

    The approach control point near *port2* is placed in the direction
    *opposite* to ``port2.orientation`` so the spline arrives at *port2*
    tangentially from outside the component (i.e. the path exits in the
    direction of ``port2.orientation``).

    Parameters
    ----------
    port1 : Port
        Starting port.  The route exits in the direction of
        ``port1.orientation``.
    port2 : Port
        Ending port.  The route arrives so the waveguide exits in the
        direction of ``port2.orientation``.
    smoothing : callable
        Path-smoothing function with the signature
        ``smoothing(points, radius) -> gf.Path``.  Defaults to
        ``gf.path.smooth``.

    Returns
    -------
    gf.Component
        Extruded waveguide component.
    """
    # c = gf.Component()
    # if port1.width != port2.width:
    #     raise RuntimeError("TODO: taper")
    # if port1.layer != port2.layer:
    #     raise RuntimeError("TODO: layer")

    R = 100

    p1 = np.array(port1.center, dtype=float)
    p2 = np.array(port2.center, dtype=float)
    d1 = np.array([np.cos(np.deg2rad(port1.orientation)), np.sin(np.deg2rad(port1.orientation))])
    d2 = np.array([np.cos(np.deg2rad(port2.orientation)), np.sin(np.deg2rad(port2.orientation))])

    D = p2 - p1
    dist = np.linalg.norm(D)

    # Collinear opposing: d1 = -d2 and p1,p2 lie on the d1 ray → straight path.
    collinear_opposing = (
        np.dot(d1 + d2, d1 + d2) < 1e-6
        and dist > 1e-9
        and abs(D[0] * d1[1] - D[1] * d1[0]) / dist < 0.01
    )

    if collinear_opposing or dist < 1e-9:
        path = smoothing(points=[p1, p2], radius=R)
    else:
        # arm = dist/3 keeps both control-polygon bends gentle enough that
        # smooth() can always fit the chosen radius R.
        arm = dist / 3.0
        c1 = p1 + arm * d1
        c2 = p2 - arm * d2
        path = smoothing(points=[p1, c1, c2, p2], radius=R, bend=gf.path.arc)

    cross_section = None

    if cross_section is None:
        return gf.path.extrude(path, width=port1.width, layer=port1.layer)
    else:
        return gf.path.extrude(path, cross_section=cross_section)


# ---------------------------------------------------------------------------
# Path planners: pure-geometry solvers + gdsfactory drawing helpers
# Ported from pGDS/primitives.cpp
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class _Arc:
    """Parameters for a single circular arc segment."""
    angle_deg: float  # signed: positive = CCW, negative = CW
    radius: float     # always positive


# --- Pure-geometry helpers (no gdsfactory) ----------------------------------

def _perp_ccw(v: np.ndarray) -> np.ndarray:
    """90° CCW rotation: [x, y] → [−y, x]."""
    return np.array([-v[1], v[0]])


def _rotate2d(v: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a 2D vector by *angle* radians CCW."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([v[0]*c - v[1]*s, v[0]*s + v[1]*c])


def _signed_arc_deg(
    c: np.ndarray,
    start_pt: np.ndarray,
    end_pt: np.ndarray,
    ccw: bool,
    choose_shortest: bool,
) -> float:
    """Signed subtended angle in degrees for an arc on circle *c*.

    Positive = CCW, negative = CW.  *choose_shortest* selects the ≤180°
    arc; False selects the >180° wrap-around.
    """
    u = start_pt - c
    v = end_pt - c
    ru, rv = np.linalg.norm(u), np.linalg.norm(v)
    if ru < 1e-12 or rv < 1e-12:
        return 0.0
    ang = np.arccos(np.clip(np.dot(u, v) / (ru * rv), -1.0, 1.0))
    abs_ang = ang if choose_shortest else (2 * np.pi - ang)
    return float(np.degrees(abs_ang)) * (1.0 if ccw else -1.0)


def _solve_circular(
    p0: np.ndarray,
    d0: np.ndarray,
    p1: np.ndarray,
    d1: np.ndarray,
    min_radius: float = 0.0,
) -> "list[_Arc] | None":
    """Solve for the two equal-radius arc path between two directed points.

    Returns a list of two ``_Arc`` specs (first arc then second arc), or
    ``None`` when the geometry degenerates to a straight line (collinear
    opposing ports) or no solution exists above *min_radius*.

    Both arcs share the same |R|.  The signed radius R is found via the
    constraint |ci − cf|² = 4R² where ci = p0 + perp_ccw(d0)·R and
    cf = p1 + perp_ccw(d1)·R.

    Parameters
    ----------
    p0, d0 : ndarray (2,)
        Start position and unit direction.
    p1, d1 : ndarray (2,)
        End position and unit direction.
    min_radius : float
        Reject candidates with |R| < min_radius.

    Returns
    -------
    list of _Arc or None
    """
    D = p1 - p0
    dist = np.linalg.norm(D)
    if dist < 1e-12:
        return None
    if np.dot(d0 + d1, d0 + d1) < 1e-6 and 1.0 - np.dot(D / dist, d0) < 1e-6:
        return None  # collinear opposing → straight line

    dp = _perp_ccw(d1) - _perp_ccw(d0)
    a_c = np.dot(dp, dp) - 4.0
    b_c = 2.0 * np.dot(dp, D)
    c_c = np.dot(D, D)

    disc = b_c**2 - 4.0 * a_c * c_c
    raw_roots: list[float] = []
    if abs(a_c) < 1e-12:
        if abs(b_c) > 1e-12:
            raw_roots = [-c_c / b_c]
    elif disc >= 0.0:
        sq = np.sqrt(disc)
        raw_roots = [(-b_c + sq) / (2 * a_c), (-b_c - sq) / (2 * a_c)]

    best_len = np.inf
    best: "list[_Arc] | None" = None

    for R_raw in raw_roots:
        for s in (1, -1):
            R = s * R_raw
            if abs(R) < 1e-9 or (min_radius > 0.0 and abs(R) < min_radius):
                continue
            ci = p0 + _perp_ccw(d0) * R
            cf = p1 + _perp_ccw(d1) * R
            m = (ci + cf) / 2.0
            if abs((ci - cf) @ (ci - cf) - 4.0 * R * R) > 1e-2 * max(1.0, R * R):
                continue
            ccw = R > 0
            cross0 = (p0 - ci)[0] * (m - ci)[1] - (p0 - ci)[1] * (m - ci)[0]
            choose0 = (cross0 >= 0) == (R > 0)
            cross1 = (m - cf)[0] * (p1 - cf)[1] - (m - cf)[1] * (p1 - cf)[0]
            choose1 = (cross1 >= 0) == (R > 0)
            a1 = _signed_arc_deg(ci, p0, m, ccw, choose0)
            a2 = _signed_arc_deg(cf, m, p1, ccw, choose1)
            arc_len = abs(R) * np.deg2rad(abs(a1) + abs(a2))
            if arc_len < best_len:
                best_len = arc_len
                best = [_Arc(a1, abs(R)), _Arc(a2, abs(R))]

    return best


def _solve_ata(
    p0: np.ndarray,
    d0: np.ndarray,
    p1: np.ndarray,
    d1: np.ndarray,
    radius: float,
) -> "tuple[_Arc, float, _Arc] | None":
    """Solve for the shortest arc-tangent-arc path at a fixed bend radius.

    Evaluates the four left/right combinations (ll, lr, rl, rr) and returns
    the shortest valid path as ``(arc1, straight_length, arc2)``, or ``None``
    if no solution exists.

    Same-side pairs use an internal tangent (length = sqrt(|L|²−4r²));
    opposite-side pairs use an external tangent (length = |L|).

    Parameters
    ----------
    p0, d0 : ndarray (2,)
        Start position and unit direction.
    p1, d1 : ndarray (2,)
        End position and unit direction.
    radius : float
        Fixed arc radius for both bends.

    Returns
    -------
    tuple (_Arc, float, _Arc) or None
    """
    r = float(radius)
    perp0 = _perp_ccw(d0)
    perp1 = _perp_ccw(d1)
    bl = p0 + r * perp0   # CCW center at start
    br = p0 - r * perp0   # CW  center at start
    el = p1 + r * perp1   # CCW center at end
    er = p1 - r * perp1   # CW  center at end

    best_len = np.inf
    best: "tuple[_Arc, float, _Arc] | None" = None

    for s0, c0, s1, c1 in [(+1, bl, +1, el),   # ll: same-side, internal tangent
                             (+1, bl, -1, er),   # lr: opposite,  external tangent
                             (-1, br, +1, el),   # rl: opposite,  external tangent
                             (-1, br, -1, er)]:  # rr: same-side, internal tangent
        L = c1 - c0
        L_len = np.linalg.norm(L)
        if L_len < 1e-9:
            continue
        L_unit = L / L_len
        same_side = (s0 == s1)
        if same_side:
            if L_len <= 2.0 * r + 1e-9:
                continue
            phi = np.arcsin(np.clip(2.0 * r / L_len, -1.0, 1.0))
            tangent_len = np.sqrt(max(0.0, L_len**2 - 4.0 * r**2))
            pcw_L = np.array([L_unit[1], -L_unit[0]])
            if s0 == +1:
                tpt0 = c0 + _rotate2d(pcw_L, +phi) * r
                tpt1 = c1 - _rotate2d(pcw_L, +phi) * r
            else:
                tpt0 = c0 - _rotate2d(pcw_L, -phi) * r
                tpt1 = c1 + _rotate2d(pcw_L, -phi) * r
        else:
            tangent_len = L_len
            tangent_perp = -s0 * _perp_ccw(L_unit)
            tpt0 = c0 + tangent_perp * r
            tpt1 = c1 + tangent_perp * r

        ccw0 = s0 > 0
        cross0 = (p0 - c0)[0] * (tpt0 - c0)[1] - (p0 - c0)[1] * (tpt0 - c0)[0]
        choose0 = (cross0 >= 0) == (s0 > 0)
        a1 = _signed_arc_deg(c0, p0, tpt0, ccw0, choose0)

        ccw1 = s1 > 0
        cross1 = (tpt1 - c1)[0] * (p1 - c1)[1] - (tpt1 - c1)[1] * (p1 - c1)[0]
        choose1 = (cross1 >= 0) == (s1 > 0)
        a2 = _signed_arc_deg(c1, tpt1, p1, ccw1, choose1)

        total_len = r * np.deg2rad(abs(a1) + abs(a2)) + tangent_len
        if total_len < best_len:
            best_len = total_len
            best = (_Arc(a1, r), tangent_len, _Arc(a2, r))

    return best


# --- gdsfactory drawing helpers ---------------------------------------------

def _build_path(arcs: "list[_Arc]", straight_len: float = 0.0) -> gf.Path:
    """Assemble Euler arc segments and an optional straight into a single Path.

    The straight is inserted between ``arcs[0]`` and ``arcs[1]`` (i.e. after
    the first arc slot, regardless of whether that arc has a non-zero angle).
    If all arc angles are zero the result is a pure straight of *straight_len*.
    """
    segments: list[gf.Path] = []
    for i, arc in enumerate(arcs):
        if abs(arc.angle_deg) > 1e-9:
            segments.append(gf.path.euler(radius=arc.radius, angle=arc.angle_deg))
        if i == 0 and straight_len > 1e-9:
            segments.append(gf.path.straight(length=straight_len))

    if not segments:
        return gf.path.straight(length=max(straight_len, 1e-6))

    result = segments[0]
    for seg in segments[1:]:
        result = result + seg
    return result


def _extrude_and_place(
    path: gf.Path,
    port1: Port,
    cross_section: CrossSectionSpec,
) -> gf.Component:
    """Extrude *path* with *cross_section* and position it to start at *port1*."""
    if cross_section is not None:
        extruded = gf.path.extrude(path, cross_section=cross_section)
    else:
        extruded = gf.path.extrude(path, width=port1.width, layer=port1.layer)
    c = gf.Component()
    ref = c.add_ref(extruded)
    ref.connect("o1", port1)
    return c


# --- Public path-planner API ------------------------------------------------

def connect_circular(
    port1: Port,
    port2: Port,
    cross_section: CrossSectionSpec = None,
    min_radius: float = 0.0,
) -> gf.Component:
    """Route *port1* to *port2* using two equal-radius Euler arcs.

    ``_solve_circular`` computes the shared radius so the path departs *port1*
    and arrives at *port2* with matching tangent directions.  The resulting
    two-arc path is extruded with *cross_section* (or *port1*'s width/layer
    when ``None``).  When the ports are collinear and opposing a straight
    waveguide is used instead.

    Parameters
    ----------
    port1 : Port
        Departure port.
    port2 : Port
        Arrival port.
    cross_section : CrossSectionSpec, optional
        Cross-section for extrusion.  ``None`` inherits width and layer from
        *port1*.
    min_radius : float
        Reject arc solutions with |R| below this value.

    Returns
    -------
    gf.Component
    """
    p0 = np.array(port1.center, float)
    d0 = np.array([np.cos(np.deg2rad(port1.orientation)), np.sin(np.deg2rad(port1.orientation))])
    p1 = np.array(port2.center, float)
    d1 = np.array([np.cos(np.deg2rad(port2.orientation)), np.sin(np.deg2rad(port2.orientation))])

    arcs = _solve_circular(p0, d0, p1, d1, min_radius)

    if arcs is None:
        path = gf.path.straight(length=float(np.linalg.norm(p1 - p0)))
    else:
        path = _build_path(arcs)

    return _extrude_and_place(path, port1, cross_section)


def connect_ata(
    port1: Port,
    port2: Port,
    radius: float,
    cross_section: CrossSectionSpec = None,
) -> gf.Component:
    """Route *port1* to *port2* via arc-tangent-arc at a fixed bend *radius*.

    ``_solve_ata`` evaluates all four left/right combinations and selects the
    shortest path.  The result is built from two Euler arcs with an optional
    straight segment between them, then extruded with *cross_section*.

    Parameters
    ----------
    port1 : Port
        Departure port.
    port2 : Port
        Arrival port.
    radius : float
        Bend radius for both arcs.
    cross_section : CrossSectionSpec, optional
        Cross-section for extrusion.  ``None`` inherits width and layer from
        *port1*.

    Returns
    -------
    gf.Component
    """
    p0 = np.array(port1.center, float)
    d0 = np.array([np.cos(np.deg2rad(port1.orientation)), np.sin(np.deg2rad(port1.orientation))])
    p1 = np.array(port2.center, float)
    d1 = np.array([np.cos(np.deg2rad(port2.orientation)), np.sin(np.deg2rad(port2.orientation))])

    result = _solve_ata(p0, d0, p1, d1, radius)

    if result is None:
        path = gf.path.straight(length=float(np.linalg.norm(p1 - p0)))
    else:
        arc1, straight_len, arc2 = result
        path = _build_path([arc1, arc2], straight_len)

    return _extrude_and_place(path, port1, cross_section)
