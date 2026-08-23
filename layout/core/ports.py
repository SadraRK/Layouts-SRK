"""
Port-level helpers for gdsfactory ports.

Free functions operating on ``gf.Port`` (``extend``, ``extend_to``,
``bend_towards``/``bend_to`` and the cardinal/relative wrappers, ``flipped``,
``rotated``, ``translated``, ``mirrored``, ``copy``, ``measure``,
``route_to``, ``bind``, ``get_direction``, ``get_position``,
``get_intersection``), a
``Port(center, orientation)`` convenience factory, and ``install()``, which
attaches the helpers as methods on ``gf.Port`` itself so every port instance
— constructed directly, read back from a component, or returned by a router
— carries them::

    from layout.core.ports import Port

    p = Port((0, 0), 90)                                    # center, direction
    q = p.bend_to(orientation=(1, 1), add_to_component=c)   # angle/vector/Port
    r = q.extend(50, add_to_component=c).flipped()
    s = c.ports["o1"].bend_east(add_to_component=c)         # read-back ports too
    w = s.copy(width=2.0)                                   # copy-with-overrides
    e = w.route_to(other, method="ata", radius=100,
                   add_to_component=c)                      # -> far-end port
    L = e.pathlength                                        # accumulated length
    d = q.position - p.position                             # ndarray positions
    v = p.direction                                         # unit vector [cos, sin]

    b = c.ports["o1"].bind(c, bend=100)                     # bound port: draws into
    end = b.extend(50).bend_north().extend_to(y=500)        # c with r=100 bends
    end = end.route_to(other, method="ata")                 # bindings propagate

Duck-typing is used throughout: directions (``bend_towards``, the factory,
``copy``) accept an angle in degrees, a 2-vector or a Port; points
(``measure``, ``rotate`` centers, ``copy(center=...)``) accept a Port or
``(x, y)``; ``get_intersection`` accepts a ``(point, direction)`` ray; a bare
number for ``bend`` means an euler bend of that radius (and ``radius=`` on
any ``bend_*`` overrides whatever radius that bend resolves to).

Drawing helpers accumulate traversed length on the returned port as
``port.info["pathlength"]`` (read it via the ``pathlength`` property; it is
preserved across ``copy``/``flip``/``rotate`` and reset with
``copy(pathlength=0)``), so a chain of ``extend``/``bend_*``/``route_to``
calls tracks its own length.

Note: ``mirrored`` is a participle partly because kfactory already defines
``port.mirror`` as the boolean mirror *flag*, which must not be shadowed.
Also ``from layout.core.ports import Port`` shadows the gdsfactory Port
*class* with the factory function: use ``gf.Port`` for ``isinstance`` checks.

``install()`` is called from ``layout/core/__init__.py``, so importing any
``layout.core.*`` module activates the methods.

Why patching instead of a subclass: gdsfactory ports are kfactory ``DPort``
views over ``BasePort`` storage, and every accessor (``component.ports[...]``,
``instance.ports[...]``, ``port.copy()``) reconstructs a plain hardcoded
``DPort`` — a subclass would be silently demoted on every round-trip.  Methods
must therefore live on ``DPort`` itself, where every freshly minted wrapper
finds them.  Per-port *data* should go in ``port.info`` (persisted on the
``BasePort``), never in instance attributes (they die with the wrapper).
"""
import warnings

import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.port import Port as _GfPort
from gdsfactory.typings import CrossSectionSpec

from layout.core.layers import Layers

# Default euler bend radius for drawing helpers (bend_towards and the
# connect_intersection fallback derive their radius from this when the caller
# gives none).
_DEFAULT_BEND_RADIUS = 200.0


def _split_angle(angle: float) -> "tuple[int, float]":
    """Sub-bend count and per-bend angle keeping each |angle| <= 180 deg.

    Euler arc-floorplan bends are only endpoint-faithful to 180 deg (beyond,
    the ``use_eff`` scaling balloons the path, then mirrors it); equal
    sub-arcs compose exactly, so a chain lands where the single arc
    floorplan would.
    """
    n = max(1, int(np.ceil(abs(angle) / 180.0)))
    return n, angle / n


def _component_length(comp, fallback: float = 0.0) -> float:
    """``comp.info.length`` as a float, or *fallback* when absent."""
    try:
        return float(comp.info.length)
    except (AttributeError, TypeError, KeyError):
        return float(fallback)


def _layer_index(layer):
    """Resolve a (gdslayer, datatype) tuple to its integer layer index.

    The raw kfactory ``DPort`` constructor only accepts integer indices;
    tuples must be resolved through the active PDK.
    """
    if isinstance(layer, tuple):
        return gf.get_layer(layer)
    return layer


def _parse_orientation(value) -> float:
    """Duck-type a direction: angle in degrees, 2-vector ``(dx, dy)``, or Port.

    * scalar -> returned as-is (degrees);
    * an object with an ``orientation`` attribute (a Port) -> its orientation;
    * a 2-element vector -> ``atan2(dy, dx)`` in degrees.
    """
    if np.isscalar(value):
        return float(value)
    if hasattr(value, "orientation"):
        return float(value.orientation)
    v = np.asarray(value, dtype=float)
    if v.shape == (2,):
        return float(np.degrees(np.arctan2(v[1], v[0])))
    raise TypeError(f"cannot interpret {value!r} as a direction "
                    "(expected angle in degrees, 2-vector, or Port)")


def _parse_point(value) -> np.ndarray:
    """Duck-type a position: a Port (its center) or a 2-vector ``(x, y)``."""
    if hasattr(value, "center"):
        return np.asarray(value.center, dtype=float)
    v = np.asarray(value, dtype=float)
    if v.shape == (2,):
        return v
    raise TypeError(f"cannot interpret {value!r} as a point (expected Port or 2-vector)")


def _parse_port(value) -> _GfPort:
    """Duck-type a port-like value: a Port, or a ``(point, direction)`` pair.

    The pair form builds a geometry-only port (point and direction each
    duck-type in turn, so ``((0, 0), 90)``, ``((0, 0), (1, 1))`` and
    ``(other_port, other_port)`` all work); its width/layer are placeholders,
    fit for geometric queries only.
    """
    if hasattr(value, "center") and hasattr(value, "orientation"):
        return value
    try:
        point, direction = value
        return Port(_parse_point(point), _parse_orientation(direction), layer=0)
    except (TypeError, ValueError):
        raise TypeError(f"cannot interpret {value!r} as a port "
                        "(expected Port or (point, direction))") from None


def _copy_info(src, dst) -> None:
    """Copy every ``info`` entry from port-info *src* onto *dst*."""
    try:
        items = dict(src)
    except TypeError:
        items = src.model_dump()
    for k, v in items.items():
        dst[k] = v


def Port(
    center=(0.0, 0.0),
    orientation: float = 0,
    width: float = 1.0,
    layer=Layers.wg,
    name: str = "o1",
    port_type: str = "optical",
) -> _GfPort:
    """Convenience factory: a plain ``gf.Port`` with the boilerplate defaulted.

    ``Port((x, y), direction)`` is all that is needed; ``width``, ``layer``
    and ``name`` have sensible defaults and layer tuples are resolved to the
    integer index the underlying constructor requires.  Duck-typed:
    *orientation* takes an angle in degrees, a 2-vector, or another Port;
    *center* takes an ``(x, y)`` point or another Port (its center).  Returns
    a genuine ``gf.Port`` (no subclass), so it is compatible with everything.
    """
    return _GfPort(
        name=name,
        center=_parse_point(center),
        width=width,
        orientation=_parse_orientation(orientation),
        layer=_layer_index(layer),
        port_type=port_type,
    )


# Geometric queries

def get_direction(port) -> np.ndarray:
    """Return the unit direction vector for *port*'s orientation (``port.direction``).

    Parameters
    ----------
    port : Port
        Port whose orientation is used.

    Returns
    -------
    numpy.ndarray
        ``[cos(theta), sin(theta)]`` where theta is ``port.orientation`` in degrees.
    """
    return np.array([np.cos(np.deg2rad(port.orientation)), np.sin(np.deg2rad(port.orientation))])


def get_intersection(port1, port2):
    """Return the point where the two ports' center lines intersect.

    Each port defines a ray starting at its center and going in the direction
    of its orientation.  The intersection of the two infinite lines through
    those rays is returned.

    Parameters
    ----------
    port1, port2 : Port | (point, direction)
        Duck-typed: a Port, or a ``(point, direction)`` ray where the point
        is a Port or 2-vector and the direction is an angle, 2-vector or
        Port.

    Returns
    -------
    numpy.ndarray or None
        ``(x, y)`` intersection point, or ``None`` if the lines are parallel
        (determinant smaller than 1e-6).
    """
    port1 = _parse_port(port1)
    port2 = _parse_port(port2)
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
    return port1.center + t1 * np.array([np.cos(theta1), np.sin(theta1)])


def _one_target(caller: str, other, x, y) -> None:
    """Require exactly one of the ``other`` / ``x=`` / ``y=`` target forms."""
    if (other is not None) + (x is not None) + (y is not None) != 1:
        raise ValueError(f"{caller}: give exactly one of other=, x=, y=")


def measure(port, other=None, *, x=None, y=None, along: bool = False) -> float:
    """Measure from *port* to a target: another port/point, or an axis line.

    Exactly one target must be given:

    * ``other`` — a Port or ``(x, y)`` point;
    * ``x`` — the vertical line ``x = const``;
    * ``y`` — the horizontal line ``y = const``.

    With ``along=False`` (default) the plain distance is returned: Euclidean
    to a port/point, ``|delta-x|`` / ``|delta-y|`` to an axis line.

    With ``along=True`` the **signed** distance traveled along the port's own
    direction is returned: to a port/point, until hitting the line through the
    target perpendicular to the port's direction (the projection of the
    separation onto ``port.vector``); to ``x=`` / ``y=``, until the port's ray
    crosses that axis line (negative if it lies behind the port; raises
    ``ValueError`` if the port runs parallel to it).  Feed the result to
    `extend` — or use `extend_to` — to walk a port up to a target.
    """
    _one_target("measure", other, x, y)

    p = np.asarray(port.center, dtype=float)
    if not along:
        if other is not None:
            return float(np.linalg.norm(_parse_point(other) - p))
        if x is not None:
            return float(abs(x - p[0]))
        return float(abs(y - p[1]))

    v = get_direction(port)
    if other is not None:
        return float((_parse_point(other) - p) @ v)
    if x is not None:
        if abs(v[0]) < 1e-12:
            raise ValueError(f"measure: port (orientation {port.orientation:g} deg) "
                             f"runs parallel to the line x={x:g}")
        return float((x - p[0]) / v[0])
    if abs(v[1]) < 1e-12:
        raise ValueError(f"measure: port (orientation {port.orientation:g} deg) "
                         f"runs parallel to the line y={y:g}")
    return float((y - p[1]) / v[1])


# Copy-with-changes helpers

# The pristine DPort.copy, captured before install() wraps it.  Guarded so a
# module reload does not capture (and then recurse into) our own wrapper.
_dport_copy = _GfPort.copy
if getattr(_dport_copy, "_layout_ports_wrapper", False):
    _dport_copy = _dport_copy._layout_ports_original

_COPY_FIELDS = ("name", "center", "orientation", "width", "layer", "port_type", "pathlength")


def copy(port, *args, **overrides) -> _GfPort:
    """``port.copy()`` with optional field overrides.

    With no override fields this defers to kfactory's ``DPort.copy``
    (including its ``trans``/``post_trans`` arguments, positional or
    keyword).  With keyword overrides — ``name``, ``center``,
    ``orientation``, ``width``, ``layer``, ``port_type``, ``pathlength`` — a
    fresh port is constructed with those fields replaced, e.g.
    ``port.copy(width=2.0, orientation=90)``.  (``width`` is a read-only
    property on gdsfactory 9.x ports, so an override-copy is the only way to
    change it.)  ``orientation`` duck-types (angle, 2-vector, or Port),
    ``center`` duck-types (point or Port), layer tuples are resolved, and
    ``port.info`` — including the accumulated ``pathlength`` — the port type
    and the kfactory mirror flag are preserved.  Installed as
    ``gf.Port.copy``.
    """
    trans_args = {k: overrides.pop(k) for k in ("trans", "post_trans") if k in overrides}
    if not overrides:
        return _dport_copy(port, *args, **trans_args)
    if args or trans_args:
        raise TypeError("copy: trans/post_trans cannot be combined with "
                        "field overrides")
    unknown = set(overrides) - set(_COPY_FIELDS)
    if unknown:
        raise TypeError(f"copy: unknown field(s) {sorted(unknown)}; "
                        f"expected any of {_COPY_FIELDS}")
    new = _GfPort(
        name=overrides.get("name", port.name),
        center=(_parse_point(overrides["center"])
                if "center" in overrides else port.center),
        width=overrides.get("width", port.width),
        orientation=(_parse_orientation(overrides["orientation"])
                     if "orientation" in overrides else port.orientation),
        layer=(_layer_index(overrides["layer"])
               if "layer" in overrides else port.layer),
        port_type=overrides.get("port_type", port.port_type),
    )
    new.mirror = port.mirror
    _copy_info(port.info, new.info)
    if "pathlength" in overrides:
        new.info["pathlength"] = float(overrides["pathlength"])
    return new


copy._layout_ports_wrapper = True
copy._layout_ports_original = _dport_copy


def flipped(port) -> _GfPort:
    """Return a copy of *port* with orientation rotated 180 deg."""
    p = port.copy()
    p.orientation = (p.orientation + 180) % 360
    return p


def rotated(port, angle: float, center=None) -> _GfPort:
    """Return a copy of *port* rotated by *angle* degrees (CCW positive).

    With ``center=None`` the port rotates in place (orientation only);
    otherwise both position and orientation rotate about *center* (a Port or
    ``(x, y)`` point).
    """
    p = port.copy()
    p.orientation = (p.orientation + angle) % 360
    if center is not None:
        c = _parse_point(center)
        th = np.deg2rad(angle)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        p.center = c + rot @ (np.asarray(port.center, dtype=float) - c)
    return p


def mirrored(port, other=None, *, x=None, y=None) -> _GfPort:
    """Return a copy of *port* reflected across a line.

    Exactly one mirror line must be given:

    * ``other`` — a Port (or ``(point, direction)`` pair): the line through
      its center along its orientation;
    * ``x`` — the vertical line ``x = const``;
    * ``y`` — the horizontal line ``y = const``.

    Both the position and the orientation are reflected.  (Named with the
    participle also because kfactory already uses ``port.mirror`` for the
    boolean mirror flag, which must not be shadowed.)
    """
    _one_target("mirrored", other, x, y)

    if x is not None:
        anchor = np.array([float(x), 0.0])
        u = np.array([0.0, 1.0])
    elif y is not None:
        anchor = np.array([0.0, float(y)])
        u = np.array([1.0, 0.0])
    else:
        line = _parse_port(other)
        anchor = np.asarray(line.center, dtype=float)
        u = get_direction(line)

    # Reflection across the line through *anchor* with direction *u*:
    # R = 2 u u^T - I applied about the anchor.
    refl = 2.0 * np.outer(u, u) - np.eye(2)
    center = anchor + refl @ (np.asarray(port.center, dtype=float) - anchor)
    direction = refl @ get_direction(port)
    return copy(port, center=center, orientation=direction)


def translated(port, *args) -> _GfPort:
    """Return a copy of *port* displaced by a vector.

    Duck-typed: ``translated(port, (dx, dy))``, ``translated(port, dx, dy)``
    and ``translated(port, dx)`` (dy = 0) all work.
    """
    if len(args) == 1 and np.isscalar(args[0]):
        d = np.array([float(args[0]), 0.0])
    elif len(args) == 1:
        d = np.asarray(args[0], dtype=float)
    elif len(args) == 2:
        d = np.array([float(args[0]), float(args[1])])
    else:
        raise TypeError(
            "translated: expected translated(port, (dx, dy)), "
            "translated(port, dx, dy) or translated(port, dx)")
    if d.shape != (2,):
        raise TypeError(f"translated: cannot interpret {args!r} as a displacement")
    return copy(port, center=(port.center[0] + d[0], port.center[1] + d[1]))


def _connected_output_port(comp, port, in_name="o2", out_name="o1") -> _GfPort:
    """Port where *out_name* of *comp* lands when *in_name* is connected to *port*.

    Pure math — computes the connect() transform (rotate *in_name* to face
    *port*, translate onto it) and applies it to *out_name*, without
    instantiating *comp* anywhere.  Lets callers dry-run a placement without
    leaking a throwaway Component into the layout's cell registry.
    """
    pin, pout = comp.ports[in_name], comp.ports[out_name]
    delta = np.deg2rad(port.orientation + 180.0 - pin.orientation)
    cs, sn = np.cos(delta), np.sin(delta)
    rot = np.array([[cs, -sn], [sn, cs]])
    center = np.array(port.center) + rot @ (np.array(pout.center) - np.array(pin.center))
    return _GfPort(
        name=port.name,
        center=center,
        width=pout.width,
        orientation=(pout.orientation + np.degrees(delta)) % 360,
        layer=pout.layer,
        port_type=port.port_type,  # bend output inherits the input port's type
    )


# Single-step drawing primitives

def _draw_straight(component, p_from, p_to, cross_section: CrossSectionSpec = None):
    """Draw a straight between two ports.

    ``cross_section is None`` fills a ``route_quad`` on ``p_from.layer``;
    otherwise the cross-section is extruded, stamped to the port width
    (tapered when ``p_from`` and ``p_to`` widths differ).
    """
    if cross_section is None:
        gf.routing.route_quad(component, p_from, p_to.copy(), layer=p_from.layer)
        return
    xs = gf.get_cross_section(cross_section)
    path = gf.path.Path([p_from.center, p_to.center])
    if np.isclose(p_from.width, p_to.width):
        extruded = gf.path.extrude(path, cross_section=xs.copy(width=p_from.width))
    else:
        extruded = gf.path.extrude_transition(path, gf.path.transition(
            xs.copy(width=p_from.width), xs.copy(width=p_to.width), width_type="linear"))
    # The path is already in absolute coordinates, so a plain add_ref places the
    # straight correctly — no connect (which would flip a segment whose p_from
    # faces away from p_to, e.g. connect_intersection's second leg).
    component.add_ref(extruded)


def extend(
    port,
    distance: float = 10,
    new_width: "float | None" = None,
    add_to_component: "gf.Component | None" = None,
    cross_section: "CrossSectionSpec | None" = None,
) -> _GfPort:
    """Return a new port displaced from *port* by *distance* along its orientation.

    The new port center is ``port.center + distance * [cos(theta), sin(theta)]`` where
    theta is ``port.orientation`` in degrees.  Negative *distance* moves the port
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
        Cross-section used when drawing into *add_to_component*.  ``None``
        uses the port's bound cross-section (see `bind`) if any, else a
        simple filled quad.

    Returns
    -------
    Port
        A new port at the extended position.
    """
    dv = distance * get_direction(port)
    if new_width is None:
        new_width = port.width
    add_to_component = _resolve_component(port, add_to_component)
    if cross_section is None:
        cross_section = _bound_value(port, "bind_cross_section")

    new_port = copy(port, center=port.center + dv, width=new_width)
    # Accumulate traversed length on the port itself (copy() carried the
    # incoming value over); |distance|: extending backwards still adds waveguide.
    new_port.info["pathlength"] = float(port.info.get("pathlength", 0.0)) + abs(distance)

    if add_to_component is not None:
        _draw_straight(add_to_component, port, new_port, cross_section)

    return new_port


def extend_to(port, other=None, *, x=None, y=None, allow_backwards=False, **kwargs) -> _GfPort:
    """Extend *port* along its direction until it reaches a target.

    The target is exactly one of ``other`` (a Port or point: extends to the
    line through it perpendicular to the port's direction), ``x=`` (a vertical
    line) or ``y=`` (a horizontal line) — the signed `measure(..., along=True)`
    distance.  A target *behind* the port raises ``ValueError`` unless
    ``allow_backwards=True`` (a backwards extension silently draws over the
    geometry the port came from).  Keyword arguments (``add_to_component``,
    ``new_width``, …) are forwarded to `extend`.
    """
    d = measure(port, other, x=x, y=y, along=True)
    if d < 0 and not allow_backwards:
        raise ValueError(
            f"extend_to: target lies {-d:g} um behind the port "
            f"(orientation {port.orientation:g} deg); pass allow_backwards=True "
            "to draw backwards deliberately")
    return extend(port, d, **kwargs)


def _with_radius(bend, radius: float):
    """*bend* with its ``radius=`` overridden.

    Flattened rather than nested (``partial(partial(f, radius=200),
    radius=50)`` resolves correctly but hides the effective radius from the
    ``keywords["radius"]`` lookups that read a factory's baked radius).
    """
    if isinstance(bend, partial):
        return partial(bend.func, *bend.args, **{**bend.keywords, "radius": radius})
    return partial(bend, radius=radius)


def bend_towards(
    port,
    orientation: float = 0,
    bend=None,
    radius: "float | None" = None,
    direction_override: int = 0,
    add_to_component: "gf.Component | None" = None,
    cross_section: CrossSectionSpec = None,
) -> _GfPort:
    """Bend a port to face *orientation* and return the output port.

    Inserts a bend component into *add_to_component* and returns the output
    port after the bend; when *add_to_component* is ``None`` the output port
    is computed arithmetically and no geometry is created anywhere (dry run).
    The output port preserves the input port's name.

    If the port already faces *orientation* (modulo 360 deg) the input port is
    returned unchanged and no geometry is added.

    Parameters
    ----------
    port : Port
        Input port before the bend.
    orientation : float | (dx, dy) | Port
        Target direction: an angle in degrees (0 = east, 90 = north,
        180 = west, 270 = south), a 2-vector, or another Port (its
        orientation is used).
    bend : callable | float, optional
        Factory that produces a bend component when called with ``angle``,
        ``width`` / ``cross_section``, and ``layer``.  Duck-typed: a bare
        number means "the default Euler bend with this radius".  ``None``
        (default) uses the port's bound bend (see `bind`), falling back to
        an Euler bend of radius 200.
    radius : float OR None
        Bend radius.  When not ``None`` it overrides the radius of whatever
        *bend* resolves to (the explicit factory, the port's bound bend or
        the default), so a chain can keep one bend factory and vary its
        radius per call; ``None`` (default) leaves the factory's own radius
        alone.  Raises if *bend* is a factory that takes no ``radius``.
    direction_override : int
        When non-zero, forces the turn direction (+1 left / CCW, -1 right /
        CW) instead of computing it automatically from *orientation*.
    add_to_component : gf.Component, optional
        Component to add the bend geometry to.  ``None`` = dry run.
    cross_section : CrossSectionSpec, optional
        Cross-section for the bend.  ``None`` uses the port's bound
        cross-section (see `bind`) if any, else the port's ``width`` and
        ``layer`` directly.

    Returns
    -------
    Port
        Output port after the bend, with the same name as the input port.
    """
    if bend is None:
        bend = _bound_value(port, "bind_bend")
    if bend is None:
        bend = partial(gf.components.bend_euler_all_angle, radius=_DEFAULT_BEND_RADIUS)
    if np.isscalar(bend):
        # Duck-typed: a bare number is a bend radius for the default euler.
        bend = partial(gf.components.bend_euler_all_angle, radius=float(bend))
    if radius is not None:
        if float(radius) <= 0:
            raise ValueError(
                f"bend_towards: radius must be positive, got {radius!r}")
        bend = _with_radius(bend, float(radius))
    if cross_section is None:
        cross_section = _bound_value(port, "bind_cross_section")

    orientation = _parse_orientation(orientation)
    angle = np.mod(180 + port.orientation - orientation, 360) - 180

    # Tolerance (not exact equality): float drift in chained port math must
    # not spawn a degenerate near-zero-angle bend.  1e-6 deg is far below the
    # 1 nm layout grid at any practical bend radius.  Return a copy, not the
    # input: every helper here has value semantics, and an aliased return
    # would let a later `q.name = ...` mutate the caller's port.
    if abs(angle) < 1e-6:
        return copy(port)

    # Honor a forced turn direction by taking the long way around to the
    # same final orientation (e.g. a +90 left turn becomes a -270 right turn).
    if direction_override and np.sign(angle) == np.sign(direction_override):
        angle -= 360 * np.sign(angle)

    # A long-way turn is realized as chained equal sub-bends (see _split_angle).
    n_sub, sub_angle = _split_angle(angle)

    if cross_section is None:
        extruded = gf.get_component(bend, angle=sub_angle, width=port.width, layer=port.layer)
    else:
        # Normalize to a plain CrossSection: a DCrossSection read off a port
        # (e.g. an RF port's cross_section) is unhashable and breaks the bend
        # factory's @gf.cell cache.
        extruded = gf.get_component(bend, angle=sub_angle, cross_section=gf.get_cross_section(cross_section))

    # Arc length for pathlength accounting; a factory without info.length
    # falls back to the arc formula when its baked radius is known.
    radius_hint = getattr(bend, "keywords", {}).get("radius")
    distance_ = n_sub * _component_length(
        extruded,
        abs(np.deg2rad(sub_angle)) * radius_hint if radius_hint else 0.0)

    add_to_component = _resolve_component(port, add_to_component)
    if add_to_component is None:
        # Dry run: compute the output port arithmetically instead of placing
        # the bend in a throwaway Component (which would leak a cell into the
        # layout registry on every call).
        new_port = port
        for _ in range(n_sub):
            new_port = _connected_output_port(extruded, new_port)
    else:
        cursor = port
        for _ in range(n_sub):
            b = add_to_component.add_ref_off_grid(extruded)
            # connect only positions the bend at the port; a bend extruded from
            # a cross-section carries its own ports (a heater heater bend, an RF
            # bend), so tolerate layer/width/type mismatches — the geometry is
            # correct.
            b.connect("o2", cursor, allow_type_mismatch=True,
                      allow_width_mismatch=True, allow_layer_mismatch=True)
            cursor = b.ports["o1"]
        # Inherit the input port's name and type — bending an RF trace keeps it
        # RF, even though the bend geometry's own ports are optical.
        new_port = cursor.copy(name=port.name, port_type=port.port_type)

    # The output port's geometry comes from the bend, but its metadata
    # (binding, pathlength base, ...) continues the input port's chain.
    _copy_info(port.info, new_port.info)
    new_port.info["pathlength"] = float(port.info.get("pathlength", 0.0)) + distance_

    return new_port


def bend_west(port, **kwargs) -> _GfPort:
    """Bend *port* to face west (180 deg). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=180, **kwargs)


def bend_east(port, **kwargs) -> _GfPort:
    """Bend *port* to face east (0 deg). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=0, **kwargs)


def bend_north(port, **kwargs) -> _GfPort:
    """Bend *port* to face north (90 deg). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=90, **kwargs)


def bend_south(port, **kwargs) -> _GfPort:
    """Bend *port* to face south (270 deg). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=-90, **kwargs)


def bend_by(port, angle: float = 90, **kwargs) -> _GfPort:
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


# Naming twin: `bend_to` matches `extend_to` / `route_to`; both names stay.
bend_to = bend_towards


def route_to(port, other, method: str = "intersection", add_to_component=None, **kwargs) -> _GfPort:
    """Route from *port* to *other* via :func:`layout.core.routing.connect`.

    Returns the far-end port: a copy of *other* whose ``pathlength`` is
    *port*'s accumulated pathlength plus the route length (and which inherits
    *port*'s `bind` target), so a drawing chain continues its accounting
    through the route.  The route geometry is placed into *add_to_component*,
    or into *port*'s bound component when none is given; with neither, the
    route is solved but not placed (dry run for lengths/feasibility).

    *method* is the connect strategy (``"intersection"`` | ``"ata"`` | ``"aaa"`` |
    ``"circular"`` | ``"spline"``); all further keyword arguments are
    forwarded to `connect` (``radius``, ``bend``, ``bend_width``,
    ``routing_width``, ``taper_length``, ``cross_section``, …).  Use
    `connect` directly if you want the route Component itself.
    """
    from layout.core.routing import connect  # deferred: routing imports this module
    add_to_component = _resolve_component(port, add_to_component)
    bound_bend = _bound_value(port, "bind_bend")
    if bound_bend is not None:
        if np.isscalar(bound_bend):
            kwargs.setdefault("radius", float(bound_bend))
        else:
            kwargs.setdefault("bend", bound_bend)
            # connect solves/places at its own radius; honor the factory's
            # baked radius so the routed bends match the chain's bends.
            factory_radius = getattr(bound_bend, "keywords", {}).get("radius")
            if factory_radius is not None:
                kwargs.setdefault("radius", float(factory_radius))
    bound_cs = _bound_value(port, "bind_cross_section")
    if bound_cs is not None:
        kwargs.setdefault("cross_section", bound_cs)
    route = connect(port, other, method=method, add_to_component=add_to_component, **kwargs)
    end = copy(other)
    end.info["pathlength"] = (float(port.info.get("pathlength", 0.0))
                              + float(route.info.get("length", 0.0)))
    # The chain's bindings continue at the far end.
    for key in ("bind_component", "bind_bend", "bind_cross_section"):
        v = port.info.get(key)
        if v:
            end.info[key] = v
    return end


def get_position(port) -> np.ndarray:
    """The port center as a numpy array (``port.position``), ready for arithmetic.

    ``port.center`` itself stays a tuple: overriding it to return an ndarray
    would change ``==`` to elementwise comparison and break tuple semantics
    that kfactory internals rely on.
    """
    return np.asarray(port.center, dtype=float)


def get_pathlength(port) -> float:
    """Accumulated drawn length (``port.pathlength``), 0.0 when nothing drawn.

    Stored in ``port.info["pathlength"]`` by `extend`/`bend_towards`/
    `route_to`; reset with ``port.copy(pathlength=0)``.
    """
    return float(port.info.get("pathlength", 0.0))


# Bound drawing defaults: a port can carry a default drawing target plus a
# default bend and cross-section, so a chain does not repeat kwargs on every
# step.  port.info only holds serializable scalars (it is written into GDS
# metadata), so scalars (a bend radius, a spec string, the component's
# *name*) are stored directly and live objects (bend factories, CrossSection
# objects) are stored as registry tokens.  The component registry is needed
# even though components have names: kfactory's own name lookups
# (gf.kcl[name] / kcl.dkcells[name]) return bare KCell/DKCell views without
# the gf.Component drawing API, so the name alone cannot recover a target.
_BOUND_COMPONENTS: dict = {}
_BOUND_OBJECTS: dict = {}


def bind(port, component=None, *, bend=None, cross_section=None) -> _GfPort:
    """Return a copy of *port* with drawing defaults bound to it.

    Each call sets the bindings to exactly the given values — omitted ones
    are cleared, so ``port.bind()`` removes all bindings.

    * ``component`` — default drawing target: `extend`/`bend_*`/`route_to`
      draw into it when no explicit ``add_to_component=`` is given;
    * ``bend`` — default bend (a bare radius or a factory) for
      `bend_towards` and the cardinal/relative wrappers; `route_to` maps a
      radius onto ``connect(radius=...)`` and a factory onto
      ``connect(bend=...)`` (using the factory's baked ``radius=`` keyword,
      if any, as the routing radius);
    * ``cross_section`` — default cross-section (spec string or object) for
      `extend`/`bend_*`/`route_to`.

    Bindings live in ``port.info`` (``"bind_component"`` / ``"bind_bend"`` /
    ``"bind_cross_section"`` — the ``bind_`` prefix keeps clear of
    gdsfactory's own port-info keys such as ``"cross_section"``, which it
    stamps on every extruded port).  Scalars and spec strings are stored
    directly; live objects via a module registry (their token is
    session-local).  Bindings propagate through
    ``copy``/`flipped`/`bend_*`/`route_to` like any other info::

        p = c.ports["o1"].bind(c, bend=100)
        end = p.extend(50).bend_north().extend_to(y=500).route_to(other)

    An explicit keyword at a call site overrides a binding (though ``None``
    means "use the binding", not "force the default").  A stale binding — a
    port re-imported from GDS, a component renamed by ``@gf.cell``, a new
    session — warns and is treated as unbound.
    """
    p = copy(port)
    if component is None:
        p.info["bind_component"] = ""
    else:
        _BOUND_COMPONENTS[component.name] = component
        p.info["bind_component"] = component.name
    _bind_value(p, "bind_bend", bend)
    _bind_value(p, "bind_cross_section", cross_section)
    return p


def _bind_value(port, key, value) -> None:
    """Store a binding in ``port.info[key]``: scalars directly, objects by token."""
    if value is None:
        port.info[key] = ""
    elif isinstance(value, (str, int, float, bool)):
        port.info[key] = value
    else:
        token = f"!{key}:{id(value):x}"
        _BOUND_OBJECTS[token] = value
        port.info[key] = token


def _bound_value(port, key):
    """Load a binding from ``port.info[key]``; ``None`` when unbound.

    A stale object token (re-imported GDS, another session) warns and is
    treated as unbound, mirroring `_resolve_component`.
    """
    v = port.info.get(key)
    if v is None or v == "":
        return None
    if isinstance(v, str) and v.startswith("!"):
        obj = _BOUND_OBJECTS.get(v)
        if obj is None:
            warnings.warn(
                f"port carries binding {v!r} for {key!r}, which is unknown in "
                "this session (stale binding, e.g. from GDS metadata); "
                "treating as unbound",
                stacklevel=3)
            return None
        return obj
    return v


def _resolve_component(port, add_to_component):
    """An explicit drawing target wins; otherwise the port's bound component."""
    if add_to_component is not None:
        return add_to_component
    token = port.info.get("bind_component")
    if not token:
        return None
    component = _BOUND_COMPONENTS.get(token)
    if component is None:
        warnings.warn(
            f"port is bound to component {token!r}, which is unknown in this "
            "session (stale binding, e.g. from GDS metadata or a renamed "
            "cell); treating as unbound",
            stacklevel=3)
        return None
    return component


# Method installation on gf.Port

_METHODS = {
    "extend": extend,
    "extend_to": extend_to,
    "bend_towards": bend_towards,
    "bend_to": bend_to,
    "bend_west": bend_west,
    "bend_east": bend_east,
    "bend_north": bend_north,
    "bend_south": bend_south,
    "bend_by": bend_by,
    "flipped": flipped,
    "rotated": rotated,
    "mirrored": mirrored,
    "translated": translated,
    "intersect": get_intersection,
    "measure": measure,
    "route_to": route_to,
    "bind": bind,
}
# Names we deliberately wrap (original preserved and called through).
_WRAPPED = {
    "copy": copy,
}
_PROPERTIES = {
    "direction": get_direction,    # unit direction vector
    "position": get_position,      # center as ndarray
    "pathlength": get_pathlength,  # accumulated drawn length
}


def _is_ours(attr) -> bool:
    fn = attr.fget if isinstance(attr, property) else attr
    return getattr(fn, "__module__", "") == __name__ or getattr(fn, "_layout_ports_wrapper", False)


def install() -> None:
    """Attach the port helpers as methods/properties on ``gf.Port``.

    Idempotent.  Raises ``AttributeError`` if ``gf.Port`` (kfactory
    ``DPort``) already defines one of the names — a future upstream release
    claiming a name must fail loudly here rather than be silently shadowed.
    (``copy`` is the sanctioned exception: it wraps and defers to the
    original.)
    """
    for name, fn in _METHODS.items():
        existing = getattr(gf.Port, name, None)
        if existing is not None and not _is_ours(existing):
            raise AttributeError(
                f"gf.Port already defines {name!r} (upstream collision); "
                "rename the layout.core.ports helper before installing")
        setattr(gf.Port, name, fn)
    for name, fn in _WRAPPED.items():
        setattr(gf.Port, name, fn)
    for name, fn in _PROPERTIES.items():
        existing = getattr(gf.Port, name, None)
        if existing is not None and not _is_ours(existing):
            raise AttributeError(
                f"gf.Port already defines {name!r} (upstream collision); "
                "rename the layout.core.ports helper before installing")
        setattr(gf.Port, name, property(fn))
