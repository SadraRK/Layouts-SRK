"""
Port-level helpers for gdsfactory ports.

Free functions operating on ``gf.Port`` (``extend``, ``extend_to``,
``bend_towards`` and the cardinal/relative wrappers, ``flipped``,
``rotated``, ``translated``, ``mirrored``, ``copy``, ``measure``,
``route_to``, ``bind``, ``get_direction``, ``get_position``,
``get_intersection``), a
``Port(center, orientation)`` convenience factory, and ``install()``, which
attaches the helpers as methods on ``gf.Port`` itself so every port instance
-- constructed directly, read back from a component, or returned by a router
-- carries them::

    from layout.core.ports import Port

    p = Port((0, 0), 90)                                    # center, direction
    q = p.bend_towards(orientation=(1, 1), add_to_component=c)   # angle/vector/Port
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
(``measure``, ``rotated`` centers, ``copy(center=...)``) accept a Port or
``(x, y)``; ``get_intersection`` accepts a ``(point, direction)`` ray; a bare
number for ``bend`` means an euler bend of that radius (and ``radius=`` on
any ``bend_*`` overrides whatever radius that bend resolves to).

Every drawing helper (``extend``, ``bend_towards`` and its wrappers,
``route_to``) takes ``add_to_component``: an explicit target always wins,
otherwise the port's bound component (see ``bind``) is used, and only a
port with neither is a dry run that draws nothing and only computes the
returned port.

Drawing helpers accumulate traversed length on the returned port as
``port.info["pathlength"]`` (read it via the ``pathlength`` property; it is
preserved across ``copy``/``flipped``/``rotated`` and reset with
``copy(pathlength=0)``), so a chain of ``extend``/``bend_*``/``route_to``
calls tracks its own length.

Note: ``mirrored`` is a participle because kfactory already defines
``port.mirror`` as the boolean mirror *flag*, which must not be shadowed;
its siblings follow the same form.  Also ``from layout.core.ports import
Port`` shadows the gdsfactory Port *class* with the factory function: use
``gf.Port`` for ``isinstance`` checks.

``install()`` is called from ``layout/core/__init__.py``, so importing any
``layout.core.*`` module activates the methods.

Why patching instead of a subclass: gdsfactory ports are kfactory ``DPort``
views over ``BasePort`` storage, and every accessor (``component.ports[...]``,
``instance.ports[...]``, ``port.copy()``) reconstructs a plain hardcoded
``DPort`` -- a subclass would be silently demoted on every round-trip.  Methods
must therefore live on ``DPort`` itself, where every freshly minted wrapper
finds them.  Per-port *data* should go in ``port.info`` (persisted on the
``BasePort``), never in instance attributes (they die with the wrapper).
"""

import numbers
import warnings
from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory.port import Port as _GfPort
from gdsfactory.typings import CrossSectionSpec

from layout.core.layers import Layers

# Bend radius, in microns, wherever neither a bend factory nor radius= sets one.
_DEFAULT_BEND_RADIUS = 200.0


def _split_angle(angle: float) -> "tuple[int, float]":
    r"""Sub-bend count and per-bend angle keeping each :math:`|\theta| \le 180` degrees.

    Euler arc-floorplan bends are only endpoint-faithful to 180 degrees (beyond,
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

    Parameters
    ----------
    value : float OR (float, float) OR Port
        A scalar angle in degrees, returned as-is; an object with an
        ``orientation`` attribute, giving its orientation; or a 2-vector,
        giving its angle in degrees.

    Returns
    -------
    float
        Orientation, in degrees.
    """
    if np.isscalar(value):
        return float(value)
    if hasattr(value, "orientation"):
        return float(value.orientation)
    v = np.asarray(value, dtype=float)
    if v.shape == (2,):
        return float(np.degrees(np.arctan2(v[1], v[0])))
    raise TypeError(
        f"cannot interpret {value!r} as a direction (expected angle in degrees, 2-vector, or Port)"
    )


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
        raise TypeError(
            f"cannot interpret {value!r} as a port (expected Port or (point, direction))"
        ) from None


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

    ``Port((x, y), direction)`` is all that is needed.

    Parameters
    ----------
    center : (float, float) OR Port
        Position, in microns, or another Port (its center).
    orientation : float OR (float, float) OR Port
        An angle in degrees, a 2-vector, or another Port.
    width : float
        Port width, in microns.
    layer : int OR tuple
        Layer index, or a ``(layer, datatype)`` tuple resolved to the integer
        index the underlying constructor requires.

    Returns
    -------
    gf.Port
        A genuine ``gf.Port`` (no subclass), so it is compatible with everything.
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
    r"""Unit direction vector for *port*'s orientation (``port.direction``).

    Returns
    -------
    numpy.ndarray
        :math:`[\cos\theta, \sin\theta]` for ``port.orientation`` in degrees.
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

    A = np.array([[np.cos(theta1), -np.cos(theta2)], [np.sin(theta1), -np.sin(theta2)]])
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
    r"""Measure from *port* to a target: another port/point, or an axis line.

    Exactly one of ``other``, ``x`` and ``y`` is given.

    Parameters
    ----------
    other : Port OR (float, float), optional
        Target port or point.
    x, y : float, optional
        Target vertical line at ``x`` or horizontal line at ``y``, in microns.
    along : bool
        ``False`` returns the plain distance: Euclidean to a port/point,
        :math:`|\Delta x|` / :math:`|\Delta y|` to an axis line.  ``True``
        returns the **signed** distance traveled along the port's own
        direction: to a port/point, until hitting the line through the target
        perpendicular to the port's direction (the projection of the
        separation onto ``port.direction``); to an axis line, until the port's
        ray crosses it (negative if it lies behind the port).

    Returns
    -------
    float
        Distance, in microns.  Feed an ``along=True`` result to `extend` -- or
        use `extend_to` -- to walk a port up to a target.

    Raises
    ------
    ValueError
        If not exactly one target is given, or if ``along=True`` and the port
        runs parallel to the target axis line.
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
            raise ValueError(
                f"measure: port (orientation {port.orientation:g} deg) "
                f"runs parallel to the line x={x:g}"
            )
        return float((x - p[0]) / v[0])
    if abs(v[1]) < 1e-12:
        raise ValueError(
            f"measure: port (orientation {port.orientation:g} deg) "
            f"runs parallel to the line y={y:g}"
        )
    return float((y - p[1]) / v[1])


# Copy-with-changes helpers

# The pristine DPort.copy, captured before install() wraps it; else a module reload
# captures our own wrapper and every copy recurses.
_dport_copy = _GfPort.copy
if getattr(_dport_copy, "_layout_ports_wrapper", False):
    _dport_copy = _dport_copy._layout_ports_original

_COPY_FIELDS = ("name", "center", "orientation", "width", "layer", "port_type", "pathlength")


def copy(port, *args, **overrides) -> _GfPort:
    """``port.copy()`` with optional field overrides.  Installed as ``gf.Port.copy``.

    ``width`` is a read-only property on gdsfactory 9.x ports, so an
    override-copy is the only way to change it.  ``port.info`` -- including
    the accumulated ``pathlength`` -- the port type and the kfactory mirror
    flag are preserved.

    Parameters
    ----------
    *args
        Positional ``trans``/``post_trans`` for kfactory's ``DPort.copy``.
    **overrides
        Fields to replace in a freshly constructed port -- ``name``,
        ``center``, ``orientation``, ``width``, ``layer``, ``port_type``,
        ``pathlength`` -- e.g. ``port.copy(width=2.0, orientation=90)``.
        ``orientation`` duck-types (angle, 2-vector, or Port), ``center``
        duck-types (point or Port), and layer tuples are resolved.  With no
        override fields this defers to kfactory's ``DPort.copy``, which also
        takes ``trans``/``post_trans`` by keyword.

    Raises
    ------
    TypeError
        If ``trans``/``post_trans`` are combined with field overrides, or a
        field is unknown.
    """
    trans_args = {k: overrides.pop(k) for k in ("trans", "post_trans") if k in overrides}
    if not overrides:
        return _dport_copy(port, *args, **trans_args)
    if args or trans_args:
        raise TypeError("copy: trans/post_trans cannot be combined with field overrides")
    unknown = set(overrides) - set(_COPY_FIELDS)
    if unknown:
        raise TypeError(f"copy: unknown field(s) {sorted(unknown)}; expected any of {_COPY_FIELDS}")
    new = _GfPort(
        name=overrides.get("name", port.name),
        center=(_parse_point(overrides["center"]) if "center" in overrides else port.center),
        width=overrides.get("width", port.width),
        orientation=(
            _parse_orientation(overrides["orientation"])
            if "orientation" in overrides
            else port.orientation
        ),
        layer=(_layer_index(overrides["layer"]) if "layer" in overrides else port.layer),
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
    """Return a copy of *port* with orientation rotated 180 degrees."""
    p = port.copy()
    p.orientation = (p.orientation + 180) % 360
    return p


def rotated(port, angle: float, center=None) -> _GfPort:
    """Return a copy of *port* rotated by *angle* degrees (CCW positive).

    Parameters
    ----------
    center : Port OR (float, float), optional
        Pivot for both position and orientation.  ``None`` rotates the port in
        place (orientation only).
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

    Exactly one of ``other``, ``x`` and ``y`` is given.  Both the position and
    the orientation are reflected.

    Parameters
    ----------
    other : Port OR (point, direction), optional
        Mirror line through its center along its orientation.
    x, y : float, optional
        Vertical mirror line at ``x`` or horizontal mirror line at ``y``, in
        microns.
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

    # Reflection across the line through *anchor* along *u*: R = 2 u u^T - I.
    refl = 2.0 * np.outer(u, u) - np.eye(2)
    center = anchor + refl @ (np.asarray(port.center, dtype=float) - anchor)
    direction = refl @ get_direction(port)
    return copy(port, center=center, orientation=direction)


def translated(port, *args) -> _GfPort:
    """Return a copy of *port* displaced by a vector.

    Parameters
    ----------
    *args
        Displacement, in microns: ``(dx, dy)``, ``dx, dy``, or ``dx`` alone
        (``dy = 0``).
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
            "translated(port, dx, dy) or translated(port, dx)"
        )
    if d.shape != (2,):
        raise TypeError(f"translated: cannot interpret {args!r} as a displacement")
    return copy(port, center=(port.center[0] + d[0], port.center[1] + d[1]))


def _connected_output_port(comp, port, in_name="o2", out_name="o1") -> _GfPort:
    """Port where *out_name* of *comp* lands when *in_name* is connected to *port*.

    Pure math -- computes the connect() transform (rotate *in_name* to face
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

    Parameters
    ----------
    cross_section : CrossSectionSpec, optional
        Extruded at the port width, tapered when the ``p_from`` and ``p_to``
        widths differ.  ``None`` fills a ``route_quad`` on ``p_from.layer``.
    """
    if cross_section is None:
        gf.routing.route_quad(component, p_from, p_to.copy(), layer=p_from.layer)
        return
    xs = gf.get_cross_section(cross_section)
    path = gf.path.Path([p_from.center, p_to.center])
    if np.isclose(p_from.width, p_to.width):
        extruded = gf.path.extrude(path, cross_section=xs.copy(width=p_from.width))
    else:
        extruded = gf.path.extrude_transition(
            path,
            gf.path.transition(
                xs.copy(width=p_from.width), xs.copy(width=p_to.width), width_type="linear"
            ),
        )
    # Absolute coordinates, so add_ref places it.
    component.add_ref(extruded)


def extend(
    port,
    distance: float = 10,
    new_width: "float | None" = None,
    add_to_component: "gf.Component | None" = None,
    cross_section: "CrossSectionSpec | None" = None,
) -> _GfPort:
    """Return a new port displaced from *port* by *distance* along its orientation.

    Parameters
    ----------
    distance : float
        Displacement, in microns.  Negative moves the port backwards, against
        its orientation; orientation and layer are preserved either way.
    new_width : float, optional
        Width of the returned port, in microns.  Defaults to ``port.width``.
    add_to_component : gf.Component, optional
        If provided, a straight waveguide segment connecting the two port
        positions is added to this component.  ``None`` defers to the port's
        bound component, if any (see `bind`).
    cross_section : CrossSectionSpec, optional
        Cross-section used when drawing into *add_to_component*.  ``None``
        uses the port's bound cross-section (see `bind`) if any, else a
        simple filled quad.
    """
    dv = distance * get_direction(port)
    if new_width is None:
        new_width = port.width
    add_to_component = _resolve_component(port, add_to_component)
    if cross_section is None:
        cross_section = _bound_value(port, "bind_cross_section")

    new_port = copy(port, center=port.center + dv, width=new_width)
    # Accumulate traversed length on the port; extending backwards still adds waveguide.
    new_port.info["pathlength"] = float(port.info.get("pathlength", 0.0)) + abs(distance)

    if add_to_component is not None and abs(distance) > 0:
        _draw_straight(add_to_component, port, new_port, cross_section)

    return new_port


def extend_to(port, other=None, *, x=None, y=None, allow_backwards=False, **kwargs) -> _GfPort:
    """Extend *port* along its direction until it reaches a target.

    Exactly one of ``other``, ``x`` and ``y`` is given; the extension is the
    signed `measure(..., along=True)` distance.

    Parameters
    ----------
    other : Port OR (float, float), optional
        Extends to the line through it perpendicular to the port's direction.
    x, y : float, optional
        Extends to the vertical line at ``x`` or the horizontal line at ``y``,
        in microns.
    allow_backwards : bool
        Allow a target *behind* the port; a backwards extension silently draws
        over the geometry the port came from.
    **kwargs
        Forwarded to `extend` (``add_to_component``, ``new_width``, ...).

    Raises
    ------
    ValueError
        If the target lies behind the port and ``allow_backwards`` is ``False``.
    """
    d = measure(port, other, x=x, y=y, along=True)
    if d < 0 and not allow_backwards:
        raise ValueError(
            f"extend_to: target lies {-d:g} um behind the port "
            f"(orientation {port.orientation:g} deg); pass allow_backwards=True "
            "to draw backwards deliberately"
        )
    return extend(port, d, **kwargs)


def _baked_radius(bend) -> "float | None":
    """The ``radius=`` keyword baked into a bend factory, else ``None``."""
    radius = getattr(bend, "keywords", {}).get("radius")
    return None if radius is None else float(radius)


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
    port after the bend; with no drawing target (see *add_to_component*) the
    output port is computed arithmetically and no geometry is created anywhere
    (dry run).
    The output port preserves the input port's name.

    If the port already faces *orientation* (modulo 360 degrees) the input port is
    returned unchanged and no geometry is added.

    Parameters
    ----------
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
    radius : float, optional
        Bend radius, in microns.  When not ``None`` it overrides the radius of whatever
        *bend* resolves to (the explicit factory, the port's bound bend or
        the default), so a chain can keep one bend factory and vary its
        radius per call; ``None`` (default) leaves the factory's own radius
        alone.  Raises if *bend* is a factory that takes no ``radius``.
    direction_override : int
        When non-zero, forces the turn direction (+1 left / CCW, -1 right /
        CW) instead of computing it automatically from *orientation*.
    add_to_component : gf.Component, optional
        Component to add the bend geometry to.  ``None`` defers to the
        port's bound component, if any (see `bind`).
    cross_section : CrossSectionSpec, optional
        Cross-section for the bend.  ``None`` uses the port's bound
        cross-section (see `bind`) if any, else the port's ``width`` and
        ``layer`` directly.  Either way the bend is drawn at the port's width.

    Returns
    -------
    Port
        Output port after the bend, with the same name as the input port.
    """
    if bend is None:
        bend = _bound_value(port, "bind_bend")
    if bend is None:
        bend = partial(gf.components.bend_euler_all_angle, radius=_DEFAULT_BEND_RADIUS)
    if isinstance(bend, numbers.Real):
        # Duck-typed: a bare number is a bend radius for the default euler.
        bend = partial(gf.components.bend_euler_all_angle, radius=float(bend))
    if radius is not None:
        if float(radius) <= 0:
            raise ValueError(f"bend_towards: radius must be positive, got {radius!r}")
        bend = partial(bend, radius=float(radius))
    if cross_section is None:
        cross_section = _bound_value(port, "bind_cross_section")

    orientation = _parse_orientation(orientation)
    angle = np.mod(180 + port.orientation - orientation, 360) - 180

    # A tolerance, not exact equality, else drift spawns a degenerate near-zero bend.
    if abs(angle) < 1e-6:
        return copy(port)  # value semantics: never alias the caller's port

    # Honor a forced turn direction by taking the long way to the same orientation.
    if direction_override and np.sign(angle) == np.sign(direction_override):
        angle -= 360 * np.sign(angle)

    # A long-way turn is realized as chained equal sub-bends (see _split_angle).
    n_sub, sub_angle = _split_angle(angle)

    if cross_section is None:
        extruded = gf.get_component(bend, angle=sub_angle, width=port.width, layer=port.layer)
    else:
        # Normalize to a plain CrossSection; a port's DCrossSection is unhashable.
        extruded = gf.get_component(
            bend,
            angle=sub_angle,
            cross_section=gf.get_cross_section(cross_section).copy(width=port.width),
        )

    # Arc length for pathlength accounting, from the factory's baked radius if needed.
    radius_hint = _baked_radius(bend)
    distance_ = n_sub * _component_length(
        extruded, abs(np.deg2rad(sub_angle)) * radius_hint if radius_hint else 0.0
    )

    add_to_component = _resolve_component(port, add_to_component)
    if add_to_component is None:
        # Dry run: pure arithmetic, else every call leaks a throwaway cell.
        new_port = port
        for _ in range(n_sub):
            new_port = _connected_output_port(extruded, new_port)
    else:
        cursor = port
        for _ in range(n_sub):
            b = add_to_component.add_ref_off_grid(extruded)
            # Position-only connect: a bend extruded from a cross-section carries optical ports.
            b.connect(
                "o2",
                cursor,
                allow_type_mismatch=True,
                allow_width_mismatch=True,
                allow_layer_mismatch=True,
            )
            cursor = b.ports["o1"]
        # Flush the off-grid vinsts, else a component never cached or written reads as a gap.
        if hasattr(add_to_component, "insert_vinsts"):
            add_to_component.insert_vinsts(recursive=False)
        # Inherit the input port's name and type -- bending an RF trace keeps it RF.
        new_port = cursor.copy(name=port.name, port_type=port.port_type)

    # The output port's geometry comes from the bend; its metadata continues the input chain.
    _copy_info(port.info, new_port.info)
    new_port.info["pathlength"] = float(port.info.get("pathlength", 0.0)) + distance_

    return new_port


def bend_west(port, **kwargs) -> _GfPort:
    """Bend *port* to face west (180 degrees). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=180, **kwargs)


def bend_east(port, **kwargs) -> _GfPort:
    """Bend *port* to face east (0 degrees). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=0, **kwargs)


def bend_north(port, **kwargs) -> _GfPort:
    """Bend *port* to face north (90 degrees). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=90, **kwargs)


def bend_south(port, **kwargs) -> _GfPort:
    """Bend *port* to face south (270 degrees). See `bend_towards` for keyword args."""
    return bend_towards(port, orientation=-90, **kwargs)


def bend_by(port, angle: float = 90, **kwargs) -> _GfPort:
    """Bend *port* by a relative *angle* (degrees, CCW positive).

    Keyword arguments are forwarded to `bend_towards`.
    """
    if abs(angle) >= 360:
        raise ValueError(
            f"bend_by: angle must be under a full turn, got {angle!r}; a whole circle "
            "returns to the same orientation and has no bend to draw"
        )
    # A target orientation cannot express a half turn or more, so name the winding as well.
    turn = np.mod(180 - angle, 360) - 180
    if not kwargs.get("direction_override") and not np.isclose(turn, -angle):
        kwargs["direction_override"] = int(np.sign(turn))
    return bend_towards(port, orientation=port.orientation + angle, **kwargs)


def bend_left(port, **kwargs) -> _GfPort:
    """Bend *port* 90 degrees left (CCW). See `bend_towards` for keyword args."""
    return bend_by(port, 90, **kwargs)


def bend_right(port, **kwargs) -> _GfPort:
    """Bend *port* 90 degrees right (CW). See `bend_towards` for keyword args."""
    return bend_by(port, -90, **kwargs)


def route_to(port, other, method: str = "intersection", add_to_component=None, **kwargs) -> _GfPort:
    """Route from *port* to *other* via :func:`layout.core.routing.connect`.

    Parameters
    ----------
    method : str
        The `connect` strategy: ``"intersection"`` | ``"ata"`` | ``"aaa"`` |
        ``"circular"`` | ``"spline"`` | ``"manhattan"`` | ``"linear"``.
    add_to_component : gf.Component, optional
        Target for the route geometry.  ``None`` uses *port*'s bound
        component; with neither, the route is solved but not placed (dry run
        for lengths/feasibility).
    **kwargs
        Forwarded to `connect` (``radius``, ``bend``, ``bend_width``,
        ``routing_width``, ``taper_length``, ``cross_section``, ...); *port*'s
        bound bend and cross-section fill those not given.

    Returns
    -------
    gf.Port
        The far-end port: a copy of *other* whose ``pathlength`` is *port*'s
        accumulated pathlength plus the route length, carrying *port*'s `bind`
        values, so a drawing chain continues its accounting through the route.

    See Also
    --------
    layout.core.routing.connect : Returns the route Component itself.
    """
    from layout.core.routing import connect  # deferred: routing imports this module

    add_to_component = _resolve_component(port, add_to_component)
    bound_bend = _bound_value(port, "bind_bend")
    if bound_bend is not None:
        if isinstance(bound_bend, numbers.Real):
            kwargs.setdefault("radius", float(bound_bend))
        else:
            kwargs.setdefault("bend", bound_bend)
            # Honor the factory's baked radius so routed bends match the chain's bends.
            kwargs.setdefault("radius", _baked_radius(bound_bend))
    bound_cs = _bound_value(port, "bind_cross_section")
    if bound_cs is not None:
        kwargs.setdefault("cross_section", bound_cs)
    route = connect(port, other, method=method, add_to_component=add_to_component, **kwargs)
    length = (
        float(route.length())
        if isinstance(route, gf.Path)
        else float(route.info.get("length", 0.0))
    )
    end = copy(other)
    end.info["pathlength"] = float(port.info.get("pathlength", 0.0)) + length
    # The chain's bindings continue at the far end.
    for key in ("bind_component", "bind_bend", "bind_cross_section"):
        if key in port.info or key in end.info:
            end.info[key] = port.info.get(key, "")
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


# Bound drawing defaults: live factories and CrossSections, which port.info cannot hold.
_BOUND_COMPONENTS: dict = {}
_BOUND_OBJECTS: dict = {}


def bind(port, component=None, *, bend=None, cross_section=None) -> _GfPort:
    """Return a copy of *port* with drawing defaults bound to it.

    Each call sets the bindings to exactly the given values -- omitted ones
    are cleared, so ``port.bind()`` removes all bindings.

    Parameters
    ----------
    component : gf.Component, optional
        Default drawing target: `extend`/`bend_*`/`route_to` draw into it when
        no explicit ``add_to_component=`` is given.
    bend : float OR callable, optional
        Default bend (a bare radius or a factory) for `bend_towards` and the
        cardinal/relative wrappers; `route_to` maps a radius onto
        ``connect(radius=...)`` and a factory onto ``connect(bend=...)``
        (using the factory's baked ``radius=`` keyword, if any, as the routing
        radius).
    cross_section : CrossSectionSpec, optional
        Default cross-section (spec string or object) for
        `extend`/`bend_*`/`route_to`.

    Notes
    -----
    Bindings live in ``port.info`` (``"bind_component"`` / ``"bind_bend"`` /
    ``"bind_cross_section"`` -- the ``bind_`` prefix keeps clear of
    gdsfactory's own port-info keys such as ``"cross_section"``, which it
    stamps on every extruded port).  Scalars and spec strings are stored
    directly; live objects via a module registry (their token is
    session-local).  Bindings propagate through
    ``copy``/`flipped`/`bend_*`/`route_to` like any other info::

        p = c.ports["o1"].bind(c, bend=100)
        end = p.extend(50).bend_north().extend_to(y=500).route_to(other)

    An explicit keyword at a call site overrides a binding (though ``None``
    means "use the binding", not "force the default").  A stale binding -- a
    port re-imported from GDS, a component renamed by ``@gf.cell``, a new
    session -- warns and is treated as unbound.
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
                stacklevel=3,
            )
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
            stacklevel=3,
        )
        return None
    return component


# Method installation on gf.Port

_METHODS = {
    "extend": extend,
    "extend_to": extend_to,
    "bend_towards": bend_towards,
    "bend_west": bend_west,
    "bend_east": bend_east,
    "bend_north": bend_north,
    "bend_south": bend_south,
    "bend_by": bend_by,
    "bend_left": bend_left,
    "bend_right": bend_right,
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
    "direction": get_direction,  # unit direction vector
    "position": get_position,  # center as ndarray
    "pathlength": get_pathlength,  # accumulated drawn length
}


def _is_ours(attr) -> bool:
    """True when a ``gf.Port`` attribute is one this module installed."""
    fn = attr.fget if isinstance(attr, property) else attr
    return getattr(fn, "__module__", "") == __name__ or getattr(fn, "_layout_ports_wrapper", False)


def install() -> None:
    """Attach the port helpers as methods/properties on ``gf.Port``.

    Idempotent.  Raises ``AttributeError`` if ``gf.Port`` (kfactory
    ``DPort``) already defines one of the names -- a future upstream release
    claiming a name must fail loudly here rather than be silently shadowed.
    (``copy`` is the sanctioned exception: it wraps and defers to the
    original.)
    """
    for name, fn in _METHODS.items():
        existing = getattr(gf.Port, name, None)
        if existing is not None and not _is_ours(existing):
            raise AttributeError(
                f"gf.Port already defines {name!r} (upstream collision); "
                "rename the layout.core.ports helper before installing"
            )
        setattr(gf.Port, name, fn)
    for name, fn in _WRAPPED.items():
        setattr(gf.Port, name, fn)
    for name, fn in _PROPERTIES.items():
        existing = getattr(gf.Port, name, None)
        if existing is not None and not _is_ours(existing):
            raise AttributeError(
                f"gf.Port already defines {name!r} (upstream collision); "
                "rename the layout.core.ports helper before installing"
            )
        setattr(gf.Port, name, property(fn))
