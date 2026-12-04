"""
Fiber-facing couplers and the chip-scale assemblies built from them.

:func:`tapered_fiber_linear` draws the inverse taper that meets a lensed/tapered fiber,
:func:`tapered_fiber_3d` adds its double-etch conversion, and :func:`tapered_fiber_coupler`
wraps that in the alignment furniture (fiber footprint, ticks, glue spots, oxide opening,
logos, labels). :func:`tapered_fiber_inout` and :func:`tapered_fiber_device` compose them
into whole chips, terminating their facet ends with
:func:`layout.coupling.edge.edge_coupler`; :func:`tapered_fiber_test` loops two couplers
back to back on one side and reaches no facet. All three flatten their geometry and
publish no ports.

Every composite takes its parts as ``*_spec`` factories (``taper_spec``,
``tapered_fiber_spec``, ``edge_coupler_spec``, ``device_spec``), so a caller customizes
with ``functools.partial`` -- ``tapered_fiber_780`` and ``tapered_fiber_1550`` are the two
in-house presets. All are called with no arguments except ``tapered_fiber_spec`` in
:func:`tapered_fiber_inout` and :func:`tapered_fiber_device`, which is handed
``bend_side`` and the composite's ``**kwargs``.
"""

from functools import partial

import gdsfactory as gf
import numpy as np

from layout.core.layers import Layers
from layout.core.logos import get_cal, get_ionq
from layout.core.routing import connect
from layout.core.text import text
from layout.coupling.edge import edge_coupler


@gf.cell
def tapered_fiber_linear(
    length=50,
    width1=0.5,
    width2=0.2,
    taper_length=None,
):
    """Just the part that couples with the fiber: a linear taper, padded out to ``length``.

    Parameters
    ----------
    length : float
        Total length, in microns.
    width1, width2 : float
        Taper widths at ``o1`` and ``o2``, in microns.
    taper_length : float, optional
        Taper length, in microns; ``None`` is the whole ``length``. Anything shorter puts
        the balance into a straight at ``width1`` behind ``o1``.

    Returns
    -------
    gf.Component
        Ports ``o1`` at the ``width1`` end and ``o2`` at the ``width2`` end.
    """
    c = gf.Component()

    if taper_length is None:
        taper_length = length

    taper = c.add_ref(
        gf.components.taper(length=taper_length, width1=width1, width2=width2, layer=Layers.wg)
    )
    p = taper.ports["o1"]
    q = taper.ports["o2"]

    if taper_length < length:
        dx = length - taper_length
        taper.move((dx, 0))
        p = taper.ports["o1"]
        q = taper.ports["o2"]
        p = p.extend(dx, add_to_component=c)

    c.add_ports([p, q])

    return c


@gf.cell
def tapered_fiber_3d(
    taper_spec=tapered_fiber_linear,
    overhang=120,
    release_width=31,
):
    """Part that couples to the fiber, plus the converter to the waveguide layer: the 3D design.

    Parameters
    ----------
    taper_spec : ComponentFactory
        Fiber-coupling part, registered with its ``o1`` at ``x = 0`` and covered by a
        double-etch strip, starting at the published ``o1``, that releases the taper.
    overhang : float
        Length, in microns, the release strip runs past the taper's east end.
    release_width : float
        Width of the release strip, in microns.

    Returns
    -------
    gf.Component
        Ports ``o1`` and ``o2`` of ``taper_spec``, with ``o1`` extended 20 microns.
    """
    c = gf.Component()

    taper = c.add_ref(taper_spec())
    taper.move((-taper.ports["o1"].center[0], 0))

    p1 = taper.ports["o1"]
    p1 = p1.extend(20, add_to_component=c)
    p2 = taper.ports["o2"]

    x1 = p1.center[0]
    x2 = p2.center[0] + overhang
    w = release_width

    c.add_polygon(
        [
            (x1, -w / 2),
            (x1, w / 2),
            (x2, w / 2),
            (x2, -w / 2),
        ],
        layer=Layers.wg_doubleetch,
    )

    c.add_ports([p1, p2])

    return c


def _bend_by_width_transition(component, port, angle, radius, end_width, npoints=33):
    """Draw a circular bend whose width changes smoothly from the input port."""
    if radius <= 0 or angle == 0 or end_width <= 0:
        raise ValueError("Require positive radius/end_width and a nonzero bend angle")

    start = np.asarray(port.center, dtype=float)
    heading = np.radians(port.orientation)
    turn = np.radians(angle)
    turn_sign = np.sign(turn)
    normal = np.array([-np.sin(heading), np.cos(heading)])
    center = start + turn_sign * radius * normal
    radial = start - center

    fractions = np.linspace(0.0, 1.0, npoints)
    rotations = turn * fractions
    cos_rot = np.cos(rotations)
    sin_rot = np.sin(rotations)
    centers = center + np.column_stack(
        (radial[0] * cos_rot - radial[1] * sin_rot, radial[0] * sin_rot + radial[1] * cos_rot)
    )
    headings = heading + rotations
    normals = np.column_stack((-np.sin(headings), np.cos(headings)))
    smoothstep = fractions**2 * (3 - 2 * fractions)
    widths = port.width + (end_width - port.width) * smoothstep
    upper = centers + normals * (widths[:, None] / 2)
    lower = centers - normals * (widths[:, None] / 2)
    polygon = np.vstack((upper, lower[::-1]))
    component.add_polygon(polygon.tolist(), layer=port.layer)

    endpoint = centers[-1]
    return gf.Port(
        name=port.name,
        center=tuple(endpoint),
        width=end_width,
        orientation=(port.orientation + angle) % 360,
        layer=port.layer,
    )


@gf.cell
def tapered_fiber_coupler(
    taper_spec=tapered_fiber_3d,
    tapered_fiber_angle=1.5,
    tapered_fiber_length=5e3,
    bend_radius=40,
    bend_side=1,
    draw_logos=True,
    label="1550",
    label2="",
    suspension_window_offset=0,
    suspension_window_length=2e3,
    suspension_window_width=12,
    suspension_window_flare=2,
    output_bend_end_width=None,
):
    """Tapered fiber coupler plus mode converter, with glue spots, alignment ticks and logos.

    The fiber is drawn as a footprint running east from its own tip at the origin, over
    the taper, whose narrow end sits further east beneath it; two glue-spot windows lie
    under the fiber and an oxide opening surrounds the taper.

    Parameters
    ----------
    taper_spec : ComponentFactory
        Fiber-coupling part plus its converter, :func:`tapered_fiber_3d` by default.
    tapered_fiber_angle : float
        Drawn taper angle of the fiber, in degrees.
    tapered_fiber_length : float
        Distance from the tip to where the fiber reaches its full 250 micron width, in
        microns.
    bend_radius, bend_side : float
        Radius of the 30 degree output bend, in microns; the signs of ``bend_side`` and
        ``bend_radius`` together turn it up or down.
    draw_logos : bool
        Draws the logos beside the glue spots.
    label, label2 : str
        Text written above and below the coupler, twice: small on the waveguide layer at
        the taper, large on the double-etch layer between the glue spots.
    suspension_window_offset, suspension_window_length : float
        Start of the oxide opening behind the fiber tip, and its length, in microns.
    suspension_window_width : float
        Width of the oxide opening at its start, in microns.
    suspension_window_flare : float
        Opening angle of the oxide opening, in units of ``tapered_fiber_angle``.
    output_bend_end_width : float, optional
        If set, smoothly widen the output bend from its input width to this width
        along the curved section itself.

    Returns
    -------
    gf.Component
        Port ``o1`` leaving west at the taper's back and ``o2`` leaving east through the
        output bend.
    """
    c = gf.Component()

    # Fiber taper.
    taper = c.add_ref(taper_spec())

    # Output bend and taper
    radius = abs(bend_radius)
    angle = -bend_side * np.sign(bend_radius) * 30
    if output_bend_end_width is None:
        p = taper.ports["o2"].bend_by(angle, radius=radius, add_to_component=c)
    else:
        p = _bend_by_width_transition(
            c,
            taper.ports["o2"],
            angle=angle,
            radius=radius,
            end_width=output_bend_end_width,
        )
    p = p.extend(20, add_to_component=c, new_width=0.8)

    # Input taper
    q = taper.ports["o1"].extend(20, add_to_component=c, new_width=0.8)
    q2 = q.extend(10, add_to_component=c, new_width=0.8)

    c.add_ports([p, q2])

    # Triangle representation of the fiber.
    tapered_fiber_width = tapered_fiber_length * np.tan(np.radians(tapered_fiber_angle))
    tapered_fiber_extension = 5e3
    c.add_polygon(
        [
            (tapered_fiber_length, -tapered_fiber_width / 2),
            (tapered_fiber_length, -125),
            (tapered_fiber_length + tapered_fiber_extension, -125),
            (tapered_fiber_length + tapered_fiber_extension, 125),
            (tapered_fiber_length, 125),
            (tapered_fiber_length, tapered_fiber_width / 2),
            (0, 0),
        ],
        layer=Layers.fiber,
    )

    # Ticks for aligning the tip of the fiber.
    alignment_mark_x = 0
    for i in [-1, 1]:
        x1 = alignment_mark_x
        w = 15
        d1 = 0.25
        d2 = 5
        c.add_polygon(
            [
                (x1 + d1, i * w / 2 + d2),
                (x1 + d1, i * w / 2 - d2),
                (x1 - d1, i * w / 2 - d2),
                (x1 - d1, i * w / 2 + d2),
            ],
            layer=Layers.wg,
        )

    # Glue spots
    glue_spot_width = 200
    glue_spot_offset = 450 + taper.ports["o2"].center[0]

    X = [glue_spot_offset, glue_spot_offset + 500]

    for x in X:
        for glue_layer in [Layers.wg_doubleetch, Layers.via]:
            c.add_ref(
                gf.components.circle(
                    radius=glue_spot_width / 2,
                    layer=glue_layer,
                )
            ).move((x, 0))
    glue_radius = glue_spot_width / 2
    c.info["glue_spot_bbox"] = (
        min(X) - glue_radius,
        max(X) + glue_radius,
        -glue_radius,
        glue_radius,
    )

    # Place the suspension-window start relative to the alignment mark.
    suspension_window_start = alignment_mark_x - suspension_window_offset
    open_length = suspension_window_length
    open_width = open_length * np.tan(np.radians(tapered_fiber_angle * suspension_window_flare))
    c.add_polygon(
        [
            (suspension_window_start + open_length, -3 - open_width / 2),
            (suspension_window_start, -suspension_window_width / 2),
            (suspension_window_start, suspension_window_width / 2),
            (suspension_window_start + open_length, 3 + open_width / 2),
        ],
        layer=Layers.via,
    )

    # Optional process logos.
    if draw_logos:
        x = taper.ports["o2"].center[0] / 2
        c.add_ref(get_cal(width=20, layer=Layers.wg)).move((x, 27))
        c.add_ref(get_ionq(width=16, layer=Layers.wg)).move((x, -27))

    # Text
    for x, layer, size in zip(
        [-20, glue_spot_offset + 250],
        [Layers.wg, Layers.wg_doubleetch],
        [5, 20],
    ):
        for s, label_ in zip([1, -1], [label, label2]):
            if not label_:
                continue
            c.add_ref(
                text(
                    text=label_,
                    layer=layer,
                    size=size,
                    justify="center",
                )
            ).move(
                (
                    x,
                    (1 * s - 0.5) * size + s * 15 + (30 if layer == Layers.wg_doubleetch else 0),
                )
            )

    return c


# 780 nm tapered fiber coupler
tapered_fiber_780 = partial(
    tapered_fiber_coupler,
    taper_spec=partial(
        tapered_fiber_3d,
        taper_spec=partial(
            tapered_fiber_linear,
            width1=0.5,
            width2=0.2,
            length=20,
        ),
    ),
)

# 1550 nm tapered fiber coupler
tapered_fiber_1550 = partial(
    tapered_fiber_coupler,
    taper_spec=partial(
        tapered_fiber_3d,
        taper_spec=partial(
            tapered_fiber_linear,
            width1=0.7,
            width2=0.2,
            length=50,
        ),
    ),
)


@gf.cell
def tapered_fiber_coupler_parallel(
    taper_spec=tapered_fiber_3d,
    tether_length=500,
    bend_radius=100,
    bend_side=1,
):
    """Tapered-fiber coupler with a straight, waveguide-parallel edge facet.

    The fiber taper and its double-etch converter are placed at the origin. Its
    narrow ``o2`` output is carried through a 90 degree tether bend and a straight
    run to an edge-coupler facet. ``o1`` remains the west-facing device connection.
    """
    c = gf.Component()
    taper = c.add_ref(taper_spec())
    q = taper.ports["o1"].extend(20, add_to_component=c, new_width=0.8)

    # Turn the taper output onto the parallel (horizontal) facet axis, then route
    # to a west-facing edge coupler. bend_side selects which side of the taper
    # the bend occupies.
    p = taper.ports["o2"].bend_by(-90 * bend_side, radius=bend_radius, add_to_component=c)
    p = p.extend(tether_length, add_to_component=c, new_width=0.8)
    edge = c.add_ref(edge_coupler()).rotate(180)
    edge.connect("o2", p)
    c.add_port("o1", port=q)
    c.add_port("o2", port=edge.ports["o1"])
    return c


@gf.cell
def tapered_fiber_test(
    tapered_fiber_spec=tapered_fiber_1550,
    spacing_y=300,
    tapered_fiber_angle=10,
):
    """Same-side, U-shaped tapered fiber coupler test.

    Two couplers with their ``o1`` ends joined by a circular
    :func:`layout.core.routing.connect` route.

    Parameters
    ----------
    spacing_y : float
        Separation of the two couplers, in microns.
    tapered_fiber_angle : float
        Angle each coupler is splayed out by, in degrees.

    Returns
    -------
    gf.Component
        Flattened, with no ports.
    """
    c = gf.Component()

    ports = []

    for s in [-1, 1]:
        dev = (
            c.add_ref(tapered_fiber_spec())
            .rotate(tapered_fiber_angle * s)
            .move((0, s * spacing_y / 2))
        )
        ports.append(dev.ports["o1"])

    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )

    c.flatten()

    return c


@gf.cell
def tapered_fiber_device(
    tapered_fiber_spec1=None,
    tapered_fiber_spec2=tapered_fiber_1550,
    edge_coupler_spec=edge_coupler,
    chip_length=21e3,
    tapered_fiber_angle=10,
    taper_same_side=False,
    device_spec=None,
    ports=None,
    **kwargs,
):
    """Full device: tapered fiber couplers joined by a long waveguide, optionally through a device.

    The middle device -- a mux or MZI, say -- serves the more complicated DFG or SQZ
    experiments. Fiber 2 sits near the east facet; fiber 1 goes to the west facet, or
    beside fiber 2 when ``taper_same_side`` is set. The free ``o1`` ends are the arms the
    middle device is spliced between. With no fiber 1 and no device, the west edge coupler
    is wired straight across to fiber 2's arm.

    Parameters
    ----------
    tapered_fiber_spec1, tapered_fiber_spec2 : ComponentFactory, optional
        Fiber-coupler factories, called with ``bend_side`` and ``kwargs``. ``None`` omits
        one.
    edge_coupler_spec : ComponentFactory
        Facet coupler each fiber's ``o2`` is routed out to.
    chip_length : float
        Facet-to-facet width, in microns. Each edge coupler's cell origin lands at
        plus or minus half ``chip_length``, putting its facet end half an edge-coupler
        length beyond.
    tapered_fiber_angle : float
        Rotation applied to each fiber coupler, in degrees.
    taper_same_side : bool or float
        Puts fiber 1 on the same (east) side as fiber 2, offset this many microns in y.
        ``True`` means 300; ``False`` sends fiber 1 to the west facet instead.
    device_spec : ComponentFactory, optional
        4-port device to splice between the two fiber arms. Its two unused ports are
        routed to their own edge couplers as diagnostics.
    ports : (str, str), optional
        The device ports spliced to fiber 1 and fiber 2. With ``taper_same_side`` only
        ``("o4", "o1")``, a coupler's bar path along the lower guide; else ``("o2", "o4")``,
        its cross path (the default), or ``("o2", "o3")``, the bar path along the upper guide.
    **kwargs
        Forwarded to both fiber-coupler specs.

    Returns
    -------
    gf.Component
        Flattened, with no ports.

    Raises
    ------
    ValueError
        For a combination whose arms are never drawn: ``device_spec`` needs both
        fibers, and omitting ``tapered_fiber_spec1`` needs ``tapered_fiber_spec2`` to
        wire the west edge coupler across to, and rules out ``taper_same_side``. Also
        for any other ``ports``.
    """
    if device_spec is not None:
        missing = [
            n
            for n, s in (
                ("tapered_fiber_spec1", tapered_fiber_spec1),
                ("tapered_fiber_spec2", tapered_fiber_spec2),
            )
            if s is None
        ]
        if missing:
            raise ValueError(
                "tapered_fiber_device: device_spec is spliced between the two fiber "
                f"arms, so it requires {' and '.join(missing)}"
            )
    if tapered_fiber_spec1 is None and tapered_fiber_spec2 is None:
        raise ValueError(
            "tapered_fiber_device: with no tapered_fiber_spec1 the west edge coupler is "
            "wired across to fiber 2, so it requires tapered_fiber_spec2"
        )
    if tapered_fiber_spec1 is None and taper_same_side:
        raise ValueError(
            "tapered_fiber_device: taper_same_side puts fiber 1 beside fiber 2, so it "
            "requires tapered_fiber_spec1"
        )

    c = gf.Component()

    taper_position = chip_length / 2 - 1.5e3

    if tapered_fiber_spec2 is not None:
        tf2 = (
            c.add_ref(tapered_fiber_spec2(bend_side=+1, **kwargs))
            .rotate(tapered_fiber_angle)
            .move((taper_position, 75))
        )

        p = tf2.ports["o1"].bend_west()
        tf2.move((0, -p.center[1]))
        p = tf2.ports["o1"].bend_west(add_to_component=c, radius=500)

        ec2 = c.add_ref(edge_coupler_spec()).rotate(180).move((chip_length / 2, -40))

        connect(
            ec2.ports["o2"],
            tf2.ports["o2"],
            method="intersection",
            add_to_component=c,
            radius=500,
        )

    if tapered_fiber_spec1 is not None:
        tf1 = c.add_ref(
            tapered_fiber_spec1(bend_side=(1 if taper_same_side else -1), **kwargs)
        ).rotate(tapered_fiber_angle)

        q = tf1.ports["o1"].bend_west()
        tf1.move((0, -q.center[1]))

        if taper_same_side:
            if taper_same_side is True:
                taper_same_side = 300
            tf1.move((taper_position, taper_same_side))
        else:
            tf1.move((-taper_position - 100, 100))

        q = tf1.ports["o1"].bend_west(add_to_component=c)

        if taper_same_side:
            ec1 = (
                c.add_ref(edge_coupler_spec())
                .rotate(180)
                .move((chip_length / 2, taper_same_side - 40))
            )
            connect(
                ec1.ports["o2"],
                tf1.ports["o2"],
                method="intersection",
                add_to_component=c,
                radius=500,
            )

    if not taper_same_side:
        ec1 = c.add_ref(edge_coupler_spec())

        if tapered_fiber_spec1 is not None:
            qq = tf1.ports["o2"].bend_west(add_to_component=c, radius=150)
            ec1.move((-chip_length / 2, qq.center[1]))
            connect(
                ec1.ports["o2"],
                qq,
                method="intersection",
                add_to_component=c,
                radius=150,
            )
        else:
            ec1.move((-chip_length / 2, 0))

    kwargs_connect = dict(
        method="intersection",
        add_to_component=c,
        routing_width=2,
        bend_width=0.8,
        radius=150,
        taper_length=50,
    )

    if device_spec is not None:
        device_position = chip_length / 2 - 1e3
        dev = c.add_ref(device_spec())
        routes = (("o4", "o1"),) if taper_same_side else (("o2", "o4"), ("o2", "o3"))
        ports = routes[0] if ports is None else tuple(ports)
        if ports not in routes:
            raise ValueError(f"ports={ports!r} must be one of {routes}")
        port1, port2 = ports
        anchor = dev.ports[port2 if taper_same_side else port1].center
        dev.move((-anchor[0] - device_position, -anchor[1] + (taper_same_side or 0)))

        connect(dev.ports[port2], p, **kwargs_connect)
        connect(dev.ports[port1], q, **kwargs_connect)

        # Diagnostic ports
        spare = sorted({"o1", "o2", "o3", "o4"} - {port1, port2})
        yy = [-90, 400]
        for i, port in enumerate(spare):
            pp = dev.ports[port]
            if i == 0:
                y = pp.center[1]
            else:
                y = yy[taper_same_side != 0]

            j = -(2 * i - 1)
            ec = c.add_ref(edge_coupler_spec())
            ec.rotate(i * 180)
            ec.move((-j * chip_length / 2, y))

            if i == 1:
                pp = pp.copy(center=(pp.center[0] + 300, y))
                connect(
                    dev.ports[port],
                    pp.flipped(),
                    method="circular",
                    add_to_component=c,
                    radius=150,
                )

            connect(
                ec.ports["o2"],
                pp,
                method="intersection",
                add_to_component=c,
                radius=150,
            )

    if tapered_fiber_spec1 is None:
        connect(ec1.ports["o2"], p, **kwargs_connect)

    c.flatten()

    return c


@gf.cell
def tapered_fiber_inout(
    tapered_fiber_spec=tapered_fiber_1550,
    edge_coupler_spec=edge_coupler,
    chip_length=5e3,
    tapered_fiber_angle=5,
    **kwargs,
):
    """Different-side tapered fiber in/out coupler test, connected by an S-bend waveguide.

    The two couplers face opposite facets, each ``o2`` bending out to its own edge
    coupler, while their ``o1`` ends meet in the middle.

    Parameters
    ----------
    edge_coupler_spec : ComponentFactory
        Facet coupler each ``o2`` is routed out to.
    chip_length : float
        Facet-to-facet width, in microns. Each edge coupler's cell origin sits at plus or
        minus half ``chip_length``, and its facet end reaches half an edge-coupler length
        beyond.
    tapered_fiber_angle : float
        Angle the couplers are splayed off their facets, in degrees.
    **kwargs
        Forwarded to ``tapered_fiber_spec``.

    Returns
    -------
    gf.Component
        Flattened, with no ports.
    """
    c = gf.Component()

    taper_position = 200

    ports = []

    for i in range(2):
        j = 2 * i - 1
        ang = i * 180

        tf = (
            c.add_ref(tapered_fiber_spec(bend_side=+1, **kwargs))
            .rotate(180 + ang + tapered_fiber_angle)
            .move((j * taper_position, -j * 100))
        )

        # Center connection
        ports.append(tf.ports["o1"])

        # Output edge coupler
        p = tf.ports["o2"].bend_towards(180 + ang, add_to_component=c, radius=1000)

        ec = c.add_ref(edge_coupler_spec()).rotate(ang).move((j * chip_length / 2, p.center[1]))

        connect(
            p,
            ec.ports["o2"],
            add_to_component=c,
        )

    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )

    c.flatten()

    return c
