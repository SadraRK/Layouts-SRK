"""
Test-structure builders: grating-to-grating loopbacks and facet fan-outs.

:func:`connect_grating_couplers` routes a device between two gratings;
:func:`connect_edge_couplers` runs every port of a device out to the chip facets and caps
each one with a :func:`layout.coupling.edge.edge_coupler`. :func:`waveguide_grating` is a
grating-coupled U of waveguide for propagation loss, and :func:`waveguide_grating_nest`
nests several for a cutback.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from kfactory import kdb

from layout.core.layers import Layers
from layout.core.ports import Port
from layout.core.routing import connect
from layout.core.text import text
from layout.coupling.edge import edge_coupler
from layout.coupling.grating import grating


def _optical_ports(ports):
    """The optical ports, one per guide: a port named twice keeps its ``o``-number."""
    physical = {}
    for port in (p for p in ports if p.port_type == "optical"):
        key = (
            round(float(port.center[0]), 3),
            round(float(port.center[1]), 3),
            round(float(port.orientation), 3),
        )
        numbered = port.name[:1] == "o" and port.name[1:].isdigit()
        kept = physical.get(key)
        if kept is None or (numbered and not (kept.name[:1] == "o" and kept.name[1:].isdigit())):
            physical[key] = port
    return list(physical.values())


@gf.cell
def connect_edge_couplers(
    component,
    position,
    chip_length,
    horizontal=True,
    label="",
    dy=None,
    stub_length=20,
    routing_width=0.8,
    radius=200,
    taper_length=500,
    edge_length=1e3,
    edge_width=3,
    label_size=20,
):
    """Run each optical port of ``component`` out to a chip facet, capped with an edge coupler.

    Each port is bent toward a facet, routed out with an ``ata`` route and terminated in a
    :func:`layout.coupling.edge.edge_coupler` straddling that facet.

    Parameters
    ----------
    position : (float, float)
        Placement of ``component``, in microns.
    chip_length : float
        Facet-to-facet span, in microns. Each coupler's cell origin lands at
        plus or minus half ``chip_length``, putting its facet end half an ``edge_length``
        beyond.
    horizontal : bool
        Axis the couplers run along. A port already on this axis runs straight out to its
        own side; a port on the other axis takes a quarter turn, putting the two ends of
        that axis into a Z: unset, the west-facing ports go north and the east-facing ports
        go south; set, the north-facing ports go west and the south-facing ports go east.
    label : str
        Written beside each coupler, suffixed with the port name.
    dy : float, optional
        Coupler pitch at the facet, in microns, so a fan of ports lands on a regular
        spacing centered on the fan. ``None`` keeps each port on its own line.
    stub_length : float
        Narrowing stub drawn at each port ahead of the route, in microns.
    routing_width : float
        Width, in microns, of the stub, of the routed straights and of the coupler's
        chip end.
    radius : float
        Bend radius, in microns, for the turn out of each port and the route to its
        coupler.
    taper_length, edge_length, edge_width : float
        Edge-coupler geometry, in microns: widening taper, facet run, facet width.
    label_size : float
        Text size of each label, in microns.

    Returns
    -------
    gf.Component
        The ports of ``component`` plus one ``ec_<name>`` facet port per coupler, facing
        off the chip and continuing that port's ``pathlength`` chain.

    Raises
    ------
    ValueError
        If a port sits off the 90 degree grid.
    """
    c = gf.Component()
    ref = c.add_ref(component).move(position)
    c.add_ports(list(ref.ports))

    # Which facet each port leaves through, as a quarter-turn index east/north/west/south.
    routes = []
    for port in _optical_ports(ref.ports):
        turns = float(port.orientation) / 90
        if abs(turns - round(turns)) > 1e-6:
            raise ValueError(
                f"connect_edge_couplers: port {port.name!r} at {port.orientation:g} deg is "
                "off the 90 deg grid"
            )
        axis = int(round(turns)) % 4
        out = axis if (axis % 2 == 0) == bool(horizontal) else 3 - axis
        p = port.extend(stub_length, new_width=routing_width, add_to_component=c)
        routes.append((out, port.name, p.bend_towards(90 * out, radius=radius, add_to_component=c)))

    for out in sorted({r[0] for r in routes}):
        lat = 1 - out % 2
        sign = 1 if out < 2 else -1
        group = sorted((r for r in routes if r[0] == out), key=lambda r: r[2].center[lat])

        offsets = [r[2].center[lat] for r in group]
        if dy is not None:
            offsets = np.mean(offsets) + dy * (np.arange(len(group)) - (len(group) - 1) / 2)

        for (_, name, p), offset in zip(group, offsets):
            facet = np.zeros(2)
            facet[out % 2] = sign * chip_length / 2
            facet[lat] = offset

            ec = c.add_ref(
                edge_coupler(
                    length=edge_length,
                    width=edge_width,
                    taper_length=taper_length,
                    taper_width=routing_width,
                )
            ).rotate((90 * out + 180) % 360)
            ec.move(tuple(float(v) for v in facet))

            q = p.route_to(
                ec.ports["o2"],
                method="ata",
                add_to_component=c,
                routing_width=routing_width,
                radius=radius,
            )
            c.add_ports(
                [
                    ec.ports["o1"].copy(
                        name=f"ec_{name}",
                        pathlength=q.pathlength + edge_length + taper_length,
                    )
                ]
            )

            text_position = facet.copy()
            text_position[out % 2] -= sign * edge_length / 2
            text_position[lat] += 2 * label_size
            c.add_ref(text(text=label + str(name), size=label_size, justify="center")).move(
                tuple(float(v) for v in text_position)
            )

    return c


def _grating_ports(ports):
    """The two port names a grating pair attaches to by default.

    Two optical ports are taken as they are; ports all facing one way give the outermost two
    across that direction; otherwise ``o1`` with ``o3``, else ``o2``.
    """
    optical = _optical_ports(ports)
    if len(optical) < 2:
        raise ValueError(
            f"connect_grating_couplers: need two optical ports, got {[p.name for p in optical]}"
        )
    if len(optical) == 2:
        return tuple(p.name for p in optical)
    if len({round(p.orientation) % 360 for p in optical}) == 1:
        axis = 1 if round(optical[0].orientation) % 180 == 0 else 0
        ends = sorted(optical, key=lambda p: p.center[axis])
        return ends[-1].name, ends[0].name
    return ("o1", "o3") if "o3" in {p.name for p in optical} else ("o1", "o2")


@gf.cell
def connect_grating_couplers(
    device_spec=None,
    grating_spec=grating,
    ports=None,
    separation=(-50, 50),
    shape=None,
    shift_grating_x=0,
    label: str = "test_grating",
    bend_kwargs={},
    center: bool = True,
    loop_height: float | None = None,
    **kwargs,
):
    """Grating -> ``device_spec`` -> grating test structure, routed from the device's own ports.

    With no ``device_spec`` the two gratings are looped straight back to each other.

    Parameters
    ----------
    device_spec : ComponentFactory, optional
        Device to test, called with ``kwargs``.
    grating_spec : ComponentFactory
        Grating factory; called with ``kwargs`` when there is no ``device_spec``, else
        with no arguments.
    ports : (str, str), optional
        The two device ports the gratings attach to. ``None`` takes the device's two
        optical ports, the outermost two when they all face one way, else ``o1`` with
        ``o3`` (or ``o2``); fewer than two raises. A port off the 90 degree grid first
        turns onto it. The device never moves; the gratings go west of it:

        * one north and one south, bounding box narrower than 500 microns (a ring): the
          input grating goes below the box and one route loops around its right and top;
        * one north and one south, box 500 microns or wider (a racetrack): the gratings sit
          three bend radii west of ``ports[0]`` and both ports route straight to them;
        * one west and one east on a line with device on both sides (an inside-coupled
          racetrack's bus ends): the input grating caps the west port and the east one
          loops back through the device's interior;
        * anything else: each port heads west clear of the device, round its far side,
          and the lower one is capped by the input grating while the upper one drops into
          the output grating from above, climbing first when it would arrive too low.
    separation : (float, float)
        *Added*, in microns, to the output grating's offset from the input one -- the
        opposite sign to :func:`layout.coupling.grating.grating_loopback`, which subtracts it, so
        ``separation=(0, 100)`` moves the output grating *up*. Where the device ports are
        vertical, ``dx`` displaces the input grating along ``-x`` instead.
    shape : (float, float), optional
        Overrides the arrangements above: the device origin goes 40 microns east of the first
        grating's port and the route turns at ``(x, y/2)`` and ``(x/2, y)`` on its way to
        the second.
    shift_grating_x : float
        Moves the gratings toward ``+x`` in the wide north/south branch, in microns.
    label : str
        Drawn beside the input grating; the default ``"test_grating"`` is replaced by the
        grating and device cell names.
    bend_kwargs : dict
        Forwarded to every route; its ``radius`` (50 when absent) also sets the turns a
        port makes to head west.
    center : bool
        Center the structure on its bounding box; ``False`` leaves the device at the origin.
    loop_height : float, optional
        Height of the route's top run above the output grating's port, in microns, where a
        route drops into that grating from above; ``None`` keeps it one bend radius up.
    **kwargs
        Forwarded to ``device_spec``, or to ``grating_spec`` when there is no device.

    Returns
    -------
    gf.Component
        Publishes no ports.
    """
    bend_kwargs = dict(bend_kwargs)  # the branches below fill in defaults

    c = gf.Component()
    sub = gf.Component(label + c.name)

    if device_spec is None:
        gra = grating_spec(**kwargs)
    else:
        gra = grating_spec()

    g1 = c.add_ref(gra).rotate(180)
    g2 = c.add_ref(gra).rotate(-90)

    c1 = np.array(g1.center)

    d = None

    if device_spec is not None:
        d = c.add_ref(device_spec(**kwargs))

        if ports is None:
            ports = _grating_ports(d.ports)

        p1 = d.ports[ports[0]]
        p2 = d.ports[ports[1]]

        if shape is None:
            # A port off the 90 deg grid first turns onto it.
            r = bend_kwargs.get("radius") or 50
            p1, p2 = (
                p.bend_towards(90 * round(p.orientation / 90) % 360, radius=r, add_to_component=c)
                for p in (p1, p2)
            )
            west, east = (p1, p2) if p1.orientation == 180 else (p2, p1)

            def drop(p):
                """Route *p*, heading west or east, along a rectangle down into ``g2``."""
                g = g2.ports["o1"]
                top = g.y + (r if loop_height is None else loop_height)
                if p.orientation == 0 or p.y < top:
                    p = p.bend_north(radius=r, add_to_component=c)
                    p = p.extend_to(y=max(p.y, top - r), add_to_component=c)
                    p = p.bend_west(radius=r, add_to_component=c)
                g = g.extend_to(y=p.y - r, add_to_component=c).bend_east(
                    radius=r, add_to_component=c
                )
                connect(g, p, add_to_component=c, **bend_kwargs)

            # Device grows to take in the turned ports, so every escape below runs outside it.
            bbox = d.dbbox() + kdb.DBox(*p1.center, *p2.center)
            # A shared line off the center, with device on both sides of it, is enclosed.
            inward = {p1.orientation, p2.orientation} == {0, 180} and (
                abs(east.y - west.y) < 1e-3 < abs(bbox.center().y - west.y)
                and bbox.bottom + west.width < west.y < bbox.top - west.width
            )
            if inward:
                # The ports open into the device: the west one is capped, the east one loops back.
                g1.connect("o1", west.extend(10), allow_width_mismatch=True)
                connect(
                    g1.ports["o1"], west, add_to_component=c, **{**bend_kwargs, "method": "linear"}
                )
                g2.move(np.array(g1.center) - c1 + np.array(separation))
                drop(east)

            elif (p1.orientation == 90 and p2.orientation == 270) or (
                p2.orientation == 90 and p1.orientation == 270
            ):
                # Ports are vertical: the bounding box gives how far to move the second grating.
                padding = 8
                bbox = d.bbox()
                base = np.array((p1.x, bbox.p1.y))

                if bbox.width() < 500:
                    # Gratings start on the lower left and loop around the upper right.
                    base[1] -= padding
                    g1.move((base[0] - separation[0], base[1]))
                    g2.move((base[0], base[1] + separation[1]))

                    pright = p1.copy(orientation=90, center=(bbox.right + padding, bbox.center().y))
                    ptop = p1.copy(orientation=180, center=(bbox.center().x, bbox.top + padding))

                    connect(g1.ports["o1"], pright.flipped(), add_to_component=c, **bend_kwargs)
                    connect(pright, ptop.flipped(), add_to_component=c, **bend_kwargs)
                    if p2.orientation == 90:
                        connect(p1, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p2, ptop, add_to_component=c, **bend_kwargs)
                    else:
                        connect(p2, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p1, ptop, add_to_component=c, **bend_kwargs)
                else:
                    # Gratings stay entirely on the left side.
                    radius = bend_kwargs.setdefault("radius", 50)
                    base[0] -= 3 * radius - shift_grating_x
                    base[1] += 2 * padding
                    g1.move((base[0] - separation[0], base[1]))
                    g2.move((base[0], base[1] + separation[1]))

                    bend_kwargs.setdefault("method", "ata")

                    if p2.orientation == 90:
                        connect(p2, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p1, g1.ports["o1"], add_to_component=c, **bend_kwargs)
                    else:
                        connect(p1, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p2, g1.ports["o1"], add_to_component=c, **bend_kwargs)
            else:
                # Both ports head west clear of the device; the lower is capped by the input
                # grating and the upper drops into the output one from above.
                def escape(p, q, floor=-np.inf, ceiling=np.inf, component=None):
                    """Turn *p* west clear of the device, round its far side, between the bounds.

                    Only a turn can move the westward run: an upward one rises to *floor*, a
                    downward one sinks to *ceiling*.
                    """
                    kw = {"radius": r, "add_to_component": component}
                    o = round(p.orientation) % 360
                    if o == 0:
                        up = (
                            p.y > q.y if round(q.orientation) % 360 == 0 else p.y >= bbox.center().y
                        )
                        p = (p.bend_north if up else p.bend_south)(**kw)
                        y = (
                            max(bbox.top + r, floor - r)
                            if up
                            else min(bbox.bottom - r, ceiling + r)
                        )
                        p = p.extend_to(y=y, add_to_component=component).bend_west(**kw)
                    elif o != 180:
                        if round(q.orientation) % 360 == o and p.x > q.x:
                            p = p.extend(2 * r, add_to_component=component)  # clears the other
                        y = max(p.y, floor - r) if o == 90 else min(p.y, ceiling + r)
                        p = p.extend_to(y=y, add_to_component=component).bend_west(**kw)
                    if p.x > bbox.left + 1e-3:
                        p = p.extend_to(x=bbox.left, add_to_component=component)
                    return p

                # A dry run finds which port escapes lower; that one sets where the gratings go,
                # low enough, where it can sink, for the upper one to drop straight in.
                lower, upper = sorted(((p1, p2), (p2, p1)), key=lambda pq: escape(*pq).y)
                rise = g2.ports["o1"].y + separation[1] - g1.ports["o1"].y
                lower = escape(*lower, ceiling=escape(*upper).y - r - rise, component=c)
                g1.connect("o1", lower.extend(10), allow_width_mismatch=True)
                g2.move(np.array(g1.center) - c1 + np.array(separation))
                floor = g2.ports["o1"].y + r
                if escape(*upper, floor).y < floor:
                    # Too low to drop into the output grating: room for it to climb first.
                    g1.movex(-3 * r)
                    g2.movex(-3 * r)
                upper = escape(*upper, floor, component=c)
                connect(
                    g1.ports["o1"], lower, add_to_component=c, **{**bend_kwargs, "method": "linear"}
                )
                drop(upper)
        else:
            g1.move((-separation[0], 0))
            g2.move((0, separation[1]))

            pright = p1.copy(orientation=90, center=(shape[0], shape[1] / 2))
            ptop = p1.copy(orientation=180, center=(shape[0] / 2, shape[1]))

            d.move((g1.ports["o1"].x + 40, 0))

            p1 = d.ports[ports[0]]
            p2 = d.ports[ports[1]]

            connect(g1.ports["o1"], p1, add_to_component=c, **bend_kwargs)
            connect(p2, pright.flipped(), add_to_component=c, **bend_kwargs)
            connect(pright, ptop.flipped(), add_to_component=c, **bend_kwargs)
            connect(ptop, g2.ports["o1"], add_to_component=c, **bend_kwargs)
    else:
        # Grating only case.
        g2.move(separation)
        connect(g1.ports["o1"], g2.ports["o1"], add_to_component=c, **bend_kwargs)

    # Label where the input grating is.
    if label == "test_grating":
        label = g1.cell.name + "\n" + (d.cell.name if d else "")

    c.add_label(
        label,
        np.array(g1.center) - c1,
        layer=(Layers.wg[0], 1),
    )

    ref = sub.add_ref(c)
    if center:
        ref.move(-np.array(ref.center))

    return sub


@gf.cell
def _waveguide_u(width, length, taper_length, spacing, end_width, radius=None):
    """The bare U of :func:`waveguide_grating`, centered on its arms; ``o1`` upper, ``o2`` lower."""
    c = gf.Component()
    p = Port((-length / 2, -spacing / 2), 0, width=end_width, name="o2")
    c.add_port(port=p.flipped())
    p = p.extend(taper_length, new_width=width, add_to_component=c)
    p = p.extend(length - taper_length, add_to_component=c)
    if radius is None:
        p = p.bend_by(180, radius=spacing / 2, add_to_component=c)
    elif 2 * radius > spacing:
        raise ValueError(
            f"waveguide_grating: radius={radius:g} is over half of spacing={spacing:g}"
        )
    else:
        p = p.bend_by(90, radius=radius, add_to_component=c)
        p = p.extend(spacing - 2 * radius, add_to_component=c)
        p = p.bend_by(90, radius=radius, add_to_component=c)
    p = p.extend(length - taper_length, add_to_component=c)
    p = p.extend(taper_length, new_width=end_width, add_to_component=c)
    c.add_port(port=p.copy(name="o1"))
    c.info["length"] = p.pathlength
    return c


@gf.cell
def waveguide_grating(
    width=2.0,
    length=4000,
    taper_length=100,
    spacing=150,
    radius=None,
    grating_spec=grating,
    **kwargs,
):
    """A waveguide folded into a U, grating-coupled at its open ends.

    Two arms ``spacing`` apart, joined at ``+x`` by a 180 deg Euler bend of radius
    ``spacing / 2``, or by two 90 deg ones of ``radius`` and the straight between them;
    each open end tapers from the grating's width to ``width``, and
    :func:`connect_grating_couplers` puts the gratings on them in its usual pattern.

    Parameters
    ----------
    width : float
        Waveguide width, in microns, through the arms and the bend.
    length : float
        Length of each arm, taper included, in microns.
    taper_length : float
        Length of each taper, in microns.
    spacing : float
        Center-to-center distance between the arms, in microns.
    radius : float, optional
        Radius of the two 90 deg Euler bends closing the U, in microns; ``None`` closes it with
        one 180 deg bend.
    grating_spec : ComponentFactory
        Grating factory, called with no arguments; its cell publishes ``o1``.
    **kwargs
        Forwarded to :func:`connect_grating_couplers` (``separation``, ``bend_kwargs``,
        ``label``).

    Returns
    -------
    gf.Component
        Centered on the box the two arms span, with the U's length between its ends on
        ``info["length"]``; publishes no ports.

    Raises
    ------
    ValueError
        If ``radius`` is over half of ``spacing``.
    """
    u = partial(
        _waveguide_u,
        width=width,
        length=length,
        taper_length=taper_length,
        spacing=spacing,
        end_width=grating_spec().ports["o1"].width,
        radius=radius,
    )
    kwargs.setdefault("bend_kwargs", {"radius": 50})
    c = gf.Component()
    c.add_ref(
        connect_grating_couplers(device_spec=u, grating_spec=grating_spec, center=False, **kwargs)
    )
    c.info["length"] = u().info["length"]
    return c


@gf.cell
def waveguide_grating_nest(n=5, pitch=(500, 25), length=1000, spacing=150, **kwargs):
    """``n`` :func:`waveguide_grating` U's nested about one center, for a cutback.

    Parameters
    ----------
    n : int
        Number of U's.
    pitch : (float, float)
        Growth of each U over the next one inside it at each end, in microns: ``x`` on its
        arms, ``y`` on each side of its spacing.
    length, spacing : float
        The innermost U's arm length and spacing, in microns.
    **kwargs
        Forwarded to :func:`waveguide_grating`.

    Returns
    -------
    gf.Component
        The nest, centered like each U; ``info["lengths"]`` lists each one's waveguide
        length, innermost first.
    """
    c = gf.Component()
    lengths = []
    for i in range(n):
        u = waveguide_grating(
            length=length + 2 * i * pitch[0], spacing=spacing + 2 * i * pitch[1], **kwargs
        )
        c.add_ref(u)
        lengths.append(u.info["length"])
    c.info["lengths"] = lengths
    return c
