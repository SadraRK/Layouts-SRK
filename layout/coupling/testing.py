"""
Test-structure builders: grating-to-grating loopbacks and facet fan-outs.

:func:`connect_grating_couplers` routes a device between two gratings;
:func:`connect_edge_couplers` runs every port of a device out to the chip facets and caps
each one with a :func:`layout.coupling.edge.edge_coupler`.
"""

import warnings

import gdsfactory as gf
import numpy as np

from layout.core.layers import Layers
from layout.core.routing import connect
from layout.core.text import text
from layout.coupling.edge import edge_coupler
from layout.coupling.grating import grating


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

    # A 2x2 device names each port twice; route each guide once, under its o-number.
    physical = {}
    for port in (p for p in ref.ports if p.port_type == "optical"):
        key = (
            round(float(port.center[0]), 3),
            round(float(port.center[1]), 3),
            round(float(port.orientation), 3),
        )
        numbered = port.name[:1] == "o" and port.name[1:].isdigit()
        kept = physical.get(key)
        if kept is None or (numbered and not (kept.name[:1] == "o" and kept.name[1:].isdigit())):
            physical[key] = port

    # Which facet each port leaves through, as a quarter-turn index east/north/west/south.
    routes = []
    for port in physical.values():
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
        The two device ports the gratings attach to -- ``("o1", "o3")`` when the device
        has an ``o3``, else ``("o1", "o2")``. Only three orientation pairs are handled;
        any other -- an east-facing port among them, as the defaults of a 2x2 or west/east
        device give -- leaves the gratings and the device stacked at the origin with no
        route drawn, and warns:

        * both facing west: the device points left, so both gratings go on its left,
          ``separation`` apart;
        * one north and one south, bounding box narrower than 500 microns: the input
          grating goes below the box's bottom edge and the output one ``separation``
          from it, close enough that at the default it lands over the device; one route
          loops around the right and over the top of the box to reach the north-facing
          port;
        * one north and one south, box 500 microns or wider: the gratings are anchored
          three bend radii west of ``ports[0]`` -- the port, not the bounding box, so a
          device wider than six radii spans its own gratings -- and the two ports route
          straight to them.
    separation : (float, float)
        *Added*, in microns, to the output grating's offset from the input one -- the
        opposite sign to :func:`layout.coupling.grating.grating_loopback`, which subtracts it, so
        ``separation=(0, 100)`` moves the output grating *up*. Where the device ports are
        vertical, ``dx`` displaces the input grating along ``-x`` instead.
    shape : (float, float), optional
        Overrides all three branches: the device origin goes 40 microns east of the first
        grating's port and the route turns at ``(x, y/2)`` and ``(x/2, y)`` on its way to
        the second.
    shift_grating_x : float
        Moves the gratings toward ``+x`` in the wide north/south branch, in microns.
    label : str
        Drawn beside the input grating; the default ``"test_grating"`` is replaced by the
        grating and device cell names.
    bend_kwargs : dict
        Forwarded to every route; the wide north/south branch defaults ``radius`` to 50
        and ``method`` to ``"ata"``.
    **kwargs
        Forwarded to ``device_spec``, or to ``grating_spec`` when there is no device.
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
            if "o3" in d.ports:
                ports = ("o1", "o3")
            else:
                ports = ("o1", "o2")

        p1 = d.ports[ports[0]]
        p2 = d.ports[ports[1]]

        if shape is None:
            if p1.orientation == 180 and p2.orientation == 180:
                # Device is pointing towards the left so gratings all go on the left.
                g1.connect("o1", p2.extend(10), allow_width_mismatch=True)
                connect(g1.ports["o1"], p2, method="linear", add_to_component=c, **bend_kwargs)
                g2.move(np.array(g1.center) - c1 + np.array(separation))
                connect(g2.ports["o1"], p1, add_to_component=c, **bend_kwargs)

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
                warnings.warn(
                    f"connect_grating_couplers: ports {ports} face {p1.orientation:g} and "
                    f"{p2.orientation:g} deg, a pair no branch routes, so both gratings stack on "
                    "the device with no route. Pass ports= facing west or north/south, or shape=."
                )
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
    ref.move(-np.array(ref.center))

    return sub
