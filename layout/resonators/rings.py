r"""
Circular ring resonator side-coupled to a straight bus.

**Length bookkeeping.**  A ring has no through path, so the two channels of
:mod:`layout.core.ports` split cleanly here.  The drawn round-trip length lives on
``component.info["length"]``; ``port.info["pathlength"]`` is stamped by the bus.

**Port naming.**  The bus ports are the package's routable ``o1``/``o2``.  Every other port
here — ``l``/``r``/``u``/``d``, ``center_up``/``center_down`` — is a *placement helper*:
nothing is drawn at it, it is there to hang a coupler, an electrode or a mask off, and it
stays at pathlength 0.
"""

import gdsfactory as gf

from layout.core.layers import Layers


@gf.cell
def ring_point(
    width: float = 1.5,
    radius: float = 150,
    gap: float = 0.7,
    bus_width: float = 0.8,
    bus_length: float = 150,
    metal: float = 0,
    metal_angle: float = 360,
    metal_width: float = 0.5,
):
    r"""Circular ring of *radius* point-coupled across *gap* to a straight bus running
    north-south down its west side, with bus ports ``o1`` (north) and ``o2`` (south).

    *metal* optionally adds an electrode over *metal_angle* degrees of the ring: a
    positive value draws a single track of that width centered on the guide, a negative
    one a pair of *metal_width* tracks straddling it with ``abs(metal)`` of clear gap
    between their inner edges.
    """
    c = gf.Component()

    # ring = c.add_ref(gf.components.ring_single(
    #     radius=radius,
    #     width=width_ring,
    #     gap=gap,
    #     layer=Layers.ring,
    # ))

    c.add_ref(gf.components.ring(
        radius=radius,
        width=width,
        angle_resolution=.25,
        # gap=gap,
        layer=Layers.wg,
    ))

    if metal != 0:
        if metal > 0:
            c.add_ref_off_grid(gf.components.ring(
                radius=radius,
                width=metal,
                angle_resolution=1,
                angle=metal_angle,
                layer=Layers.metal1,
            )).rotate((metal_angle - 360)/2.)
        else:
            c.add_ref_off_grid(gf.components.ring(
                radius=radius+(metal-metal_width)/2,
                width=metal_width,
                angle_resolution=1,
                angle=metal_angle,
                layer=Layers.metal1,
            )).rotate((metal_angle - 360)/2.)
            c.add_ref_off_grid(gf.components.ring(
                radius=radius-(metal-metal_width)/2,
                width=metal_width,
                angle_resolution=1,
                angle=metal_angle,
                layer=Layers.metal1,
            )).rotate((metal_angle - 360)/2.)

        # The electrode arc lands off the 90 deg grid; flatten realizes it as polygons.
        c.flatten()


    # ring.move((0, radius + gap + (width_bus + width_ring)/2))

    cs = gf.CrossSection(sections=[
        gf.Section(width=bus_width, offset=0, layer=Layers.wg),
    ])

    bus = c.add_ref(gf.components.straight(length=bus_length, width=bus_width, cross_section=cs))
    # bus.movex(-bus_length/2)
    bus.move((-bus_length/2, (radius + gap + (bus_width + width)/2))).rotate(90)

    # c.add_ports(bus.ports)
    for i, y in enumerate([bus.ymax, bus.ymin]):
        port = c.add_port(name=f"o{i+1}", center=(bus.center[0], y), width=bus_width, orientation=-90*(i*2-1), layer=Layers.wg)
        # o1/o2 terminate the bus straight.
        port.info["pathlength"] = float(bus_length)

    return c
