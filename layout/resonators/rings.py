"""
Circular ring resonator side-coupled to a straight bus.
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
    bus_x_offset: float = 0,
    metal: float = 0,
    metal_angle: float = 360,
    metal_width: float = 0.5,
):
    """Circular ring point-coupled to a straight bus running north-south down its west side.

    Parameters
    ----------
    width : float
        Ring waveguide width, in microns.
    radius : float
        Ring radius, in microns.
    gap : float
        Ring-to-bus edge-to-edge gap, in microns.
    bus_x_offset : float
        Shift of the bus in x after it is placed, in microns, so that a guide routed back to
        its ports lands at ``gap`` from the ring instead of the bus itself; the bus then sits
        ``gap - bus_x_offset`` away, published as ``info["bus_separation"]``.
    bus_width : float
        Bus waveguide width, in microns.
    bus_length : float
        Length of the bus straight, in microns; also the pathlength stamped on
        ``o1``/``o2``.
    metal : float
        Electrode over the ring, in microns: a positive value draws a single track of
        that width centered on the guide, a negative one a pair of ``metal_width``
        tracks straddling it with ``abs(metal)`` of clear gap between their inner
        edges, and zero draws none.
    metal_angle : float
        Arc the electrode covers, in degrees.
    metal_width : float
        Width of each track when *metal* is negative; see *metal*.

    Returns
    -------
    gf.Component
        Bus ports ``o1`` (north) and ``o2`` (south), each stamped with the bus
        pathlength.
    """
    c = gf.Component()

    c.add_ref(
        gf.components.ring(
            radius=radius,
            width=width,
            angle_resolution=0.25,
            layer=Layers.wg,
        )
    )

    if metal != 0:
        if metal > 0:
            c.add_ref_off_grid(
                gf.components.ring(
                    radius=radius,
                    width=metal,
                    angle_resolution=1,
                    angle=metal_angle,
                    layer=Layers.metal1,
                )
            ).rotate(-metal_angle / 2.0)
        else:
            c.add_ref_off_grid(
                gf.components.ring(
                    radius=radius + (metal - metal_width) / 2,
                    width=metal_width,
                    angle_resolution=1,
                    angle=metal_angle,
                    layer=Layers.metal1,
                )
            ).rotate(-metal_angle / 2.0)
            c.add_ref_off_grid(
                gf.components.ring(
                    radius=radius - (metal - metal_width) / 2,
                    width=metal_width,
                    angle_resolution=1,
                    angle=metal_angle,
                    layer=Layers.metal1,
                )
            ).rotate(-metal_angle / 2.0)

        # The electrode arc lands off the 90 deg grid; flatten realizes it as polygons.
        c.flatten()

    cs = gf.CrossSection(
        sections=[
            gf.Section(width=bus_width, offset=0, layer=Layers.wg),
        ]
    )

    bus = c.add_ref(gf.components.straight(length=bus_length, width=bus_width, cross_section=cs))
    bus.move((-bus_length / 2, (radius + gap + (bus_width + width) / 2))).rotate(90)
    bus.movex(bus_x_offset)
    c.info["bus_separation"] = float(gap - bus_x_offset)

    for i, y in enumerate([bus.ymax, bus.ymin]):
        port = c.add_port(
            name=f"o{i + 1}",
            center=(bus.center[0], y),
            width=bus_width,
            orientation=-90 * (i * 2 - 1),
            layer=Layers.wg,
        )
        # o1/o2 terminate the bus straight.
        port.info["pathlength"] = float(bus_length)

    return c
