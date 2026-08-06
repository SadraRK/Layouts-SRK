
"""
Resonator components. TODO: This is messy right now.
"""

import numpy as np
from numpy import pi
import gdsfactory as gf
from gdsfactory import logger

from layout.core.layers import Layers
from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods


# Physical constants and default parameters
c0 = 299792458  # Speed of light in m/s
RT_radius = 150
RT_wg_ring3 = 1.2
RT_wg_ring4 = 2.0
Euler_ratio = 0.5
wg_pulley_bus = 0.8

NL_ngrp = 2.275
NL_RFFSR0 = 30.7 * 1.01  # optical FSR in RF frequency
NL_Matchpath = c0 / NL_ngrp / ((NL_RFFSR0) * 1e9) * 1e6  # in micrometers

NLRT_clength2 = 25
NLRT_wg_ring3 = 0.96
NLRT_wg_ring4 = 1.6
NLRT_gap = 1.05


# Helper functions converted from PHIDL to gdsfactory

@gf.cell
def path(width: float = 1, length: float = 10, layer=Layers.wg, orientation: int = 0):
    """
    Creates a rectangular waveguide path with ports.
    Converted from Chunho's PHIDL path function.
    """
    if orientation not in (0, 90):
        raise ValueError(f"path: orientation must be 0 or 90, got {orientation!r}")

    c = gf.Component()

    # Create rectangle
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=layer)

    if orientation == 90:
        c.add_port(name='d', center=[0, width/2], width=width, orientation=180, layer=layer)
        c.add_port(name='u', center=[length, width/2], width=width, orientation=0, layer=layer)
        c.add_port(name='l', center=[length/2, width], width=length, orientation=90, layer=layer)
        c.add_port(name='r', center=[length/2, 0], width=length, orientation=-90, layer=layer)
        c.rotate(angle=90, center=[0, 0])
        ends = ('d', 'u')
    else:
        c.add_port(name='l', center=[0, width/2], width=width, orientation=180, layer=layer)
        c.add_port(name='r', center=[length, width/2], width=width, orientation=0, layer=layer)
        c.add_port(name='u', center=[length/2, width], width=length, orientation=90, layer=layer)
        c.add_port(name='d', center=[length/2, 0], width=length, orientation=-90, layer=layer)
        ends = ('l', 'r')

    # The two end ports terminate the strip; the transverse ports are
    # placement helpers and stay at pathlength 0.
    for name in ends:
        c.ports[name].info["pathlength"] = float(length)

    return c


@gf.cell
def coupler_pulley(width: float = 1.2, radius: float = 50, angle: float = 30, gap: float = 1, layer=Layers.wg):
    """
    Creates a pulley coupler from circular bends.
    Converted from Chunho's PHIDL coupler_pulley function.
    """
    c = gf.Component()

    # Create the curved path using gdsfactory's euler bends
    # Simplified version - creating a curved coupler structure

    # Create the main curved section
    bend1 = c.add_ref(gf.components.bend_circular(radius=radius, angle=-angle, width=width, layer=layer))
    bend2 = c.add_ref(gf.components.bend_circular(radius=radius, angle=angle, width=width, layer=layer))
    bend3 = c.add_ref(gf.components.bend_circular(radius=radius, angle=angle, width=width, layer=layer))
    bend4 = c.add_ref(gf.components.bend_circular(radius=radius, angle=-angle, width=width, layer=layer))

    # Connect them in sequence
    bend2.connect('o1', bend1.ports['o2'])
    bend3.connect('o1', bend2.ports['o2'])
    bend4.connect('o1', bend3.ports['o2'])

    # Move to create gap
    bend1.movex(-gap - width)
    bend2.movex(-gap - width)
    bend3.movex(-gap - width)
    bend4.movex(-gap - width)

    # c.flatten()

    c.add_port(name="base", port=bend2.ports['o2'])
    # "base" is on the bus waveguide; u/d/center_up/gap_center are bbox placement helpers.
    c.ports["base"].info["pathlength"] = float(4 * radius * np.deg2rad(abs(angle)))

    # The strip ends, from the arc chain: a bbox extreme is a tangent point, not an endpoint.
    c.add_port(name='l', port=bend1.ports['o1'])
    c.add_port(name='r', port=bend4.ports['o2'])
    c.add_port(name='u', center=[c.xmax - width/2, c.ymax], width=width, orientation=90, layer=layer)
    c.add_port(name='d', center=[c.xmax - width/2, c.ymin], width=width, orientation=270, layer=layer)
    c.add_port(name='center_up', center=[0.0, 0.0], width=width, orientation=90, layer=layer)
    c.add_port(name='gap_center', center=[c.xmin + width, 0.0], width=width, orientation=0, layer=layer)

    c.flatten()

    return c


@gf.cell
def nonuniform_ring_racetrack_v4(
    width1: float = 1.2,
    width2: float = 1.2,
    ring_x_len: float = 500,
    taper_length: float = 200,
    radius: float = 88,
    layer=Layers.ring,
    p: float = 1,
    test_device_spec=None,
):
    """
    Creates a non-uniform racetrack ring with tapered sections (version 4).
    Simplified gdsfactory version of Chunho's PHIDL function.
    """
    c = gf.Component()

    # Curved sections (approximated with circular bends)
    bend = gf.components.bend_euler_all_angle(radius=radius, angle=180, p=p, width=width1, layer=layer)
    bend1 = c.add_ref_off_grid(bend)
    bend2 = c.add_ref_off_grid(bend)

    dy = (bend1.ysize - width1) / 2

    bend1.rotate(180).move((-ring_x_len/2 - taper_length, dy))
    bend2.move((ring_x_len/2 + taper_length, -dy))

    c.flatten()

    # Connect the arms
    loop_length = 2 * float(bend.info.length)
    pairs = [(bend1.ports['o1'], bend2.ports['o2']), (bend2.ports['o1'], bend1.ports['o2'])]
    pair = pairs[0]
    arm_length = connect_intersection(c, pair[0], pair[1], taper_length=taper_length, routing_width=width2)
    loop_length += 2 * arm_length

    # If we have a test device, then we do some checks and add it.
    if test_device_spec is not None:
        test_device = test_device_spec()

        if not "o1" in test_device.ports or not "o2" in test_device.ports:
            raise ValueError("test_device must have ports 'o1' and 'o2'")

        port_distance = test_device.ports["o1"].center - test_device.ports["o2"].center
        port_center = (test_device.ports["o1"].center + test_device.ports["o2"].center) / 2

        if port_distance[1] != 0:
            raise ValueError("test_device ports 'o1' and 'o2' must be horizontally aligned")

        if np.abs(port_distance[0]) > arm_length:
            raise ValueError("test_device ports 'o1' and 'o2' must be within the racetrack length")

        pair = pairs[1]

        test_ref = c.add_ref(test_device).move((-port_center[0]/2, pair[0].center[1] - port_center[1]))

        interloper_ports = [test_ref.ports["o1"], test_ref.ports["o2"]]

        # Sort ports by x-coordinate to determine which is left and which is right
        interloper_ports.sort(key=lambda p: p.center[0])

        # connect_intersection(c, pair[0], pair[1], taper_length=taper_length, routing_width=width2)
        connect_intersection(c, pair[0], interloper_ports[0], taper_length=taper_length, routing_width=width2)
        connect_intersection(c, interloper_ports[1], pair[1], taper_length=taper_length, routing_width=width2)

    logger.debug("nonuniform_ring_racetrack_v4 loop_length={:.4f}", loop_length)

    bb = c.bbox()  # Force bounding box calculation for correct port placement
    xmin, ymin, xmax, ymax = bb.p1.x, bb.p1.y, bb.p2.x, bb.p2.y

    # Add ports
    c.add_port(name='l', center=[xmin, (ymax + ymin)/2], width=width1, orientation=90, layer=layer)
    c.add_port(name='r', center=[xmax, 0], width=width1, orientation=0, layer=layer)
    c.add_port(name='u', center=[0, ymax-width2/2], width=width2, orientation=90, layer=layer)
    c.add_port(name='d', center=[0, ymin+width2/2], width=width2, orientation=270, layer=layer)
    c.add_port(name='center_up', center=[0.0, 0.0], width=width1, orientation=90, layer=layer)
    c.add_port(name='center_down', center=[0.0, 0.0], width=width1, orientation=270, layer=layer)

    # Exact drawn round-trip length (bends + the two routed taper/straight
    # runs).  The ports above are floating placement helpers (pathlength 0),
    # so the loop length lives on the component instead.
    c.info["length"] = float(loop_length)

    return c


# Eulercurve Racetrack Resonator

@gf.cell
def racetrack(
    width_ring=0.96,
    width_arm=1.6,
    width_bus=0.8,
    gap=1.04,
    radius : float = 150,
    taper_length=100,
    coupler_length=35,
    deep=False,
    test_device_spec=None,
):
    """This function was adapted from Chunho, with many of the original variable names."""
    c = gf.Component()

    RT_radius = radius

    # AsymAM
    coupler_angle=coupler_length/RT_radius/pi*180 #Coupling angle is defined by half
    ring_y_len1=0
    init_ring_x_len1=(NL_Matchpath-ring_y_len1*2-RT_radius*2*pi)/2

    # Each 180 deg euler bend runs long by this much versus the pi*R assumed above.
    euler_excess = float(
        gf.components.bend_euler_all_angle(
            angle=180, radius=RT_radius, p=Euler_ratio
        ).info["length"]
    ) - pi * RT_radius
    init_ring_path_length = 2 * init_ring_x_len1 + 2 * pi * RT_radius + 4 * taper_length
    path_diff = NL_Matchpath - init_ring_path_length
    ring_x_len1 = init_ring_x_len1 + path_diff / 2 - euler_excess

    logger.debug(
        "racetrack ring_x_len1={:.4f} coupler_angle={:.4f} target={:.4f}",
        ring_x_len1, coupler_angle, NL_Matchpath)

    # Create nonuniform racetrack ring
    ring1 = nonuniform_ring_racetrack_v4(
        width1=width_ring,
        width2=width_arm,
        ring_x_len=ring_x_len1,
        taper_length=taper_length,
        radius=RT_radius,
        layer=Layers.ring,
        p=Euler_ratio,
        test_device_spec=test_device_spec,
    )
    ring1_ref = c.add_ref(ring1)

    # Create pulley coupler
    coupler = coupler_pulley(
        width=width_bus,
        radius=RT_radius,
        angle=coupler_angle,
        gap=0,
        layer=Layers.wg,
    )
    coupler_wg1 = c.add_ref(coupler)
    coupler_wg1.connect('base', ring1_ref.ports['l'], allow_width_mismatch=True, allow_layer_mismatch=True)
    coupler_wg1.movex(-gap-width_bus/2)

    c.add_port(name='o1', port=coupler_wg1.ports['l'])
    c.add_port(name='o2', port=coupler_wg1.ports['r'])
    c.add_port(name='u', port=ring1_ref.ports['u'])
    c.add_port(name='d', port=ring1_ref.ports['d'])

    # Rings report their round-trip length here.
    c.info["length"] = float(ring1.info["length"])

    # Air cladded version
    if deep:
        for layer, pad in [(Layers.via, 40), (Layers.wg_doubleetch, 60)]:
            c.add_ref(
                gf.components.rectangle(
                    size=(ring1_ref.xsize+pad, ring1_ref.ysize+pad),
                    centered=True,
                    layer=layer
                )
            ).move(ring1_ref.center)

    # c.flatten()

    return c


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
            c.add_ref(gf.components.ring(
                radius=radius,
                width=metal,
                angle_resolution=1,
                angle=metal_angle,
                layer=Layers.metal1,
            )).rotate((metal_angle - 360)/2.)
        else:
            c.add_ref(gf.components.ring(
                radius=radius+(metal-metal_width)/2,
                width=metal_width,
                angle_resolution=1,
                angle=metal_angle,
                layer=Layers.metal1,
            )).rotate((metal_angle - 360)/2.)
            c.add_ref(gf.components.ring(
                radius=radius-(metal-metal_width)/2,
                width=metal_width,
                angle_resolution=1,
                angle=metal_angle,
                layer=Layers.metal1,
            )).rotate((metal_angle - 360)/2.)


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