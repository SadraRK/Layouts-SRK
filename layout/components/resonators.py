
"""
Resonator components. TODO: This is messy right now.
"""

import numpy as np
from numpy import pi
import gdsfactory as gf
from gdsfactory import logger

from layout.core.layers import Layers
from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods
from layout.core.ports import Port
from layout.core.routing import connect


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
def path(path_w: float = 1, path_len: float = 10, layer=Layers.wg, orientation: int = 0):
    """
    Creates a rectangular waveguide path with ports.
    Converted from Chunho's PHIDL path function.
    """
    c = gf.Component()

    # Create rectangle
    c.add_polygon([(0, 0), (path_len, 0), (path_len, path_w), (0, path_w)], layer=layer)

    if orientation == 90:
        c.add_port(name='d', center=[0, path_w/2], width=path_w, orientation=180, layer=layer)
        c.add_port(name='u', center=[path_len, path_w/2], width=path_w, orientation=0, layer=layer)
        c.add_port(name='l', center=[path_len/2, path_w], width=path_len, orientation=90, layer=layer)
        c.add_port(name='r', center=[path_len/2, 0], width=path_len, orientation=-90, layer=layer)
        c.rotate(angle=90, center=[0, 0])
        ends = ('d', 'u')
    else:
        c.add_port(name='l', center=[0, path_w/2], width=path_w, orientation=180, layer=layer)
        c.add_port(name='r', center=[path_len, path_w/2], width=path_w, orientation=0, layer=layer)
        c.add_port(name='u', center=[path_len/2, path_w], width=path_len, orientation=90, layer=layer)
        c.add_port(name='d', center=[path_len/2, 0], width=path_len, orientation=-90, layer=layer)
        ends = ('l', 'r')

    # The two end ports terminate the strip; the transverse ports are
    # placement helpers and stay at pathlength 0.
    for name in ends:
        c.ports[name].info["pathlength"] = float(path_len)

    return c


@gf.cell
def coupler_pulley(width: float = 1.2, radius: float = 50, angle: float = 30, gap: float = 1, layer=Layers.wg, use_eff: bool = False, p: float = 0):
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
    # "base" sits on the bus waveguide (the four chained arcs) and reports
    # its full length; the bbox-derived ports below are floating placement
    # helpers and stay at pathlength 0.
    c.ports["base"].info["pathlength"] = float(4 * radius * np.deg2rad(abs(angle)))

    # Add ports similar to original
    c.add_port(name='l', center=[c.xmin, 0], width=width, orientation=180, layer=layer)
    c.add_port(name='r', center=[c.xmax, 0], width=width, orientation=0, layer=layer)
    c.add_port(name='u', center=[c.xmax - width/2, c.ymax], width=width, orientation=90, layer=layer)
    c.add_port(name='d', center=[c.xmax - width/2, c.ymin], width=width, orientation=270, layer=layer)
    c.add_port(name='center_up', center=[0.0, 0.0], width=width, orientation=90, layer=layer)
    c.add_port(name='gap_center', center=[c.xmin + width, 0.0], width=width, orientation=0, layer=layer)

    c.flatten()

    return c


@gf.cell
def nonuniform_ring_racetrack_v4(width1: float = 1.2, width2: float = 1.2, ring_x_len: float = 500,
                                 taperlength: float = 200, radius: float = 88, layer=Layers.ring,
                                 use_eff: bool = True, p: float = 1):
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

    bend1.rotate(180).move((-ring_x_len/2 - taperlength, dy))
    bend2.move((ring_x_len/2 + taperlength, -dy))

    c.flatten()

    loop_length = 2 * float(bend.info.length)
    for pairs in [(bend1.ports['o1'], bend2.ports['o2']), (bend2.ports['o1'], bend1.ports['o2'])]:
        loop_length += connect_intersection(c, pairs[0], pairs[1], taper_length=taperlength, routing_width=width2)
    # # Connect back to start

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

@gf.cell
def nonuniform_ring_racetrack_v3(width1: float = 1.2, width2: float = 1.2, ring_x_len: float = 500,
                                 taperlength: float = 200, radius: float = 88, layer=Layers.ring,
                                 use_eff: bool = True, p: float = 1):
    """
    Creates a non-uniform racetrack ring with tapered sections (version 3).
    Simplified gdsfactory version of Chunho's PHIDL function.
    """
    c = gf.Component()

    # Straights run at width2. Use a standard strip cross_section (not a hand-built
    # CrossSection) so the straight keeps its o1/o2 ports — a bare
    # CrossSection(sections=...) has no port_names and drops the ports.
    cs2 = gf.cross_section.strip(width=width2, layer=layer)

    # Create the racetrack using gdsfactory components
    # Main straight sections
    straight1 = c.add_ref(gf.components.straight(length=ring_x_len, cross_section=cs2))
    straight2 = c.add_ref(gf.components.straight(length=ring_x_len, cross_section=cs2))

    # Curved sections (approximated with circular bends)
    bend = gf.components.bend_euler(radius=radius, angle=180, p=p, width=width1, layer=layer)
    bend1 = c.add_ref(bend)
    bend2 = c.add_ref(bend)

    # Tapered sections
    taper1 = c.add_ref(gf.components.taper(length=taperlength, width1=width1, width2=width2, layer=layer))
    taper2 = c.add_ref(gf.components.taper(length=taperlength, width1=width2, width2=width1, layer=layer))
    taper3 = c.add_ref(gf.components.taper(length=taperlength, width1=width1, width2=width2, layer=layer))
    taper4 = c.add_ref(gf.components.taper(length=taperlength, width1=width2, width2=width1, layer=layer))

    # Position components to form racetrack
    # This is a simplified layout - the original is more complex
    straight1.move((0, 0))
    taper1.connect('o2', straight1.ports['o2'])
    bend1.connect('o1', taper1.ports['o1'])
    taper2.connect('o2', bend1.ports['o2'])
    straight2.connect('o1', taper2.ports['o1'])
    taper3.connect('o2', straight2.ports['o2'])
    bend2.connect('o1', taper3.ports['o1'])
    taper4.connect('o2', bend2.ports['o2'])
    # Connect back to start

    # Add ports
    c.add_port(name='l', center=[c.xmin, (c.ymax + c.ymin)/2], width=width1, orientation=90, layer=layer)
    c.add_port(name='r', center=[c.xmax, 0], width=width1, orientation=0, layer=layer)
    c.add_port(name='u', center=[0, c.ymax], width=width2, orientation=90, layer=layer)
    c.add_port(name='d', center=[0, c.ymin], width=width2, orientation=270, layer=layer)
    c.add_port(name='center_up', center=[0.0, 0.0], width=width1, orientation=90, layer=layer)
    c.add_port(name='center_down', center=[0.0, 0.0], width=width1, orientation=270, layer=layer)

    # Exact drawn round-trip length: two straights, two 180-deg bends, four
    # tapers.  The ports above are floating placement helpers (pathlength 0),
    # so the loop length lives on the component instead.
    c.info["length"] = float(2 * ring_x_len + 2 * bend.info.length + 4 * taperlength)

    return c

#Eulercurve Racetrack Resonator
step=50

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
):
    c = gf.Component()

    RT_radius = radius

    #AsymAM
    coupler_angle=coupler_length/RT_radius/pi*180 #Coupling angle is defined by half
    ring_y_len1=0
    init_ring_x_len1=(NL_Matchpath-ring_y_len1*2-RT_radius*2*pi)/2

    # Calculate ring dimensions to match desired path length
    init_ring_path_length = 2 * init_ring_x_len1 + 2 * pi * RT_radius + 4 * taper_length
    path_diff = NL_Matchpath - init_ring_path_length
    ring_x_len1 = init_ring_x_len1 + path_diff / 2 - 171

    logger.debug(
        "racetrack ring_x_len1={:.4f} coupler_angle={:.4f} target={:.4f}",
        ring_x_len1, coupler_angle, NL_Matchpath)

    # Create nonuniform racetrack ring
    ring1 = nonuniform_ring_racetrack_v4(
        width1=width_ring,
        width2=width_arm,
        ring_x_len=ring_x_len1,
        taperlength=taper_length,
        radius=RT_radius,
        layer=Layers.ring,
        use_eff=True,
        p=Euler_ratio
    )
    ring1_ref = c.add_ref(ring1)
    # Create pulley coupler
    coupler = coupler_pulley(
        width=width_bus,
        radius=RT_radius,
        angle=coupler_angle,
        gap=0,
        layer=Layers.wg,
        use_eff=True,
        p=0
    )
    coupler_wg1 = c.add_ref(coupler)
    coupler_wg1.connect('base', ring1_ref.ports['l'], allow_width_mismatch=True, allow_layer_mismatch=True)
    coupler_wg1.movex(-gap-width_bus/2)

    c.add_port(name='o1', port=coupler_wg1.ports['l'])
    c.add_port(name='o2', port=coupler_wg1.ports['r'])
    c.add_port(name='u', port=ring1_ref.ports['u'])
    c.add_port(name='d', port=ring1_ref.ports['d'])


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
def TestDeepRT():
            c = gf.Component()
            # Note: D, D12 were unused in original code
            #AsymAM
            coupler_angle=NLRT_clength2/RT_radius/pi*180 #Coupling angle is defined by half
            ring_y_len1=0
            init_ring_x_len1=(NL_Matchpath-ring_y_len1*2-RT_radius*2*pi)/2
            wgcp=NLRT_gap

            # Calculate ring dimensions to match desired path length
            taperlength1 = 200  # Default taper length
            init_ring_path_length = 2 * init_ring_x_len1 + 2 * pi * RT_radius + 4 * taperlength1
            path_diff = NL_Matchpath - init_ring_path_length
            ring_x_len1 = init_ring_x_len1 + path_diff / 2

            logger.debug(
                "TestDeepRT ring_x_len1={:.4f} coupler_angle={:.4f} target={:.4f}",
                ring_x_len1, coupler_angle, NL_Matchpath)

            # Create nonuniform racetrack ring
            ring2 = nonuniform_ring_racetrack_v4(
                width1=NLRT_wg_ring3,
                width2=NLRT_wg_ring4,
                ring_x_len=ring_x_len1,
                taperlength=taperlength1,
                radius=RT_radius,
                layer=Layers.ring,
                use_eff=True,
                p=Euler_ratio
            )
            ring_path1 = 2 * ring_x_len1 + 2 * pi * RT_radius + 4 * taperlength1
            ring2_ref = c.add_ref(ring2)

            # Create pulley coupler
            coupler = coupler_pulley(
                width=wg_pulley_bus,
                radius=RT_radius,
                angle=coupler_angle,
                gap=0,
                layer=Layers.wg,
                use_eff=True,
                p=0
            )
            coupler_wg2 = c.add_ref(coupler)
            coupler_wg2.connect('gap_center', ring2_ref.ports['l'], allow_width_mismatch=True, allow_layer_mismatch=True)
            coupler_wg2.movex(-wgcp)

            # Create input/output tapers
            taper_length = 200  # Default taper length
            coupler_input = c.add_ref(gf.components.taper(length=taper_length, width1=0.8, width2=wg_pulley_bus, layer=Layers.wg))
            coupler_output = c.add_ref(gf.components.taper(length=taper_length, width1=wg_pulley_bus, width2=0.8, layer=Layers.wg))
            coupler_input.connect('o2', coupler_wg2.ports['u'])
            coupler_output.connect('o1', coupler_wg2.ports['d'])

            #PR mask
            PRmask2= c.add_ref(gf.components.rectangle(size=(ring2_ref.xsize+100, ring2_ref.ysize+100), layer=Layers.wg_doubleetch))
            PRmask2.center = ring2_ref.center

            #Text
            gap_body1 = 10  # Default electrode gap
            text0 = f'gap {round(wgcp, 4)} Elecgap {round(gap_body1, 4)}'
            text1 = f'WGW {round(RT_wg_ring3, 4)} & TaperRingW {round(RT_wg_ring4, 4)}'
            text2 = f'Tlength {round(ring_path1, 1)}'

            label_ring0 = c.add_ref(gf.components.text(text0, size=7, justify='center', layer=Layers.label))
            label_ring0.center = [ring2_ref.center[0], ring2_ref.center[1] + 30]
            label_ring1 = c.add_ref(gf.components.text(text1, size=7, justify='center', layer=Layers.label))
            label_ring1.center = [label_ring0.center[0], label_ring0.center[1] -20]
            label_ring2 = c.add_ref(gf.components.text(text2, size=7, justify='center', layer=Layers.label))
            label_ring2.center = [label_ring0.center[0], label_ring0.center[1] -40]

            c.add_port(name='in1', port=coupler_input.ports['o1'])
            c.add_port(name='out1', port=coupler_output.ports['o2'])

            c.flatten()

            return c

@gf.cell
def ring_point(
    width_ring : float = 1.5,
    width_bus : float = 0.8,
    gap : float = 0.7,
    radius : float = 150,
    metal : float = 0,
    bus_length : float = 150,
):
    c = gf.Component(f"ring_point_gap={gap}_radius={radius}_metal={metal}_width_bus={width_bus}_width_ring={width_ring}")

    # ring = c.add_ref(gf.components.ring_single(
    #     radius=radius,
    #     width=width_ring,
    #     gap=gap,
    #     layer=Layers.ring,
    # ))

    c.add_ref(gf.components.ring(
        radius=radius,
        width=width_ring,
        angle_resolution=.25,
        # gap=gap,
        layer=Layers.ring,
    ))

    if metal != 0:
        if metal > 0:
            c.add_ref(gf.components.ring(
                radius=radius,
                width=metal,
                angle_resolution=2.5,
                layer=Layers.gold1,
            ))
        else:
            metal_width = .5
            c.add_ref(gf.components.ring(
                radius=radius+(metal-metal_width)/2,
                width=metal_width,
                angle_resolution=2.5,
                layer=Layers.gold1,
            ))
            c.add_ref(gf.components.ring(
                radius=radius-(metal-metal_width)/2,
                width=metal_width,
                angle_resolution=2.5,
                layer=Layers.gold1,
            ))


    # ring.move((0, radius + gap + (width_bus + width_ring)/2))

    cs = gf.CrossSection(sections=[
        gf.Section(width=width_bus, offset=0, layer=Layers.wg),
    ])

    bus = c.add_ref(gf.components.straight(length=bus_length, width=width_bus, cross_section=cs))
    # bus.movex(-bus_length/2)
    bus.move((-bus_length/2, -(radius + gap + (width_bus + width_ring)/2))).rotate(90)

    # c.add_ports(bus.ports)
    for i, y in enumerate([bus.ymax, bus.ymin]):
        port = c.add_port(name=f"o{i+1}", center=(bus.center[0], y), width=width_bus, orientation=-90*(i*2-1), layer=Layers.wg)
        # o1/o2 terminate the bus straight.
        port.info["pathlength"] = float(bus_length)

    return c

# length_ring in the spiral_ring function means the total ring length
@gf.cell
def spiral_ring(
    width_ring: float = 1.5,
    length_ring: float = 1000000,
    spiral_spacing: float = 10,
    length_contct_spiral: float = 50,
    n_loops: int = 10,
):
    """
    Creates a closed ring made from two identical spirals.

    Parameters
    ----------
    length_ring:
        Desired total length of the two spirals in µm.

        The lengths of the extensions and connecting routes are ignored.
    """

    c = gf.Component()

    cs = gf.CrossSection(
        sections=[
            gf.Section(
                width=width_ring,
                offset=0,
                layer=Layers.wg,
                port_names=("o1", "o2"),
            ),
        ],
        radius=80,
    )

    # ---------------------------------------------------------
    # 1. Generate two trial spirals
    # ---------------------------------------------------------
    trial_straight_1 = 100.0
    trial_straight_2 = 200.0

    trial_spiral_1 = gf.components.spiral(
        length=trial_straight_1,
        spacing=spiral_spacing,
        cross_section=cs,
        n_loops=n_loops,
    )

    trial_spiral_2 = gf.components.spiral(
        length=trial_straight_2,
        spacing=spiral_spacing,
        cross_section=cs,
        n_loops=n_loops,
    )

    # Actual optical path lengths of the trial spirals
    trial_total_1 = float(trial_spiral_1.info["length"])
    trial_total_2 = float(trial_spiral_2.info["length"])
    # trial_total_1 = _measure_component_reference_length(trial_spiral_1)
    # trial_total_2 = _measure_component_reference_length(trial_spiral_2)

    # ---------------------------------------------------------
    # 2. Find the linear relation:
    #
    # total_spiral_length = slope * straight_length + intercept
    # ---------------------------------------------------------
    slope = (
        trial_total_2 - trial_total_1
    ) / (
        trial_straight_2 - trial_straight_1
    )

    intercept = trial_total_1 - slope * trial_straight_1

    # Since there are two identical spirals
    target_spiral_length = length_ring / 2

    # Solve for the required straight-length input
    required_straight_length = (
        target_spiral_length - intercept
    ) / slope

    if required_straight_length <= 0:
        raise ValueError(
            f"Requested ring length {length_ring:.3f} µm is too short "
            f"for n_loops={n_loops} and spacing={spiral_spacing} µm."
        )

    # ---------------------------------------------------------
    # 3. Generate the final spiral
    # ---------------------------------------------------------
    spiral = gf.components.spiral(
        length=required_straight_length,
        spacing=spiral_spacing,
        cross_section=cs,
        n_loops=n_loops,
    )

    actual_spiral_length = float(spiral.info["length"])
    actual_two_spiral_length = 2 * actual_spiral_length

    # ---------------------------------------------------------
    # 4. Add the two spiral references
    # ---------------------------------------------------------
    upper_ref = c << spiral
    lower_ref = c << spiral

    lower_ref.movey(
        upper_ref.ymin
        - length_contct_spiral
        - lower_ref.ymax
    )

    up1 = upper_ref.ports["o1"]
    up2 = upper_ref.ports["o2"]
    lo1 = lower_ref.ports["o1"]
    lo2 = lower_ref.ports["o2"]

    dx = abs(
        spiral.ports["o2"].center[0]
        - spiral.ports["o1"].center[0]
    )

    # ---------------------------------------------------------
    # 5. Add extensions and close the ring
    #
    # These lengths are intentionally ignored in length_ring.
    # ---------------------------------------------------------
    up1 = up1.extend(
        dx + spiral_spacing,
        add_to_component=c,
    )

    lo1 = lo1.extend(
        dx,
        add_to_component=c,
    )

    lo2 = lo2.extend(
        spiral_spacing,
        add_to_component=c,
    )

    connect(
        up2,
        lo1,
        method="ata",
        add_to_component=c,
    )

    connect(
        up1,
        lo2,
        method="ata",
        add_to_component=c,
    )

    # ---------------------------------------------------------
    # 6. Add placement port
    # ---------------------------------------------------------
    ring_midpoint = (
        c.xmax,
        (up1.center[1] + lo2.center[1]) / 2,
    )

    c.add_port(
        name="ring_coupler_center",
        center=ring_midpoint,
        width=width_ring,
        orientation=180,
        layer=Layers.wg,
        port_type="placement",
    )

    # ---------------------------------------------------------
    # 7. Save and print length information
    # ---------------------------------------------------------
    c.info["target_two_spiral_length"] = length_ring
    c.info["actual_two_spiral_length"] = actual_two_spiral_length
    c.info["single_spiral_length"] = actual_spiral_length
    c.info["straight_length_input"] = required_straight_length
    c.info["length_error"] = actual_two_spiral_length - length_ring

    print("----- Spiral length calculation -----")
    print(f"Trial 1 straight length:  {trial_straight_1:.3f} µm")
    print(f"Trial 1 total length:     {trial_total_1:.3f} µm")
    print(f"Trial 2 straight length:  {trial_straight_2:.3f} µm")
    print(f"Trial 2 total length:     {trial_total_2:.3f} µm")
    print(f"Slope:                    {slope:.6f}")
    print(f"Intercept:                {intercept:.3f} µm")
    print()
    print(f"Target ring length:       {length_ring:.3f} µm")
    print(f"Target per spiral:        {target_spiral_length:.3f} µm")
    print(f"Required straight input:  {required_straight_length:.3f} µm")
    print(f"Actual per spiral:        {actual_spiral_length:.3f} µm")
    print(f"Actual two spirals:       {actual_two_spiral_length:.3f} µm")
    print(
        f"Two-spiral length error:  "
        f"{actual_two_spiral_length - length_ring:.3f} µm"
    )

    return c