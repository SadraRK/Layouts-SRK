r"""
Ring and racetrack resonators, plus the pulley coupler and strip primitives they
are built from.

`racetrack` is the entry point: an Euler-bend racetrack (`nonuniform_ring_racetrack_v4`)
cut to a target round-trip length and side-coupled through a `coupler_pulley` bend.
`ring_point` is a plain circular ring with a straight bus, and `spiral_ring` closes two
spirals into one long loop.

**Length bookkeeping.**  A ring has no through path, so the two channels of
:mod:`layout.core.ports` split cleanly here.  The drawn round-trip length of a ring
lives on ``component.info["length"]``; ``port.info["pathlength"]`` carries accumulated
drawn length along a *chain* of ports and is stamped only by the strip-like primitives
(`path`, `coupler_pulley`, the bus of `ring_point`) and by `test_multiple`.

**Port naming.**  The bus ports of a resonator are the package's routable ``o1``/``o2``.
Every other port here — ``l``/``r``/``u``/``d``, ``center_up``/``center_down``,
``base``, ``gap_center`` — is a *placement helper*: nothing is drawn at it, it is there
to hang a coupler, an electrode or a mask off, and it stays at pathlength 0.
`cascade` links several copies of a device end to end along the arm.

**Length bookkeeping.**  A racetrack has no through path, so the two channels of
:mod:`layout.core.ports` split cleanly here.  The drawn round-trip length lives on
``component.info["length"]``; ``port.info["pathlength"]`` carries accumulated drawn length
along a *chain* of ports and is stamped by `coupler_pulley` and `cascade`.

**Port naming.**  The bus ports are the package's routable ``o1``/``o2``.  Every other port
here -- ``l``/``r``/``u``/``d``, ``center_up``/``center_down``, ``base``, ``gap_center`` -- is a
*placement helper*, there to hang a coupler, an electrode or a mask off; some sit on drawn
material (`coupler_pulley`'s ``l``/``r`` are the bus strip's own ends) and some float free.
`coupler_pulley`'s ``base`` and `cascade`'s ``o1``/``o2`` are the ports that carry a
pathlength; every other port here reads 0, `racetrack`'s exported ``o1``/``o2`` among them.
"""

import numpy as np
from numpy import pi
import gdsfactory as gf
from gdsfactory import logger

from gdsfactory.typings import ComponentFactory, LayerSpec

from layout.core.constants import c0, n_group_ln
from layout.core.layers import Layers
from layout.core.routing import connect, connect_intersection  # extend/bend_* are gf.Port methods


# Racetrack defaults, in microns.
RT_radius = 150       # Euler bend radius of the ring and of its pulley coupler.
RT_wg_ring3 = 1.2     # Waveguide width through the bends.
RT_wg_ring4 = 2.0     # Waveguide width along the straight arms.
Euler_ratio = 0.5     # Euler bend ``p``: fraction of the bend spent on the clothoid.
wg_pulley_bus = 0.8   # Bus waveguide width of the pulley coupler.

# Ring whose optical FSR matches the RF drive FSR, from FSR = c0 / (n_g L).
NL_RFFSR0 = 30.7 * 1.01     # Target FSR, GHz.
NL_Matchpath = c0 / n_group_ln / ((NL_RFFSR0) * 1e9) * 1e6  # Matched round-trip length, um.


# Helper functions converted from PHIDL to gdsfactory

@gf.cell
def path(width: float = 1, length: float = 10, layer=Layers.wg, orientation: int = 0):
    """Rectangular waveguide strip of *length* along *orientation* (0 or 90 deg).

    The two end ports (``l``/``r`` horizontal, ``d``/``u`` vertical) terminate the strip
    and report its length as their pathlength. The transverse pair face across the strip
    and are given ``width=length`` so they span its whole side — placement helpers for
    butting something up against the strip, not waveguide ports.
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
    r"""Pulley bus coupler: four circular arcs of *angle* wrapping a ring of *radius*.

    The arcs alternate sense (-, +, +, -) so the bus leaves and returns along its
    original heading, hugging the ring over ``2*angle`` in the middle.  ``base`` is the
    anchor `racetrack` mates to the ring's ``l`` port before opening the coupling gap,
    and the one port stamped with the four-arc pathlength; ``l``/``r`` are the bus ends
    and read 0.  *gap* shifts the whole chain in x.
    """
    c = gf.Component()

    # Four alternating arcs, chained head to tail.
    bend1 = c.add_ref(gf.components.bend_circular(radius=radius, angle=-angle, width=width, layer=layer))
    bend2 = c.add_ref(gf.components.bend_circular(radius=radius, angle=angle, width=width, layer=layer))
    bend3 = c.add_ref(gf.components.bend_circular(radius=radius, angle=angle, width=width, layer=layer))
    bend4 = c.add_ref(gf.components.bend_circular(radius=radius, angle=-angle, width=width, layer=layer))

    bend2.connect('o1', bend1.ports['o2'])
    bend3.connect('o1', bend2.ports['o2'])
    bend4.connect('o1', bend3.ports['o2'])

    # Open the coupling gap.
    bend1.movex(-gap - width)
    bend2.movex(-gap - width)
    bend3.movex(-gap - width)
    bend4.movex(-gap - width)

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
def cascade(
    device_spec,
    num_devices: int = 1,
    **kwargs,
):
    """Several copies of a device linked end to end.

    The device is traversed o1 to o2, or o1 to o3 when it has an o3 -- so a
    device whose o2 is a tap or drop port runs o1-o3 instead.  Copies
    meet at like-named ports, every other one mirrored (``oN`` being o2 or o3):

        o1 : dev1.o1, dev1.oN : dev2.oN, dev2.o1 : dev3.o1, dev3.oN : o2

    Mirroring instead of rotating keeps every copy the same way up, so a device
    that is asymmetric across its through axis stays consistent along the cascade.

    Parameters
    ----------
    device_spec : ComponentFactory
        Factory for the device to chain; must produce ports ``o1`` and, if present,
        ``o3``, else ``o2``.
    num_devices : int
        Copies of *device_spec* linked end to end.
    **kwargs
        Forwarded to *device_spec*.

    Returns
    -------
    gf.Component
        Chain with its two free ends exported as ``o1`` and ``o2``, whichever ports
        of the device they came from; the copies' other ports are not re-exported.
    """
    if num_devices < 1:
        raise ValueError(f"cascade: num_devices must be >= 1, got {num_devices}")

    c = gf.Component()

    device = device_spec(**kwargs)

    # Far end of the through path: o3 when the device has one, else o2.
    far = "o3" if "o3" in device.ports else "o2"

    if "o1" not in device.ports or far not in device.ports:
        raise ValueError(f"cascade: device_spec must produce a component with ports 'o1' and '{far}'")

    refs = [c.add_ref(device)]
    for i in range(1, num_devices):
        # Odd copies meet the previous at the far end, even at o1; connect ignores the target's
        # own mirror flag, so a far-end mating has to ask for it.
        name = far if i % 2 else "o1"
        refs.append(c.add_ref(device).connect(name, refs[-1].ports[name], mirror=(name == far)))

    c.add_port(name="o1", port=refs[0].ports["o1"])
    c.add_port(name="o2", port=refs[-1].ports["o1" if (num_devices - 1) % 2 else far])

    # Length on the component, pathlength on the end ports.
    if "length" in device.info:
        c.info["length"] = float(device.info["length"]) * num_devices

    device_pathlength = max(
        float(device.ports["o1"].info.get("pathlength", 0.0)),
        float(device.ports[far].info.get("pathlength", 0.0)),
    )
    if device_pathlength:
        for port_name in ("o1", "o2"):
            c.ports[port_name].info["pathlength"] = device_pathlength * num_devices

    return c


@gf.cell
def nonuniform_ring_racetrack_v4(
    bend_width: float = 1.2,
    arm_width: float = 1.2,
    ring_x_len: float = 500,
    taper_length: float = 200,
    radius: float = 88,
    layer=Layers.ring,
    p: float = 1,
    device_spec=None,
    num_devices: int = 1,
):
    r"""Closed racetrack ring: two 180 deg Euler bends at *bend_width* joined by two
    straight arms routed at *arm_width*.

    Each arm is drawn by `connect_intersection`, so the *taper_length* tapers between the
    two widths are part of the route and the arm spans ``ring_x_len + 2*taper_length``.
    *device_spec* interrupts both arms with a device (chained *num_devices* deep through
    `cascade`), mirrored on the upper arm to keep the ring symmetric about
    its own centerline; the routes then run from the bend ends to the device ports.

    Parameters
    ----------
    bend_width, arm_width : float
        Waveguide width, in microns, through the bends and along the arms.
    ring_x_len : float
        Straight run of each arm between the tapers, in microns.
    taper_length : float
        Length of each width taper joining an arm to a bend, in microns.
    radius : float
        Euler bend radius, in microns.
    p : float
        Clothoid fraction of the Euler bend.
    device_spec : ComponentFactory, optional
        Factory for a device to splice into both arms. None draws bare arms.
    num_devices : int
        Copies of *device_spec* chained into each arm.

    Returns
    -------
    gf.Component
        Ring with the drawn round-trip length on ``info["length"]`` and the module's
        placement-helper ports (``l``/``r``/``u``/``d``/``center_up``/``center_down``).
    """
    c = gf.Component()

    # Curved sections (approximated with circular bends)
    bend = gf.components.bend_euler_all_angle(radius=radius, angle=180, p=p, width=bend_width, layer=layer)
    bend1 = c.add_ref_off_grid(bend)
    bend2 = c.add_ref_off_grid(bend)

    dy = (bend1.ysize - bend_width) / 2

    bend1.rotate(180).move((-ring_x_len/2 - taper_length, dy))
    bend2.move((ring_x_len/2 + taper_length, -dy))

    c.flatten()

    # Connect the arms
    loop_length = 2 * float(bend.info.length)
    pairs = [(bend1.ports['o1'], bend2.ports['o2']), (bend2.ports['o1'], bend1.ports['o2'])]

    # A test device, if any, goes through cascade and onto both arms.
    if device_spec is not None and num_devices > 0:
        test_device = cascade(device_spec=device_spec, num_devices=num_devices)

        if "o1" not in test_device.ports or "o2" not in test_device.ports:
            raise ValueError(
            "nonuniform_ring_racetrack_v4: the device_spec cascade must expose 'o1' and 'o2'")

        p1 = np.array(test_device.ports["o1"].center, dtype=float)
        p2 = np.array(test_device.ports["o2"].center, dtype=float)
        port_distance = p1 - p2

        if port_distance[1] != 0:
            raise ValueError("test_device ports 'o1' and 'o2' must be horizontally aligned")

        arm_span = abs(pairs[0][0].center[0] - pairs[0][1].center[0])
        if np.abs(port_distance[0]) > arm_span:
            raise ValueError("test_device ports 'o1' and 'o2' must be within the racetrack length")

        # The device carries its own drawn length; fall back to its port spacing.
        device_length = float(test_device.info.get("length", abs(port_distance[0])))

        # Both arms get one, the upper copy mirrored so the ring stays symmetric.
        for pair, flip in zip(pairs, (True, False)):
            test_ref = c.add_ref(test_device)
            if flip:
                test_ref.mirror_y()

            # Center the device (or the chain of them) on the arm it interrupts.
            port_center = (np.array(test_ref.ports["o1"].center, dtype=float)
                           + np.array(test_ref.ports["o2"].center, dtype=float)) / 2
            test_ref.move((-port_center[0], pair[0].center[1] - port_center[1]))

            interloper_ports = [test_ref.ports["o1"], test_ref.ports["o2"]]

            # Hand each arm end the device port on its own side, else the two routes cross.
            interloper_ports.sort(
                key=lambda p, end=pair[0]: np.linalg.norm(np.array(p.center) - np.array(end.center))
            )

            loop_length += device_length
            loop_length += connect_intersection(
                c, pair[0], interloper_ports[0], taper_length=taper_length, routing_width=arm_width)
            loop_length += connect_intersection(
                c, interloper_ports[1], pair[1], taper_length=taper_length, routing_width=arm_width)
    else:
        for pair in pairs:
            loop_length += connect_intersection(
                c, pair[0], pair[1], taper_length=taper_length, routing_width=arm_width)

    logger.debug("nonuniform_ring_racetrack_v4 loop_length={:.4f}", loop_length)

    bb = c.bbox()  # Force bounding box calculation for correct port placement
    xmin, ymin, xmax, ymax = bb.p1.x, bb.p1.y, bb.p2.x, bb.p2.y

    # Add ports: l/r span the drawn extent, u/d ride the arm centerlines.
    arm_y = float(bend1.ports['o1'].center[1])
    c.add_port(name='l', center=[xmin, (ymax + ymin)/2], width=bend_width, orientation=90, layer=layer)
    c.add_port(name='r', center=[xmax, 0], width=bend_width, orientation=0, layer=layer)
    c.add_port(name='u', center=[0, arm_y], width=arm_width, orientation=90, layer=layer)
    c.add_port(name='d', center=[0, -arm_y], width=arm_width, orientation=270, layer=layer)
    c.add_port(name='center_up', center=[0.0, 0.0], width=bend_width, orientation=90, layer=layer)
    c.add_port(name='center_down', center=[0.0, 0.0], width=bend_width, orientation=270, layer=layer)

    # Exact drawn round-trip length; the ports above are floating placement helpers (pathlength 0).
    c.info["length"] = float(loop_length)

    return c


@gf.cell
def racetrack(
    bend_width: float = 0.96,
    arm_width: "float | None" = 1.6,
    bus_width: "float | None" = 0.8,
    gap: float = 1.04,
    radius: float = 150,
    length: "float | None" = None,
    taper_length: float = 100,
    coupler_length: float = 35,
    deep_etch: bool = False,
    also_via: bool = True,
    device_spec: "ComponentFactory | None" = None,
    num_devices: int = 1,
    layer: LayerSpec = Layers.wg,
):
    """Creates an Euler-curve racetrack ring resonator with a pulley bus coupler.

    Adapted from Chunho, with many of the original variable names. The ring is
    built by `nonuniform_ring_racetrack_v4` (straight arms joining two 180 deg
    Euler bends) sized so its round-trip length matches *length*, and coupled
    to a bus waveguide through a `coupler_pulley` bend.

    Parameters
    ----------
    bend_width : float
        Waveguide width, in microns, through the two Euler bends and, when
        *arm_width* or *bus_width* is None, the fallback width for those sections too.
    arm_width : float, optional
        Waveguide width of the ring's straight arms, in microns. None uses
        *bend_width*.
    bus_width : float, optional
        Waveguide width of the bus/pulley coupler, in microns. None uses
        *bend_width*.
    gap : float
        Bus-to-ring gap at the tangency point mid-coupler, in microns. The ring bend is
        Euler and the bus circular, so the gap opens up either side of that point.
    radius : float
        Bend radius, in microns: the ring's Euler bends and the pulley coupler's
        circular arcs.
    length : float, optional
        Target round-trip length of the ring, in microns. None uses the
        module-level `NL_Matchpath` (RF-FSR-matched length).
    taper_length : float
        Length of each taper joining the ring's arms and bends, in microns.
    coupler_length : float
        Sets the pulley angle, ``coupler_length/radius`` radians. Each of the coupler's
        four arcs runs this long, in microns, so the drawn bus is ``4*coupler_length``
        and it hugs the ring over ``2*coupler_length``.
    deep_etch : bool or float
        Adds air-cladding double-etch (and via) windows around the ring. A float
        scales the window width as a fraction of the ring, anchored on its right.
    also_via : bool
        Includes the via window alongside the double-etch one.
    device_spec : ComponentFactory, optional
        Factory for an interrupter device inserted into both ring arms (see
        `nonuniform_ring_racetrack_v4`). None omits it.
    num_devices : int
        Number of *device_spec* copies chained into each arm.
    layer : LayerSpec
        Layer for the ring and bus waveguides.

    Returns
    -------
    gf.Component
        Racetrack resonator with bus ports ``o1``/``o2`` and ring placement
        helpers ``u``/``d``. The ring's drawn round-trip length is on
        ``info["length"]``; ``o1``/``o2`` report pathlength 0 although the bus
        between them draws ``4*coupler_length``.
    """
    if arm_width is None:
        arm_width = bend_width
    if bus_width is None:
        bus_width = bend_width

    c = gf.Component()

    RT_radius = radius

    if length is None:
        length = NL_Matchpath

    # AsymAM
    coupler_angle=coupler_length/RT_radius/pi*180 #Coupling angle is defined by half
    ring_y_len1=0
    init_ring_x_len1=(length-ring_y_len1*2-RT_radius*2*pi)/2

    # Each 180 deg euler bend runs long by this much versus the pi*R assumed above.
    euler_excess = float(
        gf.components.bend_euler_all_angle(
            angle=180, radius=RT_radius, p=Euler_ratio
        ).info["length"]
    ) - pi * RT_radius
    init_ring_path_length = 2 * init_ring_x_len1 + 2 * pi * RT_radius + 4 * taper_length
    path_diff = length - init_ring_path_length
    ring_x_len1 = init_ring_x_len1 + path_diff / 2 - euler_excess

    if ring_x_len1 < 0:
        raise ValueError(
            f"racetrack: ring_x_len1={ring_x_len1:.4f} < 0, length={length:.4f}, "
            f"taper_length={taper_length:.4f}, radius={RT_radius:.4f}"
        )

    logger.debug(
        "racetrack ring_x_len1={:.4f} coupler_angle={:.4f} target={:.4f}",
        ring_x_len1, coupler_angle, length)

    # Create nonuniform racetrack ring
    ring1 = nonuniform_ring_racetrack_v4(
        bend_width=bend_width,
        arm_width=arm_width,
        ring_x_len=ring_x_len1,
        taper_length=taper_length,
        radius=RT_radius,
        layer=layer,
        p=Euler_ratio,
        device_spec=device_spec,
        num_devices=num_devices,
    )
    ring1_ref = c.add_ref(ring1)

    # Create pulley coupler
    coupler = coupler_pulley(
        width=bus_width,
        radius=RT_radius,
        angle=coupler_angle,
        gap=0,
        layer=layer,
    )
    coupler_wg1 = c.add_ref(coupler)
    coupler_wg1.connect('base', ring1_ref.ports['l'], allow_width_mismatch=True, allow_layer_mismatch=True)
    coupler_wg1.movex(-gap-bus_width/2)

    c.add_port(name='o1', port=coupler_wg1.ports['l'])
    c.add_port(name='o2', port=coupler_wg1.ports['r'])
    c.add_port(name='u', port=ring1_ref.ports['u'])
    c.add_port(name='d', port=ring1_ref.ports['d'])

    # Rings report their round-trip length here.
    c.info["length"] = float(ring1.info["length"])

    # Air cladded version
    if deep_etch:
        if deep_etch is True:
            deep_etch = 1
        cases = [(Layers.wg_doubleetch, 40)]
        if also_via:
            cases += [(Layers.via, 20),]
        for etch_layer, pad in cases:
            width = ring1_ref.xsize*deep_etch
            shift = ring1_ref.xsize*(1-deep_etch)/2
            c.add_ref(
                gf.components.rectangle(
                    size=(width+pad, ring1_ref.ysize+pad),
                    centered=True,
                    layer=etch_layer
                )
            ).move((ring1_ref.center[0] + shift, ring1_ref.center[1]))

    return c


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
    r"""Circular ring of *radius* point-coupled across *gap* to a straight bus running
    north-south down its west side, with bus ports ``o1`` (north) and ``o2`` (south).
    ``bus_x_offset`` translates only the bus waveguide in x; components routed
    to its ports follow the shift while the circular ring remains fixed.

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

    # ``cs`` already contains ``bus_width``; passing width again is redundant
    # and newer gdsfactory versions warn that it is ignored.
    bus = c.add_ref(gf.components.straight(length=bus_length, cross_section=cs))
    # bus.movex(-bus_length/2)
    bus.move((-bus_length/2, (radius + gap + (bus_width + width)/2))).rotate(90)
    bus.movex(bus_x_offset)

    # c.add_ports(bus.ports)
    for i, y in enumerate([bus.ymax, bus.ymin]):
        port = c.add_port(name=f"o{i+1}", center=(bus.center[0], y), width=bus_width, orientation=-90*(i*2-1), layer=Layers.wg)
        # o1/o2 terminate the bus straight.
        port.info["pathlength"] = float(bus_length)

    return c

@gf.cell
def spiral_ring(
    width_ring: float = 1.5,
    length_ring: float = 1000000,
    spiral_spacing: float = 10,
    length_contct_spiral: float = 50,
    n_loops: int = 10,
):
    r"""Closed ring made from two identical spirals facing each other.

    A spiral's drawn length is affine in the straight length it is asked for, so two
    trial spirals fix that line and *length_ring* is inverted through it.  The
    extensions and the two routes that close the loop are not counted, so the drawn
    round trip runs long; ``info["actual_two_spiral_length"]`` and
    ``info["length_error"]`` report what the spirals alone came to.

    Parameters
    ----------
    length_ring : float
        Desired combined length of the two spirals, in µm.
    length_contct_spiral : float
        Vertical clearance left between the two spirals.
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
    # 7. Save length information
    # ---------------------------------------------------------
    c.info["target_two_spiral_length"] = length_ring
    c.info["actual_two_spiral_length"] = actual_two_spiral_length
    c.info["single_spiral_length"] = actual_spiral_length
    c.info["straight_length_input"] = required_straight_length
    c.info["length_error"] = actual_two_spiral_length - length_ring

    logger.debug(
        "spiral_ring fit slope={:.6f} intercept={:.3f} straight_input={:.3f}",
        slope, intercept, required_straight_length)
    logger.debug(
        "spiral_ring target={:.3f} per_spiral={:.3f} actual={:.3f} error={:.3f}",
        length_ring, actual_spiral_length, actual_two_spiral_length,
        actual_two_spiral_length - length_ring)

    return c
