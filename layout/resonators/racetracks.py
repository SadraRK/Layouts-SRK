r"""
Racetrack resonators and the pulley coupler they are side-coupled through.

`racetrack` is the entry point: an Euler-bend racetrack (`nonuniform_ring_racetrack_v4`)
cut to a target round-trip length and side-coupled through a `coupler_pulley` bend.
`test_multiple` chains several copies of a device end to end along the arm.

**Length bookkeeping.**  A racetrack has no through path, so the two channels of
:mod:`layout.core.ports` split cleanly here.  The drawn round-trip length lives on
``component.info["length"]``; ``port.info["pathlength"]`` carries accumulated drawn length
along a *chain* of ports and is stamped by `coupler_pulley` and `test_multiple`.

**Port naming.**  The bus ports are the package's routable ``o1``/``o2``.  Every other port
here — ``l``/``r``/``u``/``d``, ``center_up``/``center_down``, ``base``, ``gap_center`` — is a
*placement helper*: nothing is drawn at it, it is there to hang a coupler, an electrode or a
mask off, and it stays at pathlength 0.
"""

import numpy as np
from numpy import pi
import gdsfactory as gf
from gdsfactory import logger

from gdsfactory.typings import ComponentFactory, LayerSpec

from layout.core.constants import c0, n_group_ln
from layout.core.layers import Layers
from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods


# Euler bend ``p``: fraction of the bend spent on the clothoid.
Euler_ratio = 0.5

# Ring whose optical FSR matches the RF drive FSR, from FSR = c0 / (n_g L).
NL_RFFSR0 = 30.7 * 1.01     # Target FSR, GHz.
NL_Matchpath = c0 / n_group_ln / ((NL_RFFSR0) * 1e9) * 1e6  # Matched round-trip length, um.


@gf.cell
def coupler_pulley(width: float = 1.2, radius: float = 50, angle: float = 30, gap: float = 1, layer=Layers.wg):
    r"""Pulley bus coupler: four circular arcs of *angle* wrapping a ring of *radius*.

    The arcs alternate sense (-, +, +, -) so the bus leaves and returns along its
    original heading, hugging the ring over ``2*angle`` in the middle.  ``base`` is the
    anchor `racetrack` mates to the ring's ``l`` port before opening the coupling gap;
    ``l``/``r`` are the bus ends and carry the four-arc pathlength through ``base``.
    *gap* shifts the whole chain in x.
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
def test_multiple(
    device_spec,
    num_devices: int = 1,
    **kwargs,
):
    """
    Creates a test component with multiple copies of a device, chained end to end.

    The device is traversed o1 to o2, or o1 to o3 when it has an o3 — so a
    device whose o2 is a tap or drop port chains along o1-o3 instead.  Copies
    meet at like-named ports, every other one mirrored (``oN`` being o2 or o3):

        o1 : dev1.o1, dev1.oN : dev2.oN, dev2.o1 : dev3.o1, dev3.oN : o2

    Mirroring instead of rotating keeps every copy the same way up, so a device
    that is asymmetric across its through axis stays consistent along the chain.
    The chain always exports its two free ends as o1 and o2, whichever ports of
    the device they came from; the copies' other ports are not re-exported.

    ``kwargs`` are forwarded to *device_spec*.
    """
    if num_devices < 1:
        raise ValueError(f"test_multiple: num_devices must be >= 1, got {num_devices}")

    c = gf.Component()

    device = device_spec(**kwargs)

    # Far end of the through path: o3 when the device has one, else o2.
    far = "o3" if "o3" in device.ports else "o2"

    if "o1" not in device.ports or far not in device.ports:
        raise ValueError(f"test_multiple: device_spec must produce a component with ports 'o1' and '{far}'")

    refs = [c.add_ref(device)]
    for i in range(1, num_devices):
        # Odd copies meet the previous one at the far end, even copies at o1, so
        # the free end alternates.  connect() ignores the target's own mirror
        # flag (kfactory's connect_use_mirror=False), so the far-end matings are
        # the ones that need mirror=True; the o1 matings land back unmirrored.
        name = far if i % 2 else "o1"
        refs.append(c.add_ref(device).connect(name, refs[-1].ports[name], mirror=(name == far)))

    c.add_port(name="o1", port=refs[0].ports["o1"])
    c.add_port(name="o2", port=refs[-1].ports["o1" if (num_devices - 1) % 2 else far])

    # Length bookkeeping in the file's conventions: the drawn length lives on
    # the component, and the end ports carry the chain's pathlength.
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
    `test_multiple`), mirrored on the upper arm to keep the ring symmetric about
    its own centerline; the routes then run from the bend ends to the device ports.

    Parameters
    ----------
    bend_width, arm_width : float
        Waveguide width through the bends and along the arms.
    ring_x_len : float
        Straight run of each arm between the tapers.
    taper_length : float
        Length of each width taper joining an arm to a bend.
    radius, p : float
        Euler bend radius and clothoid fraction.
    device_spec : ComponentFactory OR None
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

    # If we have a test device, then we do some checks and add it to both arms.
    # Even a single one goes through test_multiple, so the through path is
    # picked the same way (o1-o3 when the device has an o3) whatever the count.
    if device_spec is not None and num_devices > 0:
        test_device = test_multiple(device_spec=device_spec, num_devices=num_devices)

        if "o1" not in test_device.ports or "o2" not in test_device.ports:
            raise ValueError("test_device must have ports 'o1' and 'o2'")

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

        # Both arms get one, the upper copy mirrored across the x axis so the
        # ring stays symmetric about its own centerline.
        for pair, flip in zip(pairs, (True, False)):
            test_ref = c.add_ref(test_device)
            if flip:
                test_ref.mirror_y()

            # Center the device (or the chain of them) on the arm it interrupts.
            port_center = (np.array(test_ref.ports["o1"].center, dtype=float)
                           + np.array(test_ref.ports["o2"].center, dtype=float)) / 2
            test_ref.move((-port_center[0], pair[0].center[1] - port_center[1]))

            interloper_ports = [test_ref.ports["o1"], test_ref.ports["o2"]]

            # Hand each arm end the device port on its own side, otherwise the
            # two routes cross and neither pair of ports faces the other.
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

    # Exact drawn round-trip length (bends + the two routed taper/straight
    # runs).  The ports above are floating placement helpers (pathlength 0),
    # so the loop length lives on the component instead.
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
    test_device_spec: "ComponentFactory | None" = None,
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
        Waveguide width through the two Euler bends and, when *arm_width* or
        *bus_width* is None, the fallback width for those sections too.
    arm_width : float OR None
        Waveguide width of the ring's straight arms. None uses *bend_width*.
    bus_width : float OR None
        Waveguide width of the bus/pulley coupler. None uses *bend_width*.
    gap : float
        Coupling gap between the bus and the ring.
    radius : float
        Euler bend radius for both the ring and the pulley coupler.
    length : float OR None
        Target round-trip length of the ring. None uses the module-level
        `NL_Matchpath` (RF-FSR-matched length).
    taper_length : float
        Length of each taper joining the ring's arms and bends.
    coupler_length : float
        Arc length of the pulley coupler, converted internally to an angle.
    deep_etch : bool OR float
        Adds air-cladding double-etch (and via) windows around the ring. A float
        scales the window width as a fraction of the ring, anchored on its right.
    also_via : bool
        Includes the via window alongside the double-etch one.
    test_device_spec : ComponentFactory OR None
        Factory for an interrupter device inserted into both ring arms (see
        `nonuniform_ring_racetrack_v4`). None omits it.
    num_devices : int
        Number of *test_device_spec* copies chained into each arm.
    layer : LayerSpec
        Layer for the ring and bus waveguides.

    Returns
    -------
    gf.Component
        Racetrack resonator with bus ports 'o1'/'o2' and ring placement
        helpers 'u'/'d'. The ring's drawn round-trip length is on
        ``info["length"]``.
    """
    if arm_width is None:
        arm_width = bend_width
    if bus_width is None:
        bus_width = bend_width

    c = gf.Component()

    if length is None:
        length = NL_Matchpath

    # AsymAM
    coupler_angle=coupler_length/radius/pi*180 #Coupling angle is defined by half
    ring_y_len1=0
    init_ring_x_len1=(length-ring_y_len1*2-radius*2*pi)/2

    # Each 180 deg euler bend runs long by this much versus the pi*R assumed above.
    euler_excess = float(
        gf.components.bend_euler_all_angle(
            angle=180, radius=radius, p=Euler_ratio
        ).info["length"]
    ) - pi * radius
    init_ring_path_length = 2 * init_ring_x_len1 + 2 * pi * radius + 4 * taper_length
    path_diff = length - init_ring_path_length
    ring_x_len1 = init_ring_x_len1 + path_diff / 2 - euler_excess

    if ring_x_len1 < 0:
        raise ValueError(
            f"racetrack: ring_x_len1={ring_x_len1:.4f} < 0, length={length:.4f}, "
            f"taper_length={taper_length:.4f}, radius={radius:.4f}"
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
        radius=radius,
        layer=layer,
        p=Euler_ratio,
        device_spec=test_device_spec,
        num_devices=num_devices,
    )
    ring1_ref = c.add_ref(ring1)

    # Create pulley coupler
    coupler = coupler_pulley(
        width=bus_width,
        radius=radius,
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
