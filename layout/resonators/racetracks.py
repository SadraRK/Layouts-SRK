r"""
Racetrack resonators and the pulley coupler they are built from.

:func:`racetrack` is the entry point: an Euler-bend :func:`racetrack_ring` cut to a target
round-trip length and side-coupled to a bus, either through a :func:`coupler_pulley` bend or
along its lower arm; :func:`racetrack_split` keeps one half of it. :func:`cascade` links
several copies of a device end to end along the arm.  Circular rings live in
:mod:`layout.resonators.rings` and spiral loops in :mod:`layout.resonators.spiral`.

**Length bookkeeping.**  A racetrack has no through path, so the two channels of
:mod:`layout.core.ports` split cleanly here.  The drawn round-trip length lives on
``component.info["length"]``; ``port.info["pathlength"]`` carries accumulated drawn length
along a *chain* of ports and is stamped by :func:`coupler_pulley` and :func:`cascade`.

**Port naming.**  The bus ports are the package's routable ``o1``/``o2``.  Every other port
here -- ``l``/``r``/``u``/``d``, ``center_up``/``center_down``, ``base``, ``gap_center`` -- is a
*placement helper*, there to hang a coupler, an electrode or a mask off; some sit on drawn
material (:func:`coupler_pulley`'s ``l``/``r`` are the bus strip's own ends) and some float
free, typed ``port_type="placement"`` as is the mid-bus ``base``.  :func:`coupler_pulley`'s
``base`` and :func:`cascade`'s ``o1``/``o2`` are the ports that carry a pathlength; every other
port here reads 0, :func:`racetrack`'s exported ``o1``/``o2`` among them.
"""

import gdsfactory as gf
import numpy as np
from gdsfactory import logger
from gdsfactory.typings import ComponentFactory, LayerSpec
from kfactory import kdb
from scipy.optimize import brentq

from layout.core.constants import c0, n_group_ln
from layout.core.layers import Layers
from layout.core.ports import Port  # also installs extend/bend_by/flipped on gf.Port
from layout.core.routing import connect_intersection

euler_p = 0.5  # Euler bend ``p``: fraction of the bend spent on the clothoid.

# Ring whose optical FSR matches the RF drive FSR, from FSR = c0 / (n_g L).
rf_fsr = 30.7 * 1.01  # Target FSR, in GHz.
rf_matched_length = c0 / n_group_ln / (rf_fsr * 1e9) * 1e6  # Matched round-trip length, in um.


@gf.cell
def coupler_pulley(
    width: float = 1.2, radius: float = 50, angle: float = 30, gap: float = 1, layer=Layers.wg
):
    r"""Pulley bus coupler: four circular arcs of *angle* wrapping a ring of *radius*.

    The arcs alternate sense (-, +, +, -) so the bus leaves and returns along its
    original heading.  The middle arcs share the ring's *radius* rather than sitting
    concentric with it, so the spacing departs from *gap* along the wrap.

    Parameters
    ----------
    width : float
        Bus waveguide width, in microns.
    radius : float
        Radius of each arc, in microns.
    angle : float
        Angle of each arc, in degrees.
    gap : float
        Coupling gap, in microns; the whole chain shifts ``gap + width`` in -x.

    Returns
    -------
    gf.Component
        Port ``base``, the anchor :func:`racetrack` mates to the ring's ``l`` port before
        opening the coupling gap and the one port stamped with the four-arc pathlength;
        ``l``/``r`` at the bus ends, reading 0; and placement helpers ``u``/``d``,
        ``center_up`` and ``gap_center``.
    """
    c = gf.Component()

    # Four alternating arcs, chained head to tail.
    bend1 = c.add_ref(
        gf.components.bend_circular(radius=radius, angle=-angle, width=width, layer=layer)
    )
    bend2 = c.add_ref(
        gf.components.bend_circular(radius=radius, angle=angle, width=width, layer=layer)
    )
    bend3 = c.add_ref(
        gf.components.bend_circular(radius=radius, angle=angle, width=width, layer=layer)
    )
    bend4 = c.add_ref(
        gf.components.bend_circular(radius=radius, angle=-angle, width=width, layer=layer)
    )

    bend2.connect("o1", bend1.ports["o2"])
    bend3.connect("o1", bend2.ports["o2"])
    bend4.connect("o1", bend3.ports["o2"])

    # Open the coupling gap.
    bend1.movex(-gap - width)
    bend2.movex(-gap - width)
    bend3.movex(-gap - width)
    bend4.movex(-gap - width)

    c.add_port(name="base", port=bend2.ports["o2"].copy(port_type="placement"))
    # "base" is on the bus waveguide; u/d/center_up/gap_center are bbox placement helpers.
    c.ports["base"].info["pathlength"] = float(4 * radius * np.deg2rad(abs(angle)))

    # The strip ends, from the arc chain: a bbox extreme is a tangent point, not an endpoint.
    c.add_port(name="l", port=bend1.ports["o1"])
    c.add_port(name="r", port=bend4.ports["o2"])
    placement = {"width": width, "layer": layer, "port_type": "placement"}
    c.add_port(name="u", center=[c.xmax - width / 2, c.ymax], orientation=90, **placement)
    c.add_port(name="d", center=[c.xmax - width / 2, c.ymin], orientation=270, **placement)
    c.add_port(name="center_up", center=[0.0, 0.0], orientation=90, **placement)
    c.add_port(name="gap_center", center=[c.xmin + width, 0.0], orientation=0, **placement)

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
    meet at like-named ports, every other one mirrored (``oN`` being o2 or o3)::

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
        raise ValueError(
            f"cascade: device_spec must produce a component with ports 'o1' and '{far}'"
        )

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
def racetrack_ring(
    bend_width: float = 1.2,
    arm_width: float = 1.2,
    arm_length: float = 500,
    taper_length: float = 200,
    radius: float = 88,
    p: float = euler_p,
    device_spec=None,
    num_devices: int = 1,
    layer=Layers.wg,
):
    r"""Closed racetrack ring: two 180 deg Euler bends joined by two straight arms.

    The arms are routed by
    :func:`~layout.core.routing.connect_intersection`, so the width tapers are part of the
    route.

    Parameters
    ----------
    bend_width, arm_width : float
        Waveguide width, in microns, through the bends and along the arms.
    arm_length : float
        Straight run of each arm at ``arm_width`` between the tapers, in microns, centered
        on ``x = 0``; an arm spans ``arm_length`` plus twice ``taper_length``.
    taper_length : float
        Length of each width taper joining an arm to a bend, in microns.
    radius : float
        Euler bend radius, in microns.
    p : float
        Clothoid fraction of the Euler bend.
    device_spec : ComponentFactory, optional
        Factory for a device to splice into both arms, chained ``num_devices`` deep through
        :func:`cascade` and mirrored on the upper arm to keep the ring symmetric about its
        own centerline; the routes then run from the bend ends to the device ports. None
        draws bare arms.
    num_devices : int
        Copies of ``device_spec`` chained into each arm.
    layer : LayerSpec
        Waveguide layer.

    Returns
    -------
    gf.Component
        Ring with the drawn round-trip length on ``info["length"]`` and the module's
        placement-helper ports (``l``/``r``/``u``/``d``/``center_up``/``center_down``).
    """
    c = gf.Component()

    bend = gf.components.bend_euler_all_angle(
        radius=radius, angle=180, p=p, width=bend_width, layer=layer
    )
    bend1 = c.add_ref_off_grid(bend)
    bend2 = c.add_ref_off_grid(bend)

    dy = (bend1.ysize - bend_width) / 2

    bend1.rotate(180).move((-arm_length / 2 - taper_length, dy))
    bend2.move((arm_length / 2 + taper_length, -dy))

    c.flatten()

    loop_length = 2 * float(bend.info.length)
    pairs = [(bend1.ports["o1"], bend2.ports["o2"]), (bend2.ports["o1"], bend1.ports["o2"])]

    if device_spec is not None and num_devices > 0:
        device = cascade(device_spec=device_spec, num_devices=num_devices)

        if "o1" not in device.ports or "o2" not in device.ports:
            raise ValueError("racetrack_ring: the device_spec cascade must expose 'o1' and 'o2'")

        p1 = np.array(device.ports["o1"].center, dtype=float)
        p2 = np.array(device.ports["o2"].center, dtype=float)
        port_distance = p1 - p2

        if port_distance[1] != 0:
            raise ValueError(
                "racetrack_ring: device ports 'o1' and 'o2' must be horizontally aligned"
            )

        arm_span = abs(pairs[0][0].center[0] - pairs[0][1].center[0])
        if np.abs(port_distance[0]) > arm_span:
            raise ValueError("racetrack_ring: device ports 'o1' and 'o2' must fit within the arm")

        # The device carries its own drawn length; fall back to its port spacing.
        device_length = float(device.info.get("length", abs(port_distance[0])))

        # Both arms get one, the upper copy mirrored so the ring stays symmetric.
        for pair, flip in zip(pairs, (True, False)):
            device_ref = c.add_ref(device)
            if flip:
                device_ref.mirror_y()

            # Center the device (or the chain of them) on the arm it interrupts.
            port_center = (
                np.array(device_ref.ports["o1"].center, dtype=float)
                + np.array(device_ref.ports["o2"].center, dtype=float)
            ) / 2
            device_ref.move((-port_center[0], pair[0].center[1] - port_center[1]))

            # Hand each arm end the device port on its own side, else the two routes cross.
            ends = sorted(
                [device_ref.ports["o1"], device_ref.ports["o2"]],
                key=lambda q, end=pair[0]: np.linalg.norm(
                    np.array(q.center) - np.array(end.center)
                ),
            )

            loop_length += device_length
            loop_length += connect_intersection(
                c, pair[0], ends[0], taper_length=taper_length, routing_width=arm_width
            )
            loop_length += connect_intersection(
                c, ends[1], pair[1], taper_length=taper_length, routing_width=arm_width
            )
    else:
        for pair in pairs:
            loop_length += connect_intersection(
                c, pair[0], pair[1], taper_length=taper_length, routing_width=arm_width
            )

    logger.debug("racetrack_ring loop_length={:.4f}", loop_length)

    bb = c.bbox()  # Force bounding box calculation for correct port placement
    xmin, ymin, xmax, ymax = bb.p1.x, bb.p1.y, bb.p2.x, bb.p2.y

    # l/r span the drawn extent, u/d ride the arm centerlines.
    arm_y = float(bend1.ports["o1"].center[1])
    placement = {"layer": layer, "port_type": "placement"}
    c.add_port(
        name="l", center=[xmin, (ymax + ymin) / 2], width=bend_width, orientation=90, **placement
    )
    c.add_port(name="r", center=[xmax, 0], width=bend_width, orientation=0, **placement)
    c.add_port(name="u", center=[0, arm_y], width=arm_width, orientation=90, **placement)
    c.add_port(name="d", center=[0, -arm_y], width=arm_width, orientation=270, **placement)
    c.add_port(name="center_up", center=[0.0, 0.0], width=bend_width, orientation=90, **placement)
    c.add_port(
        name="center_down", center=[0.0, 0.0], width=bend_width, orientation=270, **placement
    )

    c.info["length"] = float(loop_length)

    return c


@gf.cell
def racetrack(
    bend_width: float = 0.96,
    arm_width: float | None = 1.6,
    bus_width: float | None = 0.8,
    gap: float = 1.04,
    radius: float = 150,
    length: float | None = None,
    taper_length: float = 100,
    coupler_length: float = 35,
    straight_coupling: float | None = None,
    s_bend_offset: float = 50,
    deep_etch: bool = False,
    also_via: bool = True,
    device_spec: ComponentFactory | None = None,
    num_devices: int = 1,
    layer: LayerSpec = Layers.wg,
):
    """Euler-curve racetrack ring resonator side-coupled to a bus.

    Adapted from Chunho. The ring is a :func:`racetrack_ring` sized so its round-trip
    length matches ``length``. The bus wraps the left bend as a :func:`coupler_pulley`,
    or, with ``straight_coupling``, runs parallel to the lower arm, tapers to ``bus_width``
    beside the ring's own tapers and s-bends ``s_bend_offset`` away from it on two Euler
    bends of ``radius``.

    Parameters
    ----------
    bend_width : float
        Waveguide width, in microns, through the two Euler bends and, when
        ``arm_width`` or ``bus_width`` is None, the fallback width for those sections too.
    arm_width : float, optional
        Waveguide width of the ring's straight arms, in microns, and of the bus where it
        runs along the arm with ``straight_coupling``. None uses ``bend_width``.
    bus_width : float, optional
        Waveguide width of the bus, in microns. None uses ``bend_width``.
    gap : float
        Bus-to-ring edge gap, in microns. For the pulley it is set at the tangency point
        mid-coupler and opens up either side, the ring bend being Euler and the bus
        circular. With ``straight_coupling`` a negative gap puts the bus inside the ring.
    radius : float
        Bend radius, in microns: the ring's Euler bends and the bus bends.
    length : float, optional
        Target round-trip length of the ring, in microns. None uses the
        module-level ``rf_matched_length`` (RF-FSR-matched length).
    taper_length : float
        Length of each taper joining the ring's arms and bends, in microns; with
        ``straight_coupling``, also of the bus taper from ``arm_width`` to ``bus_width``
        at each end of the coupling run.
    coupler_length : float
        Length of the coupling section, in microns. For the pulley it sets the angle,
        ``coupler_length`` over ``radius`` in radians, of each of the four arcs, so the
        drawn bus is four times ``coupler_length``; the bus is not concentric with the ring,
        so the coupling grows only weakly with it. With ``straight_coupling`` it is the
        length of the straight run parallel to the arm.
    straight_coupling : float, optional
        Couples along the lower arm instead of through the pulley, placing the straight run
        within the arm's ``arm_width`` section: 1 (or True) at its -x end, 0 centered, -1 at
        its +x end, and values between interpolated, so 0.5 centers it a quarter of the way
        in from the -x end, less a quarter of ``coupler_length``. At 1 and -1 the bus tapers
        span the ring's. None uses the pulley.
    s_bend_offset : float
        Lateral distance, in microns, each straight-coupler s-bend carries the bus away from
        the arm.
    deep_etch : bool or float
        Adds air-cladding double-etch (and via) windows around the ring. A float
        scales the window width as a fraction of the ring, anchored on its right.
    also_via : bool
        Includes the via window alongside the double-etch one.
    device_spec : ComponentFactory, optional
        Factory for an interrupter device inserted into both ring arms (see
        :func:`racetrack_ring`). None omits it.
    num_devices : int
        Number of ``device_spec`` copies chained into each arm.
    layer : LayerSpec
        Layer for the ring and bus waveguides.

    Returns
    -------
    gf.Component
        Racetrack resonator with bus ports ``o1``/``o2`` and ring placement helpers
        ``u``/``d``. With the pulley, ``o1`` and ``o2`` are the upper and lower ends of
        the bus on the -x side; with ``straight_coupling``, its -x and +x ends. The ring's
        drawn round-trip length is on ``info["length"]``; ``o1``/``o2`` report pathlength 0.

    Raises
    ------
    ValueError
        If ``length`` leaves no room for the arms, the straight coupler is longer than the
        arm, ``straight_coupling`` is outside [-1, 1], or two 90 deg bends of ``radius``
        cannot reach ``s_bend_offset``.
    """
    if arm_width is None:
        arm_width = bend_width
    if bus_width is None:
        bus_width = bend_width
    if length is None:
        length = rf_matched_length

    c = gf.Component()

    # Each arm carries half of what the two bends and four tapers leave of the loop.
    bend_length = float(
        gf.components.bend_euler_all_angle(angle=180, radius=radius, p=euler_p).info["length"]
    )
    arm_length = length / 2 - bend_length - 2 * taper_length

    if arm_length < 0:
        raise ValueError(
            f"racetrack: arm_length={arm_length:.4f} < 0, length={length:.4f}, "
            f"taper_length={taper_length:.4f}, radius={radius:.4f}"
        )

    logger.debug("racetrack arm_length={:.4f} target={:.4f}", arm_length, length)

    ring = racetrack_ring(
        bend_width=bend_width,
        arm_width=arm_width,
        arm_length=arm_length,
        taper_length=taper_length,
        radius=radius,
        layer=layer,
        device_spec=device_spec,
        num_devices=num_devices,
    )
    ring_ref = c.add_ref(ring)

    if straight_coupling is None:
        coupler = coupler_pulley(
            width=bus_width,
            radius=radius,
            angle=np.rad2deg(coupler_length / radius),
            gap=0,
            layer=layer,
        )
        bus = c.add_ref(coupler)
        bus.connect(
            "base",
            ring_ref.ports["l"],
            allow_width_mismatch=True,
            allow_layer_mismatch=True,
            allow_type_mismatch=True,
        )
        bus.movex(-gap - bus_width / 2)
        ends = [bus.ports["l"], bus.ports["r"]]
    else:
        # Lateral reach of one Euler bend of radius R turning by theta, as racetrack_ring draws it.
        def reach(angle):
            return gf.path.euler(radius=radius, angle=angle, p=euler_p, use_eff=True).points[-1][1]

        if (
            coupler_length > arm_length
            or abs(straight_coupling) > 1
            or 2 * reach(90) < s_bend_offset
        ):
            raise ValueError(
                f"racetrack: straight_coupling={straight_coupling} needs |straight_coupling| <= 1, "
                f"coupler_length={coupler_length:.4f} <= arm_length={arm_length:.4f} "
                f"and s_bend_offset={s_bend_offset} <= {2 * reach(90):.4f} at radius={radius}"
            )
        # +1 below the lower arm, -1 above it, inside the ring.
        side = -1 if gap < 0 else 1
        x = -float(straight_coupling) * (arm_length - coupler_length) / 2
        y = float(ring_ref.ports["d"].center[1]) - side * (abs(gap) + arm_width)
        start = Port((x - coupler_length / 2, y), 0, width=arm_width, layer=layer)
        end = start.extend(coupler_length, add_to_component=c)
        # Two opposite bends of the same turn carry the bus twice one bend's reach.
        angle = brentq(lambda a: 2 * reach(a) - s_bend_offset, 1e-6, 90)
        ends = []
        for port, turn in ((start.flipped(), side), (end, -side)):
            port = port.extend(taper_length, new_width=bus_width, add_to_component=c)
            port = port.bend_by(turn * angle, radius=radius, add_to_component=c)
            ends.append(port.bend_by(-turn * angle, radius=radius, add_to_component=c))

    for name, end in zip(("o1", "o2"), ends):
        c.add_port(
            name=name,
            center=end.center,
            orientation=end.orientation,
            width=bus_width,
            layer=layer,
        )
    c.add_port(name="u", port=ring_ref.ports["u"])
    c.add_port(name="d", port=ring_ref.ports["d"])

    c.info["length"] = float(ring.info["length"])

    # Air-cladded version.
    if deep_etch:
        if deep_etch is True:
            deep_etch = 1
        cases = [(Layers.wg_doubleetch, 40)]
        if also_via:
            cases += [(Layers.via, 20)]
        for etch_layer, pad in cases:
            width = ring_ref.xsize * deep_etch
            shift = ring_ref.xsize * (1 - deep_etch) / 2
            c.add_ref(
                gf.components.rectangle(
                    size=(width + pad, ring_ref.ysize + pad), centered=True, layer=etch_layer
                )
            ).move((ring_ref.center[0] + shift, ring_ref.center[1]))

    return c


@gf.cell
def racetrack_split(length_split: float = 100, **kwargs):
    """Half of a :func:`racetrack`, cut at the middle of its arms on every layer.

    Each cut arm tapers from its arm width to a point beyond the cut. The half keeps the
    whole racetrack's frame, so a left and a right half built alike share an origin.

    Parameters
    ----------
    length_split : float
        Length of each tip taper, in microns. Positive keeps the left half, which carries
        the bus; negative keeps the right half, which carries none.
    **kwargs
        Forwarded to :func:`racetrack`.

    Returns
    -------
    gf.Component
        Half racetrack with ring placement helpers ``u``/``d`` at the cut, plus the bus
        ports ``o1``/``o2`` on a left half. ``info["length"]`` is the drawn length of the
        half, tips included.

    Raises
    ------
    ValueError
        If *length_split* is 0, or a device is spliced into the arms, where the cut falls.
    """
    if not length_split:
        raise ValueError("racetrack_split: length_split must be nonzero; use racetrack")
    if kwargs.get("device_spec") is not None and kwargs.get("num_devices", 1) > 0:
        raise ValueError("racetrack_split: the cut would fall through the device_spec")

    whole = racetrack(**kwargs)
    c = gf.Component()

    bb = whole.dbbox().enlarged(1)
    keep = (
        kdb.DBox(bb.left, bb.bottom, 0, bb.top)
        if length_split > 0
        else kdb.DBox(0, bb.bottom, bb.right, bb.top)
    )
    keep = kdb.Region(keep.to_itype(whole.kcl.dbu))
    for index in whole.kcl.layer_indexes():
        region = kdb.Region(whole.begin_shapes_rec(index)) & keep
        if not region.is_empty():
            c.shapes(index).insert(region)

    # A port cannot be zero wide, so each tip is a bare triangle off the cut arm.
    for name in ("u", "d"):
        port = whole.ports[name]
        y, w = float(port.center[1]), float(port.width)
        c.shapes(port.layer).insert(
            kdb.DPolygon(
                [kdb.DPoint(0, y + w / 2), kdb.DPoint(length_split, y), kdb.DPoint(0, y - w / 2)]
            )
        )

    for port in whole.ports:
        if port.name in ("u", "d") or length_split > 0:
            c.add_port(name=port.name, port=port)

    c.info["length"] = float(whole.info["length"]) / 2 + 2 * abs(length_split)

    return c
