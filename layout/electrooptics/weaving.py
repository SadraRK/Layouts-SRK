"""
Woven modulator assemblies: Q-switches and composite test and trap structures.

Each is built from the coplanar modulators in :mod:`layout.electrooptics.modulators`.
A woven assembly threads one optical path repeatedly through the same
electrodes, so its two arms are followed by hand rather than routed, each
drawn segment's length collected into a list as it is placed.
:func:`q_switch` reports its round-trip total on ``component.info["length"]``,
the same channel :func:`layout.resonators.racetracks.racetrack` and the routers
report through; :func:`pm_pm_trap` only logs its own.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

from layout.core.layers import Layers
from layout.core.ports import _component_length
from layout.core.routing import connect_intersection
from layout.devices.couplers import directional_coupler
from layout.electrooptics.modulators import am_bent, am_pm_pm, recycler
from layout.electrooptics.rf import coplanar, coplanar_pads, get_electrode_length, rf_default

# Importing layout.core installs the port helpers (extend, bend_*, ...) on every gf.Port.


@gf.cell(check_instances="ignore")
def q_switch(
    coupler_spec=directional_coupler,
    coplanar_spec=coplanar,
    length=1e3,
    delay_angle=27,
):
    """Q-switch: a loop closed by two couplers, driven by one coplanar electrode.

    Light entering ``o1`` circulates through both arms of the coplanar phase modulator
    and leaves at ``o2``.  The two arms are traced by hand so the loop's round-trip
    length -- the path both arms share plus the mean of the two arms -- can be reported.

    Parameters
    ----------
    coupler_spec : callable
        Coupler factory for both couplers, called with ``layer``.
    coplanar_spec : callable
        Electrode factory, called with ``length`` and pads on its west end only.
    length : float
        Electrode length, in microns.
    delay_angle : float
        Turn, in degrees, of the inside return bends, which trims the arm imbalance.

    Returns
    -------
    gf.Component
        Optical ports ``o1``/``o2``; the round-trip length in ``info["length"]``.
    """
    layer = Layers.wg

    c = gf.Component()

    coplanar_spec = partial(coplanar_spec, sides=[-1], length=length)

    pm1 = c.add_ref(coplanar_spec())

    dy = np.abs(pm1.ports["wg1"].center[1] - pm1.ports["wg2"].center[1])

    dcx = length / 2 + 160
    dcy = 0
    dcy_full = 300 + dy + dcy - 20
    dc1 = c.add_ref(coupler_spec(layer=layer)).move((dcx, dcy_full))
    dc2 = c.add_ref(coupler_spec(layer=layer)).move((dcx, dcy))

    pl_inside = []
    pl_outside = []
    # Common path traverses one arm of each directional coupler.
    pl_common = [dc1.ports["ur"].pathlength + dc2.ports["ur"].pathlength]

    # Output side
    connect_bend = partial(gf.components.bend_euler, radius=(dcy_full) / 2, p=0.1)
    pl_common.append(connect_intersection(c, dc1.ports["lr"], dc2.ports["ur"], bend=connect_bend))

    # add_ports, not add_port: the latter also stamps a cross_section key into .info.
    c.add_ports(
        [
            dc1.ports["ur"].copy(name="o1", layer=Layers.wg),
            dc2.ports["lr"].copy(name="o2", layer=Layers.wg),
        ]
    )

    # Modulator DC side
    dc2_inside = dc2.ports["ul"].bend_by(-10, add_to_component=c)
    dc2_outside = dc2.ports["ll"].bend_by(10, add_to_component=c)
    pl_inside.append(dc2_inside.pathlength - dc2.ports["ul"].pathlength)
    pl_outside.append(dc2_outside.pathlength - dc2.ports["ll"].pathlength)

    # The electrode's corner ports are markers; the guides drawn at them end in optical ports.
    guide = dict(layer=layer, port_type="optical")
    mod_inside = pm1.ports["ur"].copy(width=dc2_inside.width, **guide)
    mod_outside = pm1.ports["lr"].copy(width=dc2_outside.width, **guide)

    pl_inside.append(connect_intersection(c, mod_inside, dc2_inside))
    pl_outside.append(connect_intersection(c, mod_outside, dc2_outside))

    # Modulator loopback side
    loop_inside = pm1.ports["ul"].copy(width=dc2_outside.width, **guide)
    loop_outside = pm1.ports["ll"].copy(width=dc2_outside.width, **guide)

    pl_outside.append(
        connect_intersection(c, loop_outside.flipped(), mod_outside.flipped(), routing_width=2)
    )
    pl_inside.append(
        connect_intersection(c, loop_inside.flipped(), mod_inside.flipped(), routing_width=2)
    )

    ang = delay_angle

    return_inside = (
        dc1.ports["ll"]
        .bend_by(15 + ang, add_to_component=c)
        .bend_by(-45 - 2 * ang, add_to_component=c)
    )
    pl_inside.append(return_inside.pathlength - dc1.ports["ll"].pathlength)

    return_outside = dc1.ports["ul"].bend_west(add_to_component=c)
    pl_outside.append(return_outside.pathlength - dc1.ports["ul"].pathlength)

    mid_outside = return_outside.flipped()
    mid_outside.center = (loop_outside.center[0], return_outside.center[1])

    mid_inside = return_inside.copy()
    mid_inside.orientation = 0.0
    mid_inside.center = (loop_inside.center[0], return_outside.center[1] - 10)

    pl_outside.append(connect_intersection(c, return_outside, mid_outside, routing_width=2))
    pl_inside.append(connect_intersection(c, return_inside, mid_inside, routing_width=2))

    bend_outside = gf.components.bend_euler180(
        p=0.1,
        radius=(mid_outside.center[1] - loop_outside.center[1]) / 2,
        layer=layer,
        width=dc2_outside.width,
    )
    c.add_ref(bend_outside).connect("o2", loop_outside)
    bend_inside = gf.components.bend_euler180(
        p=0.1,
        radius=(mid_inside.center[1] - loop_inside.center[1]) / 2,
        layer=layer,
        width=dc2_outside.width,
    )
    c.add_ref(bend_inside).connect("o2", loop_inside)

    pl_inside.append(
        _component_length(bend_inside, np.pi * (mid_inside.center[1] - loop_inside.center[1]) / 2)
    )
    pl_outside.append(
        _component_length(
            bend_outside, np.pi * (mid_outside.center[1] - loop_outside.center[1]) / 2
        )
    )

    # Round-trip length of the switch loop, on info["length"] like the rings.
    c.info["length"] = float(np.sum(pl_common) + (np.sum(pl_inside) + np.sum(pl_outside)) / 2)

    logger.debug("q_switch {}", c.name)
    logger.debug("  pl_common={} sum={}", pl_common, np.sum(pl_common))
    logger.debug("  pl_inside={} sum={}", pl_inside, np.sum(pl_inside))
    logger.debug("  pl_outside={} sum={}", pl_outside, np.sum(pl_outside))
    logger.debug("  dl={}", np.sum(pl_outside) - np.sum(pl_inside))
    logger.debug("  l={}", np.sum(pl_common) + (np.sum(pl_inside) + np.sum(pl_outside)) / 2)

    return c


# Coplanar electrode lengths, trimming each section's round-trip length to its design target.
q_switch_length_full = 1326.38
am_bent_length = 2.25e3


@gf.cell(check_instances="ignore")
def am_bent_qswitch_test(
    am_bent_spec=partial(am_bent, coupler_spec2=recycler),
    q_switch_spec=partial(q_switch, length=q_switch_length_full),
    coplanar_spec=coplanar,
    pad_pitch=1.35e3,
):
    """Test structure: a folded AM whose lower output feeds a Q-switch.

    The AM, mirrored so its ports face east, routes its ``o1`` port down and west into
    the Q-switch's ``o1``.

    Parameters
    ----------
    am_bent_spec : callable
        Folded AM factory, called with ``coplanar_spec``; defaults to
        :func:`layout.electrooptics.modulators.am_bent` on a recycling loop.
    q_switch_spec : callable
        Q-switch factory, called with no arguments.
    coplanar_spec : callable
        Electrode factory for the AM, called with its length and pads on both ends.
    pad_pitch : float
        Distance, in microns, by which the Q-switch sits below the AM.

    Returns
    -------
    gf.Component
        All three face east, numbered top to bottom: ``o1`` is the input, on the AM's upper
        coupler; ``o2`` sits on its lower one -- the recycling loop by default -- and ``o3``
        is the switched output.
    """
    c = gf.Component()

    am_bent_spec = partial(
        am_bent_spec, coplanar_spec=partial(coplanar_spec, length=am_bent_length, sides=[1, -1])
    )
    am = c.add_ref(am_bent_spec()).mirror_x(x=0).move((am_bent_length / 2, 0))

    qswitch = c.add_ref(q_switch_spec()).move((q_switch_length_full / 2, -pad_pitch))

    pc = (
        am.ports["o1"]
        .bend_south(add_to_component=c)
        .extend(800, add_to_component=c)
        .bend_west(add_to_component=c)
    )

    pc2 = qswitch.ports["o1"].bend_towards(-45, add_to_component=c)

    connect_intersection(c, pc, pc2)

    pc3 = (
        qswitch.ports["o2"].bend_towards(45, add_to_component=c).bend_towards(0, add_to_component=c)
    )

    c.add_port("o1", port=am.ports["o4"])
    c.add_port("o2", port=am.ports["o2"])
    c.add_port("o3", port=pc3)

    return c


@gf.cell(check_instances="ignore")
def pm_pm_trap(coupler_spec=directional_coupler, **kwargs):
    """Trap drive assembly: a phase-modulator pair and an amplitude arm interfered.

    A :func:`layout.electrooptics.modulators.pm_pm` sits at the origin and a coplanar
    amplitude section one and a half ``pad_pitch`` above it; two couplers close them
    into one interferometer.  Each arm of the upper coupler carries a nichrome heater
    drawn on its own offset cross-section over the waveguide, wired out to the
    ``metal1`` pads on the west edge.

    Parameters
    ----------
    coupler_spec : callable
        Factory for both couplers, called with no arguments.
    **kwargs
        ``am_length`` (default 12000), the amplitude section's length in microns, is
        consumed here; ``pad_pitch`` and ``coplanar_spec`` are read here too, and all
        but ``am_length`` go to :func:`layout.electrooptics.modulators.am_pm_pm`.

    Returns
    -------
    gf.Component
        Entered at ``o2`` and left at ``o1``, with the ``placement`` port ``bypass`` marking
        the loop.
    """
    c = gf.Component()

    am_length = kwargs.pop("am_length", 1.2e4)
    pad_pitch = kwargs.get("pad_pitch", 1.35e3)
    coplanar_spec = kwargs.get("coplanar_spec", coplanar)

    PM = am_pm_pm(am_length=0, **kwargs)

    c.add_ref(PM)

    pm_length = get_electrode_length(PM)
    am1 = c.add_ref(coplanar_spec(length=am_length, sides=[-1])).move(
        (-(pm_length - am_length) / 2, 1.5 * pad_pitch)
    )

    rf_radius = 500
    rf_bend = partial(gf.components.bend_circular, radius=rf_radius)

    # Bind rf_default for the chain, else a port's single-section cross-section drops the grounds.
    rf = am1.ports["rf1"]
    p = rf.bind(c, bend=rf_bend, cross_section=rf_default).extend(15e3).bend_by(45)
    p = p.extend(
        np.sqrt(2) * (pad_pitch * 2 - p.center[1] - (1 - np.sqrt(2) / 2) * rf_radius)
    ).bend_by(-45)
    p = p.extend(pm_length / 2 - p.center[0])
    c.add_ref(coplanar_pads()).connect("rf1", p)

    dy = np.abs(am1.ports["wg1"].center[1] - am1.ports["wg2"].center[1])

    pl = []

    # Arms
    for y in [-dy / 2, dy / 2]:
        p1 = am1.ports["wg1"].flipped()
        p1.center = (p1.center[0], 1.5 * pad_pitch + y)
        p2 = am1.ports["wg3"].flipped()
        p2.center = (p2.center[0], 1.5 * pad_pitch + y)
        length = connect_intersection(c, p1, p2, routing_width=2)
        if y < 0:
            pl.append(length)

    # DC 1 (lower) and connections
    dc1 = c.add_ref(coupler_spec())
    # o3 at the coupler's own width, so a coupler_spec of another width still connects.
    p = PM.ports["o3"].copy(width=dc1.ports["ul"].width)
    dc1.connect(dc1.ports["ul"], p)

    c.add_port("o2", port=dc1.ports["ll"])

    p_short = dc1.ports["lr"].bend_north(add_to_component=c)
    pl.append(p_short.pathlength - dc1.ports["lr"].pathlength)
    pl.append(connect_intersection(c, p_short, am1.ports["ll"], routing_width=2))

    p_long = dc1.ports["ur"].extend(10, add_to_component=c).bend_north(add_to_component=c)
    connect_intersection(c, p_long, am1.ports["ul"], routing_width=2)

    # DC 2 (upper) and connections
    p.center = (p.center[0], am1.ports["ul"].center[1] + 400)

    dc2 = c.add_ref(coupler_spec())
    dc2.connect(dc2.ports["ul"], p)

    # Heated arms: each drawn twice over one centerline, on nicr and as bare waveguide.
    p_heater_bends0 = [dc2.ports["ul"], dc2.ports["ll"]]
    p_heater_bends = list(p_heater_bends0)
    heater_bend = partial(gf.components.bend_euler, radius=3000)

    for i in [0, 1]:
        j = 2 * i - 1

        heater_cs = gf.cross_section.cross_section(
            width=7,
            offset=j * (3 + 7 / 2.0 + 2),
            layer=Layers.heater,
        )

        for cs in [heater_cs, None]:
            p_heater_bends[i] = p_heater_bends0[i].copy()

            for a in [1, -2, 1]:
                p_heater_bends[i] = p_heater_bends[i].bend_by(
                    a * j * 10,
                    add_to_component=c,
                    bend=heater_bend,
                    cross_section=cs,
                )

    # Optical-arm bookkeeping: side 0's waveguide pass carries its bends as a pathlength delta.
    pl.append(p_heater_bends[0].pathlength - p_heater_bends0[0].pathlength)

    p_short = am1.ports["ur"].extend(20, add_to_component=c).bend_north(add_to_component=c)
    connect_intersection(c, p_short, p_heater_bends[0], routing_width=2)

    p_long = am1.ports["lr"].extend(30, add_to_component=c).bend_north(add_to_component=c)
    pl.append(p_long.pathlength - am1.ports["lr"].pathlength)
    pl.append(connect_intersection(c, p_long, p_heater_bends[1], routing_width=2))

    # Heater connections
    heater_base = 100
    pad1 = gf.components.pad(size=(400, 150), layer=Layers.metal1)
    pad2 = gf.components.pad(size=(heater_base, heater_base), layer=Layers.heater)
    pad3 = gf.components.pad(size=(70, 6), layer=Layers.heater)
    for i in [0, 1, 2]:
        c.add_ref(pad1).move((-pm_length / 2 - 60, 2 * pad_pitch + 200 * i))

    for i in [0, 1]:
        j = 2 * i - 1

        center = np.array(p_heater_bends0[i].center, dtype=float)
        center[1] += j * 15
        c.add_ref(pad3).rotate(-j * 11).move(center)

        center = np.array(p_heater_bends[i].center, dtype=float)
        center[1] += j * 15
        c.add_ref(pad3).rotate(j * 11).move(center)

        center = np.array(p_heater_bends0[i].center, dtype=float)
        center[0] -= heater_base / 2
        center[1] += j * (heater_base - 7 + 17) / 2
        c.add_ref(pad2).move(center)

        heater_width = 60
        if i == 1:
            path = gf.path.Path(
                [
                    (center[0] + heater_width / 2, center[1]),
                    (center[0] - 400 + 70, center[1]),
                    (center[0] - 400 + 70, center[1] + 570),
                    (center[0] + heater_width / 2, center[1] + 570),
                ]
            )
        else:
            path = gf.path.Path(
                [
                    (center[0], center[1] + heater_width / 2),
                    (center[0], center[1] - 200),
                ]
            )
        c.add_ref(path.extrude(width=heater_width, layer=Layers.metal1))

        center = np.array(p_heater_bends[i].center, dtype=float)
        center[0] += heater_base / 2
        center[1] += j * (heater_base - 7 + 17) / 2
        c.add_ref(pad2).move(center)

        target = (-pm_length / 2, 2 * pad_pitch + 100 - j * 55)

        heater_width = 60
        if i == 1:
            mid = (center[0], target[1])
            path = gf.path.Path([(center[0], center[1] - heater_width / 2), mid, target])
        else:
            centerb = center + (2 * heater_width, 0)
            mid = (centerb[0], target[1])
            path = gf.path.Path([(center[0] - heater_width / 2, center[1]), centerb, mid, target])
        c.add_ref(path.extrude(width=heater_width, layer=Layers.metal1))

    # DC 2 output side
    p_inside = dc2.ports["ur"].extend(40, add_to_component=c).bend_south(add_to_component=c)
    pl.append(p_inside.pathlength - dc2.ports["ur"].pathlength)
    pl.append(connect_intersection(c, p_inside, PM.ports["o1"], routing_width=2))

    p_outside = dc2.ports["lr"]

    c.add_port("o1", port=p_outside)
    # A dry-run chain draws nothing, so reset the pathlength it accumulated.
    c.add_port(
        "bypass", port=p_outside.extend(50).bend_south().copy(pathlength=0, port_type="placement")
    )

    logger.debug("pm_pm_trap pl={} sum={}", pl, np.sum(pl))

    return c
