"""
Coplanar-driven amplitude and phase modulators.

Every device here is one or more coplanar electrodes
(:func:`layout.components.rf.coplanar`) with optical arms woven through their
gaps, so the RF port naming carries over unchanged: ``rf1``/``rf2`` terminate
an electrode and ``wg1``..``wg4`` (with the ``ll``/``ul``/``lr``/``ur``
aliases) only mark where a waveguide attaches.  Composite pieces take
``coupler_spec``/``crossing_spec``/``coplanar_spec`` factories in the
package's ``*_spec`` convention, customised with :func:`functools.partial`.

Woven assemblies built on these live in :mod:`layout.components.weaving`; the
``__getattr__`` at the bottom forwards their legacy names.
"""
from functools import partial
import numpy as np

import gdsfactory as gf
from gdsfactory import logger

from layout.components.couplers import crossing, directional_coupler
from layout.components.rf import coplanar
from layout.core.routing import connect_intersection

# Port helpers (extend, bend_*, flipped, copy, translated, ...) are methods on
# every gf.Port — installed by importing layout.core; see layout.core.ports.


@gf.cell(check_instances="ignore")
def am_bent(
    coupler_spec=directional_coupler,
    coupler_spec2=directional_coupler,
    coplanar_spec=coplanar,
):
    """Folded amplitude modulator: two arm pairs sharing one coplanar electrode.

    Light runs east through the lower arm pair, folds back at the far end of
    the electrode and returns west through the upper pair, so both passes see
    the same drive.  A directional coupler closes each pair at the west face,
    where all four optical ports sit, numbered ``o1``..``o4`` up the west face:
    ``o3``/``o4`` on the upper (``coupler_spec``) coupler and ``o1``/``o2`` on the
    lower (``coupler_spec2``) one, alongside
    the electrode's ``rf1``/``rf2``.  Passing
    :func:`layout.components.weaving.recycler` as ``coupler_spec2`` swaps a
    recycling loop in for the lower coupler.
    """
    c = gf.Component()

    # RF electrode and its drive ports
    pm1 = c.add_ref(coplanar_spec())
    c.add_port("rf1", port=pm1.ports["rf1"])
    c.add_port("rf2", port=pm1.ports["rf2"])

    # Waveguide ports
    p1 = pm1.ports["wg1"]
    p2 = pm1.ports["wg2"]

    dy = np.abs(p1.center[1] - p2.center[1])
    offset = -250
    offsety = 400+dy

    p_inside1 = pm1.ports["wg4"].copy()
    p_outside1 = pm1.ports["wg3"].copy()

    p_inside2 = pm1.ports["wg3"].copy()
    p_inside2.center = (p_inside2.center[0], offsety-dy/2)
    p_outside2 = pm1.ports["wg4"].copy()
    p_outside2.center = (p_outside2.center[0], offsety+dy/2)

    p_inside1 = p_inside1.bend_north(add_to_component=c)
    connect_intersection(c, p_inside1, p_inside2)

    p_outside1 = p_outside1.extend(20, add_to_component=c).bend_north(add_to_component=c)
    connect_intersection(c, p_outside1, p_outside2)

    # Arms
    for y in [-dy/2, dy/2]:
        for y2 in [0, offsety]:
            p1 = pm1.ports["wg1"].flipped()
            p1.center = (p1.center[0], y2 + y)
            p2 = pm1.ports["wg3"].flipped()
            p2.center = (p2.center[0], y2 + y)
            connect_intersection(c, p1, p2, routing_width=2)

    # Directional Couplers
    dc_x = pm1.ports["wg1"].center[0] + offset

    dc1 = c.add_ref(coupler_spec())
    dc1.move((dc_x, offsety))

    dc2 = c.add_ref(coupler_spec2())
    dc2.rotate(180)
    dc2.move((dc_x, 0))

    p = pm1.ports["wg1"].copy()

    # Directional Coupler connections
    p.center = (p.center[0], offsety+dy/2)
    connect_intersection(c, dc1.ports["ur"], p)
    p.center = (p.center[0], offsety-dy/2)
    connect_intersection(c, dc1.ports["lr"], p)
    p.center = (p.center[0], +dy/2)
    connect_intersection(c, dc2.ports["ll"], p)
    p.center = (p.center[0], -dy/2)
    connect_intersection(c, dc2.ports["ul"], p)

    # Directional Coupler ports
    c.add_port("o4", port=dc1.ports["ul"])
    c.add_port("o3", port=dc1.ports["ll"])

    c.add_port("o2", port=dc2.ports["lr"])
    c.add_port("o1", port=dc2.ports["ur"])

    return c


@gf.cell(check_instances="ignore")
def pm_pm(**kwargs):
    """:func:`am_pm_pm` with no amplitude section: the two phase modulators alone."""
    return am_pm_pm(am_length=0, **kwargs)


def _draw_recycling_delay(component, dc1, dc2, recycling_length, width, layer):
    """Fold a delay arm of *recycling_length* between two couplers, returning its length."""
    delay_bend = partial(gf.components.bend_circular, radius=100)
    delay1 = dc1.ports["o3"].bend_north(add_to_component=component, bend=delay_bend)
    delay2 = dc2.ports["o2"].bend_north(add_to_component=component, bend=delay_bend)

    delay_center = (np.array(delay1.center) + np.array(delay2.center)) / 2
    near = gf.Port(
        "delay_bend",
        center=delay_center + np.array([-200, recycling_length/2 - 600]),
        width=width,
        orientation=90,
        layer=layer,
    )
    far = (near
        .bend_east(add_to_component=component)
        .bend_south(add_to_component=component))

    return_angle = 45
    near = near.flipped().bend_by(return_angle, add_to_component=component)
    far = far.bend_by(-return_angle, add_to_component=component)

    return float(
        delay1.pathlength - dc1.ports["o3"].pathlength
        + delay2.pathlength - dc2.ports["o2"].pathlength
        + near.pathlength + far.pathlength
        + connect_intersection(component, delay1, near)
        + connect_intersection(component, delay2, far))


@gf.cell(check_instances="ignore")
def am_pm_pm(
    coupler_spec=directional_coupler,
    crossing_spec=crossing,
    coplanar_spec=coplanar,
    am_length=500,
    am_unbalance=216-40,
    pad_pitch=1.35e3,
    recycling_length=2.8e3,
    reverse=False,
    time_trap=False,
):
    r"""Time-lens modulator: an amplitude section feeding two phase modulators.

    Two coplanar electrodes sit ``pad_pitch`` apart, each carrying an arm pair,
    and a crossing (``crossing_spec``) at their east end weaves the pairs
    together so light traverses both electrodes.  ``am_length`` prepends an
    amplitude section on the upper electrode, with ``am_unbalance`` of extra
    path woven into its upper arm; ``am_length=0`` degenerates to the plain
    two-modulator device (:func:`pm_pm`) and forces ``recycling_length=0``.  A
    non-zero ``recycling_length`` builds the delay loop that returns unused
    amplitude-section light, adding the loop's ``o0``/``o1`` free ports and its
    ``o3`` dump.

    ``IN``/``o1`` and ``o2`` are the through path and ``o4`` is a second input
    on the upper electrode.  ``reverse`` swaps the ``sides`` lists
    handed to the two electrodes, of which :func:`layout.components.rf.coplanar`
    reads only the signs; ``time_trap`` is unused.
    """
    if am_length == 0:
        recycling_length = 0

    c = gf.Component()

    # Electrode span the crossing and recycling couplers are placed against.
    length = 3e4

    if reverse:
        cpw1 = coplanar_spec(sides=[-1, 2])
        cpw2 = coplanar_spec(sides=[-2, 1])
    else:
        cpw1 = coplanar_spec(sides=[-2, 1])
        cpw2 = coplanar_spec(sides=[-1, 2])

    # Start the euler bend towards the crossing sooner for compactness
    X_inset = 0

    pm1 = c.add_ref(cpw1).move((0, pad_pitch/2))
    X =   c.add_ref(crossing_spec()).move((length/2 + 280 + X_inset - 20, 0))
    pm2 = c.add_ref(cpw2).move((0, -pad_pitch/2))

    arm_layer = pm1.ports["wg4"].layer

    # Shift arms back if desired
    c1wg3 = pm1.ports["wg3"].extend(X_inset)
    c2wg4 = pm2.ports["wg4"].extend(X_inset)

    # Bottom PM arms
    connect_intersection(c, pm2.ports["wg2"].flipped(), c2wg4.flipped(), routing_width=2)
    connect_intersection(c, pm2.ports["wg1"].flipped(), pm2.ports["wg3"].flipped(), routing_width=2)

    x_pl = [332.4395357865089,]

    x_pl.append(connect_intersection(c, pm1.ports["wg4"], X.ports["o1"].flipped()))
    connect_intersection(c, X.ports["o3"], c2wg4)
    x_pl.append(connect_intersection(c, X.ports["o2"], c1wg3))
    connect_intersection(c, X.ports["o4"], pm2.ports["wg3"])

    logger.debug("crossing pl={} sum={}", x_pl, np.sum(x_pl))

    # Input (might be connected to AM later)
    p1 = pm1.ports["wg2"]
    c.add_port("o4", port=p1)

    # Main output
    p2 = pm2.ports["wg1"]
    c.add_port("o2", port=p2)

    if am_length == 0:
        # Top PM arms
        p3 = pm1.ports["wg3"].copy()
        pa = pm1.ports["wg2"].flipped().copy(width=0.8)
        pb = pm1.ports["wg4"].flipped()
        pc = pm1.ports["wg1"].flipped()
        pd = p3.flipped()

        connect_intersection(c, pa, pb, routing_width=2)
        connect_intersection(c, pc, pd, routing_width=2)

        # Loopback
        p3 = pm2.ports["wg2"].bend_north(add_to_component=c)
        loopback = (p3.pathlength - pm2.ports["wg2"].pathlength
                    + connect_intersection(c, p3, pm1.ports["wg1"], routing_width=2))

        logger.debug("loopback={}", loopback)
    else:
        dc_positions_recycling = [0, 250, 550-20, 800+200]
        yj_position = [0, 300, 600]

        # AM arms
        am_ur = pm1.ports["wg1"].translated(am_length, 0)
        am_lr = pm1.ports["wg2"].translated(am_length, 0)

        connect_intersection(c, am_ur, pm1.ports["wg1"].flipped(), routing_width=2)
        connect_intersection(c, am_lr, pm1.ports["wg2"].flipped(), routing_width=2)

        # Top PM arms
        arm1_1 = pm1.ports["wg1"].translated(am_length+300, 0)
        arm0_1 = pm1.ports["wg2"].translated(
            am_length+(dc_positions_recycling[-1] if recycling_length else yj_position[-1]), 0
        )
        connect_intersection(c, arm0_1.flipped(), pm1.ports["wg4"].flipped(), routing_width=2)
        connect_intersection(c, arm1_1.flipped(), c1wg3.flipped(), routing_width=2)

        # Top PM, lower arm connections
        r1 = arm1_1.bend_south(add_to_component=c)
        r2 = pm2.ports["wg2"].bend_north(add_to_component=c).bend_east(add_to_component=c)
        connect_intersection(c, r1, r2, routing_width=2)

        # Unbalance length
        unbalance_offset = 20
        unbalance_length = am_unbalance - 2*unbalance_offset
        p3 = (pm1.ports["wg1"]
            .extend(unbalance_offset, add_to_component=c)
            .bend_north(add_to_component=c)
            .extend(unbalance_length, add_to_component=c)
            .bend_east(add_to_component=c)
            .extend(unbalance_offset, add_to_component=c))

        # AM connections
        if recycling_length != 0:
            coupler_spec_angled = partial(coupler_spec, bend_angle=12)
            dc = coupler_spec_angled()

            p1 = p1.bend_north(add_to_component=c).bend_east(add_to_component=c)
            dc0 = c.add_ref(dc).move((np.array(p3.center) + np.array(p1.center)) / 2 + np.array([250, 0]))

            dc1 = c.add_ref(dc).move((-length/2 + am_length + dc_positions_recycling[1], .5*pad_pitch))
            dc2 = c.add_ref(dc).move((-length/2 + am_length + dc_positions_recycling[2], .5*pad_pitch))

            connect_bend = partial(gf.components.bend_euler, radius=300)

            # AM connections 1
            connect_intersection(c, p3, dc0.ports["o2"], bend=connect_bend)
            connect_intersection(c, p1, dc0.ports["o1"], bend=connect_bend)

            c.add_port("o1", port=dc0.ports["o4"])
            c.add_port("o0", port=dc0.ports["o3"])

            # AM connections 2
            connect_intersection(c, am_lr.flipped(), dc1.ports["o2"], bend=connect_bend)
            connect_intersection(c, am_ur.flipped(), dc1.ports["o1"], bend=connect_bend)

            # Delay line
            _draw_recycling_delay(c, dc1, dc2, recycling_length, am_lr.width, arm_layer)

            # Delay line short
            connect_bend = partial(gf.components.bend_euler, radius=400)
            connect_intersection(c, dc1.ports["o4"], dc2.ports["o1"], bend=connect_bend)

            # After delay line
            port_after = dc2.ports["o1"].copy()
            port_after.center = (
                port_after.center[0] + dc_positions_recycling[2] - dc_positions_recycling[1],
                port_after.center[1],
            )

            connect_intersection(c, dc2.ports["o4"], port_after, bend=connect_bend)

            connect_intersection(c, arm0_1, port_after.flipped(), bend=connect_bend)

            port_dump = arm0_1.copy(width=dc2.ports["o4"].width)
            port_dump.center = (port_dump.center[0] + 1000, port_dump.center[1] + 130)
            connect_bend2 = partial(gf.components.bend_euler, radius=4000)

            connect_intersection(c, port_dump, dc2.ports["o3"], bend=connect_bend2)

            bypass = gf.Port(
                "bypass",
                center=(X.ports["o4"].center[0] + 20, pm2.ports["wg3"].center[1] + 300),
                width=port_dump.width,
                orientation=90,
                layer=arm_layer
            )

            dump_out = gf.Port(
                "o3",
                center=(X.ports["o4"].center[0] + 20 - 300, pm2.ports["wg3"].center[1] -150),
                width=port_dump.width,
                orientation=0,
                layer=arm_layer
            )

            connect_intersection(c, bypass, port_dump.flipped())
            connect_intersection(c, bypass.flipped(), dump_out)
            dump_out = dump_out.flipped()
            c.add_port("o3", port=dump_out)
            c.add_port("IN", port=pm1.ports["wg1"])
        else:
            c.add_port("o1", port=pm1.ports["wg1"])
            c.add_port("IN", port=pm1.ports["wg1"])

    return c


# Legacy access: these moved to layout.components.weaving.  Resolved lazily
# (PEP 562) because weaving imports am_bent/am_pm_pm from this module at
# import time; remove once the tapeout scripts migrate their imports.
_MOVED_TO_WEAVING = (
    "q_switch", "recycler", "am_bent_qswitch_test", "pm_pm_trap",
    "q_switch_length_full",
)


def __getattr__(name):
    if name in _MOVED_TO_WEAVING:
        from layout.components import weaving
        return getattr(weaving, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

