import logging
from functools import partial
import numpy as np

import gdsfactory as gf

logger = logging.getLogger(__name__)

from layout.components.couplers import crossing, directional_coupler
from layout.components.rf import coplanar
from layout.core.routing import connect_intersection

# @gf.cell(check_instances="ignore")
# def am(
#     coupler_spec=directional_coupler,
#     coupler_spec2=directional_coupler,
#     coplanar_spec=coplanar,
# ):
#     c = gf.Component()
#     pm1 = c.add_ref(coplanar_spec())

#     p1 = pm1.ports["wg1"]

#     c.add_ports(pm1.ports)

#     return c


@gf.cell(check_instances="ignore")
def am_bent(
    coupler_spec=directional_coupler,
    coupler_spec2=directional_coupler,
    coplanar_spec=coplanar,
):
    c = gf.Component()

    # RF & RF ports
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
    dc1 = c.add_ref(coupler_spec())
    dc1.move((p1.center[0] + offset, offsety))

    dc2 = c.add_ref(coupler_spec2())
    dc2.rotate(180)
    dc2.move((p1.center[0] + offset, 0))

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
    c.add_port("ul", port=dc1.ports["ul"])
    c.add_port("ll", port=dc1.ports["ll"])

    c.add_port("ur", port=dc2.ports["lr"])
    c.add_port("lr", port=dc2.ports["ur"])

    return c


@gf.cell(check_instances="ignore")
def pm_pm(**kwargs):
    return am_pm_pm(am_length=0, **kwargs)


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
    if am_length == 0:
        recycling_length = 0

    c = gf.Component()

    length = 3e4 # coplanar.__defaults__[0]

    if reverse:
        cpw1 = coplanar_spec(sides=[-1, 2])     # -2 and 2 defines where to put amplifiers on layer 1000
        cpw2 = coplanar_spec(sides=[-2, 1])
    else:
        cpw1 = coplanar_spec(sides=[-2, 1])     # -2 and 2 defines where to put amplifiers on layer 1000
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

    logger.debug("crossing pl=%s sum=%s", x_pl, np.sum(x_pl))

    # Input (might be connected to AM later)
    p1 = pm1.ports["wg2"]
    # if time_trap:
    #     p1.width = .8
    #     pm1.ports["wg2"] = extend(p1, distance=-100, new_width=2, add_to_component=c)
        # pm1.ports["wg2"] = p1
    # if time_trap:
    #     p1 = extend(p1, distance=200, new_width=.8, add_to_component=c)
    # p1 = bend_north(p1, add_to_component=c)
    # p1 = bend_east(p1, add_to_component=c)
    c.add_port("OUT2", port=p1) #.rotate(180))

    # Main output
    p2 = pm2.ports["wg1"]
    # p2 = bend_south(p2, add_to_component=c)
    # p2 = bend_east(p2, add_to_component=c)
    c.add_port("o2", port=p2) #.rotate(180))
    c.add_port("OUT", port=p2) #.rotate(180))

    if am_length == 0:
        # Top PM arms
        p3 = pm1.ports["wg3"].copy()
        # if time_trap:
        #     p3.width = .8
        #     p3 = extend(p3, distance=-100, new_width=2, add_to_component=c)
        # c.add_ref(gf.routing.route_quad(pm1.ports["wg2"], pm1.ports["wg4"], layer=arm_layer))
        # c.add_ref(gf.routing.route_quad(pm1.ports["wg1"], p3, layer=arm_layer))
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

        logger.debug("loopback=%s", loopback)

        # Bypass
        # bypass = p3.move_copy((-110, 0))
        # c.add_port(name="bypass", port=bypass)

        # bypass2 = p3.move_copy((-100, 0))
        # connect_intersection(c, bypass2, pm2.ports["wg1"])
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

        # c.add_ref(
        #     gf.components.text(
        #         text=f"Unbalance {am_unbalance} um",
        #         layer=arm_layer,
        #         justify="center",
        #     )
        # # ).move((p3.center + p1.center)/2)
        # ).move(p3.center - (0, 200))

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
            delay_bend = partial(gf.components.bend_circular, radius=100)
            delay1 = dc1.ports["o3"].bend_north(add_to_component=c, bend=delay_bend)
            delay2 = dc2.ports["o2"].bend_north(add_to_component=c, bend=delay_bend)

            delay_center = (np.array(delay1.center) + np.array(delay2.center)) / 2

            delay_bend1 = gf.Port(
                "delay_bend",
                center=delay_center + np.array([-200, recycling_length/2 - 600]),
                width=am_lr.width,
                orientation=90,
                layer=arm_layer
            )

            delay_bend2 = (delay_bend1
                .bend_east(add_to_component=c)
                .bend_south(add_to_component=c))

            return_angle = 45
            delay_bend1 = delay_bend1.flipped().bend_by(return_angle, add_to_component=c)
            delay_bend2 = delay_bend2.bend_by(-return_angle, add_to_component=c)

            connect_intersection(c, delay1, delay_bend1)
            connect_intersection(c, delay2, delay_bend2)

            # Delay line short
            connect_bend = partial(gf.components.bend_euler, radius=400)
            connect_intersection(c, dc1.ports["o4"], dc2.ports["o1"], bend=connect_bend) #, radius=500

            # After delay line
            port_after = dc2.ports["o1"].copy()
            port_after.center = (
                port_after.center[0] + dc_positions_recycling[2] - dc_positions_recycling[1],
                port_after.center[1],
            )

            connect_intersection(c, dc2.ports["o4"], port_after, bend=connect_bend) #, radius=500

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
            # dump_out = bend_south(dump_out, add_to_component=c)
            c.add_port("o3", port=dump_out)
            # c.add_port("o1", port=pm1.ports["wg1"])
            c.add_port("IN", port=pm1.ports["wg1"])
        else:
            c.add_port("o1", port=pm1.ports["wg1"])
            c.add_port("IN", port=pm1.ports["wg1"])

        # else:
        #     raise RuntimeError("Not implemented yet")

    return c


# Legacy access: these moved to layout.components.weaving.  Resolved lazily
# (PEP 562) because weaving imports am_bent/am_pm_pm from this module at
# import time; remove once the tapeout scripts migrate their imports.
_MOVED_TO_WEAVING = (
    "q_switch", "recycler", "am_bent_qswitch_test", "pm_pm_trap",
    "q_switch_length_full", "am_length",
)


def __getattr__(name):
    if name in _MOVED_TO_WEAVING:
        from layout.components import weaving
        return getattr(weaving, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

