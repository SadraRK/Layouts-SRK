from functools import partial
import numpy as np

import gdsfactory as gf

from layout.components.couplers import crossing, directional_coupler
from layout.components.rf import coplanar, coplanar_pads, coplanar_waveguide
from layout.core.routing import route, route0, bend_north, bend_south, bend_west, bend_east, bend_by, extend

# from layout.core.layers import Layers

@gf.cell
def q_switch_bent(
    coupler_spec=directional_coupler,
    crossing_spec=crossing,
    coplanar_spec=coplanar,
    dy=200,
):
    c = gf.Component()

    c.add_ref(coplanar_spec(sides=[1])).move((0, -dy/2))
    c.add_ref(coplanar_spec(sides=[])).move((0, dy/2))

    return c

@gf.cell
def q_switch(
    coupler_spec=directional_coupler,
    coplanar_spec=coplanar,
):
    c = gf.Component()

    c.add_ref(coplanar_spec(sides=[1]))

    return c

@gf.cell
def pm_pm(**kwargs):
    return am_pm_pm(am_length=0, **kwargs)

@gf.cell
def am_pm_pm(
    coupler_spec=directional_coupler,
    crossing_spec=crossing,
    coplanar_spec=coplanar,
    am_length=500,
    am_unbalance=216-40,
    pad_pitch=1.35e3,
    recycling=2.5e3,
    recycle_port_dump=False,
):
    c = gf.Component()

    length = 3e4 # coplanar.__defaults__[0]

    cpw1 = coplanar_spec(sides=[-2, 1])     # -2 and 2 defines where to put amplifiers on layer 1000
    cpw2 = coplanar_spec(sides=[-1, 2])

    # Start the euler bend towards the crossing sooner for compactness
    X_inset = 0

    c1 = c.add_ref(cpw1).move((0,pad_pitch))
    X =  c.add_ref(crossing_spec()).move((length/2 + 280 + X_inset - 20, pad_pitch/2))
    c2 = c.add_ref(cpw2).move((0,0))

    arm_layer = c1.ports["wg4"].layer

    # Shift arms back if desired
    c1wg3 = extend(c1.ports["wg3"], X_inset)
    c2wg4 = extend(c2.ports["wg4"], X_inset)

    # Bottom PM arms
    c.add_ref(gf.routing.route_quad(c2.ports["wg2"], c2wg4, layer=arm_layer))
    c.add_ref(gf.routing.route_quad(c2.ports["wg1"], c2.ports["wg3"], layer=arm_layer))

    # Crossing connections
    route0(c, X.ports["o1"], c1.ports["wg4"])
    route0(c, X.ports["o2"], c1wg3)
    route0(c, X.ports["o3"], c2wg4)
    route0(c, X.ports["o4"], c2.ports["wg3"])

    # Input (might be connected to AM later)
    p1 = c1.ports["wg2"]
    p1 = bend_north(p1, add_to_component=c)
    p1 = bend_east(p1, add_to_component=c)

    # Main output
    p2 = c2.ports["wg1"]
    p2 = bend_south(p2, add_to_component=c)
    p2 = bend_east(p2, add_to_component=c)
    c.add_port("o2", port=p2.rotate(180))

    if am_length == 0:
        # Top PM arms
        c.add_ref(gf.routing.route_quad(c1.ports["wg2"], c1.ports["wg4"], layer=arm_layer))
        c.add_ref(gf.routing.route_quad(c1.ports["wg1"], c1.ports["wg3"], layer=arm_layer))
    else:
        dc_positions_recycling = [0, 250, 550-20, 800+200]
        yj_position = [0, 300, 600]

        # AM arms
        am_ur = c1.ports["wg1"].move_copy(am_length, 0)
        am_lr = c1.ports["wg2"].move_copy(am_length, 0)
        c.add_ref(gf.c.straight(length=am_length, width=am_ur.width, layer=arm_layer)).connect("o1", am_lr)
        c.add_ref(gf.c.straight(length=am_length, width=am_ur.width, layer=arm_layer)).connect("o1", am_ur)

        # Top PM arms
        arm1_1 = c1.ports["wg1"].move_copy(am_length+300, 0)
        arm0_1 = c1.ports["wg2"].move_copy(
            am_length+(dc_positions_recycling[-1] if recycling else yj_position[-1]), 0
        )
        c.add_ref(gf.routing.route_quad(arm0_1, c1.ports["wg4"], layer=arm_layer))
        c.add_ref(gf.routing.route_quad(arm1_1, c1wg3, layer=arm_layer))

        # Top PM, lower arm connections
        r1 = bend_south(arm1_1, add_to_component=c)
        r2 = bend_north(c2.ports["wg2"], add_to_component=c)
        r2 = bend_east(r2, add_to_component=c)
        route0(c, r1, r2)

        # Unbalance length
        unbalance_offset = 20
        unbalance_length = am_unbalance - 2*unbalance_offset
        p3 = c1.ports["wg1"]
        p3 = extend(p3, unbalance_offset, add_to_component=c)
        p3 = bend_north(p3, add_to_component=c)
        p3 = extend(p3, unbalance_length, add_to_component=c)
        p3 = bend_east(p3, add_to_component=c)
        p3 = extend(p3, unbalance_offset, add_to_component=c)

        c.add_ref(
            gf.components.text(
                text=f"Unbalance {am_unbalance} um",
                layer=arm_layer,
                justify="center",
            )
        # ).move((p3.center + p1.center)/2)
        ).move(p3.center - (0, 200))

        # AM connections
        if recycling != 0:
            dc = coupler_spec(bend_angle=12)

            dc0 = c.add_ref(dc).move((p3.center + p1.center)/2 + (250, 0))
            dc1 = c.add_ref(dc).move((-length/2 + am_length + dc_positions_recycling[1], pad_pitch))
            dc2 = c.add_ref(dc).move((-length/2 + am_length + dc_positions_recycling[2], pad_pitch))

            connect_bend = partial(gf.components.bend_euler, radius=300)

            # AM connections 1
            route0(c, p3, dc0.ports["o2"], bend=connect_bend)
            route0(c, p1, dc0.ports["o1"], bend=connect_bend)

            c.add_port("o1", port=dc0.ports["o4"])
            c.add_port("o0", port=dc0.ports["o3"])

            # AM connections 2
            am_lr.rotate(180)
            am_ur.rotate(180)
            route0(c, am_lr, dc1.ports["o2"], bend=connect_bend)
            route0(c, am_ur, dc1.ports["o1"], bend=connect_bend)

            # Delay line
            delay_bend = partial(gf.components.bend_circular, radius=100)
            delay1 = bend_north(dc1.ports["o3"], add_to_component=c, bend=delay_bend)
            delay2 = bend_north(dc2.ports["o2"], add_to_component=c, bend=delay_bend)

            delay_center = (delay1.center + delay2.center)/2

            delay_bend1 = gf.Port(
                "delay_bend",
                center=delay_center + (-200, recycling/2 - 600),
                width=am_lr.width,
                orientation=90,
                layer=arm_layer
            )

            delay_bend2 = bend_east(delay_bend1, add_to_component=c)
            delay_bend2 = bend_south(delay_bend2, add_to_component=c)

            c.add_ref(
                gf.components.text(
                    text=f"Unbalance {recycling} um",
                    layer=arm_layer,
                    justify="center",
                )
            # ).move((p3.center + p1.center)/2)
            ).move(delay_bend1.center + (50, 0))

            return_angle = 45
            delay_bend1 = bend_by(delay_bend1.rotate(180), return_angle, add_to_component=c)
            delay_bend2 = bend_by(delay_bend2, -return_angle, add_to_component=c)

            route0(c, delay1, delay_bend1)
            route0(c, delay2, delay_bend2)

            # Delay line short
            connect_bend = partial(gf.components.bend_euler, radius=400)
            route0(c, dc1.ports["o4"], dc2.ports["o1"], bend=connect_bend) #, radius=500

            # After delay line
            if recycle_port_dump:
                route0(c, arm0_1, dc2.ports["o3"], bend=connect_bend)
                c.add_ref(
                    gf.components.taper(length=50, width1=dc2.ports["o4"].width, width2=0, layer=arm_layer)
                ).connect("o1", dc2.ports["o4"])
            else:
                port_after = dc2.ports["o1"].copy()
                port_after.center += (dc_positions_recycling[2] - dc_positions_recycling[1], 0)

                route0(c, dc2.ports["o4"], port_after, bend=connect_bend) #, radius=500

                route0(c, arm0_1, port_after.rotate(180), bend=connect_bend)

                port_dump = arm0_1.copy()
                port_dump.center += (1000, 150)
                connect_bend2 = partial(gf.components.bend_euler, radius=4000)

                route0(c, port_dump, dc2.ports["o3"], bend=connect_bend2)

                bypass = gf.Port(
                    "bypass",
                    center=(X.ports["o4"].center[0] + 20, c2.ports["wg3"].center[1] + 300),
                    width=arm0_1.width,
                    orientation=90,
                    layer=arm_layer
                )

                dump_out = gf.Port(
                    "o3",
                    center=(X.ports["o4"].center[0] + 20 - 300, c2.ports["wg3"].center[1] -150),
                    width=arm0_1.width,
                    orientation=0,
                    layer=arm_layer
                )

                route0(c, bypass, port_dump.rotate(180))
                route0(c, bypass.rotate(180), dump_out)
                dump_out.rotate(180)
                # dump_out = bend_south(dump_out, add_to_component=c)
                c.add_port("o3", port=dump_out)

        else:
            raise RuntimeError("Not implemented yet")

    return c

