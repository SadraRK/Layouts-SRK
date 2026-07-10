import logging
from functools import partial
import numpy as np

import gdsfactory as gf
from gdsfactory.port import Port

logger = logging.getLogger(__name__)

from layout.components.couplers import crossing, directional_coupler
from layout.components.rf import coplanar, coplanar_pads, coplanar_waveguide
from layout.core.layers import Layers
from layout.core.routing import connect_intersection

# Port helpers (extend, bend_*, flipped, copy, translated, …) are methods on
# every gf.Port — installed by importing layout.core; see layout.core.ports.


@gf.cell(check_instances="ignore")
def q_switch(
    coupler_spec=directional_coupler,
    coplanar_spec=coplanar,
    length=1e3,
    delay_angle=27,
):
    c = gf.Component()

    coplanar_spec = partial(coplanar_spec, sides=[-1], length=length)

    pm1 = c.add_ref(coplanar_spec())

    dy = np.abs(pm1.ports["wg1"].center[1] - pm1.ports["wg2"].center[1])
    # p1 = bend_east(p_ul, add_to_component=c)
    # p1 = bend_north(p_ul, add_to_component=c)
    # p1 = bend_east(p1, add_to_component=c)

    dcx = length/2+160
    dcy = 0 # -20
    dcy_full = 300+dy+dcy - 20
    dc1 = c.add_ref(coupler_spec(layer=Layers.ring)).move((dcx, dcy_full))
    dc2 = c.add_ref(coupler_spec(layer=Layers.ring)).move((dcx, dcy))

    pl_inside = []
    pl_outside = []
    pl_common = [(19*2 + 57) * 2]  # Directional coupler length

    # Output side
    connect_bend = partial(gf.components.bend_euler, radius=(dcy_full)/2, p=.1)
    connect_intersection(c, dc1.ports["lr"], dc2.ports["ur"], bend=connect_bend, pathlength_list=pl_common)

    c.add_port("in", port=dc1.ports["ur"], layer=Layers.wg)
    c.add_port("out", port=dc2.ports["lr"], layer=Layers.wg)

    # Modulator DC side
    dc2_inside = dc2.ports["ul"].bend_by(-10, add_to_component=c, pathlength_list=pl_inside)
    dc2_outside = dc2.ports["ll"].bend_by(10, add_to_component=c, pathlength_list=pl_outside)

    mod_inside = pm1.ports["ur"].copy(width=dc2_inside.width, layer=Layers.ring)
    mod_outside = pm1.ports["lr"].copy(width=dc2_outside.width, layer=Layers.ring)

    connect_intersection(c, mod_inside, dc2_inside, pathlength_list=pl_inside)
    connect_intersection(c, mod_outside, dc2_outside, pathlength_list=pl_outside)

    # Modulator loopback side
    loop_inside = pm1.ports["ul"].copy(width=dc2_outside.width, layer=Layers.ring)
    loop_outside = pm1.ports["ll"].copy(width=dc2_outside.width, layer=Layers.ring)

    connect_intersection(c, loop_outside.flipped(), mod_outside.flipped(), pathlength_list=pl_outside, routing_width=2)
    connect_intersection(c, loop_inside.flipped(), mod_inside.flipped(), pathlength_list=pl_inside, routing_width=2)

    # ang = 5
    ang = delay_angle

    # ang = 10
    # Unnamed_3665c390
    # [190, 522.1149671901776]
    # [34.92950373678075, 103.12830255799528, 710.0, 87.62694549198673, 233.53053979814118, 557.6699184743527, 532.2583814519]
    # [34.92950373678077, 103.12830255799501, 710.0, 34.92950373678077, 808.6555466999209, 665.9649845500126]
    # 712.1149671901776
    # 2259.143591511157
    # 2357.60784128149
    # dl 98.46424977033303
    # l 3020.4906835865013

    # ang = 0
    # Unnamed_a5071b19
    # [190, 522.1149671901776]
    # [34.92950373678075, 103.12830255799528, 710.0, 52.43735074829329, 159.21976789325478, 643.7012089208044, 532.2583814519]
    # [34.92950373678077, 103.12830255799501, 710.0, 34.92950373678077, 808.6555466999209, 665.9649845500126]
    # 712.1149671901776
    # 2235.6745153090287
    # 2357.60784128149
    # dl 121.93332597246126
    # l 3008.7561454854367

    return_inside = (dc1.ports["ll"]
        .bend_by(15+ang, add_to_component=c, pathlength_list=pl_inside)
        .bend_by(-45-2*ang, add_to_component=c, pathlength_list=pl_inside))

    return_outside = dc1.ports["ul"].bend_west(add_to_component=c, pathlength_list=pl_outside)

    mid_outside = return_outside.flipped()
    mid_outside.center = (loop_outside.center[0], return_outside.center[1])

    mid_inside = return_inside.copy()
    mid_inside.orientation = 0.
    mid_inside.center = (loop_inside.center[0], return_outside.center[1] - 10)

    connect_intersection(c, return_outside, mid_outside, routing_width=2, pathlength_list=pl_outside)
    connect_intersection(c, return_inside, mid_inside, routing_width=2, pathlength_list=pl_inside)

    bend_outside = gf.components.bend_euler180(
        p=.1,
        radius=(mid_outside.center[1] - loop_outside.center[1])/2,
        layer=Layers.ring,
        width=dc2_outside.width
    )
    c.add_ref(
        bend_outside
    ).connect("o2", loop_outside)
    bend_inside = gf.components.bend_euler180(
        p=.1,
        radius=(mid_inside.center[1] - loop_inside.center[1])/2,
        layer=Layers.ring,
        width=dc2_outside.width
    )
    c.add_ref(
        bend_inside
    ).connect("o2", loop_inside)

    pl_inside.append(np.pi * (mid_inside.center[1] - loop_inside.center[1]) / 2)
    pl_outside.append(np.pi * (mid_outside.center[1] - loop_outside.center[1]) / 2)

    logger.debug("q_switch %s", c.name)
    logger.debug("  pl_common=%s sum=%s", pl_common, np.sum(pl_common))
    logger.debug("  pl_inside=%s sum=%s", pl_inside, np.sum(pl_inside))
    logger.debug("  pl_outside=%s sum=%s", pl_outside, np.sum(pl_outside))
    logger.debug("  dl=%s", np.sum(pl_outside) - np.sum(pl_inside))
    logger.debug("  l=%s", np.sum(pl_common) + (np.sum(pl_inside) + np.sum(pl_outside))/2)

    return c

@gf.cell(check_instances="ignore")
def recycler(
    coupler_spec=directional_coupler,
    recycling_length=2.8e3,
):
    c = gf.Component()

    arm1 = []
    arm2 = []

    coupler_spec_angled = partial(coupler_spec, bend_angle=12)
    dc = coupler_spec_angled()

    dc1 = c.add_ref(dc).move((0, 0))
    dc2 = c.add_ref(dc).move((300, 0))

    connect_bend = partial(gf.components.bend_euler, radius=300)

    # Delay line
    delay_bend = partial(gf.components.bend_circular, radius=100)
    delay1 = dc1.ports["o3"].bend_north(add_to_component=c, bend=delay_bend, pathlength_list=arm1)
    delay2 = dc2.ports["o2"].bend_north(add_to_component=c, bend=delay_bend, pathlength_list=arm2)

    delay_center = (np.array(delay1.center) + np.array(delay2.center)) / 2

    delay_bend1 = gf.Port(
        "delay_bend",
        center=delay_center + np.array([-200, recycling_length/2 - 600]),
        # width=am_lr.width,
        width=dc1.ports["o1"].width,
        orientation=90,
        layer=dc1.ports["o1"].layer
    )

    delay_bend2 = (delay_bend1
        .bend_east(add_to_component=c, pathlength_list=arm1)
        .bend_south(add_to_component=c, pathlength_list=arm1))

    # c.add_ref(
    #     gf.components.text(
    #         text=f"Unbalance {recycling_length} um",
    #         layer=dc1.ports["o1"].layer,
    #         justify="center",
    #     )
    # # ).move((p3.center + p1.center)/2)
    # ).move(delay_bend1.center + (50, 0))

    return_angle = 45
    delay_bend1 = delay_bend1.flipped().bend_by(return_angle, add_to_component=c, pathlength_list=arm1)
    delay_bend2 = delay_bend2.bend_by(-return_angle, add_to_component=c, pathlength_list=arm1)

    connect_intersection(c, delay1, delay_bend1, pathlength_list=arm1)
    connect_intersection(c, delay2, delay_bend2, pathlength_list=arm1)

    # Delay line short
    connect_bend = partial(gf.components.bend_euler, radius=400)
    connect_intersection(c, dc1.ports["o4"], dc2.ports["o1"], bend=connect_bend, pathlength_list=arm2) #, radius=500

    logger.debug("recycler dl=%s", np.sum(arm1) - np.sum(arm2))

    c.add_port("ul", port=dc1.ports["ul"])
    c.add_port("ll", port=dc1.ports["ll"])
    c.add_port("ur", port=dc2.ports["ur"])
    c.add_port("lr", port=dc2.ports["lr"])

    return c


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
    coupler_spec2=recycler,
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


q_switch_length_full = 1326.38
am_length = 2.25e3

@gf.cell(check_instances="ignore")
def am_bent_qswitch_test(
    am_bent_spec=am_bent,
    q_switch_spec=partial(q_switch, length=q_switch_length_full),
    coplanar_spec=coplanar,
    pad_pitch=1.35e3,
):
    c = gf.Component()

    am_bent_spec = partial(am_bent_spec, coplanar_spec=partial(coplanar_spec, length=am_length, sides=[1, -1]))
    am = c.add_ref(am_bent_spec()).mirror_x(x=0).move((am_length/2, 0))

    qswitch = c.add_ref(
        q_switch_spec()
    ).move((q_switch_length_full/2, -pad_pitch))

    pc = (am.ports["lr"]
        .bend_south(add_to_component=c)
        .extend(800, add_to_component=c)
        .bend_west(add_to_component=c))

    pc2 = qswitch.ports["in"].bend_to(-45, add_to_component=c)

    connect_intersection(c, pc, pc2)

    pc3 = (qswitch.ports["out"]
        .bend_to(45, add_to_component=c)
        .bend_to(0, add_to_component=c))

    c.add_port("i1", port=am.ports["ul"])
    c.add_port("o1", port=am.ports["ur"])
    c.add_port("o2", port=pc3)

    # pc = bend_north(pc, add_to_component=c)

    # c.add_ports(am.ports)
    # c.add_ports(qswitch.ports)

    return c


@gf.cell(check_instances="ignore")
def pm_pm(**kwargs):
    return am_pm_pm(am_length=0, **kwargs)


@gf.cell(check_instances="ignore")
def pm_pm_trap(coupler_spec=directional_coupler, **kwargs):
    c = gf.Component()

    am_length = kwargs.pop("am_length", 1.2e4)
    pad_pitch = kwargs.pop("pad_pitch", 1.35e3)
    coplanar_spec = kwargs.get("coplanar_spec", coplanar)

    PM = am_pm_pm(am_length=0, time_trap=True, **kwargs)

    c.add_ref(PM)
    # c.add_ports(PM.ports)
    # c.add_port("bypass", port=PM.ports["bypass"])

    pm_length = 3e4
    # am1 = c.add_ref(
    #     am(
    #         coplanar_spec=partial(coplanar, length=am_length, sides=[1])
    #     )
    # ).move(((pm_length-am_length)/2, 1.5*pad_pitch))
    am1 = c.add_ref(
        coplanar_spec(length=am_length, sides=[-1])
    ).move((-(pm_length-am_length)/2, 1.5*pad_pitch))

    rf_radius = 500
    rf_bend = partial(gf.components.bend_circular, radius=rf_radius)

    # Bind the RF drawing target, bend and cross-section once; the chain then
    # needs none of them repeated per step.
    rf = am1.ports["rf1"]
    p = rf.bind(c, bend=rf_bend, cross_section=rf.cross_section).extend(15e3).bend_by(45)
    p = p.extend(np.sqrt(2) * (pad_pitch*2 - p.center[1] - (1 - np.sqrt(2)/2)*rf_radius)).bend_by(-45)
    p = p.extend(pm_length/2 - p.center[0])
    c.add_ref(coplanar_pads(rf_amp=None)).connect("rf1", p)

    dy = np.abs(am1.ports["wg1"].center[1] - am1.ports["wg2"].center[1])

    pl = []


    # Arms
    for y in [-dy/2, dy/2]:
        p1 = am1.ports["wg1"].flipped()
        p1.center = (p1.center[0], 1.5*pad_pitch+y)
        p2 = am1.ports["wg3"].flipped()
        p2.center = (p2.center[0], 1.5*pad_pitch+y)
        connect_intersection(c, p1, p2, routing_width=2, pathlength_list=(pl if y < 0 else None))


    # if coupler_spec is None:

    # DC 1 (lower) and connections
    # print(PM.ports)
    dc1 = c.add_ref(coupler_spec())
    p = PM.ports["OUT2"].copy()
    # extend(p, distance=100, add_to_component=c)
    # p.rotate(180)
    # extend(p, distance=100, add_to_component=c)
    # dc1.move(dc1.ports["ll"], p)
    dc1.connect(dc1.ports["ul"], p)

    c.add_port("IN", port=dc1.ports["ll"])

    p_short = dc1.ports["lr"].bend_north(add_to_component=c, pathlength_list=pl)
    connect_intersection(c, p_short, am1.ports["ll"], routing_width=2, pathlength_list=pl)

    p_long = dc1.ports["ur"].extend(10, add_to_component=c).bend_north(add_to_component=c)
    connect_intersection(c, p_long, am1.ports["ul"], routing_width=2)

    # DC 2 (upper) and connections
    p.center = (p.center[0], am1.ports["ul"].center[1] + 400)

    dc2 = c.add_ref(coupler_spec())
    dc2.connect(dc2.ports["ul"], p)

    p_heater_bends0 = [dc2.ports["ul"], dc2.ports["ll"]]
    p_heater_bends = [p_heater_bends0[0], p_heater_bends0[1]]
    heater_bend = partial(gf.components.bend_euler, radius=3000)

    for i in [0, 1]:
        j = 2 * i - 1

        heater_crosssection = gf.cross_section.cross_section(
            width=7,
            offset=j*(3+7/2.+2),
            layer=Layers.nicr,
        )

        for cs in [heater_crosssection, None]:

            p_heater_bends[i] = p_heater_bends0[i].copy()

            for a in [1, -2, 1]:
                p_heater_bends[i] = p_heater_bends[i].bend_by(
                    a * j * 10,
                    add_to_component=c,
                    bend=heater_bend,
                    cross_section=cs,
                    pathlength_list=(pl if (cs is None and i == 0) else None)
                )

    p_short = am1.ports["ur"].extend(20, add_to_component=c).bend_north(add_to_component=c)
    connect_intersection(c, p_short, p_heater_bends[0], routing_width=2)

    p_long = (am1.ports["lr"]
        .extend(30, add_to_component=c, pathlength_list=pl)
        .bend_north(add_to_component=c, pathlength_list=pl))
    connect_intersection(c, p_long, p_heater_bends[1], routing_width=2, pathlength_list=pl)

    # Heater connections
    nicr_base = 100
    pad1 = gf.components.pad(size=(400, 150), layer=Layers.gold1)
    pad2 = gf.components.pad(size=(nicr_base, nicr_base), layer=Layers.nicr)
    pad3 = gf.components.pad(size=(70, 6), layer=Layers.nicr)
    for i in [0, 1, 2]:
        c.add_ref(pad1).move((-pm_length/2 - 60, 2*pad_pitch + 200*i))
        # if i == -1:
        #     c.add_ref(pad2).move((-pm_length/2, 2*pad_pitch + 200*i))

    for i in [0, 1]:
        j = 2 * i - 1

        center = np.array(p_heater_bends0[i].center, dtype=float)
        center[1] += j * 15
        c.add_ref(pad3).rotate(-j*11).move(center)

        center = np.array(p_heater_bends[i].center, dtype=float)
        center[1] += j * 15
        c.add_ref(pad3).rotate(j*11).move(center)

        center = np.array(p_heater_bends0[i].center, dtype=float)
        center[0] -= nicr_base/2
        center[1] += j * (nicr_base-7+17)/2
        c.add_ref(pad2).move(center)

        heater_width = 60
        if i == 1:
            path = gf.path.Path([
                (center[0]+heater_width/2, center[1]),
                (center[0]-400+70, center[1]),
                (center[0]-400+70, center[1] + 570),
                (center[0]+heater_width/2, center[1] + 570),
            ])
        else:
            path = gf.path.Path([
                (center[0], center[1]+heater_width/2),
                (center[0], center[1] - 200),
            ])
        c.add_ref(path.extrude(width=heater_width, layer=Layers.gold1))

        center = np.array(p_heater_bends[i].center, dtype=float)
        center[0] += nicr_base/2
        center[1] += j * (nicr_base-7+17)/2
        c.add_ref(pad2).move(center)

        target = (-pm_length/2, 2*pad_pitch + 100 - j * 55)

        heater_width = 60
        if i == 1:
            mid = (center[0], target[1])
            path = gf.path.Path([
                (center[0], center[1]-heater_width/2),
                mid,
                target
            ])
        else:
            centerb = center + (2*heater_width, 0)
            mid = (centerb[0], target[1])
            path = gf.path.Path([
                (center[0]-heater_width/2, center[1]),
                centerb,
                mid,
                target
            ])
        c.add_ref(path.extrude(width=heater_width, layer=Layers.gold1))



    # DC 2 (lower) and connections
    p_inside = (dc2.ports["ur"]
        .extend(40, add_to_component=c, pathlength_list=pl)
        .bend_south(add_to_component=c, pathlength_list=pl))
    connect_intersection(c, p_inside, PM.ports["o2"], routing_width=2, pathlength_list=pl)

    p_outside = dc2.ports["lr"]

    c.add_port("OUT", port=p_outside)
    c.add_port("bypass", port=p_outside.extend(50).bend_south())

    logger.debug("pm_pm_trap pl=%s sum=%s", pl, np.sum(pl))


    # am1

    return c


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

    for args, kwargs in [
        ((pm1.ports["wg4"], X.ports["o1"].flipped()), dict(pathlength_list=x_pl)),
        ((X.ports["o3"], c2wg4), {}),
    ]:
        try:
            connect_intersection(c, *args, **kwargs)
        except NotImplementedError:
            logger.warning(
                "am_pm_pm: crossing connection %s -> %s NOT drawn (needs an "
                "S-bend router; pre-existing gap)", args[0].name, args[1].name)
    connect_intersection(c, X.ports["o2"], c1wg3, pathlength_list=x_pl)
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

        loopback_pl = []

        # Loopback
        p3 = pm2.ports["wg2"].bend_north(add_to_component=c, pathlength_list=loopback_pl)
        connect_intersection(c, p3, pm1.ports["wg1"], routing_width=2, pathlength_list=loopback_pl)

        logger.debug("loopback_pl=%s sum=%s", loopback_pl, np.sum(loopback_pl))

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

            if True:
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

                # c.add_ref(
                #     gf.components.text(
                #         text=f"Unbalance {recycling} um",
                #         layer=arm_layer,
                #         justify="center",
                #     )
                # # ).move((p3.center + p1.center)/2)
                # ).move(delay_bend1.center + (50, 0))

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

