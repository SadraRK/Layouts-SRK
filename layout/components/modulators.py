import logging
from functools import partial
import numpy as np

import gdsfactory as gf
from gdsfactory.port import Port

logger = logging.getLogger(__name__)

from layout.components.couplers import crossing, directional_coupler
from layout.components.rf import coplanar, coplanar_pads, coplanar_waveguide
from layout.core.layers import Layers
from layout.core.routing import bend_towards, route, route0, bend_north, bend_south, bend_west, bend_east, bend_by, extend

# from layout.core.layers import Layers


def _flip(port):
    """Return a copy of port with orientation rotated 180°."""
    p = port.copy()
    p.orientation = (p.orientation + 180) % 360
    return p


def _move_copy(port, dx, dy=0):
    """Return a copy of port displaced by (dx, dy)."""
    return Port(
        name=port.name,
        center=(port.center[0] + dx, port.center[1] + dy),
        width=port.width,
        orientation=port.orientation,
        layer=_layer_index(port.layer),
    )


def _layer_index(layer):
    """Convert a (gdslayer, datatype) tuple to its KLayout integer layer index."""
    if isinstance(layer, tuple):
        return gf.get_layer(layer)
    return layer


def _with_props(port, width=None, layer=None):
    """Return a new port with the given properties overridden."""
    return Port(
        name=port.name,
        center=port.center,
        width=width if width is not None else port.width,
        orientation=port.orientation,
        layer=_layer_index(layer) if layer is not None else port.layer,
    )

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
    route0(c, dc1.ports["lr"], dc2.ports["ur"], bend=connect_bend, pathlength_list=pl_common)

    c.add_port("in", port=dc1.ports["ur"], layer=Layers.wg)
    c.add_port("out", port=dc2.ports["lr"], layer=Layers.wg)

    # Modulator DC side
    dc2_inside = dc2.ports["ul"]
    dc2_inside = bend_by(dc2_inside, -10, add_to_component=c, pathlength_list=pl_inside)
    dc2_outside = dc2.ports["ll"]
    dc2_outside = bend_by(dc2_outside, 10, add_to_component=c, pathlength_list=pl_outside)

    mod_inside = _with_props(pm1.ports["ur"], width=dc2_inside.width, layer=Layers.ring)
    mod_outside = _with_props(pm1.ports["lr"], width=dc2_outside.width, layer=Layers.ring)

    route0(c, mod_inside, dc2_inside, pathlength_list=pl_inside)
    route0(c, mod_outside, dc2_outside, pathlength_list=pl_outside)

    # Modulator loopback side
    loop_inside = _with_props(pm1.ports["ul"], width=dc2_outside.width, layer=Layers.ring)
    loop_outside = _with_props(pm1.ports["ll"], width=dc2_outside.width, layer=Layers.ring)

    route0(c, _flip(loop_outside), _flip(mod_outside), pathlength_list=pl_outside, routing_width=2)
    route0(c, _flip(loop_inside), _flip(mod_inside), pathlength_list=pl_inside, routing_width=2)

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

    return_inside = dc1.ports["ll"]
    return_inside = bend_by(return_inside, 15+ang, add_to_component=c, pathlength_list=pl_inside)
    return_inside = bend_by(return_inside, -45-2*ang, add_to_component=c, pathlength_list=pl_inside)

    return_outside = dc1.ports["ul"]
    return_outside = bend_west(return_outside, add_to_component=c, pathlength_list=pl_outside)

    mid_outside = _flip(return_outside)
    mid_outside.center = (loop_outside.center[0], return_outside.center[1])

    mid_inside = return_inside.copy()
    mid_inside.orientation = 0.
    mid_inside.center = (loop_inside.center[0], return_outside.center[1] - 10)

    route0(c, return_outside, mid_outside, routing_width=2, pathlength_list=pl_outside)
    route0(c, return_inside, mid_inside, routing_width=2, pathlength_list=pl_inside)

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
    delay1 = bend_north(dc1.ports["o3"], add_to_component=c, bend=delay_bend, pathlength_list=arm1)
    delay2 = bend_north(dc2.ports["o2"], add_to_component=c, bend=delay_bend, pathlength_list=arm2)

    delay_center = (np.array(delay1.center) + np.array(delay2.center)) / 2

    delay_bend1 = gf.Port(
        "delay_bend",
        center=delay_center + np.array([-200, recycling_length/2 - 600]),
        # width=am_lr.width,
        width=dc1.ports["o1"].width,
        orientation=90,
        layer=dc1.ports["o1"].layer
    )

    delay_bend2 = bend_east(delay_bend1, add_to_component=c, pathlength_list=arm1)
    delay_bend2 = bend_south(delay_bend2, add_to_component=c, pathlength_list=arm1)

    # c.add_ref(
    #     gf.components.text(
    #         text=f"Unbalance {recycling_length} um",
    #         layer=dc1.ports["o1"].layer,
    #         justify="center",
    #     )
    # # ).move((p3.center + p1.center)/2)
    # ).move(delay_bend1.center + (50, 0))

    return_angle = 45
    delay_bend1 = bend_by(_flip(delay_bend1), return_angle, add_to_component=c, pathlength_list=arm1)
    delay_bend2 = bend_by(delay_bend2, -return_angle, add_to_component=c, pathlength_list=arm1)

    route0(c, delay1, delay_bend1, pathlength_list=arm1)
    route0(c, delay2, delay_bend2, pathlength_list=arm1)

    # Delay line short
    connect_bend = partial(gf.components.bend_euler, radius=400)
    route0(c, dc1.ports["o4"], dc2.ports["o1"], bend=connect_bend, pathlength_list=arm2) #, radius=500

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

    p_inside1 = bend_north(p_inside1, add_to_component=c)
    route0(c, p_inside1, p_inside2)

    p_outside1 = extend(p_outside1, distance=20, add_to_component=c)
    p_outside1 = bend_north(p_outside1, add_to_component=c)
    route0(c, p_outside1, p_outside2)

    # Arms
    for y in [-dy/2, dy/2]:
        for y2 in [0, offsety]:
            p1 = _flip(pm1.ports["wg1"])
            p1.center = (p1.center[0], y2 + y)
            p2 = _flip(pm1.ports["wg3"])
            p2.center = (p2.center[0], y2 + y)
            route0(c, p1, p2, routing_width=2)

    # Directional Couplers
    dc1 = c.add_ref(coupler_spec())
    dc1.move((p1.center[0] + offset, offsety))

    dc2 = c.add_ref(coupler_spec2())
    dc2.rotate(180)
    dc2.move((p1.center[0] + offset, 0))

    p = pm1.ports["wg1"].copy()

    # Directional Coupler connections
    p.center = (p.center[0], offsety+dy/2)
    route0(c, dc1.ports["ur"], p)
    p.center = (p.center[0], offsety-dy/2)
    route0(c, dc1.ports["lr"], p)
    p.center = (p.center[0], +dy/2)
    route0(c, dc2.ports["ll"], p)
    p.center = (p.center[0], -dy/2)
    route0(c, dc2.ports["ul"], p)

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

    pc = am.ports["lr"]
    pc = bend_south(pc, add_to_component=c)
    pc = extend(pc, distance=800, add_to_component=c)
    pc = bend_west(pc, add_to_component=c)

    pc2 = qswitch.ports["in"]
    pc2 = bend_towards(pc2, -45, add_to_component=c)

    route0(c, pc, pc2)

    pc3 = qswitch.ports["out"]
    pc3 = bend_towards(pc3, 45, add_to_component=c)
    pc3 = bend_towards(pc3, 0, add_to_component=c)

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

    p = am1.ports["rf1"]
    # p = bend_by(p, -20, add_to_component=c, bend=rf_bend, cross_section=p.cross_section)
    # p = bend_by(p, 40, add_to_component=c, bend=rf_bend, cross_section=p.cross_section)
    # p = bend_by(p, -20, add_to_component=c, bend=rf_bend, cross_section=p.cross_section)
    p = extend(p, 15e3, add_to_component=c, cross_section=p.cross_section)
    p = bend_by(p, 45, add_to_component=c, bend=rf_bend, cross_section=p.cross_section)
    p = extend(p, np.sqrt(2) * (pad_pitch*2 - p.center[1] - (1 - np.sqrt(2)/2)*rf_radius), add_to_component=c, cross_section=p.cross_section)
    p = bend_by(p, -45, add_to_component=c, bend=rf_bend, cross_section=p.cross_section)
    p = extend(p, pm_length/2 - p.center[0], add_to_component=c, cross_section=p.cross_section)
    c.add_ref(coplanar_pads(rf_amp=None)).connect("rf1", p)

    dy = np.abs(am1.ports["wg1"].center[1] - am1.ports["wg2"].center[1])

    pl = []


    # Arms
    for y in [-dy/2, dy/2]:
        p1 = _flip(am1.ports["wg1"])
        p1.center = (p1.center[0], 1.5*pad_pitch+y)
        p2 = _flip(am1.ports["wg3"])
        p2.center = (p2.center[0], 1.5*pad_pitch+y)
        route0(c, p1, p2, routing_width=2, pathlength_list=(pl if y < 0 else None))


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

    p_short = dc1.ports["lr"]
    p_short = bend_north(p_short, add_to_component=c, pathlength_list=pl)
    route0(c, p_short, am1.ports["ll"], routing_width=2, pathlength_list=pl)

    p_long = dc1.ports["ur"]
    p_long = extend(p_long, distance=10, add_to_component=c)
    p_long = bend_north(p_long, add_to_component=c)
    route0(c, p_long, am1.ports["ul"], routing_width=2)

    # DC 2 (upper) and connections
    p.center[1] = am1.ports["ul"].center[1] + 400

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
                p_heater_bends[i] = bend_by(
                    p_heater_bends[i],
                    a * j * 10,
                    add_to_component=c,
                    bend=heater_bend,
                    cross_section=cs,
                    pathlength_list=(pl if (cs is None and i == 0) else None)
                )

    p_short = am1.ports["ur"]
    p_short = extend(p_short, distance=20, add_to_component=c)
    p_short = bend_north(p_short, add_to_component=c)
    route0(c, p_short, p_heater_bends[0], routing_width=2)

    p_long = am1.ports["lr"]
    p_long = extend(p_long, distance=30, add_to_component=c, pathlength_list=pl)
    p_long = bend_north(p_long, add_to_component=c, pathlength_list=pl)
    route0(c, p_long, p_heater_bends[1], routing_width=2, pathlength_list=pl)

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

        center = p_heater_bends0[i].copy().center
        center[1] += j * 15
        c.add_ref(pad3).rotate(-j*11).move(center)

        center = p_heater_bends[i].copy().center
        center[1] += j * 15
        c.add_ref(pad3).rotate(j*11).move(center)

        center = p_heater_bends0[i].copy().center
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

        center = p_heater_bends[i].copy().center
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
    p_inside = dc2.ports["ur"]
    p_inside = extend(p_inside, distance=40, add_to_component=c, pathlength_list=pl)
    p_inside = bend_south(p_inside, add_to_component=c, pathlength_list=pl)
    route0(c, p_inside, PM.ports["o2"], routing_width=2, pathlength_list=pl)

    p_outside = dc2.ports["lr"]

    c.add_port("OUT", port=p_outside)
    c.add_port("bypass", port=bend_south(extend(p_outside, distance=50)))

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
    c1wg3 = extend(pm1.ports["wg3"], X_inset)
    c2wg4 = extend(pm2.ports["wg4"], X_inset)

    # Bottom PM arms
    route0(c, _flip(pm2.ports["wg2"]), _flip(c2wg4), routing_width=2)
    route0(c, _flip(pm2.ports["wg1"]), _flip(pm2.ports["wg3"]), routing_width=2)

    x_pl = [332.4395357865089,]

    # Crossing connections — o1 faces east; flip to treat as entrance so route0
    # sees anti-parallel ports (pm1.wg4 east ↔ flipped-o1 west).
    route0(c, pm1.ports["wg4"], _flip(X.ports["o1"]), pathlength_list=x_pl)
    route0(c, X.ports["o2"], c1wg3, pathlength_list=x_pl)
    route0(c, X.ports["o3"], c2wg4)
    route0(c, X.ports["o4"], pm2.ports["wg3"])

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
        pa = _with_props(_flip(pm1.ports["wg2"]), width=0.8)
        pb = _flip(pm1.ports["wg4"])
        pc = _flip(pm1.ports["wg1"])
        pd = _flip(p3)

        route0(c, pa, pb, routing_width=2)
        route0(c, pc, pd, routing_width=2)

        loopback_pl = []

        # Loopback
        p3 = bend_north(pm2.ports["wg2"], add_to_component=c, pathlength_list=loopback_pl)
        route0(c, p3, pm1.ports["wg1"], routing_width=2, pathlength_list=loopback_pl)

        logger.debug("loopback_pl=%s sum=%s", loopback_pl, np.sum(loopback_pl))

        # Bypass
        # bypass = p3.move_copy((-110, 0))
        # c.add_port(name="bypass", port=bypass)

        # bypass2 = p3.move_copy((-100, 0))
        # route0(c, bypass2, pm2.ports["wg1"])
    else:
        dc_positions_recycling = [0, 250, 550-20, 800+200]
        yj_position = [0, 300, 600]

        # AM arms
        am_ur = _move_copy(pm1.ports["wg1"], am_length, 0)
        am_lr = _move_copy(pm1.ports["wg2"], am_length, 0)
        # c.add_ref(gf.c.straight(length=am_length, width=am_ur.width, layer=arm_layer)).connect("o1", am_lr)
        # c.add_ref(gf.c.straight(length=am_length, width=am_ur.width,
        # layer=arm_layer)).connect("o1", am_ur)

        route0(c, am_ur, _flip(pm1.ports["wg1"]), routing_width=2)
        route0(c, am_lr, _flip(pm1.ports["wg2"]), routing_width=2)

        # Top PM arms
        arm1_1 = _move_copy(pm1.ports["wg1"], am_length+300, 0)
        arm0_1 = _move_copy(pm1.ports["wg2"],
            am_length+(dc_positions_recycling[-1] if recycling_length else yj_position[-1]), 0
        )
        # c.add_ref(gf.routing.route_quad(arm0_1, pm1.ports["wg4"], layer=arm_layer))
        # c.add_ref(gf.routing.route_quad(arm1_1, c1wg3, layer=arm_layer))
        route0(c, _flip(arm0_1), _flip(pm1.ports["wg4"]), routing_width=2)
        route0(c, _flip(arm1_1), _flip(c1wg3), routing_width=2)

        # Top PM, lower arm connections
        r1 = bend_south(arm1_1, add_to_component=c)
        r2 = bend_north(pm2.ports["wg2"], add_to_component=c)
        r2 = bend_east(r2, add_to_component=c)
        route0(c, r1, r2, routing_width=2)

        # Unbalance length
        unbalance_offset = 20
        unbalance_length = am_unbalance - 2*unbalance_offset
        p3 = pm1.ports["wg1"]
        p3 = extend(p3, unbalance_offset, add_to_component=c)
        p3 = bend_north(p3, add_to_component=c)
        p3 = extend(p3, unbalance_length, add_to_component=c)
        p3 = bend_east(p3, add_to_component=c)
        p3 = extend(p3, unbalance_offset, add_to_component=c)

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

            p1 = bend_north(p1, add_to_component=c)
            p1 = bend_east(p1, add_to_component=c)
            dc0 = c.add_ref(dc).move((np.array(p3.center) + np.array(p1.center)) / 2 + np.array([250, 0]))

            if True:
                dc1 = c.add_ref(dc).move((-length/2 + am_length + dc_positions_recycling[1], .5*pad_pitch))
                dc2 = c.add_ref(dc).move((-length/2 + am_length + dc_positions_recycling[2], .5*pad_pitch))

                connect_bend = partial(gf.components.bend_euler, radius=300)

                # AM connections 1
                route0(c, p3, dc0.ports["o2"], bend=connect_bend)
                route0(c, p1, dc0.ports["o1"], bend=connect_bend)

                c.add_port("o1", port=dc0.ports["o4"])
                c.add_port("o0", port=dc0.ports["o3"])

                # AM connections 2
                route0(c, _flip(am_lr), dc1.ports["o2"], bend=connect_bend)
                route0(c, _flip(am_ur), dc1.ports["o1"], bend=connect_bend)

                # Delay line
                delay_bend = partial(gf.components.bend_circular, radius=100)
                delay1 = bend_north(dc1.ports["o3"], add_to_component=c, bend=delay_bend)
                delay2 = bend_north(dc2.ports["o2"], add_to_component=c, bend=delay_bend)

                delay_center = (np.array(delay1.center) + np.array(delay2.center)) / 2

                delay_bend1 = gf.Port(
                    "delay_bend",
                    center=delay_center + np.array([-200, recycling_length/2 - 600]),
                    width=am_lr.width,
                    orientation=90,
                    layer=arm_layer
                )

                delay_bend2 = bend_east(delay_bend1, add_to_component=c)
                delay_bend2 = bend_south(delay_bend2, add_to_component=c)

                # c.add_ref(
                #     gf.components.text(
                #         text=f"Unbalance {recycling} um",
                #         layer=arm_layer,
                #         justify="center",
                #     )
                # # ).move((p3.center + p1.center)/2)
                # ).move(delay_bend1.center + (50, 0))

                return_angle = 45
                delay_bend1 = bend_by(_flip(delay_bend1), return_angle, add_to_component=c)
                delay_bend2 = bend_by(delay_bend2, -return_angle, add_to_component=c)

                route0(c, delay1, delay_bend1)
                route0(c, delay2, delay_bend2)

                # Delay line short
                connect_bend = partial(gf.components.bend_euler, radius=400)
                route0(c, dc1.ports["o4"], dc2.ports["o1"], bend=connect_bend) #, radius=500

            # After delay line
            port_after = dc2.ports["o1"].copy()
            port_after.center = (
                port_after.center[0] + dc_positions_recycling[2] - dc_positions_recycling[1],
                port_after.center[1],
            )

            route0(c, dc2.ports["o4"], port_after, bend=connect_bend) #, radius=500

            route0(c, arm0_1, _flip(port_after), bend=connect_bend)

            port_dump = _with_props(arm0_1, width=dc2.ports["o4"].width)
            port_dump.center = (port_dump.center[0] + 1000, port_dump.center[1] + 130)
            connect_bend2 = partial(gf.components.bend_euler, radius=4000)

            route0(c, port_dump, dc2.ports["o3"], bend=connect_bend2)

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

            route0(c, bypass, _flip(port_dump))
            route0(c, _flip(bypass), dump_out)
            dump_out = _flip(dump_out)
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

