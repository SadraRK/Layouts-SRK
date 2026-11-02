import os
import sys
from functools import partial

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.logos import get_cal, get_mj
from layout.core.markers import marker_ebl
from layout.core.qrcodes import add_coordinate_qrcode
from layout.core.routing import (
    bend_east,
    bend_north,
    bend_south,
    bend_towards,
    bend_west,
    extend,
    route0,
)
from layout.coupling.grating import grating, grating_loopback
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.couplers import (
    crossing_tapered,
    directional_coupler_straight,
)
from layout.electrooptics.modulators import am_bent, am_pm_pm
from layout.electrooptics.rf import coplanar, coplanar_pads
from layout.electrooptics.weaving import am_bent_qswitch_test, pm_pm_trap, q_switch, recycler
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

if True:
    #     pad_pitch = .5e3
    #     chip_shape = (3e4+1e3, 9e3)

    #     pm_length = 10e3
    #     am_length = 5e3
    #     q_switch_length = .5e3
    # else:
    pad_pitch = 1.35e3
    chip_shape = (3e4 + 1e3, 9e3)

    pm_length = 3e4
    am_length = 1.2e4 + 765 / 2.0
    am_length2 = 2.5e4
    q_switch_length = 750 - (3060.2269213590835 - 2106) / 2
    q_switch_length_full = 1.5e3 - (4560.226921359084 - 4213) / 2
    q_switch_angles = list(np.arange(-3, 3.1, 2) + 27)

    sm_width = 0.8
    routing_width = 2
    ec_width = 3
    ec_length = 1e3
    ec_spacing = 50

fin = gf.Component(name)


# @gf.cell
def YFAv8(version="qswitch", multi=False):
    c = gf.Component(name=name + "_" + version + ("_multi" if multi else ""))

    yshift = 2e3 if (version == "recycling") else 0

    # Chip outline
    c.add_ref(
        gf.c.rectangle(size=(chip_shape[0], chip_shape[1] - yshift), centered=True, layer=(0, 0))
    ).move((0, -yshift / 2))
    # c.add_ref(gf.c.rectangle(size=(5e3,3e3), centered=True, layer=(0,0))).move((2.2e3-3e4/2,-2e3))

    # Edge couplers
    ec_gap = ec_spacing - ec_width
    ec_cs = gf.cross_section.strip(width=ec_width, layer=Layers.wg)

    ec_bottom0 = gf.Port(
        name="bottom",
        center=(-pm_length / 2 + 2500 + 600, ec_length / 2 - chip_shape[1] / 2),
        orientation=-90,
        width=ec_width,
        layer=Layers.wg,
    )
    ec_top0 = gf.Port(
        name="top",
        center=(-pm_length / 2 + 600, chip_shape[1] / 2 - ec_length / 2 - yshift),
        orientation=90,
        width=ec_width,
        layer=Layers.wg,
    )

    straight = partial(gf.components.straight, length=ec_length, cross_section=ec_cs)
    ec_bottom = c.add_ref(
        gf.components.straight_array(n=6, spacing=ec_gap, straight=straight)
    ).connect("o2", ec_bottom0)
    ec_top = c.add_ref(
        gf.components.straight_array(n=3, spacing=ec_gap, straight=straight)
    ).connect("o2", ec_top0)

    pm_coplanar_spec = partial(
        coplanar, length=pm_length, waveguide_width=routing_width if multi else sm_width
    )

    # Main devices
    if version == "base":
        timelens = c.add_ref(
            am_pm_pm(
                crossing_spec=crossing_tapered, coplanar_spec=pm_coplanar_spec, coupler_spec2=None
            )
        )
        # timelens.move((0, pad_pitch))
    elif version == "recycling":
        timelens = c.add_ref(
            am_pm_pm(crossing_spec=crossing_tapered, coplanar_spec=pm_coplanar_spec)
        )
        # timelens.move((0, pad_pitch))
    elif version in ["trap", "qswitch", "qswitch_full"]:
        # timelens = c.add_ref(pm_pm(crossing_spec=crossing_tapered, coplanar_spec=pm_coplanar_spec, reverse=True)).mirror_x(x0=0)
        timelens = c.add_ref(
            pm_pm_trap(
                coupler_spec=directional_coupler_straight,
                crossing_spec=crossing_tapered,
                coplanar_spec=pm_coplanar_spec,
                am_length=am_length,
                pad_pitch=pad_pitch,
            )
        ).mirror_x(x0=0)
    # elif version == "q-switch":
    #     timelens = c.add_ref(am_pm_pm(crossing_spec=crossing_tapered))

    if version in ["qswitch", "qswitch_full"]:
        q_switch_length_this = q_switch_length if version == "qswitch" else q_switch_length_full
        qsw = c.add_ref(
            q_switch(
                coplanar_spec=coplanar,
                length=q_switch_length_this,
            )
        ).move((-(pm_length - q_switch_length_this) / 2, 1.5 * pad_pitch))

        c.add_label(
            "q_switch delay_angle: 27°",
            qsw.center,
        )

        p_in = qsw.ports["o1"]
        p_in = bend_north(p_in, add_to_component=c)

        p_out = qsw.ports["o2"]
        p_out = bend_south(p_out, add_to_component=c)
        p_out = extend(p_out, distance=200, add_to_component=c)
        p_out = bend_east(p_out, add_to_component=c)

        p_out_target = bend_north(timelens.ports["o1"], add_to_component=c)
        route0(c, p_out, p_out_target, taper_length=200, routing_width=routing_width)

        # am1 = c.add_ref(
        #     am(
        #         coplanar_spec=partial(coplanar, length=am_length, sides=[1])
        #     )
        # ).move(((pm_length-am_length)/2, 1.5*pad_pitch))

    if version == "trap":
        p_out_target = bend_north(timelens.ports["o1"], add_to_component=c)
        p_out_target = extend(p_out_target, distance=200, add_to_component=c)
        p_out_target = bend_west(p_out_target, add_to_component=c)
        route0(
            c,
            p_out_target,
            extend(ec_top.ports["o1"], 200, new_width=sm_width, add_to_component=c),
            # taper_length=200,
            routing_width=routing_width,
        )

    if version == "qswitch":
        p_in = bend_west(p_in, add_to_component=c)
        route0(
            c,
            p_in,
            extend(ec_top.ports["o1"], 200, new_width=sm_width, add_to_component=c),
            # taper_length=200,
            routing_width=routing_width,
        )
        # route0(
        #     c,
        #     p_in, extend(ec_top.ports["o2"], taper_length=200, new_width=sm_width, add_to_component=c),
        #     # taper_length=200,
        #     routing_width=routing_width
        # )

    if version == "qswitch_full":
        am2 = c.add_ref(
            am_bent(
                coupler_spec2=recycler,
                coplanar_spec=partial(
                    coplanar, length=am_length2, sides=[1], waveguide_width=sm_width
                ),
            )
        ).move(((pm_length - am_length2) / 2, 2.5 * pad_pitch))

        # 50 ohm termination
        p = am2.ports["rf2"]
        p = extend(
            p, pm_length / 2 + p.center[0], add_to_component=c, cross_section=p.cross_section
        )
        c.add_ref(coplanar_pads()).connect("rf1", p)

        # Optical in
        p_ul = am2.ports["o4"]
        p_ll = am2.ports["o3"]

        p_ul = bend_towards(p_ul, 240, add_to_component=c)
        p_ll = bend_towards(p_ll, 240, add_to_component=c)

        p_ul_target = ec_top.ports["o1"]
        p_ll_target = ec_top.ports["o2"]

        p_ul_target = extend(p_ul_target, distance=200, new_width=sm_width, add_to_component=c)
        p_ll_target = extend(p_ll_target, distance=200, new_width=sm_width, add_to_component=c)
        p_ll_target = extend(p_ll_target, distance=10, add_to_component=c)

        p_ul_target = bend_east(p_ul_target, add_to_component=c)
        p_ll_target = bend_east(p_ll_target, add_to_component=c)

        route0(c, p_ul, p_ul_target, routing_width=routing_width)
        route0(c, p_ll, p_ll_target, routing_width=routing_width)

        # Optical out
        p_ur = am2.ports["o2"]
        p_lr = am2.ports["o1"]

        p_ur = bend_south(p_ur, add_to_component=c)
        p_lr = bend_south(p_lr, add_to_component=c)

        p_in_target = gf.Port(
            name="qsw_in_target",
            center=(3000 - 880 - (pm_length) / 2, 2.2 * pad_pitch - 10),
            orientation=180,
            width=p_in.width,
            layer=p_in.layer,
        )
        route0(c, p_in, p_in_target)
        route0(c, p_in_target.copy().rotate(180), p_lr, routing_width=routing_width)

        p_bypass_target = gf.Port(
            name="qsw_in_target",
            center=(-(pm_length) / 2, 2.2 * pad_pitch),
            orientation=0,
            width=p_in.width,
            layer=p_in.layer,
        )
        route0(c, p_ur, p_bypass_target)

    # Handle dispersive element
    bragg_x = 0
    if version == "recycling":
        bragg_x = timelens.ports["o2"].center[0] - 200
        bragg_mir = False
    else:
        # bragg_x = timelens.ports["o2"].center[0]+200
        bragg_x = timelens.ports["bypass"].center[0]
        bragg_mir = True

    period_span = 0.016  # 30 nm bandwidth
    if version != "recycling":
        period_span *= 5

    bragg = c.add_ref(
        dispersive_element(bragg_spec=partial(bragg_ramped_chirped, period_span=period_span))
    )

    if bragg_mir:
        bragg.mirror_x(x0=0)
    dbragg = bragg.ports["o2"].center[1] - bragg.ports["o1"].center[1]
    bragg.move("o1", (bragg_x, -1.5 * pad_pitch - abs(dbragg) / 2))
    route0(
        c, bragg.ports["o2"], timelens.ports["o2"], taper_length=200, routing_width=routing_width
    )

    # route0(c, bragg.ports["o1"], c1.ports["wg2"])

    # Handle nonlinear element
    if bragg_mir:
        pad = 40
        size = (26e3, 500)
        shift_y = 0
        shift_x = 2e3
        c.add_ref(gf.c.rectangle(size=size, centered=True, layer=Layers.via)).move(
            (shift_x, shift_y - 2.5 * pad_pitch)
        )
        c.add_ref(
            gf.c.rectangle(
                size=(size[0] + pad, size[1] + pad), centered=True, layer=Layers.wg_doubleetch
            )
        ).move((shift_x, shift_y - 2.5 * pad_pitch))

        p = gf.Port(
            name="nonlinear",
            center=(shift_x - size[0] / 2 - 200, shift_y - 2.5 * pad_pitch),
            orientation=180,
            width=1.6,
            layer=(10, 0),
        )
        route0(c, bragg.ports["o1"], p.copy().rotate(180), taper_length=200)
    else:
        resonator = c.add_ref(racetrack())
        resonator_target = gf.Port(
            "target",
            orientation=270,
            center=(bragg_x, -2.5 * pad_pitch),
            layer=Layers.wg,
            width=0.8,
        )
        resonator.move("out1", resonator_target)
        route0(c, bragg.ports["o1"], resonator.ports["in1"], taper_length=200)

    # supercontinuum = c.add_ref(
    #     gf.components.spiral_racetrack(
    #         cross_section=gf.cross_section.strip(width=1.6, layer=Layers.wg),
    #         spacings=tuple(20 * np.ones(5)),
    #         min_radius=200,
    #         straight_length=3e4-6500
    #     )
    # ).move((-1e4+300, -1.5*pad_pitch))

    # Device connections
    # route0(c, timelens.ports["o2"].rotate(180), bragg.ports["o2"])
    # route0(c, supercontinuum.ports["o2"], bragg.ports["o1"])

    # Edge coupler connections
    taper_length = 200
    route0(
        c,
        extend(ec_bottom.ports["o5"], taper_length, sm_width, add_to_component=c),
        bragg.ports["o4" if bragg_mir else "o3"],
        taper_length=taper_length,
    )
    route0(
        c,
        extend(ec_bottom.ports["o4"], taper_length, sm_width, add_to_component=c),
        bragg.ports["o3" if bragg_mir else "o4"],
        taper_length=taper_length,
    )

    if bragg_mir:
        route0(c, ec_bottom.ports["o6"], p, taper_length=200)
    else:
        p = resonator.ports["out1"]
        p = extend(p, distance=200, add_to_component=c)
        p = bend_east(p, add_to_component=c)
        route0(c, p, ec_bottom.ports["o3"], taper_length=200)
        # route0(c, ec_bottom.ports["o1"], supercontinuum.ports["o1"], taper_length=taper_length)

    if version == "recycling":
        route0(
            c,
            extend(ec_bottom.ports["o6"], taper_length, sm_width, add_to_component=c),
            timelens.ports["o3"],
            taper_length=taper_length,
        )
        route0(c, ec_top.ports["o2"], timelens.ports["o6"], taper_length=taper_length)
        route0(c, ec_top.ports["o1"], timelens.ports["o5"], taper_length=taper_length)

    if version != "recycling":
        ang = q_switch_angles.pop()
        test_pulsed = c.add_ref(
            am_bent_qswitch_test(
                q_switch_spec=partial(q_switch, length=q_switch_length_full, delay_angle=ang),
                coplanar_spec=partial(coplanar, waveguide_width=sm_width),
                pad_pitch=pad_pitch,
            )
        ).move((-pm_length / 2, -2.25e3))

        c.add_label(
            "q_switch delay_angle: %.1f°" % ang,
            test_pulsed.center,
        )
    else:
        test_pulsed = None

    # Bypass ports
    if True:  # version != "recycling":
        for i in range(2) if version != "recycling" else [1]:
            port_in = gf.Port(
                name=f"bypass_in_{i + 1}",
                center=(
                    -pm_length / 2,
                    2.2 * pad_pitch + i * 10 + (-1750 if version == "recycling" else 0),
                ),
                orientation=180,
                width=sm_width,
                layer=Layers.wg,
            )
            port_mid = gf.Port(
                name=f"bypass_mid_{i + 1}",
                center=(
                    -pm_length / 2 + 230 - 600 - i * 10 + (150 if version == "recycling" else 0),
                    0,
                ),
                orientation=-90,
                width=sm_width,
                layer=Layers.wg,
            )
            port_out = gf.Port(
                name=f"bypass_out_{i + 1}",
                center=(
                    -pm_length / 2,
                    -pad_pitch - i * 10 + (-2500 + 75 if version == "recycling" else 0),
                ),
                orientation=0,
                width=sm_width,
                layer=Layers.wg,
            )

            route0(c, port_in, port_mid.copy().rotate(180))
            route0(c, port_mid, port_out.copy().rotate(180))

            taper_length = 200

            if version == "recycling":
                route0(
                    c,
                    extend(ec_top.ports[f"o{3}"], taper_length, sm_width, add_to_component=c),
                    port_in.copy().rotate(180),
                )
                route0(c, ec_bottom.ports[f"o{2}"], port_out)
            else:
                if i == 1:
                    route0(
                        c,
                        port_out,
                        bend_north(test_pulsed.ports["o3"], add_to_component=c),
                        taper_length=taper_length,
                    )

                    route0(
                        c,
                        extend(ec_bottom.ports["o1"], taper_length, sm_width, add_to_component=c),
                        test_pulsed.ports["o2"],
                        taper_length=taper_length,
                    )

                    port_out = test_pulsed.ports["o1"]

                route0(
                    c,
                    extend(
                        ec_bottom.ports[f"o{3 - i}"], taper_length, sm_width, add_to_component=c
                    ),
                    port_out,
                    taper_length=taper_length,
                )

                if i == 1:
                    route0(
                        c,
                        extend(ec_top.ports["o3"], taper_length, sm_width, add_to_component=c),
                        port_in.copy().rotate(180),
                        taper_length=taper_length,
                    )
                if i == 0 and version == "trap":
                    route0(
                        c,
                        extend(ec_top.ports["o2"], taper_length, sm_width, add_to_component=c),
                        port_in.copy().rotate(180),
                        taper_length=taper_length,
                    )

    # Logos
    for x in [-1, 0, 1]:
        c.add_ref(get_cal(width=200, layer=Layers.metal1)).move((x * 15e3, 0))
        if version != "recycling" and x == -1:
            c.add_ref(get_cal(width=200, layer=Layers.metal1)).move((x * 15e3, -2925))

    if version == "recycling" and multi:
        c.add_ref(get_mj(layer=Layers.wg)).move((15e3, -4000))

    return c


@gf.cell
def grating_tests():
    c = gf.Component()

    N = 12

    xx = np.arange(-(N / 2 - 0.5), (N / 2 - 0.5) + 1) * pad_pitch * 0.5
    yy = np.arange(-pad_pitch * 1.25, pad_pitch * 1.25 + 1, pad_pitch * 0.5)

    metal_options = [0, -3.7, 5]
    gap_options = np.arange(0.6, 1.2, 0.1)

    for i in range(6):
        for j, y in enumerate(yy):
            x = xx[i]
            dev = c.add_ref(
                grating_loopback(
                    device_spec=partial(ring_point, metal=metal_options[i % 3], gap=gap_options[j]),
                    reduce_etaloning=i // 3,
                    label=f"grating\nreduce_etaloning={i // 3}\n\nring\nmetal={metal_options[i % 3]}\ngap={gap_options[j]:.2f}",
                )
            )
            dev.move((x, y))

    bias = np.arange(-2.5, 3, 1) * 0.05

    for i in range(6):
        for j, y in enumerate(yy):
            x = xx[i + 6]
            dev = c.add_ref(
                grating_loopback(
                    grating_spec=partial(grating, bias_period=bias[i], bias_gap=bias[j]),
                    device_spec=ring_point,
                    reduce_etaloning=False,
                    label=f"grating\nbias_period={bias[i]:.2f}\nbias_gap={bias[j]:.2f}",
                )
            )
            dev.move((x, y))

    return c


def qrcode_array(subname="default", shift=(0, 0)):
    c = gf.Component(name="qr_" + subname)

    dx = 5e3
    dy = pad_pitch * 2

    # for x in np.arange(-2.5, 3, 2):
    #     for y in np.arange(-1, 2, 2):
    for x in np.arange(-2.5, 3, 2.5):
        for y in np.arange(-1, 2, 2):
            add_coordinate_qrcode(
                c,
                (x * dx + shift[0], y * dy + shift[1]),
                pattern_name=subname,
                layer=Layers.label,
            )

    return c


# fin.add_ref(
#     marker_ebl()
# )
chips = [
    fin.add_ref(YFAv8(version="trap", multi=True)),
    fin.add_ref(YFAv8(version="trap")),
    fin.add_ref(YFAv8(version="qswitch_full", multi=True)),
    fin.add_ref(YFAv8(version="qswitch_full")),
    fin.add_ref(YFAv8(version="recycling", multi=True)),
    fin.add_ref(YFAv8(version="recycling")),
]

for i, chip in enumerate(chips):
    # x = (i // 3) - .5
    # y = (i % 3) - 1
    x = (i % 2) - 0.5
    y = (i // 2) - 1

    yshift = -(2e3 if y == 1 else 0)

    chip_shift = (x * (chip_shape[0] + 1e3), y * chip_shape[1] + 1e3)

    chip.move(chip_shift)

    fin.add_ref(marker_ebl(chip_shape=(chip_shape[0], chip_shape[1] + yshift))).move(
        np.array(chip_shift) + (0, yshift / 2)
    )

    fin.add_ref(
        qrcode_array(
            array_offset=tuple(np.array(chip_shift) + (0, yshift / 4)), pattern_name=chip.name
        )
    )

    if i == 0:
        fin.add_ref(grating_tests()).move(chip_shift)

    # break

fin.show()
fin.write_gds(os.path.join(GDS, name + ".gds"), precision=1e-10)
