import os
import sys
from functools import partial

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.logos import get_cal
from layout.core.markers import marker_cross_array, marker_ebl, marker_ebl2
from layout.core.ports import Port  # factory: Port(center, orientation, ...), resolves layer tuples
from layout.core.routing import connect, route0  # extend/bend_*/flipped are gf.Port methods
from layout.core.text import text
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.coiled import coiled, width_profile
from layout.devices.couplers import (
    crossing_tapered,
)
from layout.devices.interferometers import unbalance_fsr
from layout.electrooptics.modulators import am_bent, am_pm_pm, recycler
from layout.electrooptics.rf import coplanar, coplanar_pads, get_rf_crosssection
from layout.electrooptics.weaving import q_switch

gf.gpdk.PDK.activate()
gf.kcl.dbu = 0.0001  # 0.1 nm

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
    chip_shape = (3e4 + 1e3, 5e3)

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

    taper_length = 200

    # RF drive of the AM-PM-PM recycler; the pre-compression recyclers run at f0/2 and f0/4.
    f0 = 10e9

fin = gf.Component(name)

# Inverse-designed coil width profiles: (x, w) samples in microns.
invdes = {
    1.6: (
        [0.0, 30e4],
        [1.6, 1.6],
    ),
    "300mW_24cm_old": (
        [
            0.0,
            6000.0,
            12000.0,
            18000.0,
            24000.0,
            30000.0,
            36000.0,
            42000.0,
            48000.0,
            54000.0,
            60000.0,
            66000.0,
            72000.0,
            78000.0,
            84000.0,
            90000.0,
            96000.0,
            102000.0,
            108000.0,
            114000.0,
            120000.0,
            126000.0,
            132000.0,
            138000.0,
            144000.0,
            150000.0,
            156000.0,
            162000.0,
            168000.0,
            174000.0,
            180000.0,
            186000.0,
            192000.0,
            198000.0,
            204000.0,
            210000.0,
            216000.0,
            222000.0,
        ],  # , 228000.0, 234000.0],    # Remove last two segments, avoid collapse.
        [
            1.446,
            1.3942,
            1.3466,
            1.3049,
            1.2680,
            1.2469,
            1.2402,
            1.2334,
            1.2262,
            1.2184,
            1.2099,
            1.2006,
            1.1908,
            1.1806,
            1.1704,
            1.1610,
            1.1532,
            1.1485,
            1.1496,
            1.1627,
            1.2004,
            1.2753,
            1.3691,
            1.4801,
            1.5883,
            1.6688,
            1.7286,
            1.7281,
            1.6302,
            1.5565,
            1.6861,
            1.9000,
            1.8920,
            1.8393,
            1.8107,
            1.8113,
            1.7789,
            1.8,
        ],
    ),  # , 1.5210, 1.4184]),
    "400mW_24cm": (
        [
            0.0,
            6000.0,
            12000.0,
            18000.0,
            24000.0,
            30000.0,
            36000.0,
            42000.0,
            48000.0,
            54000.0,
            60000.0,
            66000.0,
            72000.0,
            78000.0,
            84000.0,
            90000.0,
            96000.0,
            102000.0,
            108000.0,
            114000.0,
            120000.0,
            126000.0,
            132000.0,
            138000.0,
            144000.0,
            150000.0,
            156000.0,
            162000.0,
            168000.0,
            174000.0,
            180000.0,
            186000.0,
            192000.0,
            198000.0,
            204000.0,
            210000.0,
            216000.0,
            222000.0,
            228000.0,
            234000.0,
        ],
        [
            1.8000,
            1.8000,
            1.8000,
            1.8000,
            1.7788,
            1.6052,
            1.4847,
            1.3837,
            1.2856,
            1.2000,
            1.1417,
            1.1209,
            1.1425,
            1.1895,
            1.2330,
            1.2475,
            1.2347,
            1.2180,
            1.2168,
            1.2333,
            1.2606,
            1.2919,
            1.3880,
            1.4764,
            1.5778,
            1.6311,
            1.4657,
            1.6158,
            1.7439,
            1.6838,
            1.6926,
            1.7041,
            1.7403,
            1.7035,
            1.7140,
            1.7188,
            1.7635,
            1.7820,
            1.8000,
            1.68,
        ],
    ),
}

invdes_names = {
    1.6: "1.6",
    "300mW_24cm_old": "f2f",
    "400mW_24cm": "fwhm",
}


def invdes_coiled(key, bias=0.1, arm_length=21e3, **kwargs):
    """Coiled waveguide following ``invdes[key]`` (bin-centered, plus a 10 mm 1.6 um tail), widened by ``bias``."""
    x, w = (np.asarray(v, dtype=float) for v in invdes[key])
    # dx = x[1]
    # x = np.concatenate([[0], x + dx/2, [x[-1] + dx, x[-1] + dx + 1e4]])
    # w = np.round(np.concatenate([[w[0]], w, [1.6, 1.6]]), 2)
    return coiled(width=width_profile([x, w + bias]), length=x[-1], arm_length=arm_length, **kwargs)


@gf.cell()
def heater_trace(
    length=1e3, offset=5, width=3, layer=Layers.heater, pad_size=150, taper=20, side=1
):
    """Heater wire of ``length`` between two square pads, centered on x=0 with its centerline at y=side*offset.

    The wire is flush with the pad edge nearest the origin (bottom for side=1, top for side=-1), so the pads
    extend away from the waveguide. 45 degree fillets of size ``taper`` at each wire end reduce current crowding.
    """
    c = gf.Component()

    s = 1 if side >= 0 else -1
    y0 = s * (offset - width / 2)  # flush edge, shared by wire, fillets, and pads
    y1 = y0 + s * width
    yp = y0 + s * pad_size
    t = max(0, min(taper, pad_size - width, length / 2))

    c.add_polygon(
        [(-length / 2, y0), (length / 2, y0), (length / 2, y1), (-length / 2, y1)], layer=layer
    )

    for d in [-1, 1]:
        xe = d * length / 2  # wire end at the pad edge
        xf = xe - d * t
        c.add_polygon([(xe, y0), (xf, y0), (xf, y1), (xe, y1 + s * t)], layer=layer)

        xp = xe + d * pad_size
        c.add_polygon([(xe, y0), (xp, y0), (xp, yp), (xe, yp)], layer=layer)

        c.add_port(
            name=f"e{(d + 3) // 2}",
            center=(d * (length / 2 + pad_size / 2), (y0 + yp) / 2),
            width=pad_size,
            orientation=0 if d > 0 else 180,
            port_type="electrical",
            layer=layer,
        )

    return c


@gf.cell()
def YFAv9(scg="300mW_24cm", f0=10e9, qswitch=False):
    multi = True
    version = "recycling"
    c = gf.Component()  # name=name + "_" + version + ("_multi" if multi else ""))

    dev_name = name + f"_{f0 / 1e9:.0f}GHz_{invdes_names[scg]}" + ("_qsw" if qswitch else "")
    label = c.add_ref(text(dev_name, size=150, layer=Layers.metal1))
    label.move((-12500, 1450))

    yshift = 0
    taper_length = 200

    # Chip outline
    c.add_ref(
        gf.c.rectangle(size=(chip_shape[0], chip_shape[1] - yshift), centered=True, layer=(0, 0))
    ).move((0, -yshift / 2))
    # c.add_ref(gf.c.rectangle(size=(5e3,3e3), centered=True, layer=(0,0))).move((2.2e3-3e4/2,-2e3))

    # Edge couplers
    ec_gap = ec_spacing - ec_width
    ec_cs = gf.cross_section.strip(width=ec_width, layer=Layers.wg)

    shift = 1500 if qswitch else 0

    ec_bottom0 = Port(
        name="bottom",
        center=(-pm_length / 2 + 2500 + 600, ec_length / 2 - chip_shape[1] / 2),
        orientation=-90,
        width=ec_width,
        layer=Layers.wg,
    )
    ec_top0 = Port(
        name="top",
        center=(-pm_length / 2 + 600 + shift, chip_shape[1] / 2 - ec_length / 2 - yshift),
        orientation=90,
        width=ec_width,
        layer=Layers.wg,
    )

    straight_array = partial(
        gf.components.straight_array, spacing=ec_gap, length=ec_length, cross_section=ec_cs
    )
    ec_bottom = c.add_ref(straight_array(n=5)).connect("o2", ec_bottom0)
    ec_top = c.add_ref(straight_array(n=3)).connect("o2", ec_top0)

    pm_coplanar_spec = partial(
        coplanar, length=pm_length, waveguide_width=routing_width if multi else sm_width
    )

    # All heaters (hardcoded for now)
    heaters = [
        # (x,y,L,s)
        (-13775, -1568, 1000, 1),  # Main recycling
        (3100, 4177 + 150 - 5000 + 1, 1000, 1),  # Pre-compression 1 recycling
        (3100, 4177 + 150 - 5000 - 20 + 1, 1000, -1),  # Pre-compression 1 recycling
        (5800, 4091 - 5000, 1000, 1),  # Pre-compression 1 MZI
        (5800 + 1150, 4091 - 5000, 1000, 1),  # Pre-compression 1 MZI
        (3245, 4177 + 150 - 675 - 5000 + 1, 1000, 1),  # Pre-compression 2 recycling
        (3245, 4177 + 150 - 675 - 5000 - 20 + 1, 1000, -1),  # Pre-compression 2 recycling
        (5800, 4091 - 675 - 5000, 1000, 1),  # Pre-compression 2 MZI
        (5800 + 1150, 4091 - 675 - 5000, 1000, 1),  # Pre-compression 2 MZI
    ]

    if qswitch:
        heaters.append((-13850, -828.15760, 500, -1))  # Qswitch
        heaters.append((-13850 - 650, -828.15760, 500, -1))  # Qswitch

    for x, y, L, s in heaters:
        c.add_ref(heater_trace(length=L, layer=Layers.heater, side=s)).move((x, y + 2500))

    # Main AM-PM-PM section
    timelens = c.add_ref(
        am_pm_pm(
            am_length=500 * (f0 / 30e9),
            crossing_spec=crossing_tapered,
            coplanar_spec=pm_coplanar_spec,
            coupler_spec2=partial(
                recycler,
                unbalance_length=unbalance_fsr(2 * f0 / 1e12, is_thz=True),
                direction=1,
                routing_width=routing_width,
                side=1,
            ),
        )
    )  # , reverse=False))

    # Pre-compression
    bent = []
    for f, y, fold in [(f0 / 2, pad_pitch * 1.5, 1), (f0 / 4, pad_pitch * 1, 2)]:
        b = (
            c.add_ref(
                am_bent(
                    coplanar_spec=partial(
                        coplanar,
                        length=1e4,
                        sides=(1,),
                    ),
                    coupler_spec=partial(
                        recycler,
                        unbalance_length=unbalance_fsr(2 * f / 1e12, is_thz=True),
                        direction=-1,
                        routing_width=routing_width,
                        side=-1,
                        fold=fold,
                        lead=400 * (fold > 1),
                        cap_side=-1,
                        swap_center=True,
                    ),
                )
            )
            .mirror_y(y=0)
            .move((10000, y))
        )
        bent.append(b)

        b.ports["o3"].extend(100, 0.3, add_to_component=c)

        # print(b.ports["rf1"])

        # b.ports["rf2"].extend(10000, add_to_component=c)

        p = b.ports["rf2"]
        cs = get_rf_crosssection(width=50, gap=14, ground=125)
        # p = p.extend(1000, add_to_component=c, cross_section=cs)
        pads = c.add_ref(coplanar_pads())  # .connect("rf1", p)

        x = b.ports["rf2"].center[0] - (fold - 1) * 400 - 500

        pads.rotate(-90).move((x, 2e3))

        connect(p, pads.ports["rf1"], method="circular", cross_section=cs, add_to_component=c)

    if qswitch:
        qsw = (
            c.add_ref(
                q_switch(
                    coplanar_spec=coplanar,
                    length=q_switch_length_full,
                )
            )
            .mirror_y(y=0)
            .move((-(pm_length - q_switch_length_full) / 2, 1.5 * pad_pitch))
        )

        dev_in = timelens.ports["o6"].bend_east(radius=300, add_to_component=c)

        connect(
            dev_in,
            qsw.ports["o1"].bend_south(radius=150, add_to_component=c),
            method="intersection",
            radius=150,
            routing_width=routing_width,
            add_to_component=c,
        )

        port_in = ec_top.ports["o2"]
        pad = 20
        port_in = (
            port_in.extend(taper_length, new_width=sm_width, add_to_component=c)
            .bend_right(radius=150 + pad, add_to_component=c)
            .extend(30, add_to_component=c)
            .bend_right(radius=150 + pad, add_to_component=c)
            # .extend(200, add_to_component=c)
            # .bend_left(radius=150, add_to_component=c)
        )

        connect(
            port_in,
            qsw.ports["o2"],
            method="intersection",
            radius=150,
            routing_width=routing_width,
            add_to_component=c,
        )

    else:
        route0(
            c,
            ec_top.ports["o2"].extend(taper_length, sm_width, add_to_component=c),
            timelens.ports["o6"].bend_east(add_to_component=c),
            # bend_width=0.8,
            taper_length=taper_length,
            routing_width=routing_width,
        )
        # route0(c, ec_top.ports["o1"], timelens.ports["o5"], taper_length=taper_length)

    # in
    chip_in = (
        ec_top.ports["o1"]
        .extend(taper_length + 250, sm_width, add_to_component=c)
        .bend_left(radius=150, add_to_component=c)
        # .extend(6e3, add_to_component=c)
        # .bend_left(radius=150, add_to_component=c)
    )

    midpoint = Port(
        name="midpoint", center=(-8e3, 1e3 + 800), orientation=270, width=sm_width, layer=Layers.wg
    )
    connect(
        chip_in,
        midpoint,
        method="intersection",
        radius=150,
        routing_width=routing_width,
        add_to_component=c,
    )
    chip_in1 = bent[0].ports["o1"].bend_west(add_to_component=c)
    connect(
        chip_in1,
        midpoint.flipped(),
        method="intersection",
        radius=150,
        routing_width=routing_width,
        add_to_component=c,
    )

    # between
    connect(
        bent[0].ports["o4"],
        bent[1].ports["o1"],
        method="circular",
        radius=150,
        routing_width=routing_width,
        add_to_component=c,
    )

    # out
    midpoint = Port(
        name="midpoint", center=(-8e3, 1e3 + 100), orientation=270, width=sm_width, layer=Layers.wg
    )
    start0 = bent[1].ports["o4"].bend_west(add_to_component=c)
    connect(
        start0,
        midpoint,
        method="intersection",
        radius=150,
        routing_width=routing_width,
        add_to_component=c,
    )
    start = timelens.ports["o5"]
    start = start.bend_east(radius=300, add_to_component=c)
    connect(
        start,
        midpoint.flipped(),
        method="intersection",
        radius=150,
        routing_width=routing_width,
        add_to_component=c,
    )

    # Dispersive element
    bragg_x = 0
    if version == "recycling":
        bragg_x = timelens.ports["o2"].center[0]  # -200
        bragg_mir = False

    period_span = 0.016  # 30 nm bandwidth

    bragg = c.add_ref(
        dispersive_element(
            bragg_spec=partial(
                bragg_ramped_chirped,
                period_span=period_span,
                length=1240 * (30e9 / f0),
            ),
            outcoupling="left",
        )
    )

    if bragg_mir:
        bragg.mirror_x(x=0)
    dbragg = bragg.ports["o2"].center[1] - bragg.ports["o1"].center[1]
    bragg.move(bragg.ports["o2"].center, (bragg_x, -800 - 0.5 * pad_pitch - abs(dbragg) / 2))
    out0 = timelens.ports["o2"]
    out0 = out0.bend_left(radius=200, add_to_component=c)
    connect(
        bragg.ports["o1"],
        out0,
        method="ata",
        radius=200,
        taper_length=200,
        routing_width=routing_width,
        add_to_component=c,
    )

    # Handle nonlinear waveguide coil
    coil = c.add_ref(
        invdes_coiled(
            scg,
            bias=0.1,
            same_side=-1,
            turn_side="right",
            deep_etch=True,
        )
    )

    # Coil output
    radius = 270 if scg == 1.6 else 230

    out = coil.ports["o2"]
    out = out.bend_south(radius=radius)

    coil.move((ec_bottom.ports["o4"].center[0] - out.center[0], -0.5 * pad_pitch - 300))
    connect(
        coil.ports["o2"], ec_bottom.ports["o4"], method="ata", radius=radius, add_to_component=c
    )

    # Coil input
    port = bragg.ports["o2"]
    port = port.bend_north(radius=180, add_to_component=c)
    connect(
        port,
        coil.ports["o1"],
        method="intersection",
        radius=200,
        taper_length=100,
        routing_width=routing_width,
        add_to_component=c,
    )
    # port = coil.ports["o2"]

    # Edge coupler connections
    route0(
        c,
        ec_bottom.ports["o3"].extend(taper_length, sm_width, add_to_component=c),
        bragg.ports["o4" if bragg_mir else "o3"],
        taper_length=taper_length,
    )
    route0(
        c,
        ec_bottom.ports["o2"].extend(taper_length, sm_width, add_to_component=c),
        bragg.ports["o3" if bragg_mir else "o4"],
        taper_length=taper_length,
    )

    mid = timelens.ports["o3"].copy(center=(0, -pad_pitch - 200), orientation=0)
    route0(c, timelens.ports["o3"], mid, taper_length=taper_length)
    route0(
        c,
        ec_bottom.ports["o5"].extend(taper_length, sm_width, add_to_component=c),
        mid.flipped(),
        taper_length=taper_length,
    )

    test_pulsed = None

    # Bypass ports
    if True:  # version != "recycling":
        for i in range(2) if version != "recycling" else [1]:
            if qswitch:
                port_in = ec_top.ports["o3"]
                port_in = (
                    port_in.extend(taper_length, new_width=sm_width, add_to_component=c)
                    .bend_right(radius=150, add_to_component=c)
                    .bend_right(radius=150, add_to_component=c)
                    .extend(150, add_to_component=c)
                    .bend_left(radius=150, add_to_component=c)
                )
            else:
                port_in = ec_top.ports["o3"].bend_right(radius=150)
                port_in = port_in.copy(
                    center=(
                        port_in.center[0] - 100,
                        2.2 * pad_pitch + i * 10 + (-1500 if version == "recycling" else 0),
                    ),
                    width=sm_width,
                )

            port_mid = Port(
                name=f"bypass_mid_{i + 1}",
                center=(
                    -pm_length / 2 + 230 - 600 - i * 10 + (150 if version == "recycling" else 0),
                    0,
                ),
                orientation=-90,
                width=sm_width,
                layer=Layers.wg,
            )
            port_out = Port(
                name=f"bypass_out_{i + 1}",
                center=(
                    -pm_length / 2,
                    -pad_pitch - i * 10 + (-250 + 75 if version == "recycling" else 0),
                ),
                orientation=0,
                width=sm_width,
                layer=Layers.wg,
            )

            route0(c, port_in, port_mid.flipped())
            route0(c, port_mid, port_out.flipped())

            taper_length = 200

            if version == "recycling":
                if not qswitch:
                    connect(
                        ec_top.ports["o3"].extend(taper_length, sm_width, add_to_component=c),
                        port_in.flipped(),
                        method="intersection",
                        add_to_component=c,
                    )
                connect(
                    ec_bottom.ports["o1"].extend(taper_length, sm_width, add_to_component=c),
                    port_out,
                    method="intersection",
                    add_to_component=c,
                )

    # Logos
    for x in [-1, 0, 1]:
        c.add_ref(get_cal(width=200, layer=Layers.metal1)).move((x * 15e3, 0))
        if version != "recycling" and x == -1:
            c.add_ref(get_cal(width=200, layer=Layers.metal1)).move((x * 15e3, -2925))

    # if version == "recycling" and multi:
    #     c.add_ref(get_mj(layer=Layers.wg)).move((15e3, -4000))

    return c


chips = [
    fin.add_ref(YFAv9(scg="400mW_24cm", f0=15e9)),
    fin.add_ref(YFAv9(scg="400mW_24cm", f0=30e9, qswitch=True)),
    fin.add_ref(YFAv9(scg=1.6, f0=30e9)),
    fin.add_ref(YFAv9(scg="300mW_24cm_old", f0=30e9, qswitch=True)),
]

for i, chip in enumerate(chips):
    # x = (i // 3) - .5
    # y = (i % 3) - 1
    # x = (i % 2) - .5
    x = 0
    y = i - 1.5

    chip_shift = (x * (chip_shape[0]), y * chip_shape[1])

    chip.move(chip_shift)

    fin.add_ref(marker_ebl(chip_shape=chip_shape)).move(np.array(chip_shift))

    fin.add_ref(
        marker_cross_array(
            marker_x=chip_shape[0] / 2 - 5000, marker_y=chip_shape[1] / 2 - 750, layer=Layers.wg
        )
    ).move(np.array(chip_shift))

# fin.add_ref(
#     marker_square_array(
#         marker_x=chip_shape[0]/2-500, marker_y=4*chip_shape[1]/2+500, size=10, layer=Layers.wg
#     )
# )
# fin.add_ref(
#     marker_square_array(
#         marker_x=chip_shape[0]/2-500, marker_y=4*chip_shape[1]/2+500, size=200, layer=(17,0)
#     )
# )


fin.add_ref(marker_ebl2(chip_shape=(32000, 15000)))


try:
    loss = gf.import_gds(os.path.join(GDS, "2608_loss_1550.gds"))
except RuntimeError:
    print("Could not find grating gdses. Continuing without it.")
else:
    y = 0
    x = 0
    # loss2 = loss.copy()
    # loss2.flatten()
    # loss2.remap_layers({Layers.wg: Layers.label})
    Y = np.arange(2) * 5e3
    Y -= np.mean(Y)
    for i, y in enumerate(Y):
        for j, x in enumerate([-17e3, 17e3]):
            ref = fin.add_ref(loss).move((x, y))

            for etch_layer, pad, enable in (
                (Layers.wg_doubleetch, 80, i == 0),
                (Layers.via, 60, j == 0),
            ):
                if enable:
                    fin.add_ref(
                        gf.components.rectangle(
                            size=(ref.xsize + pad, ref.ysize + pad),
                            centered=True,
                            layer=etch_layer,
                        )
                    ).move((ref.x, ref.y))
    # fin.add_ref(loss).move((x-4e3, y))
    # fin.add_ref(loss2).move((x-1e3, y))

    # # y = 8e3
    # # fin.add_ref(loss).move((x+1e3, y))
    # # fin.add_ref(loss2).move((x-1e3, y))


fin.flatten()
fin.show()
fin.write_gds(os.path.join(GDS, name + ".gds"))
