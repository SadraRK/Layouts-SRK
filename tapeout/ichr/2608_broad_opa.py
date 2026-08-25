import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.paths import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.routing import connect, bend_circular
from layout.core.logos import get_mj, get_alp
from layout.core.ports import Port
from layout.core.text import text


from layout.components.pdk import load_component
from layout.components.resonators import racetrack
from layout.components.testing import grating_sweep
from layout.components.couplers import directional_coupler_straight, directional_coupler_rotated
from layout.components.interferometers import mzi
from layout.components.coiled import coiled
from layout.components.ppln import ppln_electrode
from layout.components.interferometers import mzi, unbalance_fsr
from layout.components.tapered import tapered_fiber_3d, tapered_fiber_coupler, tapered_fiber_device, tapered_fiber_linear


### Setup and fiducials

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

fin.add_ref(gf.components.rectangle(size=(20e3, 20e3), centered=True, layer=(0, 0)))
fin.add_ref(gf.components.rectangle(size=(30e3, 30e3), centered=True, layer=(0, 0)))

# fin.add_ref(
#     calipermarker_array(
#         (20e3, 20e3),
#         layer1=Layers.poleelectrode,
#         layer2=Layers.polewindow,
#     )
# )

# Global
fin.add_ref(
    calipermarker_array(
        (24e3, 28e3),
        layer1=Layers.wg,
        layer2=None,
        arm_length=100,
    )
).move((0, 0))


for y, h in zip([-8e3, 2.5e3], [4e3, 13e3]):
    fin.add_ref(gf.components.rectangle(size=(20e3, h), centered=True, layer=(0, 0))).move((0, y))

    # Dice
    fin.add_ref(
        calipermarker_array(
            (20e3, h+1e3),
            layer1=Layers.wg,
            layer2=None,
            arm_length=100,
        )
    ).move((0, y))

    # Align
    fin.add_ref(
        calipermarker_array(
            (20e3-4e3, h-1e3),
            layer1=Layers.wg,
            layer2=None,
            arm_length=75,
        )
    ).move((0, y))

@gf.cell
def wg_ec(width=1.6, length=18e3, ec_width=3, ec_length=1e3, ec_taper=500):
    c = gf.Component()

    for i in range(2):
        p = Port(
            name=f"o{i+1}",
            center=(0,0),
            orientation=180*i,
            width=width,
            layer=Layers.wg
        )

        p = p.extend(length/2, add_to_component=c)
        p = p.extend(ec_taper, new_width=ec_width, add_to_component=c)
        p = p.extend(ec_length, add_to_component=c)

    return c


# Test electrodes
for j, L in enumerate([2e3, 10e3, 16e3]):
    y0 = 0.
    x0 = [-8e3, -2e3, -8e3][j]
    if j == 2:
        y0 = 300.
    for i, y in enumerate(-6400 + 600*np.arange(4)):
        p = 3.5 + i*.5

        fin.add_ref(ppln_electrode(
            period=None,
            range_x=L,
            name=f"test_{3*i + j}",
            label_text=dict(
                name=f"test_{3*i + j}",
                period=p,
            )
        )).move(
            (x0, y0+y)
        )


# Adaptive region boxes
LL = [16e3, 10e3, 2e3]
y0 = 10e3-2e3
y = y0

for i in range(5):

    for j in range(3):
        L = LL[j]
        x0 = -8e3
        x = x0 + L/2

        for k in range(4):
            y -= 300
            if i != 3 or j == 0:
                fin.add_ref(gf.components.rectangle(size=(L, 300), centered=True, layer=(0, 0))).move((x, y))


# Broadband OPA
lambdas = [1520, 1550, 1580, 1610]
# lambdas = [1530, 1550, 1570, 1590]
# widths = [1.75, 1.85, 1.95]
widths = [1.7, 1.8, 1.9, 2.0]

# YY2 = np.array([0, 3600, 7200, 8400]) - 1300

def make_text(label, y):
    t = text(
        text=label,
        size=25,
        layer=Layers.label,
        justify="center",
    )
    fin.add_ref(t).move((-8.25e3, y-50))
    fin.add_ref(t).move((8.25e3, y-50))

for j in range(4):
    L = LL[0]
    x0 = -8e3
    x = x0 + L/2

    y = y0 - (j) * 3600

    for k in range(4):
        y -= 300

        opa = dict(
            width=widths[j],
            cladding="Air",
            etch=.4,
            lambda1=lambdas[k],
        )

        fin.add_ref(
            ppln_electrode(
                range_x=L,
                period=None,
                name=f"opa_{j}_{k}",
                label_text=opa,
            )
        ).move((x0, y))
        fin.add_ref(wg_ec(width=widths[j])).move((0, y))
        make_text(f"opa_{j}_{k}\nwl={lambdas[k]}nm\nw={widths[j]}um\nl={16}mm", y)

        if j != 3:
            # y2 = (YY2[k] + 600.*j)
            y2 = y - 1200

            fin.add_ref(
                ppln_electrode(
                    range_x=10e3,
                    period=None,
                    name=f"opa2_{j}_{k}",
                    label_text=opa,
                )
            ).move((-8e3, y2))
            fin.add_ref(wg_ec(width=widths[j])).move((0, y2))
            make_text(f"opa_{j}_{k}\nwl={lambdas[k]}nm\nw={widths[j]}um\nl={10}mm", y2)

# Broadband OPO
cases = [
    (1310, 1829, 1.6),  # 780
    (1550, 1550, 1.6),  # 780
    (1550, 2036, 1.0),  # 880
]

for j in range(3):
    L = LL[2]
    x0 = -8e3
    x = x0 + L/2

    y = y0 - (j+1) * 3600 + 1200

    for k in range(4):
        y -= 300

        case_ = cases[j]

        opo = dict(
            width=case_[2],
            cladding="Air",
            etch=.4,
            lambda1=case_[0]+30*(k-1),
            lambda2=case_[1],
        )

        fin.add_ref(
            ppln_electrode(
                range_x=L,
                period=None,
                name=f"opo_{j}_{k}",
                label_text=opo,
            )
        ).move((x0, y))

# Tapered fiber sqz
y = y0 - 4 * 3600

lambdas = [1520, 1550, 1580, 1610]

tapers = {
    "100:NIR:NL" : partial(load_component, "taperedfiber/ln100", "tf_1300+1550nm_coopt_f494_TE.json"),
    "100:VIS:NL" : partial(load_component, "taperedfiber/ln100", "tf_780nm_f206_TE.json"),
    "250:NIR:NL" : partial(load_component, "taperedfiber/ln250", "tf_1300+1550nm_coopt_f200_TE.json"),
    "100:NIR:L" : partial(tapered_fiber_linear, width1=.98, width2=.2, length=45, taper_length=10),
    "100:VIS:L" : partial(tapered_fiber_linear, width1=.5, width2=.2, length=70),
    "250:NIR:L" : partial(tapered_fiber_linear, width1=.68, width2=.2, length=65, taper_length=40),
}
couplers = {
    key: partial(
        tapered_fiber_coupler,
        tapered_fiber_spec=partial(
            tapered_fiber_3d,
            taper_spec=spec,
        ),
        label=key,
    )
    for key, spec in tapers.items()
}

for j in range(3):
    L = LL[j]
    x0 = -8e3
    x = x0 + L/2

    for k in range(4):
        y -= 300

        tapered = dict(
            width=2,    # I think loss matters more than sqz gain, so keeping larger.
            cladding="SiO2",
            etch=.4,
            lambda1=lambdas[k],
        )

        # if i != 3 or j == 0:
        #     # fin.add_ref(gf.components.rectangle(size=(L, 300), centered=True, layer=(0, 0))).move((x, y))
        fin.add_ref(
            ppln_electrode(
                range_x=L,
                period=None,
                name=f"tapered_{j}_{k}",
                label_text=tapered,
            )
        ).move((x0, y))
        # TODO tapered.
        # fin.add_ref(wg_ec(width=2)).move((0, y))
        fin.add_ref(
            tapered_fiber_device(
                tapered_fiber_spec2=partial(
                    couplers["250:NIR:NL"],
                    label2=f"{lambdas[k]}:{L/1e3:.0f}",
                ),
                chip_length=20e3,
                tapered_fiber_angle=7,
            )
        ).rotate(180).move((0, y))
        make_text(f"sqz_{j}_{k}\nwl={lambdas[k]}\nw={2}umnm\nl={int(L//1e3)}mm", y)



try:
    y = -12e3
    x = 1000
    horz = gf.import_gds(os.path.join(GDS, "2608_yfa_duv_horz.gds"))
    loss = gf.import_gds(os.path.join(GDS, "2608_loss.gds"))
    loss2 = loss.copy()
    loss2.flatten()
    # loss2.remap_layers({Layers.label: Layers.wg})
    loss2.remap_layers({Layers.wg: Layers.label})
    fin.add_ref(horz).move((x+1e3, y))
    fin.add_ref(loss).move((x-4e3, y))
    fin.add_ref(loss2).move((x-6e3, y))

    y = 10e3-500
    fin.add_ref(horz).move((x+1e3, y))
    fin.add_ref(loss).move((x-4e3, y))
    fin.add_ref(loss2).move((x-6e3, y))
except:
    print("Could not find grating gdses. Continuing without it.")


# OPOs
from layout.components.opos import opo, mux_rep

L_unbalance_um = unbalance_fsr(0.02, 1.3)
x0 = -7e3

def make_ec(port, add_to_component, dy=0, chip_edge=10e3, routing_width=0.8):
    # p = port.copy(width=1.6)
    port = port.extend(20, new_width=0.8, add_to_component=add_to_component)
    if dy != 0:
        port_ = port.extend(100).translated((0, dy))

        connect(
            port_.flipped(), port, method="circular",
            add_to_component=add_to_component,
            routing_width=routing_width,
        )

        port = port_

    if port.orientation == 0:
        distance = (chip_edge - 1e3) - port.center[0]
    elif port.orientation == 180:
        distance = (chip_edge - 1e3) + port.center[0]
    else:
        raise ValueError("Port orientation must be 0 or 180 for edge coupler.")
    p = port.extend(distance) #, new_width=1)

    connect(
        p.flipped(), port, method="ata",
        add_to_component=add_to_component,
        routing_width=routing_width,
    )

    p = p.extend(500, new_width=3, add_to_component=add_to_component)
    p = p.extend(1e3, add_to_component=add_to_component)


cases = [
    (1310, 1829, 1.6),  # 780
    (1550, 1550, 1.6),  # 780
    (1550, 2036, 1.0),  # 880
]

cases = [
    {
        "lambda1": 1310,
        "lambda2": 1829,
        "pump" : 780,
        "width": 1.6,
        "radius" : 10,  # shooting for .1 dB / turn signal, 1 dB / turn idler
        "dc" : "dc_1300nm_magic_f460_TE.json",
        "mux" : "mux_780+1300nm_f600_TE.json",
    },
    {
        "lambda1": 1550,
        "lambda2": 1550,
        "pump" : 780,
        "width": 1.6,
        "radius" : 20,  # Don't suppress modes.
        "dc" : "dc_1550nm_magic_f533_TE.json",
        "mux" : "mux_780+1550nm_f600_TE.json",
    },
    {
        "lambda1": 1550,
        "lambda2": 2036,
        "pump" : 880,
        "width": 1.0,
        "radius" : 12,  # shooting for .1 dB / turn signal, 1 dB / turn idler
        "dc" : "dc_1550nm_magic_f533_TE.json",
        "mux" : "mux_980+1550nm_f600_TE.json",
    },
]


for i in range(3):
    y = i * -3600 + 10e3 - 2e3 - 2400

    case = cases[i]

    mux_spec = partial(
        # directional_coupler_rotated,
        # coupler_spec=partial(
            load_component,
            "ln600/etch400/cladAir/",
            case["mux"],
            bias_width=0,
        # )
    )
    dc_spec = partial(
        # directional_coupler_rotated,
        # coupler_spec=partial(
            load_component,
            "ln600/etch400/cladAir/",
            case["dc"],
            bias_width=0,
        # )
    )

    mux = fin.add_ref(mux_spec()).move((x0, y-200))
    dc = fin.add_ref(dc_spec()).move((x0, y-250))

    # DY = [0, 10, 0, 10]
    ports = ["o1", "o2", "o3", "o4"]
    dy = 5

    for dev in [mux, dc]:
        for i, p in enumerate(ports):
            if dev.ports[p].center[1] < dev.center[1]:
                s = -1
            else:
                s = 1

            make_ec(dev.ports[p], add_to_component=fin, dy=dy * s)

    for j in range(4):
        y -= 300

        dev = fin.add_ref(
            opo(
                mux_wg_spec=partial(
                    mux_rep,
                    mux_spec=mux_spec,
                    length=2e3,
                    width=case["width"],
                ),
                coupler_spec=partial(
                    mzi,
                    coupler_spec=dc_spec,
                    arrangement="horizontal-1arm",
                    unbalance_length=L_unbalance_um,
                ),
                radius=case["radius"],
            )
        ).rotate(180).move((x0, y))

        for p in dev.ports:
            make_ec(p, add_to_component=fin)

        make_text(f"opo_{j}_{i}\nwl={case['lambda1']+30*(j-1)}nm\npump={case['pump']}nm\nw={case['width']}um\nl={2}mm", y-50)



# print(unbalance_fsr(0.05, 1.3))
print(unbalance_fsr(0.01, 1.3))



try:
    footprint = gf.import_gds(os.path.join(GDS, "20260809_broadband_SHG.gds"))
    fin.add_ref(footprint)
except:
    print("Could not find footprint gds/20260809_broadband_SHG.gds. Continuing without it.")




fin.write_gds(os.path.join(GDS, f"{name}.gds"))
