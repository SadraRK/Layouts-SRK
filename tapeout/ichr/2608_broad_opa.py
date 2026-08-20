import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.routing import connect, bend_circular
from layout.core.logos import get_mj, get_alp
from layout.core.ports import Port

from layout.components.pdk import load_component
from layout.components.resonators import racetrack
from layout.components.testing import test_grating
from layout.components.couplers import directional_coupler_straight
from layout.components.interferometers import mzi
from layout.components.coiled import coiled
from layout.components.ppln import ppln_electrode


### Setup and fiducials

name = __file__.split("/")[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

fin.add_ref(gf.components.rectangle(size=(20e3, 20e3), centered=True, layer=(0, 0)))
fin.add_ref(gf.components.rectangle(size=(20e3, 4e3), centered=True, layer=(0, 0))).move((0, -8e3))
fin.add_ref(gf.components.rectangle(size=(20e3, 15e3), centered=True, layer=(0, 0))).move((0, 2.5e3))
fin.add_ref(gf.components.rectangle(size=(30e3, 30e3), centered=True, layer=(0, 0)))

fin.add_ref(
    calipermarker_array(
        (20e3, 20e3),
        layer1=Layers.poleelectrode,
        layer2=Layers.polewindow,
    )
)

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
            period=p,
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
        fin.add_ref(wg_ec(width=2)).move((0, y))





try:
    footprint = gf.import_gds("gds/20260809_broadband_SHG.gds")
    fin.add_ref(footprint)
except:
    print("Could not find footprint gds/20260809_broadband_SHG.gds. Continuing without it.")




fin.write_gds(f"gds/{name}.gds")
