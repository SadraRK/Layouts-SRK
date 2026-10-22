import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np

import matplotlib.pyplot as plt
import gdsfactory as gf

from layout.core import GDS
from layout.core.asml import Reticle, Wafer
from layout.core.markers import calipermarker_array, marker_square_array, marker_ebl2
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.text import text

from layout.nonlinear.ppln import ppln_electrode

gf.gpdk.PDK.activate()

name = __file__.split(os.sep)[-1].split(".")[0]


@gf.cell
def ebeam_die(shape=(40e3, 30e3), name=name, chip_name="A"):
    c = gf.Component()

    # Outline
    c.add_ref(gf.components.rectangle(size=shape, centered=True, layer=Layers.outline))

    # Usable area
    inset = 5e3
    c.add_ref(
        gf.components.rectangle(
            size=(shape[0] - 2 * inset, shape[1] - 2 * inset), centered=True, layer=Layers.outline
        )
    )

    # QRs
    pitch = 5e3
    inset = 5e3

    if chip_name:
        full_name = name + "_" + chip_name
    else:
        full_name = name

    c.add_ref(
        qrcode_array(
            array_shape=((shape[0] - inset + pitch) // pitch, (shape[1] - inset + pitch) // pitch),
            array_pitch=(pitch, pitch),
            pattern_name=full_name,
            outline=True,
            layer=Layers.metal1,
            protection_layer=(17, 0),
        )
    )

    # Markers
    more_inset = 3e3
    c.add_ref(
        marker_ebl2(
            chip_shape=(shape[0] - inset - more_inset, 5e3),
            layer=Layers.metal1,
        )
    )
    if shape[1] > 20e3:
        c.add_ref(
            marker_ebl2(
                chip_shape=(shape[0] - inset - more_inset, 15e3),
                layer=Layers.metal1,
            )
        )

    # Omitted so that we don't have to cover with layer 17.
    # c.add_ref(
    #     calipermarker_array(
    #         chip_shape=(shape[0] - inset - more_inset, shape[1] - inset - more_inset),
    #         layer1=Layers.metal1,
    #     )
    # )

    # Edge lines
    for i in [1, -1]:
        c.add_ref(
            gf.components.rectangle(size=(shape[0] / 3, 2), centered=True, layer=Layers.metal1)
        ).move((0, i * shape[1] / 2))

        c.add_ref(
            gf.components.rectangle(size=(2, shape[1] / 3), centered=True, layer=Layers.metal1)
        ).move((i * shape[0] / 2, 0))

    # Text label
    lower_right = (-shape[0] / 2 + inset / 2 + more_inset / 2, -shape[1] / 2 + inset / 2)
    c.add_ref(
        text(
            text=name,
            size=20,
            layer=Layers.metal1,
            justify="center",
        )
    ).move((lower_right[0], lower_right[1] - 90))
    if chip_name:
        c.add_ref(
            text(
                text=chip_name,
                size=150,
                layer=Layers.metal1,
                justify="center",
            )
        ).move((lower_right[0], lower_right[1] - 60))
    c.add_ref(
        gf.components.rectangle(
            size=(200, 400),
            centered=True,
            layer=(17, 0),
        )
    ).move(lower_right)

    return c


fin = gf.Component(name=name)


fin.add_ref(gf.components.circle(radius=50e3, layer=Layers.outline))

shape = (40e3, 30e3)
i = 0
N = "ABCDEFG"

for x in [shape[0] / 2, -shape[0] / 2]:
    for y in [shape[1] / 2, -shape[1] / 2]:
        fin.add_ref(ebeam_die(shape=shape, chip_name=N[i])).move((x, y))
        i += 1

shape2 = (40e3, 15e3)
y0 = shape[1] + shape2[1] / 2
for y in [y0, -y0]:
    fin.add_ref(ebeam_die(shape=shape2, chip_name=N[i])).move((0, y))
    i += 1


fin.write_gds(os.path.join(GDS, f"{name}.gds"))
