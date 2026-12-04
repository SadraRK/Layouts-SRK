import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np

import matplotlib.pyplot as plt
import gdsfactory as gf

from layout.core import GDS, start_tapeout
from layout.core.asml import Reticle, Wafer
from layout.core.markers import marker_caliper_array, marker_square_array, marker_ebl
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.text import text

from layout.nonlinear.ppln import ppln_electrode

name = start_tapeout(__file__)


def ebeam_die(shape=(40e3, 30e3), name=name, chip_name="A"):
    if chip_name:
        full_name = name + "_" + chip_name
    else:
        full_name = name

    c = gf.Component(full_name)

    # Outline
    c.add_ref(gf.components.rectangle(size=shape, centered=True, layer=Layers.outline))

    # Usable area
    inset = 5e3
    c.add_ref(
        gf.components.rectangle(
            size=(shape[0] - 2 * inset, shape[1] - 2 * inset), centered=True, layer=Layers.outline
        )
    )
    c.add_ref(
        gf.components.rectangle(
            size=(shape[0] - 2 * inset, shape[1] - 2 * inset),
            centered=True,
            layer=Layers.apolemapping,
        )
    )
    c.add_label(
        text=full_name,
        position=(0, 0),
        layer=(40, 1),
    )

    # QRs
    pitch = 5e3
    inset = 5e3

    c.add_ref(
        qrcode_array(
            array_shape=((shape[0] - inset + pitch) // pitch, (shape[1] - inset + pitch) // pitch),
            array_pitch=(pitch, pitch),
            pattern_name=full_name,
            outline=True,
            layer=Layers.apolemarker,
            protection_layer=(17, 0),
        )
    )

    # Markers
    more_inset = 3e3
    c.add_ref(
        marker_ebl(
            chip_shape=(shape[0] - inset - more_inset, 5e3),
            layer=Layers.apolemarker,
        )
    )
    if shape[1] > 20e3:
        c.add_ref(
            marker_ebl(
                chip_shape=(shape[0] - inset - more_inset, 15e3),
                layer=Layers.apolemarker,
            )
        )

    # Omitted so that we don't have to cover with layer 17.
    # c.add_ref(
    #     marker_caliper_array(
    #         chip_shape=(shape[0] - inset - more_inset, shape[1] - inset - more_inset),
    #         layer1=Layers.apolemarker,
    #     )
    # )

    # Edge lines
    for i in [1, -1]:
        c.add_ref(
            gf.components.rectangle(size=(shape[0] / 3, 2), centered=True, layer=Layers.apolemarker)
        ).move((0, i * shape[1] / 2))

        c.add_ref(
            gf.components.rectangle(size=(2, shape[1] / 3), centered=True, layer=Layers.apolemarker)
        ).move((i * shape[0] / 2, 0))

    # Text label
    lower_right = (-shape[0] / 2 + inset / 2 + more_inset / 2, -shape[1] / 2 + inset / 2)
    c.add_ref(
        text(
            text=name,
            size=20,
            layer=Layers.apolemarker,
            justify="center",
        )
    ).move((lower_right[0], lower_right[1] - 90))
    if chip_name:
        c.add_ref(
            text(
                text=chip_name,
                size=150,
                layer=Layers.apolemarker,
                justify="center",
            )
        ).move((lower_right[0], lower_right[1] - 60))
    c.add_ref(
        gf.components.rectangle(
            size=(400, 200),
            centered=True,
            layer=(17, 0),
        )
    ).move(lower_right)

    if True:  # Output all die
        c.write_gds(os.path.join(GDS, f"{full_name}.gds"), with_metadata=False)

    return c


@gf.cell()
def ppln_test():
    c = gf.Component()

    period_ = [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5]  # 8
    duty_ = [0.3, 0.4, 0.5, 0.6]
    # electrode_gap_ = 12.5
    electrode_support_y_ = [32, 64]

    X = np.arange(4) * 1200.0
    X -= np.mean(X)
    Y = np.arange(16) * 500.0
    Y -= np.mean(Y)

    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            # electrode_tip_aspect = 2
            electrode_support_y = electrode_support_y_[(j // len(period_)) % len(period_)]
            duty = duty_[i % len(duty_)]
            period = period_[j % len(X)]
            c.add_ref(
                ppln_electrode(
                    period=period,
                    outer_gap=electrode_support_y,
                    # electrode_tip_aspect=electrode_tip_aspect,
                    # electrode_gap=electrode_gap,
                    electrode_tip_aspect=15 if electrode_support_y == 64 else 1,
                    duty_cycle=duty,
                    range_x=(0, 1e3),
                    name=f"Dev {i}, {j}\nperiod={period}\nduty={duty}\ngap={electrode_support_y}",
                )
            ).move((x - 400, y))

    return c


for case in ["2um", "10um", "400", "800"]:
    this_name = name + "_" + case
    fin = gf.Component(name=this_name)

    fin.add_ref(gf.components.circle(radius=50e3, layer=Layers.outline))

    shape = (40e3, 30e3)
    i = 0
    N = "ABCDEFG"

    for x in [shape[0] / 2, -shape[0] / 2]:
        for y in [shape[1] / 2, -shape[1] / 2]:
            fin.add_ref(ebeam_die(shape=shape, name=this_name, chip_name=N[i])).move((x, y))
            i += 1

    shape2 = (40e3, 15e3)
    y0 = shape[1] + shape2[1] / 2
    for y in [y0, -y0]:
        fin.add_ref(ebeam_die(shape=shape2, name=this_name, chip_name=N[i])).move((0, y))
        i += 1

    if case == "10um":
        for s in [-1, 1]:
            for x, y in [(22.5, -35), (42.5, 0), (22.5, 35)]:
                fin.add_ref(ppln_test()).move((s * x * 1e3, y * 1e3))

    fin.write_gds(os.path.join(GDS, f"{this_name}.gds"), with_metadata=False)
