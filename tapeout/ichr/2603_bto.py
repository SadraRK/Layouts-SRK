import os
import sys
from functools import partial

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS
from layout.core.qrcodes import add_coordinate_qrcode
from layout.coupling.grating import grating, grating_loopback
from layout.resonators.rings import ring_point

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)


@gf.cell
def grating_tests(array_pitch):
    c = gf.Component()

    dx = 2600
    dy = 500
    dd = 500
    ddx = 10

    bias = np.linspace(-0.2, 0.1, 4, endpoint=True)
    gap_options = np.linspace(0.4, 1.8, 15, endpoint=True)

    for i in range(4):
        for j in range(15):
            for k in range(4):
                dev = "dev " + str(i) + ", " + str(j) + ", " + str(k)

                x = i * dx + k * dd + j * ddx - 4600 - 400 + 200
                y = j * dy + 300 - 3000 - 860 + 10

                # I = k + 4 * i
                # J = j

                # reduce_etaloning = (j // y_reduce_etaloning) == 0
                reduce_etaloning = False

                j -= 1

                if ((j == 0 or j == 6 or j == 12) and k == 0) or ((j == 3 or j == 9) and k == 3):
                    add_coordinate_qrcode(c, (x, y), pattern_name="BTO_v1", scale=4.5)

                j += 1

                dev = c.add_ref(
                    grating_loopback(
                        grating_spec=partial(grating, bias_period=bias[i], bias_gap=bias[k]),
                        device_spec=partial(
                            ring_point, metal=False, radius=130, bus_length=60, gap=gap_options[j]
                        ),
                        reduce_etaloning=reduce_etaloning,
                        label=f"{dev}\n\ngrating\nbias_period={bias[i]:.2f}\nbias_gap={bias[k]:.2f}\n\nring\ngap={gap_options[j]:.2f}",
                    )
                )
                dev.move((x, y))

    return c


fnames = [
    os.path.join(GDS, "Yue_BTO_260304_Euler.gds"),
]

fnames_out = [
    os.path.join(GDS, "Yue_BTO_260304_Euler_ichr_edit.gds"),
]

for i, (fname, fname_out) in enumerate(zip(fnames, fnames_out)):
    fin = gf.Component("BASE")

    old = gf.import_gds(fname)

    fin.add_ref(old).rotate(90)

    new = gf.Component("grating_tests")

    new.add_ref(grating_tests(array_pitch=(600, 436.88)))

    layer_conversion = [
        ((10, 0), (2, 0)),
        ((13, 0), (2, 0)),
        ((10, 1), (2, 1)),
        ((1, 0), (11, 0)),
        ((1, 1), (11, 1)),
    ]

    # Take layer 0/0 from new, and put it in fin as layer 1/1. Also take care of labels
    for old_layer, new_layer in layer_conversion:
        for old_polygon in new.get_polygons(by_spec=old_layer):
            fin.add_polygon(old_polygon, layer=new_layer)
        for old_label in new.get_labels(layer=old_layer):
            fin.add_label(
                text=old_label.text,
                position=old_label.origin,
                layer=new_layer,
                anchor=old_label.anchor,
            )

    fin.write_gds(fname_out, precision=1e-10)
