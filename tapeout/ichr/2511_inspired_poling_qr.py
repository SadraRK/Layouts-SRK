import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import add_coordinate_qrcode

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

data = [
    ("2511_inspired_poling_v7", ((0, 8), (-1, 1)), (5e3, 14e3), (0, -500)),
    ("2511_inspired_poling_sqz_v7", ((-4, 4), (-1, 1)), (5e3, 6e3), (0, -250)),
]


def qrcode_array(data):
    c = gf.Component(name="qr_" + data[0])

    sx, sy = data[3]
    dx, dy = data[2]
    rx, ry = data[1]

    # for x in np.arange(-2.5, 3, 2):
    #     for y in np.arange(-1, 2, 2):
    for x in np.arange(rx[0], rx[1] + 1, 1):
        for y in np.arange(ry[0], ry[1] + 1, 1):
            X, Y = (x * dx + sx, y * dy + sy)
            add_coordinate_qrcode(
                c,
                (X, Y),
                pattern_name=data[0],
                layer=Layers.poleelectrode,
                scale=5,
            )
            add_coordinate_qrcode(
                c,
                (X - 1000, Y),
                pattern_name=data[0],
                layer=Layers.poleelectrode,
                scale=2.5,
            )
            add_coordinate_qrcode(
                c,
                (X + 1000, Y),
                pattern_name=data[0],
                layer=Layers.poleelectrode,
                scale=10,
            )

    return c


for data_item in data:
    # fin = gf.Component(name="QR")
    c = qrcode_array(data_item)
    # fin.add_ref(c)
    c.show()
    c.write_gds(os.path.join(GDS, data_item[0] + "_qr.gds"), precision=10e-10)
