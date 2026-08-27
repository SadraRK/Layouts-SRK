import numpy as np
from functools import partial

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core import GDS
from layout.core.markers import marker_ebl
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, bend_towards, route0, extend
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode, add_coordinate_qrcode

from layout.electrooptics.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_crosssection
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.couplers import crossing, y_junction, directional_coupler, directional_coupler_straight, crossing_tapered
from layout.electrooptics.modulators import am_pm_pm, pm_pm, am_bent
from layout.electrooptics.weaving import pm_pm_trap, q_switch, am_bent_qswitch_test
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point
from layout.coupling.grating import grating, grating_loopback

import gdsfactory as gf

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

data = [
    ("2511_inspired_poling_v7",     ((0, 8), (-1, 1)), (5e3, 14e3), (0, -500)),
    ("2511_inspired_poling_sqz_v7", ((-4, 4), (-1, 1)), (5e3, 6e3), (0, -250)),
]

def qrcode_array(data):
    c = gf.Component(name="qr_" + data[0])

    sx, sy = data[3]
    dx, dy = data[2]
    rx, ry = data[1]

    # for x in np.arange(-2.5, 3, 2):
    #     for y in np.arange(-1, 2, 2):
    for x in np.arange(rx[0], rx[1]+1, 1):
        for y in np.arange(ry[0], ry[1]+1, 1):
            X, Y = (x*dx + sx, y*dy + sy)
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