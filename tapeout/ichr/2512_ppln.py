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


c = gf.Component("FIN")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")

c.add_ref(gf.components.circle(radius=100/2*1e3, layer=(0,0)))
c.add_ref(gf.components.rectangle(size=(50e3, 50e3), centered=True, layer=(0,0)))
c.add_ref(gf.components.rectangle(size=(40e3, 40e3), centered=True, layer=(0,0)))


@gf.cell
def ppln_placeholder(size, name="ppln", index=0, ppln_type="1550SHG", width=2):
    c = gf.Component()
    c.add_ref(gf.components.rectangle(size=size, centered=True, layer=(32, 0)))
    c.add_label(f"{name}_{index}\nk={ppln_type}\nw={width}", position=(0,0), layer=(32, 1))
    return c

@gf.cell
def tushar():
    name = "sqz_array"
    c = gf.Component()
    size = (42e3, 17e3)
    c.add_ref(gf.components.rectangle(size=size, centered=True, layer=(1, 0)))
    c.add_label(name, position=(0,0), layer=(1, 1))
    return c


@gf.cell
def meter():
    name = "meter_ppln"
    c = gf.Component()
    size = (42e3, 7e3)
    c.add_ref(gf.components.rectangle(size=size, centered=True, layer=(1, 0)))
    c.add_label(name, position=(0,0), layer=(1, 1))

    Y = np.arange(25.) * .2e3
    Y -= Y.mean()

    for i, y in enumerate(Y):
        c.add_ref(ppln_placeholder((40e3, 100), name, i)).move((0, y))


    return c


@gf.cell
def pulsepump():
    c = gf.Component()
    size = (40e3, 16e3)
    c.add_ref(gf.components.rectangle(size=size, centered=True, layer=(1, 0)))
    c.add_label("pulse pump", position=(0,0), layer=(1, 1))



    # Column 1:
    # for i in I:
    #     c.add_ref(gf.components.rectangle(size=(40e3, 100), centered=True, layer=(32, 0))).move((0, i))

    # Column 2:


    # Column 3:


    return c


c.add_ref(meter()).move((0, 20e3-3.5e3))
c.add_ref(tushar()).move((0, 20e3-7e3-17e3/2))
c.add_ref(pulsepump()).move((0, -20e3+16e3/2))


i = 0

c.write_gds(fname_out, tolerance=1e-10)