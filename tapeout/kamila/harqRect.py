import numpy as np
from functools import partial
import tqdm

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core import GDS
from layout.core.markers import marker_ebl, calipermarker, calipermarker_array
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, bend_towards, route0, extend
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode, add_coordinate_qrcode, qrcode_array

from layout.electrooptics.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_crosssection
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.couplers import crossing, y_junction, directional_coupler, directional_coupler_straight, crossing_tapered
from layout.electrooptics.modulators import am_pm_pm, pm_pm, am_bent
from layout.electrooptics.weaving import pm_pm_trap, q_switch, am_bent_qswitch_test
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point
from layout.coupling.grating import grating, grating_loopback
from layout.nonlinear.ppln import ppln_electrode_2layer, ppln_electrode

import gdsfactory as gf
gf.gpdk.PDK.activate()

version = 1
name = __file__.split(os.sep)[-1].split(".")[0]
shape = (70, 750) # where we will cleave (boundaries at +/- 7500)


chip = gf.Component("TOP")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")


# Pattern outline
for i in range(5):
    cell_ref = chip.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(i,0)))
    cell_ref.move((i*200, 0))

chip.center = (0,0)


# base_period = 4.235562
# wg_width = 1.2

# rows = 5
# cols = 6
# dy = 3000
# dx = 2000
# stagger = 100



# dev.center = (0,0)
# chip.add_ref(dev)


print("writing")
chip.write_gds(fname_out)
print("wrote")