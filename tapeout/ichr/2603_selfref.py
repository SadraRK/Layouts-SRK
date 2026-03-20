import numpy as np
from functools import partial

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core.markers import marker_ebl, calipermarker, calipermarker_array
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, bend_towards, route0, extend
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode, add_coordinate_qrcode, qrcode_array

from layout.components.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_cross_section
from layout.components.bragg import ramped_chirped_bragg, dispersive_element
from layout.components.couplers import crossing, y_junction, directional_coupler, directional_coupler_straight, crossing_tapered
from layout.components.modulators import am_pm_pm, pm_pm, pm_pm_trap, q_switch, am_bent, am_bent_qswitch_test
from layout.components.resonators import racetrack, ring_point
from layout.components.gratings import grating, test_grating
from layout.components.ppln import ppln_electrode_2layer, ppln_electrode

import gdsfactory as gf
gf.gpdk.PDK.activate()

version = 1
name = __file__.split("/")[-1].split(".")[0] #+ f".v{version}"
print(name)

@gf.cell
def selfref(
    length=2e4,
    poling_length=5e3,
    poling_period=4.368020,
    poling_chirp=0,
    width=1.6,
):
    c = gf.Component()

    c.add_ref(
        ppln_electrode(
            period=poling_period,
            length=poling_length,
            chirp=poling_chirp,
        )

    )

    return c


fin = gf.Component("TOP")
fname = name
fname_out = "gds/" + fname + ".gds"

# Pattern outline
shape = (2e4, 3e4)
fin.add_ref(gf.components.rectangle(size=(shape[0] - 1e4, shape[1] - 1e4), centered=True, layer=(0,0)))
fin.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(0,0)))

# Markers and QRs
fin.add_ref(qrcode_array(
    array_size=(4,8),
    array_pitch=(3e3,2.5e3),
    array_offset=(-3e3/4,0),
    scale=5,
    pattern_name=fname, # + "\nlayer=bot",
    layer=Layers.poleelectrode,
))
fin.add_ref(calipermarker_array(marker_x=5000, marker_y=10000, layer1=Layers.wg, layer2=None))


gf.kcl.dbu = 0.0001    # .1 nm precision required by PDK
fin.write_gds(fname_out)