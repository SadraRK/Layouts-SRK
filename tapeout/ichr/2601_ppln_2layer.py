import numpy as np
from functools import partial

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
from layout.nonlinear.ppln import ppln_electrode_2layer

import gdsfactory as gf

version = 2
name = __file__.split(os.sep)[-1].split(".")[0] + f".v{version}"
print(name)


c = gf.Component("FIN")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")

# Pattern outline
c.add_ref(gf.components.rectangle(size=(1e4, 2e4), centered=True, layer=(0,0)))
c.add_ref(gf.components.rectangle(size=(2e4, 3e4), centered=True, layer=(0,0)))

# Markers and QRs
c.add_ref(qrcode_array(
    array_size=(4,8),
    array_pitch=(3e3,2.5e3),
    array_offset=(-3e3/4,0),
    scale=5,
    pattern_name=fname + "\nlayer=bot",
    layer=Layers.poleelectrode,
))
c.add_ref(qrcode_array(
    array_size=(4,8),
    array_pitch=(3e3,2.5e3),
    array_offset=(3e3/4,0),
    scale=5,
    pattern_name=fname + "\nlayer=top",
    layer=Layers.poleelectrodetop,
))
c.add_ref(calipermarker_array(marker_x=5000, marker_y=10000, layer1=Layers.poleelectrode, layer2=Layers.poleelectrodetop))

# PPLN
X = np.arange(-5e3, 5e3+1, 1500)
# X = np.arange(-10e3, 10e3+1, 1500)
X -= np.mean(X)
X -= 500
Y = np.arange(32.) * 625
Y -= np.mean(Y)

# gap =


# period_ = [3, 4, 5, 6]
period_ = [3, 3.5, 4, 4.5, 5, 5.5, 6]
duty_ = [.3, .4, .5, .6]
electrode_gap_ = [4, 6, 8, 12.5]
# electrode_tip_aspect_ = [1] * 7 + [10] * 7

# for

for i, x in enumerate(X):
    for j, y in enumerate(Y):
        electrode_tip_aspect = 2
        electrode_gap = electrode_gap_[(j // len(electrode_gap_)) % len(electrode_gap_)]
        duty = duty_[j % len(duty_)]
        period = period_[i % (len(X)//2)]
        c.add_ref(
            ppln_electrode_2layer(
                period=period,
                electrode_tip_aspect=electrode_tip_aspect,
                electrode_gap=electrode_gap,
                duty_cycle=duty,
                range_x=(0, 1e3),
                name=f"Dev {i}, {j}\nperiod={period}\nduty={duty}\ngap={electrode_gap}"
            )
        ).move((x, y))
# c.add_ref(
#     ppln_electrode(

#     )
# )


c.write_gds(fname_out, tolerance=1e-10)