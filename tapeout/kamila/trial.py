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

def eo_coefficient_mzi(length=1e4, pad_pitch=1350):
    c = gf.Component()

    # 1. Create the Active Arm (with Electrode Pads)
    active_arm = c.add_ref(coplanar(length=length, sides=[-1, 1]))

    # 2. Add Splitter and Combiner
    dc_in = c.add_ref(directional_coupler())
    dc_out = c.add_ref(directional_coupler())

    # Position couplers relative to your active arm
    dc_in.move((-length/2 - 500, 0))
    dc_out.move((length/2 + 500, 0))

    # 3. Route the Active Arm (e.g., Upper Arm)
    route0(c, dc_in.ports["o3"], active_arm.ports["ul"])
    route0(c, active_arm.ports["ur"], dc_out.ports["o2"])

    # 4. Route the Passive Reference Arm (e.g., Lower Arm, bent away to clear pads)
    # Use bend_south/route0 to pull the lower arm away from the active_arm's RF fields

    return c

chip = gf.Component("TOP")
fname_out = os.path.join(GDS, "trial" + ".gds")