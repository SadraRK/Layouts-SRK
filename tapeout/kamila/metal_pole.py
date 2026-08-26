import numpy as np
from functools import partial
import tqdm

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core import GDS
from layout.core.markers import marker_ebl, calipermarker, calipermarker_array, marker_cross_array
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
from layout.nonlinear.ppln import ppln_electrode_2layer, ppln_electrode_metal, pad_electrode_metal, ppln_electrode

import gdsfactory as gf
gf.gpdk.PDK.activate()

version = 1
name = __file__.split(os.sep)[-1].split(".")[0]
shape = (0.6e4, 0.6e4) # where we will cleave (boundaries at +/- 7500)


chip = gf.Component("TOP")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")

# Pattern outline
chip.add_ref(gf.components.rectangle(size=(shape[0] + 0.5e4, shape[1] + 0.5e4), centered=True, layer=(0,0)))
chip.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(0,0)))
chip.add_ref(marker_cross_array(shape[0]/2,shape[1]/2))
#     def marker_cross(center = (0,0), arm_length = 150, arm_width = 2, layer = Layers.globalmarker, label = None):

# chip.add_ref(calipermarker_array(chip_shape=(shape[0]-500, shape[1]+500), layer1=Layers.wg, layer2=(100,0)))

base_period = 4.5
wg_width = 1.2

rows = 19
cols = 3
dy = 280
dx = 1600
stagger = 0

dev = gf.Component("device array")
device_refs = [] # List to track all placed devices

for row in range(rows):
    for col in range(cols):
        rect_duty = (0.5 + 0.05 * col)
        cell_name = f"D({row},{col})_duty={rect_duty}"

        if row == 0:
            device_cell = pad_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row%2*(-1))*200 + 100, 0),
                center_rect_duty = rect_duty
            )
        elif row == 1:
            device_cell = ppln_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row%2*(-1))*200 + 100, 0),
                center_rect_duty = rect_duty
            )
        elif row < 5:
            device_cell = ppln_electrode(
                range_x=(-700, 700),
                period=base_period,
                name=f"D({row},{col})",
                pad_offset=((row%2*(-1))*200 + 100, 0)
            )
        elif row < 12:
            device_cell = ppln_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row%2*(-1))*200 + 100, 0),
                center_rect_duty = rect_duty
            )
        else:
            device_cell = pad_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row%2*(-1))*200 + 100, 0),
                center_rect_duty = rect_duty
            )

        # Instantiate a reference, rotate the entire assembly, and move to grid spot
        device_ref = dev.add_ref(device_cell)
        device_ref.move((dx * col, dy * row - col * stagger))

        # Track reference
        device_refs.append(device_ref)

title_text = fname_out  # Change this to your desired title
font_size = 100                 # Adjust font size as needed
text_layer = Layers.title

# Create the text component
title_comp = gf.components.text(text=title_text, size=font_size, layer=text_layer)
title_ref = chip.add_ref(title_comp)

# Center the text horizontally, and place it near the top edge (y = 2600)
title_ref.center =(0, shape[1]/2 - 50)

dev.center = (0,0)
chip.add_ref(dev)


print("writing")
chip.write_gds(fname_out)
print("wrote")