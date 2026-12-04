import os
import sys
from functools import partial

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS, start_tapeout
from layout.core.layers import Layers
from layout.core.markers import marker_cross_array
from layout.nonlinear.ppln import ppln_electrode

ppln_electrode_metal = partial(
    ppln_electrode,
    max_length=1e4,
    pad_size=(100, 100),
    electrode_tip_aspect=1,
    center_rect_height=7.0,
)
pad_electrode_metal = partial(
    ppln_electrode_metal, electrode_support_y=45, electrode_gap=8, outer_gap=12.5
)

version = 1
name = start_tapeout(__file__)
shape = (0.6e4, 0.6e4)  # where we will cleave (boundaries at +/- 7500)


chip = gf.Component("TOP")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")

# Pattern outline
chip.add_ref(
    gf.components.rectangle(size=(shape[0] + 0.5e4, shape[1] + 0.5e4), centered=True, layer=(0, 0))
)
chip.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(0, 0)))
chip.add_ref(marker_cross_array((shape[0], shape[1])))
#     def marker_cross(center = (0,0), arm_length = 150, arm_width = 2, layer = Layers.globalmarker, label = None):

# chip.add_ref(marker_caliper_array(chip_shape=(shape[0]-500, shape[1]+500), layer1=Layers.wg, layer2=(100,0)))

base_period = 4.5
wg_width = 1.2

rows = 19
cols = 3
dy = 280
dx = 1600
stagger = 0

dev = gf.Component("device array")
device_refs = []  # List to track all placed devices

for row in range(rows):
    for col in range(cols):
        rect_duty = 0.5 + 0.05 * col
        cell_name = f"D({row},{col})_duty={rect_duty}"

        if row == 0:
            device_cell = pad_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row % 2 * (-1)) * 200 + 100, 0),
                center_rect_duty=rect_duty,
            )
        elif row == 1:
            device_cell = ppln_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row % 2 * (-1)) * 200 + 100, 0),
                center_rect_duty=rect_duty,
            )
        elif row < 5:
            device_cell = ppln_electrode(
                range_x=(-700, 700),
                period=base_period,
                name=f"D({row},{col})",
                pad_offset=((row % 2 * (-1)) * 200 + 100, 0),
            )
        elif row < 12:
            device_cell = ppln_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row % 2 * (-1)) * 200 + 100, 0),
                center_rect_duty=rect_duty,
            )
        else:
            device_cell = pad_electrode_metal(
                range_x=(-700, 700),
                period=base_period,
                name=cell_name,
                pad_offset=((row % 2 * (-1)) * 200 + 100, 0),
                center_rect_duty=rect_duty,
            )

        # Instantiate a reference, rotate the entire assembly, and move to grid spot
        device_ref = dev.add_ref(device_cell)
        device_ref.move((dx * col, dy * row - col * stagger))

        # Track reference
        device_refs.append(device_ref)

title_text = fname_out  # Change this to your desired title
font_size = 100  # Adjust font size as needed
text_layer = Layers.title

# Create the text component
title_comp = gf.components.text(text=title_text, size=font_size, layer=text_layer)
title_ref = chip.add_ref(title_comp)

# Center the text horizontally, and place it near the top edge (y = 2600)
title_ref.center = (0, shape[1] / 2 - 50)

dev.center = (0, 0)
chip.add_ref(dev)


print("writing")
chip.write_gds(fname_out)
print("wrote")
