import numpy as np
from functools import partial
import tqdm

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
name = __file__.split("/")[-1].split(".")[0]
shape = (1.5e4, 1.5e4) # where we will cleave (boundaries at +/- 7500)

ec_width = 3
ec_length = 1000
ec_taper = 500

def edge_coupler(length=1000, width=3):
    c = gf.Component()
    c.add_ref(gf.components.rectangle(size=(length, width), centered=True, layer=Layers.wg))
    for x in [1, 2]:
        c.add_port(
            name=f"o{x}",
            center=((2*x-3)*length/2, 0),
            orientation=180 * (x-2),
            width=width,
            layer=Layers.wg
        )
    return c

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

# GENERATE ELECTRODE WITH CENTERED WAVEGUIDE
def make_device_with_waveguide(base_period, name, wg_width=1.2, wg_length=1800):
    """
    Creates a flat component containing the electrode and a straight 
    waveguide running directly through its horizontal center axis.
    """
    c = gf.Component()
    
    # 1. Add the electrode (spans from x = -700 to 700, total length 1400)
    electrode_ref = c.add_ref(ppln_electrode(range_x=(-700, 700), period=base_period, name=name))
    
    # 2. Add a straight waveguide through the center
    c.add_ref(gf.components.rectangle(size=(wg_length, wg_width), centered=True, layer=Layers.wg))
    
    # 3. Add ports to the waveguide ends so we can track their positions after transformation
    c.add_port(name="o1", center=(-wg_length/2, 0), orientation=180, width=wg_width, layer=Layers.wg)
    c.add_port(name="o2", center=(wg_length/2, 0), orientation=0, width=wg_width, layer=Layers.wg)
    
    return c


chip = gf.Component("TOP")
fname = name
fname_out = "tapeout/kamila/gds/" + fname + ".gds"

# Pattern outline
chip.add_ref(gf.components.rectangle(size=(shape[0] + 0.5e4, shape[1] + 0.5e4), centered=True, layer=(0,0)))
chip.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(0,0)))
chip.add_ref(marker_ebl(shape))
chip.add_ref(calipermarker_array(chip_shape=(shape[0]-500, shape[1]+500), layer1=Layers.wg, layer2=(100,0)))

base_period = 4.235562
wg_width = 1.2

rows = 5
cols = 6
dy = 3000
dx = 2000
stagger = 100

dev = gf.Component("device array")
device_refs = [] # List to track all placed devices

for row in range(rows):
    print(row)
    angle = ((row) / (rows-1)) * 90
    for col in range(cols):
        cell_name = f"a{angle:.1f}_test_{row}_{col}"
        
        # Build the combined device (Electrode + Waveguide centered)
        device_cell = eo_coefficient_mzi()
        
        # Instantiate a reference, rotate the entire assembly, and move to grid spot
        device_ref = dev.add_ref(device_cell)
        device_ref.rotate(angle)
        device_ref.move((dx * col, dy * row - col * stagger))
        
        # Track reference
        device_refs.append(device_ref)

dev.center = (0,0)
chip.add_ref(dev)

# --- GENERATE AN EDGE COUPLER PER ELECTRODE ALIGNED TO WAVEGUIDE Y-POSITIONS ---
for device_ref in device_refs:
    
    # === LEFT SIDE (INPUT) ROUTING ===
    # 1. Bend the left port to face West (180°)
    p_west = bend_west(device_ref.ports["o1"], add_to_component=chip)
    
    # 2. Place Left Edge Input Coupler flush with the left chip boundary (x = -shape[0]/2)
    #    and dynamically align its Y position to the bent port's Y center
    ec_in = chip.add_ref(edge_coupler(length=ec_length, width=ec_width))
    ec_in.move((-shape[0]/2, p_west.center[1]))
    
    # 3. Calculate the remaining horizontal distance to the edge coupler's inner port ("o2")
    dist_left = p_west.center[0] - ec_in.ports["o2"].center[0]
    
    # 4. Extend the waveguide straight to the edge coupler port, tapering to ec_width (3 um)
    extend(p_west, distance=dist_left, new_width=ec_width, add_to_component=chip)
    
    
    # === RIGHT SIDE (OUTPUT) ROUTING ===
    # 5. Bend the right port to face East (0°)
    p_east = bend_east(device_ref.ports["o2"], add_to_component=chip)
    
    # 6. Place Right Edge Output Coupler flush with the right chip boundary (x = shape[0]/2)
    #    and dynamically align its Y position to the bent port's Y center
    ec_out = chip.add_ref(edge_coupler(length=ec_length, width=ec_width))
    ec_out.move((shape[0]/2, p_east.center[1]))
    
    # 7. Calculate the remaining horizontal distance to the edge coupler's inner port ("o1")
    dist_right = ec_out.ports["o1"].center[0] - p_east.center[0]
    
    # 8. Extend the waveguide straight to the edge coupler port, tapering to ec_width (3 um)
    extend(p_east, distance=dist_right, new_width=ec_width, add_to_component=chip)
    
print("writing")
chip.write_gds(fname_out)
print("wrote")