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

# --- HELPER FUNCTION TO GENERATE ELECTRODE WITH CENTERED WAVEGUIDE ---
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
fname_out = os.path.join(GDS, fname + ".gds")

# Pattern outline
chip.add_ref(gf.components.rectangle(size=(shape[0] + 0.5e4, shape[1] + 0.5e4), centered=True, layer=(0,0)))
chip.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(0,0)))
chip.add_ref(marker_ebl(shape))
chip.add_ref(calipermarker_array(chip_shape=(shape[0]-500, shape[1]+500), layer1=Layers.wg, layer2=(100,0)))

base_period = 4.235562
wg_width = 1.2

rows = 5
cols = 6
dy = 2000
dx = 2000
stagger = 100

dev = gf.Component("device array")
device_refs = [] # List to track all placed devices

for row in range(rows):
    angle = (row / rows) * 45
    for col in range(cols):
        cell_name = f"a{angle:.1f}_test_{row}_{col}"

        # Build the combined device (Electrode + Waveguide centered)
        device_cell = make_device_with_waveguide(
            base_period=base_period,
            name=cell_name,
            wg_width=wg_width,
            wg_length=1800
        )

        # Instantiate a reference, rotate the entire assembly, and move to grid spot
        device_ref = dev.add_ref(device_cell)
        device_ref.rotate(angle)
        device_ref.move((dx * col, dy * row - col * stagger))

        # Track reference
        device_refs.append(device_ref)

dev.center = (0,0)
chip.add_ref(dev)

# --- ROUTING: edge couplers + smooth waveguide connections ---
#
# Port convention used by route(port1, port2):
#   Both ports face the direction of wave propagation.
#   The spline departs port1 in port1.orientation and arrives at port2
#   going in port2.orientation (control point c2 = p2 - arm*d2 lies
#   "behind" port2, so the tangent at arrival matches d2).
#   For collinear opposing ports (angle=0 case) the path degenerates
#   to a straight line automatically.
#
# Taper geometry:
#   Left side  – extend ec_in.o2  (+east) by ec_taper:
#                  quad goes from ec_width at x=-7000 to wg_width at x=-6500.
#                  Returned port faces east (0°) at x=-6500.
#   Right side – extend ec_out.o1 (+west, i.e. into chip) by ec_taper:
#                  ec_out.o1 faces 180°, so positive distance walks west;
#                  quad goes from ec_width at x=+7000 to wg_width at x=+6500.
#                  Returned port faces west (180°) at x=+6500.
#
# The two route() calls then connect:
#   port_in  (east,  x=-6500)  →  device.o1  (faces 180+angle°)
#   device.o2 (faces angle°)   →  port_out   (west, x=+6500)

for device_ref in device_refs:
    # Absolute port positions after rotation + translation
    y_left  = device_ref.ports["o1"].center[1]
    y_right = device_ref.ports["o2"].center[1]

    # --- Left edge coupler (chip input facet) ---
    ec_in = chip.add_ref(edge_coupler(length=ec_length, width=ec_width))
    ec_in.move((-shape[0]/2, y_left))

    # --- Right edge coupler (chip output facet) ---
    ec_out = chip.add_ref(edge_coupler(length=ec_length, width=ec_width))
    ec_out.move((shape[0]/2, y_right))

    # --- Left taper: ec_width → wg_width, departing eastward ---
    # ec_in.o2 is at (-7000, y_left), orientation 0°.
    # After extending +ec_taper eastward the narrow port sits at (-6500, y_left).
    port_in = extend(
        ec_in.ports["o2"],
        distance=ec_taper,
        new_width=wg_width,
        add_to_component=chip,
    )

    # --- Right taper: ec_width → wg_width, departing westward (into chip) ---
    # ec_out.o1 is at (+7000, y_right), orientation 180°.
    # Positive distance walks in the 180° direction (westward / into the chip),
    # placing the narrow port at (+6500, y_right), still facing 180°.
    port_out = extend(
        ec_out.ports["o1"],
        distance=ec_taper,
        new_width=wg_width,
        add_to_component=chip,
    )

    # --- Smooth route: left taper end → device input ---
    # port_in  : east  (0°)        at (-6500, y_left)
    # device.o1: (180+angle)°      at device left port
    # For angle=0 this is a straight line; for angle>0 a smooth spline.
    try:
        chip.add_ref(route(port_in, device_ref.ports["o1"], radius=100))
    except Exception as e:
        print(f"Left route failed for {device_ref.parent.name}: {e}")

    # --- Smooth route: device output → right taper end ---
    # device.o2: angle°            at device right port
    # port_out : west (180°)       at (+6500, y_right)
    # For angle=0 this is a straight line; for angle>0 a smooth spline.
    try:
        chip.add_ref(route(device_ref.ports["o2"], port_out, radius=100))
    except Exception as e:
        print(f"Right route failed for {device_ref.parent.name}: {e}")

print("writing")
chip.write_gds(fname_out)
print("wrote")
