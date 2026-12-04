import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf

from layout.core import GDS, start_tapeout
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.coupling.edge import edge_coupler
from layout.coupling.testing import waveguide_grating
from layout.devices.coils import coiled
from layout.pdk import load_component

name = start_tapeout(__file__)
print(name)

invdes = partial(load_component, "ln600/etch300/cladSiO2/", "gc_1550nm_invdes_f300_bw100")

# Grating-coupled U's, one per width, nested around a coil and a row of QR codes: the
# innermost U's arms SPACING apart and closed by two 90 deg bends of RADIUS, each U PITCH
# further out per side with a PITCH larger radius so the corners share a center, every arm
# ending at EAST and each U's open end STAGGER further west than the one inside it; both
# ends run to about 40 um from the outline.
WIDTHS = [0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 3.0]
SPACING, RADIUS, PITCH = 380, 100, 10
WEST, EAST, STAGGER = -10500, 10790, 50

# A 500 nm coil inside the innermost U, its open middle around the QR codes, its ends COIL_SPAN
# apart, each run out on 3 um waveguide (after a TAPER from 500 nm) to a facet EDGE in from
# the strip's end.
COIL_LENGTH, COIL_SPAN = 235e3, 15.8e3
EDGE, TAPER = 500, 100

fin = gf.Component(name)
fin.add_ref(gf.components.rectangle(size=(22e3, 1e3), centered=True, layer=Layers.outline))

# Nested U's, innermost first
for i, width in enumerate(WIDTHS):
    west = WEST - i * STAGGER
    fin.add_ref(
        waveguide_grating(
            width=width,
            length=EAST - west,
            taper_length=100,
            spacing=SPACING + 2 * i * PITCH,
            radius=RADIUS + i * PITCH,
            grating_spec=invdes,
            label=f"{name}_u\nwidth={width}",
        )
    ).move(((EAST + west) / 2, 0))

# Coil, its 200 um open middle centered on the strip
coil = fin.add_ref(
    coiled(width=0.5, length=COIL_LENGTH, arm_length=COIL_SPAN, arm_gap=200, arm_spacing=PITCH)
)
coil.move((0, -160))
for port in (coil.ports["o1"], coil.ports["o2"]):
    run = 11e3 - EDGE - abs(port.center[0]) - TAPER
    edge = edge_coupler(length=run, width=3, taper_length=TAPER, taper_width=0.5)
    fin.add_ref(edge).connect("o2", port)

# QR codes every 1 mm along the middle, where the waveguides leave room
fin.add_ref(
    qrcode_array(
        array_shape=(21, 1),
        array_offset=(0, 0),
        array_pitch=(1e3, 1e3),
        pattern_name=name,
        component=fin,
        avoid_layers=[Layers.wg],
        layer=Layers.label,
    )
)

fin.write_gds(os.path.join(GDS, f"{name}.gds"))
