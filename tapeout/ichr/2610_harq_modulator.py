import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.acoustics.phononics import jack_tether_small, phononic_shield
from layout.core import GDS, start_tapeout
from layout.core.layers import Layers
from layout.core.logos import get_alp, get_cal, get_harq, get_mj
from layout.core.markers import marker_caliper
from layout.core.qrcodes import add_coordinate_qrcode
from layout.core.sweep import sweep
from layout.core.text import text
from layout.coupling.testing import connect_grating_couplers
from layout.devices.couplers import y_junction
from layout.devices.meanders import meander_path
from layout.pdk import load_component
from layout.resonators.rings import ring_point
from layout.superconducting.microwave import klopfenstein_taper, klopfenstein_widths
from layout.superconducting.transducers import transducer

circular = gf.components.bend_circular
TAPER_CSV = Path(__file__).with_name("Klopfenstein_15um_GDS_coordinates.csv")
X, WIDTH, GROUND, GAP = klopfenstein_widths(filename=TAPER_CSV)


def lead_radius(s):
    """Lead turn radius ``s`` microns from the pad end: the taper's half width plus 30 um."""
    half = np.interp(X[-1] - s, X, WIDTH / 2 + GAP + GROUND)
    return max(75.0, float(half) + 30)


# "folded": the taper ends inside leads folded into columns; "row": unfolded leads, the taper
# running on into the first and last rows, which sit further out.
LEADS = "row"
LEAD_OPTIONS = {
    "folded": {"n_segments": 33, "lead_offset": 350, "lead_meander": 1500},
    "row": {"n_segments": 35, "lead_offset": 300, "end_pitch": 200},
}

# "am": y-junctions close an amplitude modulator, its north arm 100 um longer; "pm": the two
# guides stay two phase modulators.
VARIANTS = {
    "am": {"coupler_spec": y_junction, "imbalance": 100},
    "pm": {"coupler_spec": None},
}
OUTLINE = (10e3, 4e3)
FIBER_WIDTH = 3  # outputs widen to this before the edge
FIBER_TAPER = 100
OVERHANG = 500  # outputs run past the outline edge
SE_SHIFT = 250  # the southeast outputs step west by this before the edge
EXIT_RADIUS = 50  # the turn out of each pad
METAL_HALF = 0.2 / 2 + 11.4 + 15  # wire, gap and ground on each side of the path
GROUND_PAD = (250, 250)

name = start_tapeout(__file__)
print(name)

path = meander_path(
    length=5e3,
    pitch=100,
    radius=75,
    lead_radius=lead_radius,
    lead_end=(4.75e3, -1e3),
    **LEAD_OPTIONS[LEADS],
)

# Verniers, legend and logos line up with the second U-bend from the bottom. The verniers sit
# centered in the gaps between the bulbs and each lead's leg, wg/superconductor ones in the
# northeast and southwest and wg/phononic ones at the same x in the southeast and northwest.
# In the southeast the legend sits 400 um east of the vernier and HARQ over the Cal logo is
# centered between the legend and the pad; the northwest repeats them turned half round, the
# legend and logos upright with Cal still toward the edge.
head = path[0].points
pad_x, pad_y = head[0]
bends = [p for p in path[1:-1] if abs((p.end_angle - p.start_angle + 180) % 360 - 180) > 90]
band_y = sorted(float(np.mean(p.points[:, 1])) for p in bends)[1]
rows_edge = max(p.points[:, 0].max() for p in path[1:-1]) + METAL_HALF  # bulbs' metal
along = np.r_[0, np.cumsum(np.hypot(*np.diff(head, axis=0).T))]
leg = np.argmin(np.abs(head[:, 1] + band_y) + 1e6 * (np.abs(np.gradient(head[:, 0])) > 1e-6))
leg_edge = head[leg, 0] - np.interp(X[-1] - along[leg], X, WIDTH / 2 + GAP + GROUND)
vernier = marker_caliper(arm_length=50, layer1=Layers.wg, layer2=Layers.wg_doubleetch)
vernier_x = (rows_edge + leg_edge) / 2
STR_TETHER = "P=2umS"  # straight-run pitch, then the small tether, as the PnC resonators
lines = ("AM", "PM", "a=1000nm", STR_TETHER, "w=200nm", "l=202mm")
text_width = max(text(line, size=50, justify="center").dbbox().width() for line in lines)
legend = (vernier_x + 400, band_y - 50)  # the label line sits above the rest
legends = (legend, (-legend[0], -band_y - 50))
logo_x = (legend[0] + text_width / 2 + pad_x - GROUND_PAD[0]) / 2
harq, cal = get_harq(600), get_cal(300)
stack = harq.dbbox().height() + 30 + cal.dbbox().height()
LOGOS = {
    harq: (logo_x, band_y + (stack - harq.dbbox().height()) / 2),
    cal: (logo_x, band_y - (stack - cal.dbbox().height()) / 2),
}
# HARQ between the two faces at the middle of the north and south edges, 20 um inward of the
# middle of the strip between the device's metal and the outline.
MARKS = {
    get_mj(150, layer=Layers.wg): -375,
    get_harq(450): 0,
    get_alp(150, layer=Layers.metal1): 375,
}
VERNIERS = {
    Layers.wg_doubleetch: ((vernier_x, band_y), (-vernier_x, -band_y)),
    Layers.metal1: ((vernier_x, -band_y), (-vernier_x, band_y)),
}

# Loss rings in the standard grating-coupled sweep, three widths across and six gaps up, around
# QR codes at (+-3.75, +-0.5) mm: 1550 nm in the west, 1300 nm in the east, each block shifted
# off the chip's center line away from its lead.
GRATINGS = "ln400/etch300/cladAir"
LOSS = {
    1.55: ("gc_1550nm_invdes_f300_bw100", (-3.75e3, -1e3 / 3)),
    1.3: ("gc_1300nm_invdes_f250_bw100", (3.75e3, 1e3 / 3)),
}
RING_WIDTHS = (0.9, 1.0, 1.1)
RING_GAPS = np.arange(6) * 0.1 + 0.6

for variant, optics in VARIANTS.items():
    fin = gf.Component(f"{name}_{variant}")
    fin.add_ref(gf.components.rectangle(size=OUTLINE, centered=True, layer=Layers.outline))

    device = fin.add_ref(
        transducer(
            path=path,
            wire_width=0.2,
            ground_width=15,
            ground_gap=11.4,
            taper_spec=partial(klopfenstein_taper, filename=TAPER_CSV),
            phononic_shield_spec=partial(phononic_shield, pitch=2, tether_spec=jack_tether_small),
            shield_leads=False,
            ground_pad=GROUND_PAD,
            legends=legends,
            label=variant.upper(),
            label_layer=Layers.wg,
            str_tether=STR_TETHER,
            exit_radius=EXIT_RADIUS,
            exit_pitch=20,
            **optics,
        )
    )

    # Every output widens and runs out past the nearer north or south edge. The southeast ones
    # first step SE_SHIFT west on concentric arcs: right, straight, left.
    outputs = [port for port in device.ports if port.port_type == "optical"]
    southeast = sorted(
        (p for p in outputs if p.center[0] > 0 and p.center[1] < 0), key=lambda p: p.center[0]
    )
    for port in outputs:
        if port in southeast:
            span = southeast[-1].center[0] - southeast[0].center[0]
            step = port.center[0] - southeast[0].center[0]
            port = port.extend_to(y=min(p.center[1] for p in southeast), add_to_component=fin)
            port = port.bend_right(bend=circular, radius=EXIT_RADIUS + step, add_to_component=fin)
            port = port.extend_to(
                x=southeast[0].center[0] - SE_SHIFT + EXIT_RADIUS + span, add_to_component=fin
            )
            port = port.bend_left(
                bend=circular, radius=EXIT_RADIUS + span - step, add_to_component=fin
            )
        edge = np.sign(np.sin(np.radians(port.orientation))) * (OUTLINE[1] / 2 + OVERHANG)
        widened = port.extend(FIBER_TAPER, new_width=FIBER_WIDTH, add_to_component=fin)
        widened.extend_to(y=edge, add_to_component=fin)

    for outer, places in VERNIERS.items():
        marker = marker_caliper(arm_length=50, layer1=Layers.wg, layer2=outer)
        for place in places:
            fin.add_ref(marker).move(place)

    for x in (-3.75e3, 3.75e3):
        for y in (500, -500):
            add_coordinate_qrcode(fin, (x, y), pattern_name=fin.name, layer=Layers.label)
    for wavelength, (grating, center) in LOSS.items():
        rings = sweep(
            partial(
                connect_grating_couplers,
                device_spec=partial(ring_point, width=1.0, radius=150, bus_length=50),
                grating_spec=partial(load_component, GRATINGS, grating),
                ports=("o2", "o1"),
                bend_kwargs={"radius": 50, "taper_length": 40},
            ),
            pitch=(1e3 / 3, 1e3 / 3),
            sweep=({"width": RING_WIDTHS}, {"gap": RING_GAPS}),
            label=f"{fin.name}\nwavelength={wavelength}",
        )
        fin.add_ref(rings).move(center)

    middle = gf.kdb.DBox(-450, 0, 450, OUTLINE[1] / 2).to_itype(fin.kcl.dbu)
    metal = gf.kdb.Region(device.cell.begin_shapes_rec(fin.kcl.layer(*Layers.metal1)))
    strip = ((metal & gf.kdb.Region(middle)).bbox().top * fin.kcl.dbu + OUTLINE[1] / 2) / 2

    for logo, (x, y) in LOGOS.items():
        for sign in (1, -1):
            fin.add_ref(logo).move((sign * x, sign * y))
    for mark, x in MARKS.items():
        for y in (strip - 20, 20 - strip):
            fin.add_ref(mark).move((x, y))

    fin.write_gds(os.path.join(GDS, f"{name}_{variant}.gds"))
