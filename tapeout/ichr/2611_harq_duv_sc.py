"""
Reticle 2611_harq: superconducting devices, their modulator and test coils, positive resist.

The nine SC devices of the 2608_harq tape-out, inverted for positive resist, fill two
columns, with YFA and Loss between them. The modulator gets one patch per layer, and a
spiral coil sits in each free corner inside the field's circular edge. Run
2608_harq_duv_sc.py, 2611_yfa_duv.py, 2610_loss.py and 2610_harq_modulator.py first.
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import csv
from pathlib import Path

import gdsfactory as gf
import numpy as np
from kfactory import kdb

from layout.core import GDS, load_tapeout, start_tapeout
from layout.core.asml import Reticle
from layout.core.layers import Layers
from layout.core.logos import get_alp
from layout.core.qrcodes import qrcode
from layout.core.text import text

name = start_tapeout(__file__)

DEVICES_CSV = Path(__file__).with_name("resonator_devices_combined.csv")
DEVICE_SHAPE = (10000, 3500)
MODULATOR_SHAPE = (10000, 4000)  # the outline 2610_harq_modulator.py draws

# Alp logo width, in microns: clears every layer at the device center by 10 um.
LOGO_WIDTH = 90


def load_devices(path=DEVICES_CSV):
    """Solver device table as a list of dicts, one per device; floats but for ``device``."""
    with open(path, newline="") as f:
        devices = [
            {k: v if k == "device" else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]

    return devices


def device_pairs(devices, ground_widths=(1.0, 15.0)):
    """The two ground-width variants of each (signal width, Qe) design, narrow first."""
    variants = {}
    for device in devices:
        key = (device["signal_width_nm"], device["Qe_target"])
        variants.setdefault(key, {})[device["ground_width_um"]] = device

    return [
        tuple(v[g] for g in ground_widths)
        for v in variants.values()
        if all(g in v for g in ground_widths)
    ]


def harq_patch(component, name, invert=False, logo_width=None):
    """``component`` wrapped as a metal1 reticle patch by :meth:`Reticle.metadata`.

    Parameters
    ----------
    invert : bool
        Replace metal1 with its complement inside the ``Layers.outline`` rectangle, for
        positive resist; the metal1 labels are kept.
    logo_width : float or None
        Width of an Alp logo drawn on metal1 at the pattern center, in microns, before any
        inversion; ``None`` draws none.
    """
    layer = Layers.metal1
    if logo_width is not None:
        pattern = gf.Component()
        pattern.add_ref(component)
        pattern.add_ref(get_alp(width=logo_width, layer=layer))
        component = pattern
    if invert:
        inverted = gf.Component()
        inverted.add_ref(
            gf.boolean(
                A=component,
                B=component,
                operation="not",
                layer1=Layers.outline,
                layer2=layer,
                layer=layer,
            )
        )
        for option in (1, 2):
            for label in component.get_labels(layer=(layer[0], option)):
                inverted.add_label(
                    label.string, position=(label.x, label.y), layer=(layer[0], option)
                )
        component = inverted

    return Reticle.metadata(component, name, layer=layer)


@gf.cell
def coil(
    size=(900, 2900),
    wire_width=0.2,
    gap=5,
    radius=10,
    pad=250,
    lead=50,
    center=None,
    layer=Layers.metal1,
):
    """Rectangular spiral of wire filling ``size``, pads inside its top end and past its north edge.

    The inner pad is concentric with the innermost top bends, the north pad centered in x, and
    the wire length labeled just above the center.

    Parameters
    ----------
    size : (float, float)
        Extent of the spiral and its north pad, in microns.
    wire_width, gap : float
        Wire width and the gap between neighboring turns, in microns.
    radius : float
        Radius every corner is rounded to, in microns.
    pad : float
        Side of the two square pads, in microns.
    lead : float
        Gap between the outermost turn and the north pad, in microns.
    center : gf.Component or None
        Drawn at the spiral center.

    Raises
    ------
    ValueError
        When the center, the label and the inner pad do not fit inside the innermost turn
        with ``gap`` between them, or the corner before the north pad runs into it.
    """
    if radius + gap > lead:
        raise ValueError(f"coil: radius {radius} um bends the wire into the north pad.")
    p = wire_width + gap
    widest = text("L=0000mm", size=20, layer=layer).dbbox().width()
    inner = max(pad, widest, 0 if center is None else center.dbbox().width())
    spiral = (size[0], size[1] - pad - lead)
    n = int((min(spiral) - inner - 2 * (gap + radius) - wire_width + p) // (2 * p))
    if n < 1:
        raise ValueError(f"coil: {size} um is too small for one turn around the center.")
    hx, hy = ((one - (2 * n - 1) * p) / 2 for one in spiral)
    y_pad = hy - min(hx, hy)

    # Out from the center pad, one rectangle per turn, each a pitch wider on every side.
    points = [(0, y_pad), (0, hy)]
    for k in range(n):
        points += [
            (hx + k * p, hy + k * p),
            (hx + k * p, -hy - k * p),
            (-hx - (k + 1) * p, -hy - k * p),
            (-hx - (k + 1) * p, hy + (k + 1) * p),
        ]
    x_mid, y_top = -p / 2, points[-1][1]
    points += [(x_mid, y_top), (x_mid, y_top + lead + pad / 2)]
    path = gf.path.smooth(np.array(points), radius=radius, bend=gf.path.arc, npoints=24)

    c = gf.Component()
    c.add_ref(gf.path.extrude(path, layer=layer, width=wire_width))
    c.add_ref(gf.components.rectangle(size=(pad, pad), centered=True, layer=layer)).move((0, y_pad))
    label = c.add_ref(text(f"L={path.length() / 1e3:.0f}mm", size=20, layer=layer))
    label.center = (0, 0)
    label.ymin = 4 * gap
    if center is not None:
        c.add_ref(center)
        label.ymin += center.dbbox().top

    edge = gap + wire_width / 2
    free = kdb.DBox(-hx + edge, -hy + edge, hx - edge, y_pad - pad / 2 - gap)
    boxes = [label.dbbox()] + ([] if center is None else [center.dbbox()])
    if not all(free.contains(box.p1) and free.contains(box.p2) for box in boxes):
        raise ValueError(f"coil: {size} um leaves no room for the center and label below the pad.")

    north = c.add_ref(gf.components.rectangle(size=(pad, pad), centered=True, layer=layer))
    north.move((x_mid, y_top + lead + pad / 2))
    c.info["length"] = float(path.length())
    c.info["turns"] = n
    return c


fin = gf.Component("BASE")

# SC devices in two columns; every metal1 and phononics patch above them sits RAISE microns up.
PAIR_COLUMNS = 2
PAIR_PITCH = (12000, 3500)
RAISE = 500

devices = [narrow for narrow, _ in device_pairs(load_devices())]
rows = -(-len(devices) // PAIR_COLUMNS)
for i, device in enumerate(devices):
    row, column = divmod(i, PAIR_COLUMNS)
    dev = load_tapeout(f"2608_harq_duv_{device['device']}", shape=DEVICE_SHAPE)
    patch = harq_patch(dev, device["device"], invert=True, logo_width=LOGO_WIDTH)
    fin.add_ref(patch).move(
        (
            (column - (PAIR_COLUMNS - 1) / 2) * PAIR_PITCH[0],
            (row - (rows - 1) / 2) * PAIR_PITCH[1] + RAISE,
        )
    )

# YFA between the columns, recentered so the declared image covers it.
yfa = gf.Component("YFA_centered")
yfa.add_ref(load_tapeout("2611_yfa_duv")).center = (0, 0)
fin.add_ref(Reticle.metadata(yfa, "YFA", layer=[Layers.wg, Layers.label])).move((0, -1000))

# Modulator: inverted metal finishes the right column, plain metal and phononics above.
top = (rows - 1) / 2 * PAIR_PITCH[1] + PAIR_PITCH[1] / 2
variants = {v: load_tapeout(f"2610_harq_modulator_{v}") for v in ("am", "pm")}
modulator = variants["am"]  # metal and phononics, the same in both variants
right, left = PAIR_PITCH[0] / 2, -PAIR_PITCH[0] / 2
y_pos = top - PAIR_PITCH[1] + MODULATOR_SHAPE[1] / 2
y_top = y_pos + MODULATOR_SHAPE[1]
y_bottom = -top - MODULATOR_SHAPE[1] / 2
fin.add_ref(harq_patch(modulator, "Modulator_pos", invert=True)).move((right, y_pos + RAISE))
neg = Reticle.metadata(modulator, "Modulator_neg", layer=Layers.metal1)
fin.add_ref(neg).move((right - 1500, y_top + RAISE))

# Phononics declared 6.5 mm wide, so its field stays clear of the plain metal beside it.
shrink = (MODULATOR_SHAPE[0] - 6500, 0)
pnc = Reticle.metadata(modulator, "Modulator_PnC", layer=Layers.wg_doubleetch, shrink=shrink)
fin.add_ref(pnc).move((left + 1500, y_top + RAISE))

# Photonics along the bottom; the outline grows by the 500 um the outputs run past each edge.
for variant, position in (("am", (left, y_bottom)), ("pm", (right - 2000, y_bottom + RAISE))):
    wg = gf.Component(f"Modulator_{variant}_padded")
    wg.add_ref(variants[variant])
    size = (MODULATOR_SHAPE[0], MODULATOR_SHAPE[1] + 1000)
    wg.add_ref(gf.components.rectangle(size=size, centered=True, layer=Layers.outline))
    patch = Reticle.metadata(wg, f"Modulator_WG_{variant.upper()}", layer=Layers.wg)
    fin.add_ref(patch).move(position)

# Loss above YFA, its declared field clear of YFA's and of the crescent defect.
loss = Reticle.metadata(load_tapeout("2610_loss"), "Loss", layer=[Layers.wg, Layers.label])
fin.add_ref(loss).move((0, 7200))

# A coil in each free corner inside the circular field, sized by the southeast one.
COIL_OUTLINE = (1000, 3000)
coils = (
    ("Coil_pos", (9700, -9950), True),
    ("Coil_neg", (-8700, 10950), False),
)
for coil_name, position, invert in coils:
    code = qrcode(f"2611_harq_{coil_name}", scale=5, layer=Layers.metal1, pixel_type="hatch")
    spiral = coil(size=(COIL_OUTLINE[0] - 100, COIL_OUTLINE[1] - 100), center=code)
    coiled = gf.Component(f"{coil_name}_outlined")
    coiled.add_ref(spiral).move((0, -spiral.dbbox().center().y))
    coiled.add_ref(gf.components.rectangle(size=COIL_OUTLINE, centered=True, layer=Layers.outline))
    fin.add_ref(harq_patch(coiled, coil_name, invert=invert)).move(position)

Reticle.write_gds(fin, os.path.join(GDS, f"{name}.gds"), name="2611_harq")
