"""
Homodyne test devices filling a 4 x 4 mm field: as many unbalanced as balanced, as many as fit.

The devices come from :mod:`homodyne_devices`: :func:`homodyne_devices.homodyne_unbal` and
:func:`homodyne_devices.homodyne_bal`. Every device keeps its orientation, so all the gratings
face the same way. The script finds the largest number ``n`` of each that fits ``FIELD``
packed in rows ``GAP`` apart edge to edge -- the unbalanced devices first, the balanced ones
after -- centers the block in the field and draws the field's outline on the outline layer.
The cavity designs cycle through ``DESIGNS`` within each kind, and each device's GDS label
names its kind and design. The mask is named after this file.

Run with an env that has gdsfactory *and* tidy3d (``myenv``).
"""

import itertools
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import gdsfactory as gf

from homodyne_devices import GDS, homodyne_bal, homodyne_unbal
from layout.core.layers import Layers

#: Photonic-crystal cavity designs (named as in 2603_phc_sin_250), cycled within each kind.
DESIGNS = ("g34F2", "g34F4", "g34F6", "g35F2", "g35F4", "g35F6")

#: The area to fill, (width, height) in microns.
FIELD = (4000, 4000)

#: Edge-to-edge spacing between neighbouring devices, in microns.
GAP = 100


def shelves(boxes, width, gap=GAP):
    """Pack (width, height) boxes in order into rows no wider than ``width``.

    Returns
    -------
    (list of (float, float), float, float)
        Each box's lower-left corner (y measured down from the top, so negative), and the
        packed block's width and height; ``None`` if a box is wider than ``width``.
    """
    corners, x, y, row_height, used = [], 0.0, 0.0, 0.0, 0.0
    for w, h in boxes:
        if w > width:
            return None
        if x and x + w > width:  # start a new row below
            y -= row_height + gap
            x, row_height = 0.0, 0.0
        corners.append((x, y, h))
        x += w + gap
        row_height = max(row_height, h)
        used = max(used, x - gap)
    # Rows align along their tops; each device's lower-left is its row's top minus its height.
    return [(cx, cy - h) for cx, cy, h in corners], used, -y + row_height


def devices(n):
    """``n`` unbalanced then ``n`` balanced devices, designs cycling within each kind."""
    designs = list(itertools.islice(itertools.cycle(DESIGNS), n))
    return [homodyne_unbal(design=d, label=f"homodyne_unbal_{d}") for d in designs] + [
        homodyne_bal(design=d, label=f"homodyne_bal_{d}") for d in designs
    ]


def fill(field=FIELD, gap=GAP):
    """The most devices, equally many of each kind, that fit ``field``, centered in it."""
    best = None
    for n in itertools.count(1):
        parts = devices(n)
        packed = shelves([(d.dbbox().width(), d.dbbox().height()) for d in parts], field[0], gap)
        if packed is None or packed[2] > field[1]:
            break
        best = (parts, packed)
    if best is None:
        raise ValueError(f"Not even one device of each kind fits {field} um.")

    parts, (corners, width, height) = best
    c = gf.Component()
    c.add_ref(gf.components.rectangle(size=field, layer=Layers.outline))
    # Center the packed block in the field.
    x0, y0 = (field[0] - width) / 2, (field[1] + height) / 2
    for device, (x, y) in zip(parts, corners):
        box = device.dbbox()
        c.add_ref(device).move((x0 + x - box.left, y0 + y - box.bottom))
    c.info["per_kind"] = len(parts) // 2
    c.info["block"] = [float(width), float(height)]
    return c


if __name__ == "__main__":
    c = gf.Component("TOP")
    block = c.add_ref(fill())
    print(f"{block.cell.info['per_kind']} unbalanced + {block.cell.info['per_kind']} balanced, "
          f"block {block.cell.info['block'][0]:.0f} x {block.cell.info['block'][1]:.0f} um")
    # The mask is named after this script, so renaming the file renames its GDS.
    name = os.path.splitext(os.path.basename(__file__))[0]
    c.write_gds(os.path.join(GDS, f"{name}.gds"))
    c.show()
