import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS, load_tapeout, start_tapeout
from layout.core.fill import fill
from layout.core.layers import Layers

name = start_tapeout(__file__)
print(name)

# Fill and solid-fill versions of the loss chips, on an outline 0.5 mm wider on each side.
for fname in ["2610_loss", "2612_loss_racetrack"]:
    for solid in [True, False]:
        suffix = "_solid" if solid else "_fill"
        # The mask itself, renamed, so no child cell carries the mask's own name.
        fin = load_tapeout(fname)
        fin.name = fname + suffix

        w, h = fin.dbbox().width(), fin.dbbox().height()
        fin.add_ref(
            gf.components.rectangle(size=(w + 1e3, h + 1e3), centered=True, layer=Layers.outline)
        )

        if solid:
            fill(fin, Layers.label, size=(5.0, 5.0), gap=0.0, tiling="grid")
        else:
            fill(fin, Layers.label)

        fin.write_gds(os.path.join(GDS, f"{fname}{suffix}.gds"))
