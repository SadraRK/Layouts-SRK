import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS

gf.gpdk.PDK.activate()

version = 1
name = __file__.split(os.sep)[-1].split(".")[0]
shape = (70, 750)  # where we will cleave (boundaries at +/- 7500)


chip = gf.Component("TOP")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")


# Pattern outline
for i in range(5):
    cell_ref = chip.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(i, 0)))
    cell_ref.move((i * 200, 0))

chip.center = (0, 0)


# base_period = 4.235562
# wg_width = 1.2

# rows = 5
# cols = 6
# dy = 3000
# dx = 2000
# stagger = 100


# dev.center = (0,0)
# chip.add_ref(dev)


print("writing")
chip.write_gds(fname_out)
print("wrote")
