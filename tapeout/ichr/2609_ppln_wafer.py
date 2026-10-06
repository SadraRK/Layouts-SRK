import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import numpy as np

import matplotlib.pyplot as plt
import gdsfactory as gf

from layout.core import GDS
from layout.core.asml import Reticle, Wafer
from layout.nonlinear.ppln import ppln_electrode


# Steps the 2608_harq reticle over a wafer, one patch per site. Run 2608_harq_duv.py first.

gf.gpdk.PDK.activate()

name = __file__.split(os.sep)[-1].split(".")[0]

reticle = Reticle.from_gds(os.path.join(GDS, "2608_harq_duv.gds"))
print(reticle)

wafer = Wafer(reticle, edge_clearance=15e3, name=name, energy=21.0, focus=-0.1)

radius = wafer.diameter / 2 - wafer.edge_clearance

patch = "Tapered"

X = [-10.5e3, 10.5e3]

Y = np.arange(30) * 2.2e3
Y -= np.mean(Y)

# All devices are 2 um width, despite labeling {0.8, 1.5, 2} um, oops.
fin = gf.Component("PPLN")
s = 30
single_range = (-8e3-1500, 8e3+500)
YY = [
    (single_range, -950+2*s, -200),
    # (0, -650-150+s),
    (single_range, -650, 200),
    (single_range, 950, 200),
    # (0, 650+150+s),
    (single_range, 650+2*s, -200, 0),
    ((-9.5e3+100, 8.5e3+100), -350, 0),
    ((-8.5e3, 8.5e3), -50, 0),
    ((-8.5e3, 8.5e3), 200, 0),
]
ii = 0

for x in X:
    for y in Y:
        wafer.place(patch, (x, y))

        for yy in YY:
            fin.add_ref(ppln_electrode(
                range_x=yy[0],
                pad_offset=(yy[2], -15),
                name=str(ii),
            )).move((x, y+yy[1]))
            ii += 1

# X = [-10.5e3, 10.5e3]
# Y = np.arange(30) * 2e3
# Y -= np.mean(Y)

# for x in X:
#     for y in Y:
#         wafer.place(patch, (x, y))


fin.write_gds(os.path.join(GDS, f"{name}_ppln.gds"))
wafer.write_gds(os.path.join(GDS, f"{name}.gds"))
for job in wafer.export(os.path.join(GDS, f"{name}.txt")):
    print(f"wrote {os.path.basename(job)}")

reticle.plot()
plt.savefig(os.path.join(GDS, f"{name}_reticle.png"), dpi=150, bbox_inches="tight")
wafer.plot()
plt.savefig(os.path.join(GDS, f"{name}_wafer.png"), dpi=150, bbox_inches="tight")
# plt.show()
