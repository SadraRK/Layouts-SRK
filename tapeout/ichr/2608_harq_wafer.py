import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import math

import gdsfactory as gf
import matplotlib.pyplot as plt

from layout.core import GDS
from layout.core.asml import Reticle, Wafer

# Steps the 2608_harq reticle over a wafer, one patch per site. Run 2608_harq_duv.py first.

gf.gpdk.PDK.activate()

name = __file__.split(os.sep)[-1].split(".")[0]

reticle = Reticle.from_gds(os.path.join(GDS, "2608_harq_duv.gds"))
print(reticle)

wafer = Wafer(reticle, edge_clearance=15e3, name=name, energy=21.0, focus=-0.1)

# Sites on a grid that holds the widest and tallest patch, out to the edge clearance.
step = tuple(max(patch.size[i] for patch in reticle) for i in (0, 1))
radius = wafer.diameter / 2 - wafer.edge_clearance
sites = [
    (x * step[0], y * step[1])
    for y in range(-4, 5)
    for x in range(-4, 5)
    if math.hypot(abs(x) * step[0] + step[0] / 2, abs(y) * step[1] + step[1] / 2) <= radius
]

marker = "2608_harq_marker"
patches = [patch for patch in reticle.names if patch != marker]
for patch, site in zip(patches, sites[:-1]):
    wafer.place(patch, site)

# The caliper marker gets the last site to itself, on every layer, to align them to each other.
for layer in wafer.layers:
    wafer.place(marker, sites[-1], layer=layer)
print(wafer)

for patch in patches[len(sites) - 1 :]:
    print(f"no site left for {patch}.")

wafer.write_gds(os.path.join(GDS, f"{name}.gds"))
for job in wafer.export(os.path.join(GDS, f"{name}.txt")):
    print(f"wrote {os.path.basename(job)}")

reticle.plot()
plt.savefig(os.path.join(GDS, f"{name}_reticle.png"), dpi=150, bbox_inches="tight")
wafer.plot()
plt.savefig(os.path.join(GDS, f"{name}_wafer.png"), dpi=150, bbox_inches="tight")
plt.show()
