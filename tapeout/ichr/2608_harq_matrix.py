import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import itertools
import re

import matplotlib.pyplot as plt
import gdsfactory as gf

from layout.core.paths import GDS
from layout.core.asml import Reticle, Wafer


# Steps the 2608_harq plate as a combination matrix, one site per cell of it:
#
#   X   the phononic crystals, and none
#   Y   every resonator crossed with the waveguide, and without it
#
# The three sit on three layers, so each site is one resonator with the crystal and the
# guide printed over it. The matrix is a plain rectangle centred on the wafer; its corners
# reach past the edge clearance, which is accepted here. Run 2608_harq_duv.py first.

gf.gpdk.PDK.activate()

name = __file__.split(os.sep)[-1].split(".")[0]

# Site pitch, um. Narrower than the widest declared field, which place() reports.
PITCH = (10000.0, 4000.0)

# Wafer and how far off its edge to keep, um.
DIAMETER, EDGE_CLEARANCE = 100e3, 10e3

reticle = Reticle.from_gds(os.path.join(GDS, "2608_harq_duv.gds"))
print(reticle)

# X: the phononic crystals, and none.
crystals = [None] + [patch for patch in reticle.names if patch.startswith("PnC_P")]

# Y: the resonators by signal width then Qe, each with the waveguide and without it.
resonator = re.compile(r"^S(?P<width>\d+)_Qe(?P<qe>\d+)$")
resonators = sorted((patch for patch in reticle.names if resonator.match(patch)),
                    key=lambda patch: tuple(int(n) for n in resonator.match(patch).groups()))
guides = [None, "WG"]

pairs = list(itertools.product(resonators, guides))

print(f"\n{len(crystals)} columns x {len(pairs)} rows on a "
      f"{PITCH[0]/1e3:g} x {PITCH[1]/1e3:g} mm pitch:")
print(f"  x  {', '.join(patch or '(no PnC)' for patch in crystals)}")
print(f"  y  {len(resonators)} resonators x {{WG, no WG}}")

wafer = Wafer(reticle, diameter=DIAMETER, edge_clearance=EDGE_CLEARANCE, name=name,
              energy=21.0, focus=-0.1)

# One stepping cell per site, so each patch needs one image rather than one per exposure.
wafer.job.Cell.set_CellSize([p / 1e3 for p in PITCH])

# Centred on the wafer; each site takes every patch its column and row call for. The
# corners reach past the clearance, which place() says so about and this tape-out accepts.
for i, crystal in enumerate(crystals):
    x = (i - (len(crystals) - 1) / 2) * PITCH[0]
    for j, (device, guide) in enumerate(pairs):
        y = (j - (len(pairs) - 1) / 2) * PITCH[1]
        for patch in (device, crystal, guide):
            if patch is not None:
                wafer.place(patch, (x, y))

print(f"\n{wafer}")

wafer.write_gds(os.path.join(GDS, f"{name}.gds"))
for job in wafer.export(os.path.join(GDS, f"{name}.txt")):
    print(f"wrote {os.path.basename(job)}")

reticle.plot()
plt.savefig(os.path.join(GDS, f"{name}_reticle.png"), dpi=150, bbox_inches="tight")
wafer.plot()
plt.savefig(os.path.join(GDS, f"{name}_wafer.png"), dpi=150, bbox_inches="tight")
for layer in wafer.layers:
    wafer.plot(layer=layer)
    plt.savefig(os.path.join(GDS, f"{name}_wafer_{layer}.png"), dpi=150, bbox_inches="tight")
plt.show()
