import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.paths import GDS
from layout.core.layers import Layers
from layout.core.ports import Port
from layout.core.logos import get_cal


name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

# Chip outline
chip_shape = (40e3, 5e3)
fin.add_ref(
    gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0))
)

for i in range(2):
    fin.add_ref(get_cal(layer=Layers.label)).move((15e3*(2*i-1),0))

for i in range(3):
    k = i - 1
    supercontinuum = fin.add_ref(
        gf.components.spiral_racetrack(
            cross_section=gf.cross_section.strip(width=1.6, layer=Layers.wg),
            spacings=tuple((5 * (i+1)) * np.ones(5)),
            min_radius=200,
            straight_length=30e3
        )
    ).move((-15e3+20*k, 200+550*k))

    for p, d in zip(supercontinuum.ports, [-1, 1]):
        # Bend towards edge.
        q = p.bend_towards(
            90*d,
            add_to_component=fin,
            bend=partial(gf.components.bend_euler, radius=500)
        )

        distance = abs(q.center[1] - d * (chip_shape[1]/2 - 1000))
        q = q.extend(distance, add_to_component=fin)

        # Make edge coupler.
        q = q.extend(500, add_to_component=fin, new_width=3)
        q = q.extend(1000, add_to_component=fin, new_width=3)

fin.write_gds(os.path.join(GDS, f"{name}.gds"))