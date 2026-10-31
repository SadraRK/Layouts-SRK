import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.core import GDS
from layout.electrooptics.rf import coplanar
from layout.electrooptics.modulators import am
from layout.electrooptics.trees import tree

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

fin.add_ref(
    tree(
        layers=4,
        length=2e3,
        pitch=300,
        modulator_spec=partial(
            am, 
            coplanar_spec=partial(
                coplanar,
                length=1e3,
                sides=None,
            )
        )
    )
)

fin.write_gds(os.path.join(GDS, f"{name}.gds"))
