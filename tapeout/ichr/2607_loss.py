import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.resonators.rings import ring_point
from layout.core.sweep import sweep
from layout.coupling.testing import connect_grating_couplers
from layout.core.logos import get_cal, get_mj


name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

for polarity in ["pos", "neg"]:
    name_ = name
    if polarity == "pos":
        name_ += "_pos"

    fin = gf.Component(name_)

    # Chip outline
    chip_shape = (3e3, 2e3)
    fin.add_ref(
        gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0))
    )

    # QR codes for grating coupled coordinate alignment
    label_layer = Layers.label if polarity == "neg" else Layers.wg
    fin.add_ref(
        qrcode_array(
            array_shape=(3, 2),
            array_offset=(0, 0),
            array_pitch=(1000, 1000),
            pattern_name=name_,
            layer=label_layer,
        )
    )

    # Alignment marks in case there needs to be an MLA write or something
    fin.add_ref(
        calipermarker_array(
            chip_shape=(chip_shape[0]-400, chip_shape[1]-400),
            arm_length=100,
            layer1=Layers.wg,
            layer2=None,    # If this layer is filled in caliper verniers will also be drawn
        )
    )

    # Sweep of ring resonators
    M = 9
    N = 6

    gaps = np.arange(M) * .1 + 0.5
    widths = np.flip(np.arange(N) * .5 + 0.5)

    fin.add_ref(
        sweep(
            partial(
                connect_grating_couplers,
                device_spec=partial(
                    ring_point,
                    width=1.0,
                    radius=150,
                    bus_length=50,
                ),
                ports=("o2", "o1"),
                bend_kwargs=dict(radius=50),
            ),
            pitch=(1e3/3, 1e3/3),
            sweep=({"gap": gaps}, {"width": widths}),
            label=name_,
        )
    )

    fin.add_ref(get_cal(layer=label_layer)).move((0, 1e3/6))
    fin.add_ref(get_mj(width=150, layer=label_layer)).move((0, -1e3/6))

    # For this .gds, we also want to export a version compatible with positive resist.
    if polarity == "pos":
        subtract_from = gf.components.rectangle(
            size=chip_shape, centered=True, layer=Layers.wg
        )
        subtract_with = fin

        fin = gf.boolean(
            A=subtract_from,
            B=subtract_with,
            operation="not",
            layer=Layers.wg
        )
        fin.name = name_

    fin.write_gds(os.path.join(GDS, f"{name_}.gds"))