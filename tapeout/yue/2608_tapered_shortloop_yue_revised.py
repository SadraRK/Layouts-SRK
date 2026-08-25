
"""Tapered-fiber device sweep with the four Layer-2 tether variants."""

import os
import sys
from functools import partial
from itertools import cycle

import gdsfactory as gf
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from layout.components.pdk import load_component
# Local copy: edit tapered_local.py without changing the shared layout library.
from tapered_local import (
    tapered_fiber_3d,
    tapered_fiber_coupler,
    tapered_fiber_inout,
    tapered_fiber_linear,
    edge_coupler,
)
from layout.core.layers import Layers
from layout.core.markers import calipermarker_array
from layout.core.paths import GDS

from tether_variants import TETHER_FACTORIES


TETHER_LAYER = Layers.wg
TETHER_VARIANTS = (1, 2, 3, 4)
TETHER_PAD_SCALE = 1.0
EXTRA_RECTANGLE_SIZE = (50.0, 40.0)
EXTRA_RECTANGLE_GAP = 100.0
S_BEND_WIDTH = 0.8
S_BEND_TAPER_LENGTH = 10.0


### Setup and fiducials

name = __file__.split(os.sep)[-1].split(".")[0]
top_cell_name = f"{name}_tether_sweep"

gf.gpdk.PDK.activate()

fin = gf.Component(top_cell_name)

# Chip outline
y = 0
chip_shape = (5e3, 15e3)
fin.add_ref(
    gf.components.rectangle(
        size=(chip_shape[0], chip_shape[1]),
        centered=True,
        layer=(0, 0),
    )
).move((0, y))

fin.add_ref(
    gf.components.rectangle(
        size=(50, 40),
        centered=True,
        layer=(10, 0),
    )
).move((0, y))

# Alignment marks in case there needs to be an MLA write or something
fin.add_ref(
    calipermarker_array(
        chip_shape=(chip_shape[0], chip_shape[1] - 1000),
        arm_length=50,
        layer1=Layers.wg,
        layer2=None,
    )
).move((0, y))
fin.add_ref(
    calipermarker_array(
        chip_shape=(chip_shape[0] - 1000, chip_shape[1] - 1000),
        arm_length=80,
        layer1=Layers.wg,
        layer2=None,
    )
).move((0, y))


### Tapered device setup

tapers = {
    "100:NIR:NL": partial(
        load_component,
        "taperedfiber/ln100",
        "tf_1300+1550nm_coopt_f494_TE.json",
    ),
    "100:VIS:NL": partial(
        load_component,
        "taperedfiber/ln100",
        "tf_780nm_f206_TE.json",
    ),
    "250:NIR:NL": partial(
        load_component,
        "taperedfiber/ln250",
        "tf_1300+1550nm_coopt_f200_TE.json",
    ),
    "100:NIR:L": partial(
        tapered_fiber_linear,
        width1=0.98,
        width2=0.2,
        length=45,
        taper_length=10,
    ),
    "100:VIS:L": partial(
        tapered_fiber_linear,
        width1=0.5,
        width2=0.2,
        length=70,
    ),
    "250:NIR:L": partial(
        tapered_fiber_linear,
        width1=0.68,
        width2=0.2,
        length=65,
        taper_length=40,
    ),
}



couplers = {
    key: partial(
        tapered_fiber_coupler,
        tapered_fiber_spec=partial(tapered_fiber_3d, taper_spec=spec),
        # Remove the historical 20 um transition plus 10 um straight on the
        # center side. The S-bend and tether now meet the coupler endpoint.
        output_bend = False,
        center_taper_length=0,
        center_straight_length=0,
        label=key,
    )
    for key, spec in tapers.items()
}


### Device and tether sweep

N = 12
variant_iterator = cycle(TETHER_VARIANTS)
TETHER_PAD_SCALES = np.linspace(1.0, 1.0, 2 * N)

y_positions = np.arange(-N,N)*500.0

for y_position, pad_scale in zip(
    y_positions,
    TETHER_PAD_SCALES,
):
    variant = next(variant_iterator)
    device_ref = fin.add_ref(
        tapered_fiber_inout(
            chip_length=6000,
            tapered_fiber_angle=0,
            edge_coupler_spec=partial(
                edge_coupler,
                length=300,
                taper_length = 100,
            ),
            tapered_fiber_spec=couplers["250:NIR:L"],
            # Remove the long outer bend/diagonal/edge-coupler section.
            include_edge_couplers=False,
            extra_rectangle_size=EXTRA_RECTANGLE_SIZE,
            extra_rectangle_gap=EXTRA_RECTANGLE_GAP,
            extra_rectangle_layer=Layers.wg,
            s_bend_width=S_BEND_WIDTH,
            s_bend_taper_length=S_BEND_TAPER_LENGTH,
            # Attach directly to the two tapered-fiber coupler endpoints while
            # retaining the required center S-bend.
            tether_spec=partial(
                TETHER_FACTORIES[variant],
                layer=TETHER_LAYER,
                pad_scale=float(pad_scale),
            ),
        )
    )
    device_ref.move((0, y_position))


fin.write_gds(os.path.join(GDS, f"{top_cell_name}.gds"))
