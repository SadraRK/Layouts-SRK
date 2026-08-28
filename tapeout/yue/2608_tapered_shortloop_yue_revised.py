
"""Sweep taper-end widths and Layer-2 tether variants over 16 devices."""

import os
import sys
from functools import partial
from itertools import product

import gdsfactory as gf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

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
from layout.core import GDS

from tether_variants import TETHER_FACTORIES


TETHER_LAYER = Layers.wg
TETHER_VARIANTS = (1, 2, 3, 4)
TETHER_PAD_SCALE = 1.0
EXTRA_RECTANGLE_SIZE = (50.0, 40.0)
EXTRA_RECTANGLE_GAP = 100.0
TETHER_CONNECTION_WIDTHS = (0.15, 0.2, 0.25, 0.3)
TETHER_CONNECTION_BLEND_LENGTH = 2.0
S_BEND_WIDTH = 0.8
S_BEND_TAPER_LENGTH = 10.0
DEVICE_Y_PITCH = 500.0


### Setup and fiducials

name = __file__.split(os.sep)[-1].split(".")[0]
top_cell_name = f"{name}_tether_connection_width_sweep"

gf.gpdk.PDK.activate()

fin = gf.Component(top_cell_name)

# Chip outline
y = 0
chip_shape = (5e3, 13e3)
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
fin.add_ref(
    calipermarker_array(
        chip_shape=(chip_shape[0] - 2000, chip_shape[1] - 1000),
        arm_length=80,
        layer1=Layers.wg,
        layer2=None,
    )
).move((0, y))


### Tapered device setup


def make_tapered_coupler(tether_connection_width: float):
    """Return a coupler swept only at the narrow tether-side endpoint."""
    if not 0 < tether_connection_width < S_BEND_WIDTH:
        raise ValueError(
            "tether_connection_width must be positive and narrower than "
            "S_BEND_WIDTH"
        )
    taper_spec = partial(
        tapered_fiber_linear,
        # Keep the S-bend-side endpoint fixed and sweep only the endpoint that
        # directly meets the equally swept tether port.
        width1=S_BEND_WIDTH,
        width2=tether_connection_width,
        length=65,
        taper_length=40,
        smooth=True,
    )
    return partial(
        tapered_fiber_coupler,
        tapered_fiber_spec=partial(tapered_fiber_3d, taper_spec=taper_spec),
        # Remove the historical 20 um transition plus 10 um straight on the
        # center side. The S-bend meets the fixed 0.8 um taper endpoint.
        output_bend=False,
        center_taper_length=0,
        center_straight_length=0,
        label=f"TETHER_CONNECTION_W{tether_connection_width:g}",
    )


### Device sweep: 4 tether-connection widths x 4 tether variants = 16

sweep_parameters = tuple(product(TETHER_CONNECTION_WIDTHS, TETHER_VARIANTS))
device_count = len(sweep_parameters)
y_positions = tuple(
    (index - (device_count - 1) / 2-3) * DEVICE_Y_PITCH
    for index in range(device_count)
)

for y_position, (tether_connection_width, tether_variant) in zip(
    y_positions,
    sweep_parameters,
    strict=True,
):
    device_ref = fin.add_ref(
        tapered_fiber_inout(
            chip_length=6000,
            tapered_fiber_angle=0,
            edge_coupler_spec=partial(
                edge_coupler,
                length=300,
                taper_length = 100,
            ),
            tapered_fiber_spec=make_tapered_coupler(tether_connection_width),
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
                TETHER_FACTORIES[tether_variant],
                layer=TETHER_LAYER,
                pad_scale=TETHER_PAD_SCALE,
                connection_width=tether_connection_width,
                connection_taper_length=TETHER_CONNECTION_BLEND_LENGTH,
            ),
        )
    )
    device_ref.move((0, y_position))


fin.info["device_count"] = device_count
fin.info["tether_connection_widths"] = list(TETHER_CONNECTION_WIDTHS)
fin.info["s_bend_width"] = S_BEND_WIDTH
fin.info["tether_variants"] = list(TETHER_VARIANTS)
fin.info["sweep_parameters"] = [
    [float(width), int(variant)]
    for width, variant in sweep_parameters
]


fin.write_gds(os.path.join(GDS, f"{top_cell_name}.gds"))
