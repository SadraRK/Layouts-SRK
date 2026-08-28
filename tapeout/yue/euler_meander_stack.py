"""Generate an interleaved Euler-meander sweep from shared layout factories.

Edit the parameter block below to configure the mask. Reusable geometry lives
in :mod:`layout.components.meanders`.
"""

import os
import sys
from pathlib import Path


# Allow this file to run directly from any working directory.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import gdsfactory as gf

from layout.components.meanders import (
    euler_meander,
    interleaved_euler_meander_bundle,
    interleaved_width_length_euler_meander_sweep,
)
from layout.core.layers import Layers
from layout.core.paths import GDS


gf.gpdk.PDK.activate()

# Sweep settings. Edit this block; the component factories need no changes.
LENGTHS = (5000, 7000, 9000, 11000)
N_MEANDERS = 8
WIDTH_START = 0.5
WIDTH_STEP = 0.1
CUSTOM_WIDTHS = None
# Keep this at 0 so every width in a bundle has the same optical length.
# Set a positive value only when each successive width should be longer.
MEANDER_LENGTH_STEP = 0
CUSTOM_LENGTH_OFFSETS = None
N_TURNS = 3
MINIMUM_BEND_RADIUS = 120
BEND_RADIUS_STEP = 10
FACET_STRAIGHT_LENGTH = 300
FACET_BEND_RADIUS = 75
ACCESS_X_STEP = 10
INPUT_STRAIGHT_LENGTH = 300
OUTPUT_STRAIGHT_LENGTH = 300
MINIMUM_WAVEGUIDE_GAP = 2
EULER_RATIO = 1.0
NPOINTS = 720
BUNDLE_GAP = 200
BUNDLE_X_OFFSET = 100


def build_component() -> gf.Component:
    """Build the configured width-and-length meander sweep."""
    return interleaved_width_length_euler_meander_sweep(
        lengths=LENGTHS,
        n_meanders=N_MEANDERS,
        widths=CUSTOM_WIDTHS,
        width_start=WIDTH_START,
        width_step=WIDTH_STEP,
        length_step=MEANDER_LENGTH_STEP,
        length_offsets=CUSTOM_LENGTH_OFFSETS,
        n_turns=N_TURNS,
        minimum_bend_radius=MINIMUM_BEND_RADIUS,
        bend_radius_step=BEND_RADIUS_STEP,
        facet_straight_length=FACET_STRAIGHT_LENGTH,
        facet_bend_radius=FACET_BEND_RADIUS,
        access_x_step=ACCESS_X_STEP,
        input_straight_length=INPUT_STRAIGHT_LENGTH,
        output_straight_length=OUTPUT_STRAIGHT_LENGTH,
        minimum_waveguide_gap=MINIMUM_WAVEGUIDE_GAP,
        bundle_gap=BUNDLE_GAP,
        bundle_x_offset=BUNDLE_X_OFFSET,
        euler_ratio=EULER_RATIO,
        npoints=NPOINTS,
        layer=Layers.wg,
        label_layer=Layers.label,
    )


if __name__ == "__main__":
    component = build_component()
    filepath = os.path.join(GDS, "interleaved_euler_meander_sweep.gds")
    component.write_gds(filepath)
    print(f"Wrote {filepath}")
    print(f"Devices: {component.info['device_count']}")
    print(f"Maximum length error: {component.info['maximum_length_error']:.6f} um")
    component.show()
