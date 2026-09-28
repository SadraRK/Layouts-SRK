"""Dual-resist taper/tether sweep for a shared final etch.

Layer 10 is the negative-resist fine pattern: complete S-bend, tapers, and
tethers. Layer 12 is the positive-resist opening: a 5 um expansion around the
S-bend and optical tapers only; it stops at the taper/tether junction and does
not follow the tether geometry. Layer 12 also contains the original long
tapered slots, support surround slots, and glue holes. Layer 11 holds alignment
markers, taper-end ticks, and labels only. No Boolean merge is applied.
"""

import os
import sys
from math import cos, radians, sin
from functools import partial
from itertools import product
from pathlib import Path

import gdsfactory as gf
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.markers import calipermarker_array
from tapeout.yue.tapered_local import (
    edge_coupler,
    tapered_fiber_3d,
    tapered_fiber_coupler,
    tapered_fiber_inout,
)
from tapeout.yue.tether_variants import TETHER_FACTORIES


NEGATIVE_RESIST_LAYER = Layers.wg       # GDS 10/0: negative-resist fine mask
POSITIVE_RESIST_LAYER = Layers.grating  # GDS 12/0: positive-resist open mask
MARKER_LAYER = POSITIVE_RESIST_LAYER    # GDS 12/0: markers and labels
RIDGE_LAYER = Layers.mc                 # GDS 15/0: ridge taper
RIDGE_PROTECTION_LAYER = Layers.mc2     # GDS 16/0: expanded ridge protection
RIDGE_PROTECTION_MARGIN = 0.2
POSITIVE_WINDOW_MARGIN = 3.0
# Exact Layer-12 window endpoint measured beyond the physical taper end.
# Keep this at least as large as POSITIVE_WINDOW_MARGIN.
POSITIVE_WINDOW_END_EXTENSION = 15.0
TETHER_VARIANT = 4
TETHER_CONNECTION_WIDTHS = (0.1, 0.15, 0.2)
RIDGE_TAPER_LENGTHS = (40.0, 50.0, 60.0)
SLAB_TAPER_LENGTH = 60.0
TETHER_CONNECTION_BLEND_LENGTH = 2.0
TETHER_PAD_SCALE = 1.0
# Independent full taper angles for the two long slot layers.
LAYER12_CHANNEL_ANGLE = 2.0
LAYER14_CHANNEL_ANGLE = 1.5
LAYER12_CHANNEL_START_WIDTH = 6.0
LAYER14_CHANNEL_START_WIDTH = 1.0
# Moves only the beginning of each Layer-14 tapered channel outward along its
# local direction. Glue-circle positions are calculated independently and do
# not move when this value changes.
LAYER14_CHANNEL_START_OFFSET = 3.0
# Layer 12 and the restored Layer 14 tapered slots are both 2000 um long.
POSITIVE_CHANNEL_LENGTH = 2000.0
S_BEND_WIDTH = 2.0
S_BEND_TAPER_LENGTH = 10.0
S_BEND_HALF_LENGTH = 150.0
S_BEND_COMPACT_180_RADIUS = None
S_BEND_VERTICAL_HALF_SPAN = 50.0
SLAB_EXTENSION_LENGTH = 60.0
SLAB_EXTENSION_START_WIDTH = 0.8
SLAB_EXTENSION_END_WIDTH = 2.0
RIDGE_EXTENSION_START_WIDTH = 0.1
RIDGE_EXTENSION_END_WIDTH = 0.8
SUPPORT_TIP_POSITION = 30.0
SUPPORT_TIP_WIDTH = 0.5
SUPPORT_TIP_LENGTH = 10.0
SUPPORT_TIP_OVERLAP = 0.2
# ACTIVE S-BEND SUPPORT GEOMETRY.
SUPPORT_ANCHOR_PERIODS = (10.0, 15.0, 20.0)
SUPPORT_ANCHOR_NECK_WIDTH = 0.2
SUPPORT_ANCHOR_OUTER_WIDTH = 1.0
SUPPORT_ANCHOR_NECK_LENGTH = 1.5
SUPPORT_ANCHOR_TAPER_LENGTH = 3.0
SUPPORT_ANCHOR_OVERLAP = 0.2
# Two Layer-12 side windows along each existing 0.5 x 10 um alignment tip.
ALIGNMENT_TIP_WINDOW_WIDTH = 2.0
ALIGNMENT_TIP_WINDOW_LENGTH = 8.0
ALIGNMENT_TIP_WINDOW_INWARD_SHIFT = 0.2
DEVICE_Y_PITCH = 400.0
TETHER_LABEL_SIZE = 2.0
ADIABATIC_TAPER_POINTS = 201
# Detailed per-device label placed near the left taper connection. Offsets are
# measured from (-S_BEND_HALF_LENGTH, device_y).
DETAIL_LABEL_X_OFFSET = -20.0
DETAIL_LABEL_Y_OFFSET = 60.0
DETAIL_LABEL_SIZE = 3.0
# Corner overlay markers: Layer 12 is intentionally larger than Layer 10.
LAYER10_MARKER_ARM_WIDTH = 2.0
LAYER10_MARKER_CENTER_SQUARE_SIZE = 3.0
LAYER12_MARKER_SIZE_INCREASE = 10.0
LAYER12_MARKER_ARM_WIDTH = 3.0
LAYER12_MARKER_CENTER_SQUARE_SIZE = 5.0

# The support island remains; only this border around it is exposed on L12.
SUPPORT_RECTANGLE_SIZE = (50.0, 40.0)
SUPPORT_SURROUND_SLOT_WIDTH = 5.0
EXTRA_RECTANGLE_GAP = 100.0
# Start the long Layer-12 tapered slot at the end of the short rectangular
# taper-window extension, not at the distant support rectangle.
LAYER12_CHANNEL_START_OFFSET = POSITIVE_WINDOW_END_EXTENSION


def rectangular_surround_slot() -> gf.Component:
    """Return the positive 5 um frame around the support island."""
    length, width = SUPPORT_RECTANGLE_SIZE
    margin = SUPPORT_SURROUND_SLOT_WIDTH
    component = gf.Component()
    for size, center in (
        ((length + 2 * margin, margin), (0, width / 2 + margin / 2)),
        ((length + 2 * margin, margin), (0, -width / 2 - margin / 2)),
        ((margin, width), (length / 2 + margin / 2, 0)),
        ((margin, width), (-length / 2 - margin / 2, 0)),
    ):
        component.add_ref(
            gf.components.rectangle(
                size=size,
                centered=True,
                layer=POSITIVE_RESIST_LAYER,
            )
        ).move(center)
    component.add_ref(
        gf.components.rectangle(
            size=SUPPORT_RECTANGLE_SIZE,
            centered=True,
            layer=Layers.ring,
        )
    )
    return component


@gf.cell
def tapered_fiber_adiabatic(
    length: float = 50.0,
    width1: float = 0.8,
    width2: float = 0.2,
    taper_length: float | None = None,
    npoints: int = ADIABATIC_TAPER_POINTS,
    layer=NEGATIVE_RESIST_LAYER,
) -> gf.Component:
    """Quintic adiabatic taper with zero slope/curvature at both ends."""
    if taper_length is None:
        taper_length = length
    if length <= 0 or taper_length <= 0 or taper_length > length:
        raise ValueError("Require 0 < taper_length <= length")
    if width1 <= 0 or width2 <= 0:
        raise ValueError("Taper widths must be positive")
    if npoints < 8:
        raise ValueError("npoints must be at least 8")

    straight_length = length - taper_length
    transition_x = np.linspace(0.0, taper_length, npoints)
    u = transition_x / taper_length
    # Quintic smootherstep: first and second derivatives vanish at u=0,1.
    weight = 6 * u**5 - 15 * u**4 + 10 * u**3
    transition_width = width1 + (width2 - width1) * weight
    x = transition_x + straight_length
    widths = transition_width
    if straight_length > 0:
        x = np.concatenate(([0.0, straight_length], x[1:]))
        widths = np.concatenate(([width1, width1], widths[1:]))

    upper = [(float(xi), float(wi / 2)) for xi, wi in zip(x, widths)]
    lower = [
        (float(xi), float(-wi / 2))
        for xi, wi in zip(x[::-1], widths[::-1])
    ]
    component = gf.Component()
    component.add_polygon(upper + lower, layer=layer)
    component.add_port(
        name="o1",
        center=(0.0, 0.0),
        width=width1,
        orientation=180,
        layer=layer,
    )
    component.add_port(
        name="o2",
        center=(length, 0.0),
        width=width2,
        orientation=0,
        layer=layer,
    )
    component.info["profile"] = "quintic_adiabatic"
    component.info["npoints"] = npoints
    return component


@gf.cell
def two_layer_tapered_fiber(
    tether_connection_width: float = 0.2,
    ridge_taper_length: float = 40.0,
    add_support_tips: bool = True,
) -> gf.Component:
    """Slab taper plus an aligned slab/ridge adiabatic extension.

    Along the component's +x direction (S-bend toward the outer tether), the
    extension is slab 1.0->0.8 um and ridge 0.8->0.1 um. Viewed from the
    original 0.8 um slab junction toward the S-bend, this is the requested
    slab 0.8->1.0 and ridge 0.1->0.8 progression.
    """
    if not 0 < ridge_taper_length <= SLAB_EXTENSION_LENGTH:
        raise ValueError(
            "ridge_taper_length must satisfy 0 < length <= "
            "SLAB_EXTENSION_LENGTH"
        )
    component = gf.Component()

    slab_extension = component.add_ref(
        tapered_fiber_adiabatic(
            length=SLAB_EXTENSION_LENGTH,
            width1=SLAB_EXTENSION_END_WIDTH,
            width2=SLAB_EXTENSION_START_WIDTH,
            taper_length=SLAB_EXTENSION_LENGTH,
            layer=NEGATIVE_RESIST_LAYER,
        )
    )
    ridge_extension = component.add_ref(
        tapered_fiber_adiabatic(
            length=SLAB_EXTENSION_LENGTH,
            width1=RIDGE_EXTENSION_END_WIDTH,
            width2=RIDGE_EXTENSION_START_WIDTH,
            # The ridge stays at 0.8 um next to the S-bend, then tapers over
            # the swept final section so its 0.1 um point remains aligned to
            # the slab's 0.8 um junction.
            taper_length=ridge_taper_length,
            layer=RIDGE_LAYER,
        )
    )
    outer_slab_taper = component.add_ref(
        tapered_fiber_adiabatic(
            length=SLAB_TAPER_LENGTH,
            width1=SLAB_EXTENSION_START_WIDTH,
            width2=tether_connection_width,
            taper_length=SLAB_TAPER_LENGTH,
            layer=NEGATIVE_RESIST_LAYER,
        )
    )
    outer_slab_taper.connect("o1", slab_extension.ports["o2"])

    # A lateral support pair stabilizes the longer suspended transition. Each
    # tip overlaps the local slab edge slightly and extends away from both
    # sides of the waveguide.
    support_u = SUPPORT_TIP_POSITION / SLAB_EXTENSION_LENGTH
    support_weight = 6 * support_u**5 - 15 * support_u**4 + 10 * support_u**3
    local_slab_width = SLAB_EXTENSION_END_WIDTH + (
        SLAB_EXTENSION_START_WIDTH - SLAB_EXTENSION_END_WIDTH
    ) * support_weight
    support_size = (
        SUPPORT_TIP_WIDTH,
        SUPPORT_TIP_LENGTH + SUPPORT_TIP_OVERLAP,
    )
    support_center_y = (
        local_slab_width / 2
        + (SUPPORT_TIP_LENGTH - SUPPORT_TIP_OVERLAP) / 2
    )
    if add_support_tips:
        for side in (-1, 1):
            support = component.add_ref(
                gf.components.rectangle(
                    size=support_size,
                    centered=True,
                    layer=NEGATIVE_RESIST_LAYER,
                )
            )
            support.move((SUPPORT_TIP_POSITION, side * support_center_y))

    component.add_port("o1", port=slab_extension.ports["o1"])
    component.add_port("o2", port=outer_slab_taper.ports["o2"])
    component.info["profile"] = "two_layer_quintic_adiabatic"
    component.info["slab_extension_length"] = SLAB_EXTENSION_LENGTH
    component.info["slab_taper_length"] = SLAB_TAPER_LENGTH
    component.info["ridge_taper_length"] = ridge_taper_length
    component.info["support_tip_size"] = list(support_size)
    component.info["support_tip_position"] = SUPPORT_TIP_POSITION
    component.info["support_tips_added"] = add_support_tips
    component.info["slab_widths_at_extension"] = [
        SLAB_EXTENSION_START_WIDTH,
        SLAB_EXTENSION_END_WIDTH,
    ]
    component.info["ridge_widths_at_extension"] = [
        RIDGE_EXTENSION_START_WIDTH,
        RIDGE_EXTENSION_END_WIDTH,
    ]
    return component


def make_tapered_coupler(
    tether_connection_width: float,
    ridge_taper_length: float,
    add_support_tips: bool = True,
    alignment_tick_layer=NEGATIVE_RESIST_LAYER,
):
    """Return a coupler whose narrow taper end matches its tether."""
    if not 0 < tether_connection_width < S_BEND_WIDTH:
        raise ValueError(
            "tether_connection_width must be positive and narrower than "
            "S_BEND_WIDTH"
        )

    taper_spec = partial(
        two_layer_tapered_fiber,
        tether_connection_width=tether_connection_width,
        ridge_taper_length=ridge_taper_length,
        add_support_tips=add_support_tips,
    )
    return partial(
        tapered_fiber_coupler,
        tapered_fiber_spec=partial(
            tapered_fiber_3d,
            taper_spec=taper_spec,
            add_doubleetch_strip=False,
            input_extension_length=0.0,
        ),
        output_bend=False,
        center_taper_length=0,
        center_straight_length=0,
        label=f"{tether_connection_width:g}",
        waveguide_label_size=TETHER_LABEL_SIZE,
        doubleetch_label_size=TETHER_LABEL_SIZE,
        waveguide_label_layer=MARKER_LAYER,
        doubleetch_label_layer=MARKER_LAYER,
        alignment_tick_layer=alignment_tick_layer,
        alignment_tick_window_layer=POSITIVE_RESIST_LAYER,
        alignment_tick_window_width=ALIGNMENT_TIP_WINDOW_WIDTH,
        alignment_tick_window_length=ALIGNMENT_TIP_WINDOW_LENGTH,
        alignment_tick_window_inward_shift=(
            ALIGNMENT_TIP_WINDOW_INWARD_SHIFT
        ),
        alignment_tick_x_offset=SLAB_EXTENSION_LENGTH,
        glue_layers=(POSITIVE_RESIST_LAYER, Layers.via),
        oxide_open_layer=POSITIVE_RESIST_LAYER,
        oxide_open_angle=LAYER12_CHANNEL_ANGLE,
        oxide_open_length=POSITIVE_CHANNEL_LENGTH,
        oxide_open_start_width=LAYER12_CHANNEL_START_WIDTH,
        oxide_open_start_at_taper_end=True,
        oxide_open_start_offset=LAYER12_CHANNEL_START_OFFSET,
        oxide_open_duplicate_layer=Layers.via,
        oxide_open_duplicate_angle=LAYER14_CHANNEL_ANGLE,
        oxide_open_duplicate_length=2000.0,
        oxide_open_duplicate_start_width=LAYER14_CHANNEL_START_WIDTH,
        oxide_open_duplicate_start_at_taper_end=False,
        oxide_open_duplicate_start_offset=(
            SLAB_EXTENSION_LENGTH + LAYER14_CHANNEL_START_OFFSET
        ),
    )


def add_positive_window(
    device: gf.Component,
    window_source: gf.Component,
    margin: float = POSITIVE_WINDOW_MARGIN,
    end_extension: float = POSITIVE_WINDOW_END_EXTENSION,
) -> gf.Component:
    """Add Layer 12 around the S-bend/tapers, excluding the tethers."""
    if margin <= 0:
        raise ValueError("POSITIVE_WINDOW_MARGIN must be positive")
    if end_extension < margin:
        raise ValueError(
            "POSITIVE_WINDOW_END_EXTENSION must be at least "
            "POSITIVE_WINDOW_MARGIN"
        )

    negative_layer = tuple(NEGATIVE_RESIST_LAYER)
    positive_layer = tuple(POSITIVE_RESIST_LAYER)

    # Flatten only a temporary copy for the offset calculation.
    positive_window = gf.Component()
    positive_window.add_ref(window_source)
    positive_window.flatten()
    positive_window.remove_layers(
        [layer for layer in positive_window.layers if tuple(layer) != negative_layer]
    )
    positive_window.offset(
        layer=negative_layer,
        distance=margin,
        corner_mode=2,
    )
    positive_window.remap_layers(
        {negative_layer: positive_layer},
        recursive=False,
    )

    ridge_protection = gf.Component()
    ridge_protection.add_ref(device)
    ridge_protection.flatten()
    ridge_layer = tuple(RIDGE_LAYER)
    ridge_protection.remove_layers(
        [
            layer
            for layer in ridge_protection.layers
            if tuple(layer) != ridge_layer
        ]
    )
    ridge_protection.offset(
        layer=ridge_layer,
        distance=RIDGE_PROTECTION_MARGIN,
        corner_mode=2,
    )
    ridge_protection.remap_layers(
        {ridge_layer: tuple(RIDGE_PROTECTION_LAYER)},
        recursive=False,
    )

    result = gf.Component()
    result.add_ref(device)
    result.add_ref(positive_window)
    result.add_ref(ridge_protection)
    for center, orientation, taper_width in zip(
        window_source.info["taper_end_centers"],
        window_source.info["taper_end_orientations"],
        window_source.info["taper_end_widths"],
        strict=True,
    ):
        endpoint_extension = result.add_ref(
            gf.components.rectangle(
                size=(end_extension, taper_width + 2 * margin),
                centered=True,
                layer=POSITIVE_RESIST_LAYER,
            )
        )
        endpoint_extension.rotate(orientation)
        angle = radians(orientation)
        endpoint_extension.move(
            (
                center[0] + end_extension / 2 * cos(angle),
                center[1] + end_extension / 2 * sin(angle),
            )
        )
    result.info["mask_mode"] = "dual_resist_shared_etch"
    result.info["negative_resist_layer"] = negative_layer
    result.info["positive_resist_layer"] = positive_layer
    result.info["positive_window_margin"] = float(margin)
    result.info["positive_window_end_extension"] = float(end_extension)
    result.info["ridge_protection_layer"] = tuple(RIDGE_PROTECTION_LAYER)
    result.info["ridge_protection_margin"] = RIDGE_PROTECTION_MARGIN
    return result


def build_layout() -> gf.Component:
    """Build width, ridge-length, and S-bend support-period sweeps."""
    name = Path(__file__).stem
    top_cell_name = f"{name}_L10_L12"

    gf.gpdk.PDK.activate()
    fin = gf.Component(top_cell_name)
    sweep_parameters = tuple(
        product(
            TETHER_CONNECTION_WIDTHS,
            RIDGE_TAPER_LENGTHS,
            SUPPORT_ANCHOR_PERIODS,
        )
    )
    device_count = len(sweep_parameters)
    chip_height = max(10e3, (device_count - 1) * DEVICE_Y_PITCH + 1000)
    chip_shape = (5e3, chip_height)

    fin.add_ref(
        gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0))
    )
    for marker_chip_shape, arm_length in (
        ((chip_shape[0], chip_shape[1]), 50),
        ((chip_shape[0] - 1000, chip_shape[1]), 80),
    ):
        # Smaller first-layer reference marker.
        fin.add_ref(
            calipermarker_array(
                chip_shape=marker_chip_shape,
                arm_length=arm_length,
                arm_width=LAYER10_MARKER_ARM_WIDTH,
                center_square_size=LAYER10_MARKER_CENTER_SQUARE_SIZE,
                layer1=NEGATIVE_RESIST_LAYER,
                layer2=None,
            )
        )
        # Larger second-layer marker centered on the Layer-10 marker.
        fin.add_ref(
            calipermarker_array(
                chip_shape=marker_chip_shape,
                arm_length=arm_length + LAYER12_MARKER_SIZE_INCREASE,
                arm_width=LAYER12_MARKER_ARM_WIDTH,
                center_square_size=LAYER12_MARKER_CENTER_SQUARE_SIZE,
                layer1=MARKER_LAYER,
                layer2=None,
            )
        )

    y_positions = tuple(
        (index - (device_count - 1) / 2) * DEVICE_Y_PITCH
        for index in range(device_count)
    )

    for y_position, (connection_width, ridge_taper_length, support_period) in zip(
        y_positions,
        sweep_parameters,
        strict=True,
    ):
        tether_spec = partial(
            TETHER_FACTORIES[TETHER_VARIANT],
            layer=NEGATIVE_RESIST_LAYER,
            pad_scale=TETHER_PAD_SCALE,
            connection_width=connection_width,
            connection_taper_length=TETHER_CONNECTION_BLEND_LENGTH,
        )
        common_device_kwargs = dict(
            chip_length=6000,
            tapered_fiber_angle=0,
            edge_coupler_spec=partial(
                edge_coupler,
                length=300,
                taper_length=100,
            ),
            include_edge_couplers=False,
            flatten=False,
            s_bend_width=S_BEND_WIDTH,
            s_bend_taper_length=S_BEND_TAPER_LENGTH,
            s_bend_half_length=S_BEND_HALF_LENGTH,
            s_bend_compact_180_radius=S_BEND_COMPACT_180_RADIUS,
            s_bend_vertical_half_span=S_BEND_VERTICAL_HALF_SPAN,
            ridge_s_bend_layer=RIDGE_LAYER,
            ridge_s_bend_width=RIDGE_EXTENSION_END_WIDTH,
        )
        device = tapered_fiber_inout(
            **common_device_kwargs,
            s_bend_support_layer=NEGATIVE_RESIST_LAYER,
            s_bend_support_pitch=support_period,
            s_bend_support_neck_width=SUPPORT_ANCHOR_NECK_WIDTH,
            s_bend_support_outer_width=SUPPORT_ANCHOR_OUTER_WIDTH,
            s_bend_support_neck_length=SUPPORT_ANCHOR_NECK_LENGTH,
            s_bend_support_taper_length=SUPPORT_ANCHOR_TAPER_LENGTH,
            s_bend_support_overlap=SUPPORT_ANCHOR_OVERLAP,
            s_bend_support_end_clearance=support_period,
            tapered_fiber_spec=make_tapered_coupler(
                connection_width,
                ridge_taper_length,
                add_support_tips=False,
            ),
            extra_rectangle_size=SUPPORT_RECTANGLE_SIZE,
            extra_rectangle_gap=EXTRA_RECTANGLE_GAP,
            extra_rectangle_layer=POSITIVE_RESIST_LAYER,
            extra_rectangle_fill_layer=Layers.ring,
            extra_rectangle_margin=0.0,
            extra_rectangle_surround_slot_width=(
                SUPPORT_SURROUND_SLOT_WIDTH
            ),
            tether_spec=tether_spec,
        )
        window_source = tapered_fiber_inout(
            **common_device_kwargs,
            tapered_fiber_spec=make_tapered_coupler(
                connection_width,
                ridge_taper_length,
                add_support_tips=False,
                alignment_tick_layer=MARKER_LAYER,
            ),
        )
        fin.add_ref(
            add_positive_window(device, window_source)
        ).move((0, y_position))

        detail_text = (
            f"W{connection_width:g}_V{TETHER_VARIANT}_"
            f"RL{ridge_taper_length:g}_P{support_period:g}"
        )
        detail_label = fin.add_ref(
            gf.components.text(
                text=detail_text,
                size=DETAIL_LABEL_SIZE,
                layer=MARKER_LAYER,
            )
        )
        detail_label.move(
            (
                -S_BEND_HALF_LENGTH + DETAIL_LABEL_X_OFFSET,
                y_position + DETAIL_LABEL_Y_OFFSET,
            )
        )

    fin.info["device_count"] = device_count
    fin.info["tether_connection_widths"] = list(TETHER_CONNECTION_WIDTHS)
    fin.info["tether_variant"] = TETHER_VARIANT
    fin.info["slab_taper_length"] = SLAB_TAPER_LENGTH
    fin.info["ridge_taper_lengths"] = list(RIDGE_TAPER_LENGTHS)
    fin.info["s_bend_width"] = S_BEND_WIDTH
    fin.info["s_bend_half_length"] = S_BEND_HALF_LENGTH
    fin.info["taper_profile"] = "quintic_adiabatic"
    fin.info["adiabatic_taper_points"] = ADIABATIC_TAPER_POINTS
    fin.info["ridge_layer"] = tuple(RIDGE_LAYER)
    fin.info["ridge_protection_layer"] = tuple(RIDGE_PROTECTION_LAYER)
    fin.info["ridge_protection_margin"] = RIDGE_PROTECTION_MARGIN
    fin.info["slab_extension_length"] = SLAB_EXTENSION_LENGTH
    fin.info["support_anchor_periods"] = list(SUPPORT_ANCHOR_PERIODS)
    fin.info["support_anchor_neck_width"] = SUPPORT_ANCHOR_NECK_WIDTH
    fin.info["support_anchor_outer_width"] = SUPPORT_ANCHOR_OUTER_WIDTH
    fin.info["support_anchor_neck_length"] = SUPPORT_ANCHOR_NECK_LENGTH
    fin.info["support_anchor_taper_length"] = SUPPORT_ANCHOR_TAPER_LENGTH
    fin.info["support_anchor_overlap"] = SUPPORT_ANCHOR_OVERLAP
    fin.info["slab_extension_widths"] = [
        SLAB_EXTENSION_START_WIDTH,
        SLAB_EXTENSION_END_WIDTH,
    ]
    fin.info["ridge_extension_widths"] = [
        RIDGE_EXTENSION_START_WIDTH,
        RIDGE_EXTENSION_END_WIDTH,
    ]
    fin.info["alignment_tip_window_size"] = [
        ALIGNMENT_TIP_WINDOW_WIDTH,
        ALIGNMENT_TIP_WINDOW_LENGTH,
    ]
    fin.info["alignment_tip_slab_junction_offset"] = SLAB_EXTENSION_LENGTH
    fin.info["sweep_parameters"] = [
        [float(width), float(ridge_taper_length), float(support_period)]
        for width, ridge_taper_length, support_period in sweep_parameters
    ]
    fin.info["mask_mode"] = "dual_resist_shared_etch"
    fin.info["interlayer_boolean_applied"] = False
    fin.info["negative_resist_layer"] = tuple(NEGATIVE_RESIST_LAYER)
    fin.info["positive_resist_layer"] = tuple(POSITIVE_RESIST_LAYER)
    fin.info["positive_window_margin"] = POSITIVE_WINDOW_MARGIN
    fin.info["positive_window_end_extension"] = (
        POSITIVE_WINDOW_END_EXTENSION
    )
    fin.info["marker_layer"] = tuple(MARKER_LAYER)
    fin.info["detail_label_offset"] = [
        DETAIL_LABEL_X_OFFSET,
        DETAIL_LABEL_Y_OFFSET,
    ]
    fin.info["detail_label_size"] = DETAIL_LABEL_SIZE
    fin.info["tether_pad_scale"] = TETHER_PAD_SCALE
    fin.info["support_rectangle_size"] = list(SUPPORT_RECTANGLE_SIZE)
    fin.info["support_surround_slot_width"] = SUPPORT_SURROUND_SLOT_WIDTH
    fin.info["layer13_support_rectangles_only"] = True
    fin.info["layer12_channel_angle"] = LAYER12_CHANNEL_ANGLE
    fin.info["layer14_channel_angle"] = LAYER14_CHANNEL_ANGLE
    fin.info["layer12_channel_start_width"] = (
        LAYER12_CHANNEL_START_WIDTH
    )
    fin.info["layer14_channel_start_width"] = (
        LAYER14_CHANNEL_START_WIDTH
    )
    fin.info["layer14_channel_start_offset"] = (
        LAYER14_CHANNEL_START_OFFSET
    )
    fin.info["layer12_channel_start_offset"] = (
        LAYER12_CHANNEL_START_OFFSET
    )
    fin.info["positive_channel_length"] = POSITIVE_CHANNEL_LENGTH
    fin.info["tether_rectangle_slot"] = False
    return fin


if __name__ == "__main__":
    fin = build_layout()
    gds_save_options = gf.kdb.SaveLayoutOptions()
    gds_save_options.gds2_max_vertex_count = 2000
    fin.write_gds(
        os.path.join(GDS, f"{fin.name}.gds"),
        save_options=gds_save_options,
        with_metadata=False,
    )
