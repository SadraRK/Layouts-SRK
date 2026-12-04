"""
Reusable exact-length Euler meanders and compact nested sweeps.

:func:`meander_path` is the bare serpentine centerline, for a component to sweep its own
cross section along.
"""

import warnings

import gdsfactory as gf
import numpy as np
from scipy.optimize import brentq

from layout.core.layers import Layers
from layout.core.routing import _arcs_to_segments, _segments_to_path, _solve_circular

# Default values for the reusable meander factories.
LENGTHS = (5000, 7000, 9000, 11000)
N_MEANDERS = 8
WIDTH_START = 0.5
WIDTH_STEP = 0.1
CUSTOM_WIDTHS = None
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
BUNDLE_COLUMN_GAP = 200
BUNDLES_PER_ROW = 1


def _resolve_widths(
    n_meanders: int,
    widths: tuple[float, ...] | None,
    width_start: float,
    width_step: float,
    allow_duplicate_widths: bool = False,
) -> tuple[float, ...]:
    """Return custom widths or generate one width for each meander."""
    if n_meanders < 1:
        raise ValueError("n_meanders must be positive")
    if widths is not None:
        if len(widths) != n_meanders:
            raise ValueError("the number of custom widths must equal n_meanders")
        resolved_widths = tuple(float(width) for width in widths)
    else:
        if width_start <= 0 or width_step <= 0:
            raise ValueError("width_start and width_step must be positive")
        resolved_widths = tuple(
            round(width_start + index * width_step, 12) for index in range(n_meanders)
        )
    if any(width <= 0 for width in resolved_widths):
        raise ValueError("all widths must be positive")
    if not allow_duplicate_widths and len(set(resolved_widths)) != len(resolved_widths):
        raise ValueError("widths must be unique")
    return resolved_widths


def _resolve_meander_lengths(
    n_meanders: int,
    first_length: float,
    length_step: float,
    length_offsets: tuple[float, ...] | None,
) -> tuple[float, ...]:
    """Return equal or increasing target lengths for one nested bundle."""
    if first_length <= 0:
        raise ValueError("first_length must be positive")
    if length_offsets is not None:
        if len(length_offsets) != n_meanders:
            raise ValueError("the number of length offsets must equal n_meanders")
        target_lengths = tuple(first_length + float(offset) for offset in length_offsets)
    else:
        if length_step < 0:
            raise ValueError("length_step must be non-negative")
        target_lengths = tuple(first_length + index * length_step for index in range(n_meanders))
    if any(length <= 0 for length in target_lengths):
        raise ValueError("all meander lengths must be positive")
    if any(later < former for former, later in zip(target_lengths, target_lengths[1:])):
        raise ValueError("each meander length must be equal to or greater than the previous one")
    return target_lengths


@gf.cell
def euler_meander(
    width: float = WIDTH_START,
    arm_length: float = 2000,
    target_length: float | None = None,
    n_turns: int = N_TURNS,
    bend_radius: float = MINIMUM_BEND_RADIUS,
    bend_radii: tuple[float, ...] | None = None,
    facet_straight_length: float = FACET_STRAIGHT_LENGTH,
    facet_bend_radius: float = FACET_BEND_RADIUS,
    input_straight_length: float = INPUT_STRAIGHT_LENGTH,
    output_straight_length: float = OUTPUT_STRAIGHT_LENGTH,
    input_horizontal_offset: float = 0,
    output_horizontal_offset: float = 0,
    same_x_facets: bool = True,
    euler_ratio: float = EULER_RATIO,
    npoints: int = NPOINTS,
    layer=Layers.wg,
) -> gf.Component:
    """Meander made from straight arms and alternating 180-degree Euler bends.

    The number of turns is odd, so the last meander reversal is one continuous
    180-degree Euler U-bend and the two facets share x.  The input bends downward and
    the output upward, each through a 90-degree Euler access bend.

    Parameters
    ----------
    width : float
        Waveguide width, in microns.
    arm_length : float
        Length of each straight arm, in microns; solved instead when *target_length*
        is given.
    target_length : float or None
        Length, in microns, of the horizontal meander section alone.
    n_turns : int
        Number of 180-degree turns; odd, and equal to the length of *bend_radii* when
        that is given.
    bend_radius : float
        Radius, in microns, of every turn when *bend_radii* is ``None``.
    bend_radii : tuple of float or None
        Radius, in microns, of each turn in order.
    facet_straight_length : float
        Extension, in microns, of the first and last arms; at least twice the largest
        bend radius, so the facets extend beyond the bends.
    facet_bend_radius : float
        Radius, in microns, of the two 90-degree access bends.
    input_straight_length, output_straight_length : float
        Vertical terminal straights, in microns, whose final lengths are set by
        cleaving.
    input_horizontal_offset, output_horizontal_offset : float
        Horizontal straights, in microns, between the meander and each access bend.
    same_x_facets : bool
        Requires the two facets to share x, so the two horizontal offsets must match.
    euler_ratio : float
        Euler fraction ``p`` of every bend, in ``(0, 1]``.
    npoints : int
        Points sampling each 180-degree bend; at least 3.

    Returns
    -------
    gf.Component
        Port ``o1`` (output) facing up and ``o2`` (input) facing down.
        ``info["total_length"]`` covers the meander, access bends and horizontal
        offsets but not the two terminal straights; ``info["drawn_total_length"]`` is
        the complete as-drawn centerline length.
    """
    if width <= 0:
        raise ValueError("width must be positive")
    if bend_radii is None:
        if n_turns < 1:
            raise ValueError("n_turns must be positive")
        turn_radii = (float(bend_radius),) * n_turns
    else:
        if not bend_radii:
            raise ValueError("bend_radii must contain at least one radius")
        turn_radii = tuple(float(radius) for radius in bend_radii)
        if len(turn_radii) != n_turns:
            raise ValueError("n_turns must match the number of values in bend_radii")
    if n_turns % 2 == 0:
        raise ValueError("n_turns must be an odd integer")
    if any(radius <= 0 for radius in turn_radii):
        raise ValueError("all bend radii must be positive")
    if bend_radius <= 0:
        raise ValueError("bend_radius must be positive")
    if facet_bend_radius <= 0:
        raise ValueError("facet_bend_radius must be positive")
    if input_straight_length < 0 or output_straight_length < 0:
        raise ValueError("input/output straight lengths must be non-negative")
    if input_horizontal_offset < 0 or output_horizontal_offset < 0:
        raise ValueError("input/output horizontal offsets must be non-negative")
    if same_x_facets and abs(input_horizontal_offset - output_horizontal_offset) > 1e-9:
        raise ValueError("same_x_facets requires equal input/output horizontal offsets")
    maximum_bend_radius = max(turn_radii)
    if facet_straight_length < 2 * maximum_bend_radius:
        raise ValueError(
            "facet_straight_length must be at least twice the largest bend "
            "radius so the "
            "facets extend beyond the left-side Euler bends"
        )
    if not 0 < euler_ratio <= 1:
        raise ValueError("euler_ratio must be in the interval (0, 1]")
    if npoints and npoints < 3:
        raise ValueError(
            f"npoints={npoints} is too few to sample a bend; use at least 3, or leave it "
            "unset to sample automatically, else the Euler solve divides by zero and "
            "writes an overflowed polygon"
        )

    turn_lengths = tuple(
        float(
            gf.path.euler(
                radius=radius,
                angle=180,
                p=euler_ratio,
                use_eff=True,
                npoints=npoints,
            ).length()
        )
        for radius in turn_radii
    )
    total_turn_length = sum(turn_lengths)
    if target_length is not None:
        arm_length = (target_length - 2 * facet_straight_length - total_turn_length) / (n_turns + 1)
    if arm_length <= 0:
        raise ValueError("arm_length must be positive")

    path = gf.Path()

    # The first and last arms include equal facet extensions. Because the
    # number of U-turns is odd, this places o1 and o2 at the same x coordinate.
    path.append(gf.path.straight(length=arm_length + facet_straight_length))
    for turn_index, turn_radius in enumerate(turn_radii):
        turn_angle = 180 if turn_index % 2 == 0 else -180
        path.append(
            gf.path.euler(
                radius=turn_radius,
                angle=turn_angle,
                p=euler_ratio,
                use_eff=True,
                npoints=npoints,
            )
        )
        next_arm_length = arm_length
        if turn_index == n_turns - 1:
            next_arm_length += facet_straight_length
        path.append(gf.path.straight(length=next_arm_length))

    xs = gf.cross_section.strip(width=width, layer=layer)
    meander_core = gf.path.extrude(path, cross_section=xs)

    component = gf.Component()
    core_reference = component.add_ref(meander_core)

    input_core_connection = core_reference.ports["o1"]
    if input_horizontal_offset > 0:
        input_horizontal = component.add_ref(
            gf.components.straight(
                length=input_horizontal_offset,
                cross_section=xs,
            )
        )
        input_horizontal.connect("o2", input_core_connection)
        input_core_connection = input_horizontal.ports["o1"]

    output_core_connection = core_reference.ports["o2"]
    if output_horizontal_offset > 0:
        output_horizontal = component.add_ref(
            gf.components.straight(
                length=output_horizontal_offset,
                cross_section=xs,
            )
        )
        output_horizontal.connect("o1", output_core_connection)
        output_core_connection = output_horizontal.ports["o2"]

    access_bend = gf.components.bend_euler(
        radius=facet_bend_radius,
        angle=-90,
        p=euler_ratio,
        cross_section=xs,
    )
    input_bend = component.add_ref(access_bend)
    input_bend.connect("o2", input_core_connection)

    input_connection = input_bend.ports["o1"]
    if input_straight_length > 0:
        input_straight = component.add_ref(
            gf.components.straight(
                length=input_straight_length,
                cross_section=xs,
            )
        )
        input_straight.connect("o2", input_connection)
        input_connection = input_straight.ports["o1"]

    # An odd number of U-turns leaves o2 pointing west, so one 90-degree bend turns it up.
    bend_up = gf.components.bend_euler(
        radius=facet_bend_radius,
        angle=-90,
        p=euler_ratio,
        cross_section=xs,
    )
    output_bend = component.add_ref(bend_up)
    output_bend.connect("o1", output_core_connection)
    output_connection = output_bend.ports["o2"]
    output_bend_length = float(bend_up.info["length"])

    if output_straight_length > 0:
        output_straight = component.add_ref(
            gf.components.straight(
                length=output_straight_length,
                cross_section=xs,
            )
        )
        output_straight.connect("o1", output_connection)
        output_connection = output_straight.ports["o2"]

    component.add_port("o1", port=output_connection)
    component.add_port("o2", port=input_connection)

    input_bend_length = float(access_bend.info["length"])
    terminal_straight_length = input_straight_length + output_straight_length
    measured_access_length = (
        input_bend_length + output_bend_length + input_horizontal_offset + output_horizontal_offset
    )
    component.info["length"] = float(path.length())
    component.info["total_length"] = float(path.length() + measured_access_length)
    component.info["drawn_total_length"] = float(
        path.length() + measured_access_length + terminal_straight_length
    )
    component.info["access_routing_length"] = float(measured_access_length)
    component.info["drawn_access_routing_length"] = float(
        measured_access_length + terminal_straight_length
    )
    component.info["cleave_excluded_length"] = float(terminal_straight_length)
    component.info["length_excluding_facet_straights"] = float(
        path.length() - 2 * facet_straight_length
    )
    component.info["width"] = float(width)
    component.info["arm_length"] = float(arm_length)
    component.info["n_turns"] = int(n_turns)
    component.info["bend_radius"] = float(bend_radius)
    component.info["bend_radii"] = list(turn_radii)
    component.info["turn_lengths"] = list(turn_lengths)
    component.info["turn_length"] = float(total_turn_length)
    component.info["facet_straight_length"] = float(facet_straight_length)
    component.info["facet_bend_radius"] = float(facet_bend_radius)
    component.info["input_straight_length"] = float(input_straight_length)
    component.info["output_straight_length"] = float(output_straight_length)
    component.info["input_horizontal_offset"] = float(input_horizontal_offset)
    component.info["output_horizontal_offset"] = float(output_horizontal_offset)
    component.info["same_x_facets"] = bool(same_x_facets)
    component.info["bend_type"] = "180_degree_and_90_degree_euler"
    if target_length is not None:
        component.info["target_length"] = float(target_length)
        if abs(float(path.length()) - target_length) > 1e-2:
            raise ValueError(
                f"generated length {path.length():.6f} does not match target {target_length:.6f}"
            )

    if component.ports["o2"].orientation != 270:
        raise ValueError("input facet does not point downward")
    if component.ports["o1"].orientation != 90:
        raise ValueError("output facet does not point upward")
    if (
        same_x_facets
        and abs(float(component.ports["o1"].center[0]) - float(component.ports["o2"].center[0]))
        > 1e-3
    ):
        raise ValueError("input and output facets are not aligned in x")
    return component


@gf.cell
def interleaved_euler_meander_bundle(
    target_length: float = 9000,
    n_meanders: int = N_MEANDERS,
    widths: tuple[float, ...] | None = CUSTOM_WIDTHS,
    width_start: float = WIDTH_START,
    width_step: float = WIDTH_STEP,
    length_step: float = MEANDER_LENGTH_STEP,
    length_offsets: tuple[float, ...] | None = CUSTOM_LENGTH_OFFSETS,
    n_turns: int = N_TURNS,
    minimum_bend_radius: float = MINIMUM_BEND_RADIUS,
    bend_radius_step: float = BEND_RADIUS_STEP,
    facet_straight_length: float = FACET_STRAIGHT_LENGTH,
    facet_bend_radius: float = FACET_BEND_RADIUS,
    access_x_step: float = ACCESS_X_STEP,
    input_straight_length: float = INPUT_STRAIGHT_LENGTH,
    output_straight_length: float = OUTPUT_STRAIGHT_LENGTH,
    minimum_waveguide_gap: float = MINIMUM_WAVEGUIDE_GAP,
    euler_ratio: float = EULER_RATIO,
    npoints: int = NPOINTS,
    add_labels: bool = True,
    label_size: float = 8,
    label_offset: float = 20,
    allow_duplicate_widths: bool = False,
    layer=Layers.wg,
    label_layer=Layers.label,
) -> gf.Component:
    """Nest several meanders using complementary alternating bend radii.

    For each waveguide, the radius alternates between its inside and outside values
    for exactly ``n_turns`` bends.  The initial y offsets make corresponding turns
    concentric, so the waveguides interleave without crossing while keeping their
    target centerline lengths.

    Parameters
    ----------
    target_length : float
        Length, in microns, of the first device, excluding only the two terminal
        vertical cleave straights.
    widths : tuple of float or None
        Width of each meander, in microns; ``None`` generates ``n_meanders`` widths
        from *width_start* in steps of *width_step*.
    length_step : float
        Length increase, in microns, of each later device; ``0`` gives every device
        *target_length*.
    length_offsets : tuple of float or None
        Non-decreasing offset of each device's length from *target_length*, in
        microns; takes precedence over *length_step*.
    n_turns : int
        Number of 180-degree turns per meander; positive and odd.
    minimum_bend_radius, bend_radius_step : float
        Smallest radius level and the step between levels, in microns; the step must
        cover the widest waveguide plus *minimum_waveguide_gap*.
    facet_straight_length : float
        As in :func:`euler_meander`, raised to twice the largest bend radius when
        shorter.
    access_x_step : float
        Step, in microns, in horizontal access offset between neighboring waveguides;
        at least the widest waveguide plus *minimum_waveguide_gap*.
    minimum_waveguide_gap : float
        Smallest clearance between neighboring waveguides, in microns.
    label_size, label_offset : float
        Label text size and its distance east of the meanders, in microns.
    allow_duplicate_widths : bool
        Lets a width repeat, for several length groups sweeping the same widths inside
        one nested stack; ports are then named per device and length.

    Returns
    -------
    gf.Component
        Ports ``w<width>_o1``/``w<width>_o2`` per meander, or
        ``d<index>_L<length>mm_w<width>_o1``/``_o2`` with *allow_duplicate_widths*,
        decimal points written ``p``.

    See Also
    --------
    euler_meander : The single meander and the parameters not listed here.
    """
    widths = _resolve_widths(
        n_meanders=n_meanders,
        widths=widths,
        width_start=width_start,
        width_step=width_step,
        allow_duplicate_widths=allow_duplicate_widths,
    )
    target_lengths = _resolve_meander_lengths(
        n_meanders=n_meanders,
        first_length=target_length,
        length_step=length_step,
        length_offsets=length_offsets,
    )
    if n_turns < 1 or n_turns % 2 == 0:
        raise ValueError("n_turns must be a positive odd integer")
    if (
        minimum_bend_radius <= 0
        or bend_radius_step <= 0
        or facet_bend_radius <= 0
        or access_x_step <= 0
    ):
        raise ValueError("bend radii and radius steps must be positive")
    required_radial_pitch = max(widths) + minimum_waveguide_gap
    if bend_radius_step < required_radial_pitch:
        raise ValueError(
            f"bend_radius_step={bend_radius_step:g} is too small; use at least "
            f"{required_radial_pitch:g} um for the requested widths and gap"
        )
    if access_x_step < required_radial_pitch:
        raise ValueError(
            f"access_x_step={access_x_step:g} is too small; use at least "
            f"{required_radial_pitch:g} um, else the terminal facet straights merge"
        )

    radius_levels = tuple(
        minimum_bend_radius + index * bend_radius_step for index in range(len(widths))
    )
    maximum_radius = max(radius_levels)
    facet_straight_length = max(facet_straight_length, 2 * maximum_radius)

    c = gf.Component()
    radius_patterns: list[list[float]] = []
    input_access_x_offsets: list[float] = []
    output_access_x_offsets: list[float] = []
    generated_lengths: list[float] = []
    core_target_lengths: list[float] = []
    references = []

    for waveguide_index, (width, individual_target_length) in enumerate(
        zip(widths, target_lengths, strict=True)
    ):
        inside_radius = radius_levels[waveguide_index]
        outside_radius = radius_levels[-1 - waveguide_index]
        turn_pattern = tuple(
            inside_radius if turn_index % 2 == 0 else outside_radius
            for turn_index in range(n_turns)
        )
        radius_patterns.append(list(turn_pattern))
        input_access_x_offset = (len(widths) - 1 - waveguide_index) * access_x_step
        # Matching offsets preserve the same x coordinate for both facets.
        output_access_x_offset = input_access_x_offset
        input_access_x_offsets.append(float(input_access_x_offset))
        output_access_x_offsets.append(float(output_access_x_offset))

        # Subtract the access routing so every width has the same measured length.
        xs = gf.cross_section.strip(width=width, layer=layer)
        access_bend = gf.components.bend_euler(
            radius=facet_bend_radius,
            angle=-90,
            p=euler_ratio,
            cross_section=xs,
        )
        access_routing_length = (
            2 * float(access_bend.info["length"]) + input_access_x_offset + output_access_x_offset
        )
        core_target_length = individual_target_length - access_routing_length
        if core_target_length <= 0:
            raise ValueError(
                f"target length {individual_target_length:g} um is too short "
                f"for {access_routing_length:g} um of access routing"
            )
        core_target_lengths.append(float(core_target_length))
        meander = euler_meander(
            width=width,
            target_length=core_target_length,
            n_turns=n_turns,
            bend_radii=turn_pattern,
            facet_straight_length=facet_straight_length,
            facet_bend_radius=facet_bend_radius,
            input_straight_length=input_straight_length,
            output_straight_length=output_straight_length,
            input_horizontal_offset=input_access_x_offset,
            output_horizontal_offset=output_access_x_offset,
            euler_ratio=euler_ratio,
            npoints=npoints,
            layer=layer,
        )
        reference = c.add_ref(meander)
        # Concentric first bends; complementary radii then nest the guides without crossing.
        start_y_offset = maximum_radius - inside_radius
        reference.movey(start_y_offset)
        references.append(reference)

        width_tag = f"{width:g}".replace(".", "p")
        if allow_duplicate_widths:
            length_tag = f"{individual_target_length / 1000:g}".replace(".", "p")
            port_prefix = f"d{waveguide_index + 1}_L{length_tag}mm_w{width_tag}"
        else:
            port_prefix = f"w{width_tag}"
        c.add_port(f"{port_prefix}_o1", port=reference.ports["o1"])
        c.add_port(f"{port_prefix}_o2", port=reference.ports["o2"])
        generated_lengths.append(float(meander.info["total_length"]))

    if add_labels:
        label_x = max(float(reference.xmax) for reference in references) + label_offset
        label_y = min(float(reference.ymin) for reference in references)
        for waveguide_index, (width, target, pattern) in enumerate(
            zip(widths, target_lengths, radius_patterns, strict=True)
        ):
            label = gf.components.text(
                text=(
                    f"W{width:g}um_L{target / 1000:g}mm_R"
                    + "-".join(f"{radius:g}" for radius in pattern)
                ),
                size=label_size,
                layer=label_layer,
            )
            label_reference = c.add_ref(label)
            label_reference.move((label_x, label_y + waveguide_index * (label_size + 4)))

    c.info["device_count"] = len(widths)
    c.info["target_length"] = target_length
    c.info["target_lengths"] = list(target_lengths)
    c.info["core_target_lengths"] = core_target_lengths
    c.info["length_step"] = length_step
    c.info["length_offsets"] = list(length_offsets) if length_offsets is not None else None
    c.info["widths"] = list(widths)
    c.info["radius_levels"] = list(radius_levels)
    c.info["radius_patterns"] = radius_patterns
    c.info["input_access_x_offsets"] = input_access_x_offsets
    c.info["output_access_x_offsets"] = output_access_x_offsets
    c.info["n_turns"] = n_turns
    c.info["bend_type"] = "complementary_180_degree_euler"
    c.info["maximum_length_error"] = max(
        abs(generated_length - target)
        for generated_length, target in zip(generated_lengths, target_lengths, strict=True)
    )
    return c


@gf.cell
def interleaved_width_length_euler_meander_sweep(
    lengths: tuple[float, ...] = LENGTHS,
    n_meanders: int = N_MEANDERS,
    widths: tuple[float, ...] | None = CUSTOM_WIDTHS,
    width_start: float = WIDTH_START,
    width_step: float = WIDTH_STEP,
    length_step: float = MEANDER_LENGTH_STEP,
    length_offsets: tuple[float, ...] | None = CUSTOM_LENGTH_OFFSETS,
    n_turns: int = N_TURNS,
    minimum_bend_radius: float = MINIMUM_BEND_RADIUS,
    bend_radius_step: float = BEND_RADIUS_STEP,
    facet_straight_length: float = FACET_STRAIGHT_LENGTH,
    facet_bend_radius: float = FACET_BEND_RADIUS,
    access_x_step: float = ACCESS_X_STEP,
    input_straight_length: float = INPUT_STRAIGHT_LENGTH,
    output_straight_length: float = OUTPUT_STRAIGHT_LENGTH,
    minimum_waveguide_gap: float = MINIMUM_WAVEGUIDE_GAP,
    bundle_gap: float = BUNDLE_GAP,
    bundle_x_offset: float = BUNDLE_X_OFFSET,
    bundle_column_gap: float = BUNDLE_COLUMN_GAP,
    bundles_per_row: int = BUNDLES_PER_ROW,
    euler_ratio: float = EULER_RATIO,
    npoints: int = NPOINTS,
    add_labels: bool = True,
    layer=Layers.wg,
    label_layer=Layers.label,
) -> gf.Component:
    """Arrange compact interleaved width bundles in a configurable grid.

    Parameters
    ----------
    lengths : tuple of float
        Target length of each bundle, in microns, consumed row by row:
        ``bundles_per_row=2`` pairs the first two lengths in the first row and the next
        two in the second.
    bundle_gap : float
        Vertical gap between rows, in microns.
    bundle_x_offset : float
        Horizontal shift, in microns, of each later row over the one before it.
    bundle_column_gap : float
        Gap between adjacent bundles in a row, in microns.

    Returns
    -------
    gf.Component
        Each bundle's ports, prefixed ``L<length>mm_``.

    See Also
    --------
    interleaved_euler_meander_bundle : One bundle and the parameters not listed here.
    """
    if not lengths:
        raise ValueError("lengths must contain at least one value")
    if bundle_gap < 0 or bundle_column_gap < 0:
        raise ValueError("bundle gaps must be non-negative")
    if bundles_per_row < 1:
        raise ValueError("bundles_per_row must be a positive integer")
    resolved_widths = _resolve_widths(
        n_meanders=n_meanders,
        widths=widths,
        width_start=width_start,
        width_step=width_step,
    )

    c = gf.Component()
    y_cursor = 0.0
    maximum_length_error = 0.0
    x_cursor = 0.0
    row_ymax = 0.0
    bundle_grid_positions: list[list[int]] = []

    for length_index, length in enumerate(lengths):
        row_index = length_index // bundles_per_row
        column_index = length_index % bundles_per_row
        if column_index == 0:
            x_cursor = row_index * bundle_x_offset
            row_ymax = y_cursor

        bundle = interleaved_euler_meander_bundle(
            target_length=length,
            n_meanders=n_meanders,
            widths=resolved_widths,
            width_start=width_start,
            width_step=width_step,
            length_step=length_step,
            length_offsets=length_offsets,
            n_turns=n_turns,
            minimum_bend_radius=minimum_bend_radius,
            bend_radius_step=bend_radius_step,
            facet_straight_length=facet_straight_length,
            facet_bend_radius=facet_bend_radius,
            access_x_step=access_x_step,
            input_straight_length=input_straight_length,
            output_straight_length=output_straight_length,
            minimum_waveguide_gap=minimum_waveguide_gap,
            euler_ratio=euler_ratio,
            npoints=npoints,
            add_labels=add_labels,
            layer=layer,
            label_layer=label_layer,
        )
        reference = c.add_ref(bundle)
        maximum_length_error = max(
            maximum_length_error,
            float(bundle.info["maximum_length_error"]),
        )
        reference.move(
            (
                x_cursor - float(reference.xmin),
                y_cursor - float(reference.ymin),
            )
        )
        bundle_grid_positions.append([row_index, column_index])

        length_tag = f"{length / 1000:g}".replace(".", "p")
        for port in reference.ports:
            c.add_port(f"L{length_tag}mm_{port.name}", port=port)
        x_cursor = float(reference.xmax) + bundle_column_gap
        row_ymax = max(row_ymax, float(reference.ymax))
        row_is_complete = column_index == bundles_per_row - 1
        final_bundle = length_index == len(lengths) - 1
        if row_is_complete or final_bundle:
            y_cursor = row_ymax + bundle_gap

    c.info["device_count"] = len(lengths) * n_meanders
    c.info["lengths"] = list(lengths)
    c.info["widths"] = list(resolved_widths)
    c.info["length_step"] = length_step
    c.info["length_offsets"] = list(length_offsets) if length_offsets is not None else None
    c.info["minimum_waveguide_gap"] = minimum_waveguide_gap
    c.info["bundles_per_row"] = bundles_per_row
    c.info["bundle_column_gap"] = bundle_column_gap
    c.info["bundle_x_offset"] = bundle_x_offset
    c.info["bundle_grid_positions"] = bundle_grid_positions
    c.info["radius_levels"] = [
        minimum_bend_radius + index * bend_radius_step for index in range(len(resolved_widths))
    ]
    c.info["n_turns"] = n_turns
    c.info["bend_type"] = "complementary_180_degree_euler"
    c.info["maximum_length_error"] = maximum_length_error
    return c


def meander_path(
    length=6200,
    pitch=None,
    radius=100,
    n_segments=10,
    end_length=None,
    end_pitch=None,
    lead_length=500,
    lead_offset=400,
    lead_radius=None,
    lead_shift=0,
    lead_sbend=0,
    lead_meander=0,
    lead_end=None,
) -> list[gf.Path]:
    r"""Serpentine centerline with a lead off each end, its rows centered on the origin.

    The path enters down the top lead at ``x = -lead_shift``, turns east, S-bends away from
    the rows by ``lead_sbend``, runs on to the first row's east end, drops onto it and runs
    ``n_segments`` rows downward, alternating direction. Off the last row's end it drops,
    runs back, S-bends toward the rows and turns down the bottom lead at ``x = lead_shift``.
    A ``lead_meander`` folds each run into columns spanning that depth below it, as many as
    fit, each U-turn at the lead radius where it starts.

    Every bend is an Euler bend with its radius the tightest radius of curvature. A reversal
    is two quarter turns and a straight; a ``pitch`` under their height turns it into a bulb
    instead -- a bend away by :math:`\alpha`, round by :math:`180^\circ + 2\alpha` and back
    by :math:`\alpha`, with :math:`\alpha` solved for the pitch, negative where the pitch is
    near the quarter turns' height.

    Parameters
    ----------
    length : float
        Straight length of each row, in microns.
    pitch : float, optional
        Row-to-row spacing, in microns; ``None`` is the height of two quarter turns. A bulb is
        taller than the pitch, so bulbs on the same side, ``2 * pitch`` apart, can meet.
    radius : float
        Minimum bend radius of the rows' reversals, in microns.
    n_segments : int
        Number of rows.
    end_length : float, optional
        Length of the first and last rows, in microns, cut back from their lead ends; ``None``
        is ``length``.
    end_pitch : float, optional
        Spacing of the first and last rows from their neighbors, in microns, room for a taper
        running on into them, at their lead ends; each eases in to ``pitch`` on two circular
        arcs by its center, so every reversal is the same. ``None`` is ``pitch``.
    lead_length : float
        Straight length of each lead out to its end, in microns.
    lead_offset : float
        Distance from each lead's run back to its neighboring row, in microns; at least the
        height of the two quarter turns that drop from it.
    lead_radius : float OR callable, optional
        Minimum bend radius of each lead's turns, in microns, or a function of the distance
        along the lead from its end, in microns, to that radius -- each turn, S-bend or
        U-turn takes it where it starts. ``None`` is ``radius``.
    lead_shift : float
        Distance of each lead's final straight from ``x = 0``, in microns, the top one to the
        west and the bottom one to the east.
    lead_sbend : float
        How far each lead's run steps back toward the rows before its final turn, in microns.
    lead_meander : float
        Depth of the columns each lead's run folds into, in microns; 0 runs it straight.
    lead_end : tuple of float, optional
        End of the top lead, ``(x, y)`` in microns, east of the rows and below the first row.
        The lead then runs ``lead_offset`` on past the first row's east end, turns south,
        turns east at ``y`` and runs out to ``x``; the bottom lead is it turned half round,
        so ``n_segments`` must be odd. A ``lead_meander`` folds the top of the southward leg
        into columns reaching that far east. ``lead_length``, ``lead_shift`` and
        ``lead_sbend`` go unused.

    Returns
    -------
    list of gf.Path
        End to end: the top lead, from its end heading south; the rows and reversals in
        turn; the bottom lead, ending heading south. Rows of one length, and reversals of one
        hand, are congruent, so a sweep can draw each once.
    """
    end_length = length if end_length is None else end_length
    lead_radius = radius if lead_radius is None else lead_radius
    radius_at = lead_radius if callable(lead_radius) else (lambda _: lead_radius)

    def bend(angle, r=radius):
        return gf.path.euler(radius=r, angle=angle)

    def quarter(r):
        """Run and drop of one quarter turn."""
        return float(bend(90, r).points[-1, 1])

    def bulb(alpha, sign):
        return bend(-sign * alpha) + bend(sign * (180 + 2 * alpha)) + bend(-sign * alpha)

    step = 2 * quarter(radius)  # height of two quarter turns
    pitch = step if pitch is None else pitch
    end_pitch = pitch if end_pitch is None else end_pitch
    if min(pitch, end_pitch) <= 0:
        raise ValueError(f"meander_path: pitch={pitch:g} um must be positive")

    def alpha(gap):
        """The bulb angle that lands a reversal ``gap`` on."""
        # A negative alpha bends in first, for gaps between a half turn and two quarter turns.
        return brentq(lambda a: bulb(a, 1).points[-1, 1] - gap, -45, 89)

    if pitch < step:
        height = float(np.ptp(bulb(alpha(pitch), 1).points[:, 1]))
        if height >= 2 * pitch:
            warnings.warn(
                f"meander_path: each bulb is {height:.0f} um tall, so bulbs on the same side, "
                f"{2 * pitch:g} um apart, overlap",
                stacklevel=2,
            )

    def s_bend(offset, sign, r):
        """Two turns of radius ``r`` stepping ``offset`` to the left (``sign`` 1) or right (-1)."""
        if offset <= 2 * quarter(r):
            theta = brentq(lambda t: 2 * bend(t, r).points[-1, 1] - offset, 1e-6, 90)
            return bend(sign * theta, r) + bend(-sign * theta, r)
        return bend(sign * 90, r) + gf.path.straight(offset - 2 * quarter(r)) + bend(-sign * 90, r)

    def glide(offset, sign, run):
        """Two equal circular arcs stepping ``offset`` left (``sign`` 1) or right over ``run``.

        The arcs are the ones ``connect(..., "circular")`` solves for the same two ends.
        """
        arcs = _solve_circular(
            np.zeros(2),
            np.array([1.0, 0.0]),
            np.array([run, sign * offset]),
            np.array([-1.0, 0.0]),
            0.0,
        )
        return _segments_to_path(_arcs_to_segments(arcs, 0.0), p=None)

    def reversal(sign, gap):
        if gap >= step:
            return bend(90 * sign) + gf.path.straight(gap - step) + bend(90 * sign)
        return bulb(alpha(gap), sign)

    def fold(p, columns):
        """``p`` with ``columns`` columns of depth ``lead_meander`` folded off to its right."""
        if not columns:
            return p
        r = radius_at(p.length())
        p = p + bend(-90, r)  # into the first column
        for k in range(columns):
            hand = 1 if k % 2 == 0 else -1  # round the far end, then the near one
            r_next = radius_at(p.length())
            p = p + gf.path.straight(lead_meander - quarter(r) - quarter(r_next))
            if k == columns - 1:
                p = p + bend(-90, r_next)  # back along the line it left
            else:
                p = p + bend(90 * hand, r_next) + bend(90 * hand, r_next)
            r = r_next
        return p

    def lead(columns, run):
        """A top lead from its end: down, east, S-bend, columns, run, drop, west onto a row.

        Built heading east and turned a quarter clockwise at the end, so every turn keeps its
        hand; returned unplaced, with the run's eastward reach.
        """
        p = gf.path.straight(lead_length)

        def add(piece):
            nonlocal p
            p = p + piece

        def turn(angle, r=None):
            add(bend(angle, radius_at(p.length()) if r is None else r))

        turn(90)
        if lead_sbend:
            add(s_bend(lead_sbend, 1, radius_at(p.length())))
        p = fold(p, columns)
        reach = p.points[-1, 1]  # eastward from the lead's end, before the run
        add(gf.path.straight(run))
        r = radius_at(p.length())
        drop = lead_offset - 2 * quarter(r)
        if drop < 0:
            raise ValueError(
                f"meander_path: lead_offset={lead_offset:g} um is under the "
                f"{2 * quarter(r):.0f} um its two quarter turns drop"
            )
        turn(-90, r), add(gf.path.straight(drop)), turn(-90, r)
        p.rotate(-90)
        return p, reach

    def hook(row_x):
        """The top lead from ``lead_end`` onto the row starting at ``(row_x, top)``, as points.

        Built from the lead's end heading east and turned half round, so the turns keep their
        hand; the two straights are solved for the end, each turn at the lead radius where it
        starts.
        """
        end = np.array(lead_end, float)

        def solve(columns):
            run, rise = end[0] - row_x, top - end[1]
            for _ in range(30):
                p = gf.path.straight(max(run, 0.0))
                p = p + bend(-90, radius_at(p.length()))
                p = fold(p + gf.path.straight(max(rise, 0.0)), columns)
                p = p + bend(90, radius_at(p.length())) + gf.path.straight(lead_offset)
                p.rotate(180)
                miss = (p.points[0] - p.points[-1]) - (end - (row_x, top))
                run, rise = run - miss[0], rise + miss[1]
                if np.hypot(*miss) < 1e-6:
                    break
            return p, min(run, rise)

        # As many folds as the leg's rise holds, each pair of columns stepping it up.
        best = None
        for columns in range(0, 2001, 2) if lead_meander else [0]:
            p, room = solve(columns)
            if room < 0:
                break
            best = p
        if best is None:
            raise ValueError(
                f"meander_path: lead_end={tuple(lead_end)} leaves no room for the lead's turns"
            )
        return best.points - best.points[-1] + (row_x, top)

    def placed(pad_x, row_x):
        """The top lead from ``pad_x`` onto the row starting at ``(row_x, top)``, as points."""
        best = None
        for columns in range(0, 2001, 2) if lead_meander else [0]:
            p, reach = lead(columns, 0)
            if reach > row_x - pad_x:
                break
            best = columns
        if best is None:
            raise ValueError(
                f"meander_path: no room to run a lead from x = {pad_x:g} to {row_x:g} um past "
                "its turns"
            )
        p, reach = lead(best, 0)
        p, _ = lead(best, row_x - pad_x - reach)
        points = p.points - p.points[-1] + (row_x, top)
        return points

    # The end rows start end_pitch out at their lead end and glide in to the pitch by their center.
    step_out = end_pitch - pitch
    if step_out < 0:
        raise ValueError(f"meander_path: end_pitch={end_pitch:g} um is under pitch={pitch:g} um")
    top = (n_segments - 1) * pitch / 2 + step_out
    row_x = length / 2 - (length - end_length)
    if lead_end is not None and not n_segments % 2:
        raise ValueError(
            "meander_path: lead_end turns the bottom lead half round from the top, "
            f"so n_segments must be odd, not {n_segments}"
        )
    head = hook(row_x) if lead_end is not None else placed(-lead_shift, row_x)
    pieces = [gf.Path(head)]

    end, angle = (row_x, top), 180.0
    for i in range(n_segments):
        row = end_length if i in (0, n_segments - 1) else length
        down = 1 if i % 2 == 0 else -1  # a left turn heads down on a westward row
        if step_out and n_segments > 1 and i == 0:
            shapes = [glide(step_out, down, row / 2), gf.path.straight(row / 2)]
        elif step_out and n_segments > 1 and i == n_segments - 1:
            shapes = [gf.path.straight(row / 2), glide(step_out, down, row / 2)]
        else:
            shapes = [gf.path.straight(row)]
        if i < n_segments - 1:
            shapes.append(reversal(1 if i % 2 == 0 else -1, pitch))
        for shape in shapes:
            shape.rotate(angle)
            shape.move((0, 0), tuple(end))
            pieces.append(shape)
            end, angle = tuple(shape.points[-1]), shape.end_angle

    if n_segments % 2:
        tail = -head[::-1]  # the head turned half round
    else:
        tail = placed(lead_shift, row_x)[::-1] * (1, -1)  # the head mirrored top to bottom
    pieces.append(gf.Path(tail))
    return pieces
