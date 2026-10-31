"""
Reusable exact-length Euler meanders and compact nested sweeps.
"""

import gdsfactory as gf

from layout.core.layers import Layers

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
        Port ``o1`` (input) facing down and ``o2`` (output) facing up.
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

    component.add_port("o1", port=input_connection)
    component.add_port("o2", port=output_connection)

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

    if component.ports["o1"].orientation != 270:
        raise ValueError("input facet does not point downward")
    if component.ports["o2"].orientation != 90:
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
