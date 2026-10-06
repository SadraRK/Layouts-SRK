"""Exact-length coil with vertical facets aligned at the same x."""
from functools import partial

import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.routing import bend_euler
from layout.devices.coiled import coiled


@gf.cell
def coiled_same_x_facets(
    width: float = 0.5,
    spiral_length: float = 400e3,
    arm_length: float = 21e3,
    min_bend_radius: float = 300,
    radius_step: float = 20,
    end_extension_length: float = 900,
    facet_bend_radius: float = 300,
    input_straight_length: float = 3000,
    output_straight_length: float = 2000,
    layer=Layers.wg,
) -> gf.Component:
    """Exact-length Euler coil with vertical facets aligned at the same x.

    The coil count is the one whose arm length, solved exactly from
    ``spiral_length``, lands closest to *arm_length* (see
    :func:`layout.devices.coiled.coiled`). Equal horizontal extensions followed
    by opposite 90-degree Euler bends place the two vertical facet straights on
    the same x coordinate.

    ``spiral_length`` excludes the equal end extensions, facet bends, and
    terminal input/output straights. ``info["length"]`` includes all of them;
    ``info["length_excluding_input_output_straights"]`` excludes only the two
    terminal facet straights.
    """
    if min_bend_radius <= 0 or facet_bend_radius <= 0:
        raise ValueError("bend radii must be positive")
    if radius_step <= width:
        raise ValueError("radius_step must exceed the waveguide width")
    if end_extension_length < 0:
        raise ValueError("end_extension_length must be non-negative")
    if input_straight_length <= 0 or output_straight_length <= 0:
        raise ValueError("input/output straight lengths must be positive")

    xs = gf.cross_section.strip(width=width, layer=layer)
    spiral = coiled(
        width=width,
        length=spiral_length,
        arm_length=arm_length,
        arm_gap=2 * min_bend_radius,
        arm_spacing=radius_step,
        same_side=True,
        bend=bend_euler,
        layer=layer,
    )

    c = gf.Component()
    spiral_ref = c.add_ref(spiral)
    ports = list(spiral_ref.ports)
    upper = max(ports, key=lambda port: port.center[1])
    lower = min(ports, key=lambda port: port.center[1])

    upper_connection = upper
    lower_connection = lower
    if end_extension_length > 0:
        for source_port, is_upper in ((upper, True), (lower, False)):
            extension = c.add_ref(
                gf.components.straight(
                    length=end_extension_length,
                    cross_section=xs,
                )
            )
            extension.connect("o1", source_port)
            if is_upper:
                upper_connection = extension.ports["o2"]
            else:
                lower_connection = extension.ports["o2"]

    bend90 = partial(
        gf.components.bend_euler,
        radius=facet_bend_radius,
        angle=90,
        cross_section=xs,
    )
    input_bend = c.add_ref(bend90())
    input_bend.connect("o1", upper_connection)
    output_bend = c.add_ref(bend90())
    output_bend.connect("o1", lower_connection, mirror=True)

    input_straight = c.add_ref(
        gf.components.straight(
            length=input_straight_length,
            cross_section=xs,
        )
    )
    input_straight.connect("o1", input_bend.ports["o2"])
    output_straight = c.add_ref(
        gf.components.straight(
            length=output_straight_length,
            cross_section=xs,
        )
    )
    output_straight.connect("o1", output_bend.ports["o2"])

    bend90_length = float(bend90().info["length"])
    c.info["spiral_length"] = float(spiral.info["length"])
    c.info["end_extension_length"] = float(2 * end_extension_length)
    c.info["bend90_length"] = bend90_length
    c.info["input_straight_length"] = float(input_straight_length)
    c.info["output_straight_length"] = float(output_straight_length)
    c.info["n_arms"] = int(spiral.info["n_arms"])
    c.info["arm_length"] = float(spiral.info["arm_length0"])
    c.info["length_excluding_input_output_straights"] = (
        c.info["spiral_length"]
        + 2 * end_extension_length
        + 2 * bend90_length
    )
    c.info["length"] = (
        c.info["length_excluding_input_output_straights"]
        + input_straight_length
        + output_straight_length
    )
    for name, straight in (("o1", input_straight), ("o2", output_straight)):
        c.add_port(name, port=straight.ports["o2"].copy(pathlength=c.info["length"]))

    if abs(c.ports["o1"].center[0] - c.ports["o2"].center[0]) >= 1e-3:
        raise ValueError("coiled_same_x_facets: facet x coordinates do not match")
    if c.ports["o1"].orientation != 90 or c.ports["o2"].orientation != 270:
        raise ValueError("coiled_same_x_facets: facet orientations are incorrect")
    return c
