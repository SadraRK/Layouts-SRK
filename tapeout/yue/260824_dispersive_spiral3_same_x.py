import os
from functools import partial

import gdsfactory as gf

from coiled_single_180 import coiled
from layout.core.layers import Layers
from layout.core.paths import GDS
from layout.core.routing import bend_euler


gf.gpdk.PDK.activate()


@gf.cell
def spiral_with_same_x_facets(
    width: float = 0.5,
    spiral_length: float = 400e3,
    n_loops: int = 7,
    min_bend_radius: float = 300,
    radius_step: float = 20,
    end_extension_length: float = 900,
    facet_bend_radius: float = 300,
    input_straight_length: float = 3000,
    output_straight_length: float = 2000,
    layer=Layers.wg,
) -> gf.Component:
    """Euler coil with vertical input/output facets at the same x coordinate."""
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
        n_loops=n_loops,
        arm_gap=2 * min_bend_radius,
        arm_spacing=radius_step,
        same_side=True,
        bend=bend_euler,
        layer=layer,
    )

    c = gf.Component()
    spiral_ref = c.add_ref(spiral)
    ports = list(spiral_ref.ports)
    upper = max(ports, key=lambda p: p.center[1])
    lower = min(ports, key=lambda p: p.center[1])

    # Optional equal horizontal extensions. Unlike the old bounding-box
    # clearance, zero here truly adds no straight waveguide.
    upper_connection = upper
    lower_connection = lower
    if end_extension_length > 0:
        upper_extension = c.add_ref(
            gf.components.straight(length=end_extension_length, cross_section=xs)
        )
        upper_extension.connect("o1", upper)
        upper_connection = upper_extension.ports["o2"]
        lower_extension = c.add_ref(
            gf.components.straight(length=end_extension_length, cross_section=xs)
        )
        lower_extension.connect("o1", lower)
        lower_connection = lower_extension.ports["o2"]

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

    input_facet_straight = gf.components.straight(
        length=input_straight_length,
        cross_section=xs,
    )
    output_facet_straight = gf.components.straight(
        length=output_straight_length,
        cross_section=xs,
    )
    input_straight = c.add_ref(input_facet_straight)
    input_straight.connect("o1", input_bend.ports["o2"])
    output_straight = c.add_ref(output_facet_straight)
    output_straight.connect("o1", output_bend.ports["o2"])

    c.add_port("o1", port=input_straight.ports["o2"])
    c.add_port("o2", port=output_straight.ports["o2"])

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

    assert abs(c.ports["o1"].center[0] - c.ports["o2"].center[0]) < 1e-3
    assert c.ports["o1"].orientation == 90
    assert c.ports["o2"].orientation == 270
    return c


if __name__ == "__main__":
    component = spiral_with_same_x_facets()
    filepath = os.path.join(GDS, "spiral_with_same_x_facets.gds")
    component.write_gds(filepath)
    print(f"Wrote {filepath}")
    print(f"Optical length: {component.info['length']:.3f} um")
    component.show()
