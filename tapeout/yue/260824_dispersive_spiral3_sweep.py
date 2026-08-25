import os
import runpy
from pathlib import Path

import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.paths import GDS


gf.gpdk.PDK.activate()

# The reusable same-x spiral file starts with digits, so load its factory by
# path instead of importing it as a normal Python module.
_same_x_namespace = runpy.run_path(
    str(Path(__file__).with_name("260824_dispersive_spiral3_same_x.py")),
    run_name="same_x_spiral_component",
)
spiral_with_same_x_facets = _same_x_namespace["spiral_with_same_x_facets"]


@gf.cell
def spiral_sweep(
    lengths: tuple[float, ...] = (5000, 7000, 9000, 11000),
    widths: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
    n_loops: int = 0,
    min_bend_radius: float = 75,
    radius_step: float = 5,
    end_extension_length: float = 100,
    facet_bend_radius: float = 75,
    input_straight_length: float = 200,
    output_straight_length: float = 200,
    x_pitch: float = 1600,
    y_pitch: float = 800,
    layer=Layers.wg,
    label_layer=Layers.label,
) -> gf.Component:
    """Return a labeled 4-by-5 sweep of 20 fixed-length, two-loop spirals."""
    if len(lengths) * len(widths) != 20:
        raise ValueError("lengths × widths must contain exactly 20 devices")

    c = gf.Component()
    for row, length in enumerate(lengths):
        y = (len(lengths) - 1 - row) * y_pitch
        for column, width in enumerate(widths):
            x = column * x_pitch
            xs = gf.cross_section.strip(width=width, layer=layer)
            bend90_length = float(
                gf.components.bend_euler(
                    radius=facet_bend_radius,
                    angle=90,
                    cross_section=xs,
                ).info["length"]
            )
            external_length = (
                2 * end_extension_length
                + 2 * bend90_length
                + input_straight_length
                + output_straight_length
            )
            spiral_length = length - external_length
            if spiral_length <= 0:
                raise ValueError(
                    f"total length {length:g} is shorter than its "
                    f"external routing length {external_length:g}"
                )
            device = spiral_with_same_x_facets(
                width=width,
                spiral_length=spiral_length,
                n_loops=n_loops,
                min_bend_radius=min_bend_radius,
                radius_step=radius_step,
                end_extension_length=end_extension_length,
                facet_bend_radius=facet_bend_radius,
                input_straight_length=input_straight_length,
                output_straight_length=output_straight_length,
                layer=layer,
            )
            if abs(float(device.info["length"]) - length) > 1e-3:
                raise ValueError(
                    f"generated length {device.info['length']} does not match "
                    f"target {length}"
                )
            reference = c.add_ref(device)
            reference.move((x, y))

            label = gf.components.text(
                text=f"L{length / 1000:g}mm_W{width:.1f}um",
                size=35,
                layer=label_layer,
            )
            label_reference = c.add_ref(label)
            label_reference.move((x - 350, y + 330))

    c.info["device_count"] = len(lengths) * len(widths)
    c.info["n_loops"] = n_loops
    c.info["lengths"] = list(lengths)
    c.info["widths"] = list(widths)
    return c


if __name__ == "__main__":
    component = spiral_sweep()
    filepath = os.path.join(GDS, "spiral_sweep_20_devices.gds")
    component.write_gds(filepath)
    print(f"Wrote {filepath}")
    print(f"Devices: {component.info['device_count']}")
    component.show()
