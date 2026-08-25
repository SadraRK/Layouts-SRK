"""Reusable gdsfactory components for the four tethers in tether_variants.gds.

Every component is translated so its 200 nm connection endface is centered at
(0, 0).  Port ``o1`` points to the right (orientation=0 degrees), allowing the
component to be attached directly with ``reference.connect``.
"""

from __future__ import annotations

from pathlib import Path

import gdsfactory as gf

from extract_layer2_gdsfactory import read_layer_polygons


DEFAULT_SOURCE_GDS = Path(
    "/Users/yuyue/Documents/Projects/Quantum transduction/papers/tether_variants.gds"
)
DEFAULT_LAYER = (2, 0)
PORT_WIDTH = 0.2


def _tether_variant(
    variant: int,
    layer: tuple[int, int] = DEFAULT_LAYER,
    source_gds: str | Path = DEFAULT_SOURCE_GDS,
    length_scale: float = 1.0,
    width_scale: float = 1.0,
    pad_scale: float | None = None,
) -> gf.Component:
    """Build one exact tether polygon from the source GDS.

    Args:
        variant: Tether number in the source file, from 1 through 4.
        layer: Output ``(layer, datatype)``.
        source_gds: Source file containing the four Layer-2 polygons.
        length_scale: Legacy pad scale. Must equal ``width_scale``.
        width_scale: Legacy pad scale. Must equal ``length_scale``.
        pad_scale: Uniform scale applied rigidly to the far pad in both axes.
    """
    if variant not in (1, 2, 3, 4):
        raise ValueError(f"variant must be 1, 2, 3, or 4; got {variant}")
    if pad_scale is None:
        if abs(length_scale - width_scale) > 1e-12:
            raise ValueError(
                "Use one uniform pad_scale; independent length/width scaling "
                "distorts tilted tether pads"
            )
        pad_scale = length_scale
    if pad_scale <= 0:
        raise ValueError("pad_scale must be positive")

    _cell_name, polygons = read_layer_polygons(source_gds, layer_number=2)
    if len(polygons) != 4:
        raise ValueError(
            f"Expected four Layer-2 tether polygons in {source_gds}, found {len(polygons)}"
        )

    _datatype, source_points = polygons[variant - 1]

    # The connection endface is the rightmost vertical edge. In every source
    # variant it is exactly 0.2 um wide.
    x_port = max(x for x, _y in source_points)
    endface_y = [y for x, y in source_points if x == x_port]
    if len(endface_y) != 2:
        raise ValueError(
            f"Variant {variant} does not have the expected two-point right endface"
        )
    y_port = (min(endface_y) + max(endface_y)) / 2
    measured_width = max(endface_y) - min(endface_y)
    if abs(measured_width - PORT_WIDTH) > 1e-6:
        raise ValueError(
            f"Variant {variant} endface width is {measured_width:g} um, "
            f"expected {PORT_WIDTH:g} um"
        )

    # Keep the waveguide-side tether and its 0.2 um endface unchanged. Scale
    # the far pad rigidly about the pad's own center so tilted features retain
    # their angle and aspect ratio. Only the neck transition is interpolated.
    tether_length = x_port - min(x for x, _y in source_points)
    if tether_length <= 0:
        raise ValueError(f"Variant {variant} has zero or negative tether length")

    transition_start = 0.45
    pad_start = 0.7

    def normalized_distance(x: float) -> float:
        return (x_port - x) / tether_length

    pad_points = [
        (x, y)
        for x, y in source_points
        if normalized_distance(x) >= pad_start
    ]
    if not pad_points:
        raise ValueError(f"Could not identify the far pad of variant {variant}")

    # Bounding-box center is stable for asymmetric and forked pad polygons.
    pad_center_x = (
        min(x for x, _y in pad_points) + max(x for x, _y in pad_points)
    ) / 2
    pad_center_y = (
        min(y for _x, y in pad_points) + max(y for _x, y in pad_points)
    ) / 2

    def scale_pad_point(x: float, y: float) -> tuple[float, float]:
        u = normalized_distance(x)
        t = (u - transition_start) / (pad_start - transition_start)
        t = max(0.0, min(1.0, t))
        weight = t * t * (3.0 - 2.0 * t)  # smoothstep

        # For weight=1 this is a true uniform affine scale about the pad
        # center. For weight=0 the original stem and port remain exact.
        x_scaled = x + weight * (pad_scale - 1.0) * (x - pad_center_x)
        y_scaled = y + weight * (pad_scale - 1.0) * (y - pad_center_y)
        return (
            x_scaled - x_port,
            y_scaled - y_port,
        )

    points = [scale_pad_point(x, y) for x, y in source_points]

    component = gf.Component()
    component.add_polygon(points, layer=layer)
    component.add_port(
        name="o1",
        center=(0.0, 0.0),
        width=PORT_WIDTH,
        orientation=0,
        layer=layer,
        port_type="optical",
    )
    return component


@gf.cell
def tether_1(
    layer: tuple[int, int] = DEFAULT_LAYER,
    source_gds: str | Path = DEFAULT_SOURCE_GDS,
    length_scale: float = 1.0,
    width_scale: float = 1.0,
    pad_scale: float | None = None,
) -> gf.Component:
    """Variant 1: compact, vertically symmetric tether."""
    return _tether_variant(1, layer, source_gds, length_scale, width_scale, pad_scale)


@gf.cell
def tether_2(
    layer: tuple[int, int] = DEFAULT_LAYER,
    source_gds: str | Path = DEFAULT_SOURCE_GDS,
    length_scale: float = 1.0,
    width_scale: float = 1.0,
    pad_scale: float | None = None,
) -> gf.Component:
    """Variant 2: split/forked tether."""
    return _tether_variant(2, layer, source_gds, length_scale, width_scale, pad_scale)


@gf.cell
def tether_3(
    layer: tuple[int, int] = DEFAULT_LAYER,
    source_gds: str | Path = DEFAULT_SOURCE_GDS,
    length_scale: float = 1.0,
    width_scale: float = 1.0,
    pad_scale: float | None = None,
) -> gf.Component:
    """Variant 3: broad curved single-arm tether."""
    return _tether_variant(3, layer, source_gds, length_scale, width_scale, pad_scale)


@gf.cell
def tether_4(
    layer: tuple[int, int] = DEFAULT_LAYER,
    source_gds: str | Path = DEFAULT_SOURCE_GDS,
    length_scale: float = 1.0,
    width_scale: float = 1.0,
    pad_scale: float | None = None,
) -> gf.Component:
    """Variant 4: narrow curved single-arm tether."""
    return _tether_variant(4, layer, source_gds, length_scale, width_scale, pad_scale)


TETHER_FACTORIES = {
    1: tether_1,
    2: tether_2,
    3: tether_3,
    4: tether_4,
}


def add_tether_connected(
    parent: gf.Component,
    current_port: gf.Port,
    variant: int = 1,
    layer: tuple[int, int] = DEFAULT_LAYER,
    source_gds: str | Path = DEFAULT_SOURCE_GDS,
    length_scale: float = 1.0,
    width_scale: float = 1.0,
    pad_scale: float | None = None,
):
    """Add a selected tether to ``parent`` and connect its ``o1`` port.

    Returns the new ComponentReference so the caller can move, inspect, or
    retain it. The connection automatically handles translation and rotation.
    """
    try:
        factory = TETHER_FACTORIES[variant]
    except KeyError as error:
        raise ValueError(f"variant must be 1, 2, 3, or 4; got {variant}") from error

    reference = parent.add_ref(
        factory(
            layer=layer,
            source_gds=source_gds,
            length_scale=length_scale,
            width_scale=width_scale,
            pad_scale=pad_scale,
        )
    )
    reference.connect("o1", current_port)
    return reference


__all__ = [
    "tether_1",
    "tether_2",
    "tether_3",
    "tether_4",
    "add_tether_connected",
    "TETHER_FACTORIES",
]
