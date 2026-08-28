"""
Generic layer information. Chip layout. Alignment markers, etc.
"""
import gdsfactory as gf

from layout.core.layers import Layers


@gf.cell
def chip(shape, name=None, outline_width=None, centered=False):
    """
    Creates the chip outline.

    Parameters
    ----------
    shape : (float, float)
        (width, height) of the chip in microns.
    name : str, optional
        Distinguishes otherwise-identical chip cells (baked into the cell
        name by ``@gf.cell``); no label is drawn.
    outline_width : float, optional
        Width of a four-sided outline. When omitted, preserve the historical
        behavior and draw a filled rectangle.
    centered : bool
        Center the chip on ``(0, 0)``. Otherwise its lower-left corner is at
        the origin, preserving the historical behavior.

    Returns
    -------
    Component
        gdsfactory component
    """
    c = gf.Component()

    width, height = (float(value) for value in shape)
    if width <= 0 or height <= 0:
        raise ValueError("chip dimensions must be positive")

    if outline_width is None:
        c.add_ref(
            gf.components.rectangle(
                size=(width, height),
                layer=Layers.outline,
                centered=centered,
            )
        )
        return c

    outline_width = float(outline_width)
    if outline_width <= 0 or 2 * outline_width >= min(width, height):
        raise ValueError(
            "outline_width must be positive and less than half the chip size"
        )

    x0 = -width / 2 if centered else 0.0
    y0 = -height / 2 if centered else 0.0
    horizontal = gf.components.rectangle(
        size=(width, outline_width),
        layer=Layers.outline,
    )
    vertical = gf.components.rectangle(
        size=(outline_width, height - 2 * outline_width),
        layer=Layers.outline,
    )
    c.add_ref(horizontal).move((x0, y0))
    c.add_ref(horizontal).move((x0, y0 + height - outline_width))
    c.add_ref(vertical).move((x0, y0 + outline_width))
    c.add_ref(vertical).move(
        (x0 + width - outline_width, y0 + outline_width)
    )

    return c
