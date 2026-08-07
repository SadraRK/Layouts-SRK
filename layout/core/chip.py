"""
Generic layer information. Chip layout. Alignment markers, etc.
"""
import gdsfactory as gf

from layout.core.layers import Layers


@gf.cell
def chip(shape, name=None):
    """
    Creates the chip outline.

    Parameters
    ----------
    shape : (float, float)
        (width, height) of the chip in microns.
    name : str, optional
        Distinguishes otherwise-identical chip cells (baked into the cell
        name by ``@gf.cell``); no label is drawn.

    Returns
    -------
    Component
        gdsfactory component
    """
    c = gf.Component()

    c.add_ref(gf.components.rectangle(size=shape, layer=Layers.outline))

    return c
