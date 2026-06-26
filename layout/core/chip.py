"""
Generic layer information. Chip layout. Alignment markers, etc.
"""
import gdsfactory as gf


@gf.cell
def chip(shape, name=None):
    """
    Creates the chip outline and adds text label if name is given.

    Parameters
    ----------
    shape : (float, float)
        (width, height) of the chip in microns.
    name : str, optional
        Text label to add to the chip, by default None (no label).

    Returns
    -------
    Component
        gdsfactory component
    """
    c = gf.Component()

    # TODO: idk what layer this should be on
    r = gf.components.rectangle(size=shape, layer=(0,0))
    r = c << r

    return c