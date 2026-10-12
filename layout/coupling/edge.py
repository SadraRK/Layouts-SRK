"""
Facet edge couplers: a wide straight out to the cleave, tapered down to the chip guide.
"""

import gdsfactory as gf

from layout.core.layers import Layers


@gf.cell
def edge_coupler(
    length=1e3,
    width=3,
    taper_length=100,
    taper_width=0.8,
):
    """Facet edge coupler: a straight of *width* over *length*, tapered down to
    *taper_width*.

    ``o1`` is the facet end, ``o2`` the chip end; both face out of the coupler.
    """
    c = gf.Component()

    p = gf.Port(
        name="o1",
        center=(-length / 2, 0),
        width=width,
        orientation=0,
        layer=Layers.wg,
    )

    c.add_port("o1", port=p.flipped())

    p = p.extend(length, add_to_component=c)
    p = p.extend(taper_length, new_width=taper_width, add_to_component=c)

    c.add_port("o2", port=p)

    return c
