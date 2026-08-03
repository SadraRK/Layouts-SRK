"""
Mach-Zehnder interferometers built from a pair of 2x2 couplers.
"""
import warnings
import numpy as np
from functools import partial
import gdsfactory as gf
from gdsfactory import logger

from layout.core.ports import Port
from layout.core.routing import connect

from layout.components.couplers import directional_coupler_straight

@gf.cell
def mzi(
    coupler_spec=directional_coupler_straight,
    coupler_spec2=None,
    distance=None,
    type="vertical",
    unbalance_length=100,
    unbalance_width=None,
    unbalance_type=None,    # None, "x", "y",
    heater_spec=None,
    heater_inset=0,
    bend_kwargs={},
    **kwargs,
):
    """TODO"""
    c = gf.Component()

    if coupler_spec2 is None:
        coupler_spec2 = coupler_spec

    if heater_spec is not None:
        raise NotImplementedError("Heater integration is not implemented")

    if distance is None:
        distance = 150  # TODO

    c1 = c.add_ref(coupler_spec(**kwargs))
    c2 = c.add_ref(coupler_spec2(**kwargs))

    coupler_width = c1.ports["o1"].width

    if unbalance_width is None:
        unbalance_width = coupler_width

    if type == "horizontal":
        pass
    elif type == "vertical":
        c1 = c1.move((0, distance/2))
        c2 = c2.rotate(180).move((0, -distance/2))

        pairs = [[c1.ports["o3"], c2.ports["o2"]], [c1.ports["o4"], c2.ports["o1"]]]

        # TODO: error check x position of ports.

        dy = [p[0].center[1] - p[1].center[1] for p in pairs]

        ddy = dy[0] - dy[1]

        unbalance_taper = 10 if coupler_width != unbalance_width else 0

        if unbalance_length > 0:
            for i, (p1, p2) in enumerate(pairs):
                for j, p in enumerate((p1, p2)):
                    if i == 1: p = p.extend(ddy/2, add_to_component=c)
                    p = p.extend(unbalance_taper, new_width=unbalance_width, add_to_component=c)
                    if i != 1: p = p.extend(unbalance_length/2, add_to_component=c)
                    p = p.extend(unbalance_taper, new_width=coupler_width, add_to_component=c)

                    pairs[i][j] = p

        # Connect the pairs of ports.
        for p1, p2 in pairs:
            bend_kwargs.setdefault("method", "ata")
            connect(p1, p2, add_to_component=c, **bend_kwargs)

    # Expose ports.
    c.add_port("o1", port=c1.ports["o1"])
    c.add_port("o2", port=c1.ports["o2"])
    c.add_port("o3", port=c2.ports["o3"])
    c.add_port("o4", port=c2.ports["o4"])

    # Corner aliases for the o-numbered ports.
    for alias, name in [("ur", "o3"), ("ul", "o2"), ("lr", "o4"), ("ll", "o1")]:
        c.add_port(alias, port=c.ports[name])

    return c
