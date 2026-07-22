"""
Superconducting components.
"""
from gdsfactory.functions import path_length
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import CrossSectionSpec

from layout.core.layers import Layers


from layout.components.rf import get_rf_cross_section, coplanar_pads

@gf.cell
def phononic_tether(
    width=0.25,
    segments=[0.6]*5,
    gaps=0.25,
    overshoot=1
):
    c = gf.Component()


    if segments is None or gaps is None:
        x = width
    else:
        if np.isscalar(gaps) and np.isscalar(segments):
            raise ValueError("Segments and gaps cannot both be scalars.")

        if np.isscalar(gaps):
            gaps = [gaps]*(len(segments)+1)

        if np.isscalar(segments):
            segments = [segments]*(len(gaps)-1)

        x = gaps[0]
        for segment, gap in zip(segments, gaps[1:]):
            rect = gf.components.rectangle(size=(segment, segment), centered=True, layer=Layers.wg_doubleetch)
            c.add_ref(rect).move((x + segment/2, 0))
            x += segment + gap

    c.add_ref(gf.components.rectangle(size=(overshoot*2 + x, width), centered=True, layer=Layers.wg_doubleetch)).move((x/2, 0))
    c.add_port(name="a1", port_type="anchor", center=(0, 0), width=width, orientation=180, layer=Layers.wg_doubleetch)
    c.add_port(name="a2", port_type="anchor", center=(x, 0), width=width, orientation=0, layer=Layers.wg_doubleetch)

    c.flatten()

    return c


@gf.cell
def phononic_shield(
    path=None,
    tether_spec=phononic_tether,
    pitch=1.,
    gap=15.,
    side="both",
):
    c = gf.Component()

    tether = tether_spec()
    tether_length = tether.ports["a2"].center[0] - tether.ports["a1"].center[0]
    tether

    if path is None:
        path_is_linear = True
        path_length = 100
    elif isinstance(path, (int, float)):
        path_is_linear = True
        path_length = path
    else:
        raise ValueError("Path must be None or a number.")

    subtract_from = gf.components.rectangle(size=(pitch, tether_length), centered=False, layer=Layers.wg_doubleetch)

    subtract_with = gf.Component(c.name + "_subtract_with")
    subtract_with.add_ref(tether).rotate(90).move((0, 0))
    subtract_with.add_ref(tether).rotate(90).move((pitch, 0))

    # Create tethers along the path

    void = gf.boolean(
        A=subtract_from,
        B=subtract_with,
        operation="not",
        layer=Layers.wg_doubleetch
    )

    if path_is_linear:
        unit_cell = gf.Component(c.name + "_unit_cell")
        if side == "both":
            sides = [-1, 1]
        elif side == "right":
            sides = [1]
        elif side == "left":
            sides = [-1]

        if 1 in sides:
            unit_cell.add_ref(void).move((0, gap/2))
            # c.add_ref(subtract_with).move((0,  gap/2))
        if -1 in sides:
            unit_cell.add_ref(void).move((0, gap/2)).mirror_y()
            # c.add_ref(subtract_with).move((0, gap/2)).mirror_y()

        for i in range(int(path_length/pitch)):
            c.add_ref(unit_cell).move((i*pitch, 0))

    return c