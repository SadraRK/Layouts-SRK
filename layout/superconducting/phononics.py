"""
Superconducting components.
"""
from gdsfactory.functions import path_length
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import CrossSectionSpec, ComponentAlongPath, CrossSection, Section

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

    if side != "both":
        raise ValueError("Side must be 'both'. Other options are not yet implemented.")

    tether = tether_spec()
    tether_length = tether.ports["a2"].center[0] - tether.ports["a1"].center[0]

    if path is None:
        path_is_linear = True
        path_length = 100
    elif isinstance(path, (int, float)):
        path_is_linear = True
        path_length = path
    else:
        # raise ValueError("Path must be None or a number.")
        path_is_linear = False

    if path_is_linear:
        subtract_from = gf.components.rectangle(size=(pitch, tether_length), centered=False, layer=Layers.wg_doubleetch)

        subtract_with = gf.Component(c.name + "_subtract_with")
        subtract_with.add_ref(tether).rotate(90).move((0, 0))
        subtract_with.add_ref(tether).rotate(90).move((pitch, 0))
    else:
        offset = (gap + tether_length) / 2
        layer = Layers.wg_doubleetch
        s0 = gf.Section(width=1, offset=0, layer=layer, port_names=("o1", "o2"))
        s1 = gf.Section(width=tether_length, offset=offset, layer=layer, port_names=("o1", "o2"))
        s2 = gf.Section(width=tether_length, offset=-offset, layer=layer)

        cs_from = gf.CrossSection(
            sections=(s1, s2),
        )
        subtract_from = gf.path.extrude(path, cross_section=cs_from)

        # Round pitch to give an integer number of tethers along the path.
        # 1e-5 is hack to make sure last tether is placed.
        pathlength = path.length()
        pitch_ = pathlength / np.floor(pathlength / pitch) - 1e-5

        tethers = gf.Component(c.name + "_tethers")
        tethers.add_ref(tether).rotate(90).move((0, gap/2))     # TODO: sides
        tethers.add_ref(tether).rotate(-90).move((0, -gap/2))

        cs_with = gf.CrossSection(
            sections=(s0,),
            components_along_path=(ComponentAlongPath(component=tethers, spacing=pitch_),),
        )
        subtract_with = gf.path.extrude(path, cross_section=cs_with)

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
    else:
        c.add_ref(void)
        # c.add_ref(subtract_with)

    return c