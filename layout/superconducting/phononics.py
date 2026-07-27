"""
Superconducting components.
"""
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import ComponentAlongPath

from layout.core.layers import Layers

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

def get_phononic_tether_length(
    tether_spec=phononic_tether,
) -> float:
    tether = tether_spec()
    return tether.ports["a2"].center[0] - tether.ports["a1"].center[0]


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
    tether_length = get_phononic_tether_length(tether_spec=tether_spec)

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
        pitch_ = path_length / np.floor(path_length / pitch) - 1e-5

        subtract_from = gf.components.rectangle(size=(pitch_, tether_length), centered=False, layer=Layers.wg_doubleetch)

        subtract_with = gf.Component(c.name + "_subtract_with")
        subtract_with.add_ref(tether).rotate(90).move((0, 0))
        subtract_with.add_ref(tether).rotate(90).move((pitch_, 0))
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
        path_length = path.length()
        pitch_ = path_length / np.floor(path_length / pitch) - 1e-5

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

        for i in range(int(path_length/pitch_)):
            c.add_ref(unit_cell).move((i*pitch_, 0))
    else:
        c.add_ref(void)
        # c.add_ref(subtract_with)

    return c

@gf.cell
def phononic_cap(
    tether_spec=phononic_tether,
    gap=15.,
    inset=-0.5,
    outset=1,
    offset=2,
):
    tether_length = get_phononic_tether_length(tether_spec=tether_spec)

    c = gf.Component()

    inset = -0.5

    c.add_polygon(
        [
            (outset+offset, -tether_length-gap/2),
            (inset, -tether_length-gap/2),
            (inset, -gap/2),
            (outset, -gap/2),
            (outset, gap/2),
            (inset, gap/2),
            (inset, tether_length+gap/2),
            (outset+offset, tether_length+gap/2),
        ],
        layer=Layers.wg_doubleetch
    )

    return c


@gf.cell
def phononic_test(
    length=1000,
    phononic_shield_spec=phononic_shield,
):
    c = gf.Component()

    c.add_ref(phononic_shield_spec(length)).move((-length/2, 0))

    c.add_ref(phononic_cap()).rotate(180).move((-length/2, 0))
    c.add_ref(phononic_cap()).move((length/2, 0))

    return c