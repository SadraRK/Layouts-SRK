"""
Coplanar structures, etc.
"""
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec
from gdsfactory.cross_section import CrossSectionSpec #, ComponentAlongPath

from layout.core.layers import Layers

@gf.cell
def coplanar_segmented_electrode(
    rf_layer=Layers.gold1,
    rf_width=50,
    rf_gap=17.7,
    rf_segment_pitch=50,
    rf_segment_space=5,
    rf_segment_gap=3.7,
    rf_segment_width=.5,
):
    c = gf.Component()
    p = gf.path.Path()

    x1 = rf_segment_width/2
    x2 = (rf_segment_pitch-rf_segment_space)/2

    y1 = rf_segment_gap/2
    y2 = y1 + rf_segment_width
    y3 = rf_gap/2

    rf_gap_center = (rf_width + rf_gap) / 2

    for m1 in [-1, 1]:
        for m2 in [-1, 1]:
            y = rf_gap_center * m1
            c.add_polygon(
                [
                    (x2, y + m2*y1),
                    (x2, y + m2*y2),
                    (x1, y + m2*y2),
                    (x1, y + m2*y3),
                    (-x1, y + m2*y3),
                    (-x1, y + m2*y2),
                    (-x2, y + m2*y2),
                    (-x2, y + m2*y1),
                ],
                layer=rf_layer
            )

    # p1 = c.add_polygon(
    #     [
    #         (x2, y1),
    #         (x2, y2),
    #         (x1, y2),
    #         (x1, y3),
    #         (-x1, y3),
    #         (-x1, y2),
    #         (-x2, y2),
    #         (-x2, y1),
    #     ],
    #     layer=rf_layer
    # ).move((0, rf_gap_center))
    # p2 = p1.copy().mirror((0,rf_gap_center), (1,rf_gap_center))
    # # p2 = c.add_ref(p1.mirror((0,rf_gap_center), (1,rf_gap_center)))

    # p1.copy().mirror((0,0), (1,0))
    # p2.copy().mirror((0,0), (1,0))

    # c.add_ref(p1.mirror())
    # c.add_ref(p2.mirror())

    # p1 = c.add_polygon(
    #     [(-8, -6), (6, 8), (7, 17), (9, 5)],
    #     layer=rf_layer
    # )
    # c.add_ref(p1.mirror())

    return c

def get_rf_cross_section(
    rf_layer=Layers.gold1,
    rf_width=50,
    rf_gap=17.7,
    rf_ground=100,
) -> gf.CrossSection:
    """Returns the default RF cross section."""

    offset = rf_width/2 + rf_gap + rf_ground/2

    s0 = gf.Section(width=rf_width, offset=0, layer=rf_layer, port_names=("in", "out"))
    s1 = gf.Section(width=rf_ground, offset=offset, layer=rf_layer)
    s2 = gf.Section(width=rf_ground, offset=-offset, layer=rf_layer)

    # segments = coplanar_segmented_electrode()

    return gf.CrossSection(
        # width=rf_width,
        sections=(s0, s1, s2),
        # components_along_path
    )

rf_default = get_rf_cross_section()

@gf.cell
def coplanar_waveguide(
    length,
    coplanar_spec : CrossSectionSpec = rf_default,
    inset=20,
    waveguide_width=2,
):
    c = gf.Component()
    p = gf.path.straight(length=length)
    c.add_ref(gf.path.extrude(p, cross_section=coplanar_spec))

    segments = coplanar_segmented_electrode()

    for x in np.arange(25, length-25+.01, 50):
        c.add_ref(segments).move((x,0))

    # c.add_port(name="o1", port=coplanar_spec.sections[0])

    gap = coplanar_spec.sections[1].offset - coplanar_spec.sections[0].width/2 - coplanar_spec.sections[1].width/2
    offset = coplanar_spec.sections[0].width/2 + gap/2


    for x in [0, 1]:
        c.add_port(
            name=f"rf{x+1}",
            center=(-(2*x-1)*length/2, 0),
            cross_section=get_rf_cross_section(rf_gap=14),
            width=coplanar_spec.sections[0].width,
            orientation=x*180,
            port_type="electrical",
        )

    for x in [-1, 1]:
        for y in [-1, 1]:
            c.add_port(
                name=f"wg{(x+1)//2*2 + (y+1)//2 +1}",
                center=(x*(length - inset*2)/2, y*offset),
                width=waveguide_width,
                orientation=(1 - (x+1)//2)*180,
                layer=Layers.wg,
            )

    for x, y, label in [
        (-1, -1, "ll"),
        (-1,  1, "ul"),
        ( 1, -1, "lr"),
        ( 1,  1, "ur"),
    ]:
        c.add_port(
            name=label,
            center=(x*(length - inset*2)/2, y*offset),
            width=waveguide_width,
            orientation=(1 - (x+1)//2)*180,
            layer=Layers.wg,
        )

    # for
    # for y in [-1, 1]:
    #     c.add_ref(segment).move((0, y * coplanar_spec.sections[1].width))

    return c

@gf.cell
def coplanar_pads(
    gap=20,
    width=150,
    length=280,
    rf_amp=(2.946e3, 2.769e3), # QPA2211T 2.946 x 2.769 x 0.254
    coplanar_spec: CrossSectionSpec = rf_default,
):
    back = -(length/2 + gap)

    c = gf.Component()

    layer = coplanar_spec.sections[0].layer

    if False:
        # Pads
        signal = gf.components.rectangle(size=(length, width), centered=True, layer=layer)
        ground = gf.components.rectangle(size=(length + 6*gap, width), centered=True, layer=layer)
        c.add_ref(signal).move((back, 0))
        c.add_ref(ground).move((back, width + gap))
        c.add_ref(ground).move((back, -width - gap))

        # Connections
        ground_connect = gf.components.rectangle(size=(2*gap, width + 4*gap), centered=True, layer=layer)
        c.add_ref(ground_connect).move((back - length/2 - 2*gap, 0))

        signal_width = coplanar_spec.sections[0].width
        signal_connect = gf.components.rectangle(size=(gap, signal_width), centered=True, layer=layer)
        c.add_ref(signal_connect).move((back + (length + gap)/2, 0))
    else:
        back -= 60
        radius = width/2
        g_rad_off = 10

        # Pads
        signal = gf.components.rectangle(size=(150, 100), centered=True, layer=layer)
        ground = gf.components.rectangle(size=(length - 2*radius + 6*gap, width), centered=True, layer=layer)
        s_round = gf.components.circle(radius=150/2., angle_resolution=10, layer=layer)
        g_round = gf.components.circle(radius=g_rad_off+250/2., angle_resolution=10, layer=layer)
        c.add_ref(signal).move((back, 0))
        c.add_ref(s_round).move((back, 50))
        c.add_ref(s_round).move((back, -50))
        c.add_ref(g_round).move((0, width + gap - 2.3 + g_rad_off))
        c.add_ref(g_round).move((0, -width - gap + 2.3 - g_rad_off))
        # for i in [-1, 0, 1]:
        #     for j in [-1, 1]:
        #         c.add_ref(round).move((back + j*(length/2 - radius), i * (width + gap)))

        # Connections
        # ground_connect = gf.components.rectangle(size=(2*gap, width + 4*gap), centered=True, layer=layer)
        # c.add_ref(ground_connect).move((back - length/2 - 2*gap, 0))

        signal_width = coplanar_spec.sections[0].width
        signal_connect = gf.components.rectangle(size=(-back, signal_width), centered=True, layer=layer)
        c.add_ref(signal_connect).move((back/2, 0))

        signal_connect2 = gf.components.rectangle(size=(100, 100), centered=True, layer=layer)
        c.add_ref_off_grid(signal_connect2).drotate(45).move((back*.75+15, 0))


    c.add_port(
        name="rf1",
        center=(0, 0),
        width=signal_width,
        orientation=0,
        port_type="electrical",
        layer=layer
    )

    # RF amp chip
    if rf_amp is not None:
        back2 = back - 1.5*length
        c.add_ref(
            gf.components.rectangle(size=rf_amp, centered=True, layer=(1000,0))
        ).move((back2 - rf_amp[0]/2, 0))

        pad_positions = [
            (-1276,     0),  # 1
            ( -973,  1171),  # 2
            ( -598,  1171),  # 3
            ( -224,  1171),  # 4
            (+1120,  1117),  # 5
            (+1120,     0),  # 6
            (+1120, -1117),  # 7
            ( -224, -1171),  # 8
            ( -598, -1171),  # 9
            ( -973, -1171),  # 10
        ]

        for (x,y) in pad_positions:
            c.add_ref(
                gf.components.rectangle(size=(90, 140), centered=True, layer=(1000,0))
            ).move((back2 - rf_amp[0]/2 + x, y))

    return c

@gf.cell
def coplanar(
    length=3e4,
    coplanar_spec=rf_default,
    pad_spec=coplanar_pads,
    sides=[-1, 1],
    waveguide_width=2,
):
    waveguide = coplanar_waveguide(length=length, coplanar_spec=coplanar_spec, waveguide_width=waveguide_width)
    pads = gf.get_component(partial(pad_spec, coplanar_spec=coplanar_spec))
    pads_noamp = gf.get_component(partial(pad_spec, coplanar_spec=coplanar_spec, rf_amp=None))

    c = gf.Component()
    c.add_ref(waveguide).move((-length/2,0))

    if len(sides) > 0:
        if np.min(sides) < 0:
            c.add_ref(pads_noamp if np.min(sides) == -1 else pads).move((-length/2,0))
        if np.max(sides) > 0:
            c.add_ref(pads_noamp if np.max(sides) == 1 else pads).mirror_x(x=0).move((length/2,0))

    c.add_ports(waveguide.ports, prefix="")

    return c
