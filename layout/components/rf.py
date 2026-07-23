"""
Coplanar structures, etc.
"""
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import CrossSectionSpec

from layout.core.layers import Layers
from layout.core.routing import connect

@gf.cell
def coplanar_segmented_electrode(
    width=50,
    gap=17.7,
    segment_pitch=50,
    segment_space=5,
    segment_gap=3.7,
    segment_width=.5,
    layer=Layers.metal1,
):
    c = gf.Component()

    x1 = segment_width/2
    x2 =  (segment_pitch-segment_space)/2

    y1 = segment_gap/2
    y2 = y1 + segment_width
    y3 = gap/2

    gap_center =  (width + gap) / 2

    for m1 in [-1, 1]:
        for m2 in [-1, 1]:
            y = gap_center * m1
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
                layer=layer
            )

    return c

def get_rf_cross_section(
    width=50,
    gap=17.7,
    ground=100,
    layer=Layers.metal1,
) -> gf.CrossSection:
    """Returns the default RF cross section."""

    offset = width/2 + gap + ground/2

    s0 = gf.Section(width=width, offset=0, layer=layer, port_names=("o1", "o2"))
    s1 = gf.Section(width=ground, offset=offset, layer=layer)
    s2 = gf.Section(width=ground, offset=-offset, layer=layer)

    # segments = coplanar_segmented_electrode()

    cs = gf.CrossSection(
        # width=width,
        sections=(s0, s1, s2),
        # components_along_path

    )
    # cs.sections[0].
    # cs.ground_width = ground
    # cs.ground_gap = width + 2 * gap
    return cs

rf_default = get_rf_cross_section()

@gf.cell
def coplanar_waveguide(
    length,
    coplanar_spec : CrossSectionSpec = rf_default,
    inset=20,
    waveguide_width=2,
):
    c = gf.Component()
    # Center the trace on the origin so the ports below (at +-length/2) lie
    # on the geometry.
    p = gf.path.straight(length=length)
    c.add_ref(gf.path.extrude(p, cross_section=coplanar_spec)).move((-length/2, 0))

    segments = coplanar_segmented_electrode()

    for x in np.arange(25, length-25+.01, 50):
        c.add_ref(segments).move((x - length/2, 0))

    gap = coplanar_spec.sections[1].offset - coplanar_spec.sections[0].width/2 - coplanar_spec.sections[1].width/2
    offset = coplanar_spec.sections[0].width/2 + gap/2

    for x in [0, 1]:
        port = c.add_port(
            name=f"rf{x+1}",
            center=(-(2*x-1)*length/2, 0),
            cross_section=get_rf_cross_section (gap=14),
            width=coplanar_spec.sections[0].width,
            orientation=x*180,
            port_type="electrical",
        )
        # rf1/rf2 terminate the coplanar trace, which runs the full length.
        # The wg*/corner ports below only mark where optical waveguides
        # attach (nothing is drawn there) and stay at pathlength 0.
        port.info["pathlength"] = float(length)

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

    return c

@gf.cell
def coplanar_pads(
    gap=20,
    width=150,
    length=280,
    coplanar_spec: CrossSectionSpec = rf_default,
    style: str = "square_backconnect",
):
    """

    Parameters
    ==========

    style : str
        "round" : round pads
        "square" : square pads
        "square_backconnect" : square pads with back connection

    """
    c = gf.Component()

    layer = coplanar_spec.sections[0].layer
    signal_width = coplanar_spec.sections[0].width
    ground_width = coplanar_spec.sections[1].width
    signal_gap = coplanar_spec.sections[1].offset - ground_width/2 - signal_width/2

    # Pads
    if style == "round":
        back = -(length/2 + gap)
        back -= 60
        g_rad_off = 10

        signal = gf.components.rectangle(size=(150, 100), centered=True, layer=layer)
        s_round = gf.components.circle(radius=150/2., angle_resolution=10, layer=layer)
        g_round = gf.components.circle(radius=g_rad_off+250/2., angle_resolution=10, layer=layer)
        c.add_ref(signal).move((back, 0))
        c.add_ref(s_round).move((back, 50))
        c.add_ref(s_round).move((back, -50))
        c.add_ref(g_round).move((0, width + gap - 2.3 + g_rad_off))
        c.add_ref(g_round).move((0, -width - gap + 2.3 - g_rad_off))

        signal_connect2 = gf.components.rectangle(size=(100, 100), centered=True, layer=layer)
        c.add_ref_off_grid(signal_connect2).drotate(45).move((back*.75+15, 0))

        # Connections
        signal_connect = gf.components.rectangle(size=(-back, signal_width), centered=True, layer=layer)
        c.add_ref(signal_connect).move((back/2, 0))
    if "square" in style:
        signal = gf.components.rectangle(size=(width, width), centered=True, layer=layer)
        g_square = gf.components.rectangle(size=(width, width), centered=True, layer=layer)
        c.add_ref(signal).move((-length, 0))
        c.add_ref(g_square).move((-length, width + gap))
        c.add_ref(g_square).move((-length, -width - gap))

        x = -length+width/2

        # Polygon for signal connection
        c.add_polygon(
            [
                (x, width/2),
                (-10, signal_width/2),
                (0, signal_width/2),
                (0, -signal_width/2),
                (-10, -signal_width/2),
                (x, -width/2),
            ],
            layer=layer
        )

        # Polygons for ground connections
        for y in [-1, 1]:
            c.add_polygon(
                [
                    (x, y*(width/2 + gap)),
                    (0, y*(signal_width/2 + signal_gap)),
                    (ground_width/2, y*(signal_width/2 + signal_gap + ground_width/2)),
                    (x, y*(3*width/2 + gap)),
                ],
                layer=layer
            )


        if "back" in style:
            back = 50
            x = -length - width/2
            y = width/2 + gap + back/2
            p1 = gf.Port(
                name="back",
                center=(x, y),
                width=back,
                orientation=180,
                port_type="electrical",
                layer=layer
            )

            p2 = p1.copy(center=(x, -y))

            connect(p1, p2, method="ata", bend=gf.components.bend_circular, radius=gap+back/2, add_to_component=c)


    c.add_port(
        name="rf1",
        center=(0, 0),
        width=signal_width,
        orientation=0,
        port_type="electrical",
        layer=layer
    )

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
    pads_noamp = gf.get_component(partial(pad_spec, coplanar_spec=coplanar_spec, amp=None))

    c = gf.Component()
    c.add_ref(waveguide)

    if len(sides) > 0:
        if np.min(sides) < 0:
            c.add_ref(pads_noamp if np.min(sides) == -1 else pads).move((-length/2,0))
        if np.max(sides) > 0:
            c.add_ref(pads_noamp if np.max(sides) == 1 else pads).mirror_x(x=0).move((length/2,0))

    c.add_ports(waveguide.ports, prefix="")

    return c
