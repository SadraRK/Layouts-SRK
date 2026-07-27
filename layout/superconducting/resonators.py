"""
Superconducting components.
"""
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import CrossSectionSpec

from layout.core.layers import Layers
from layout.core.routing import connect
from layout.core.logos import get_harq, get_cal
from layout.core.text import text
from layout.core.qrcodes import qrcode_array

from layout.components.rf import get_rf_cross_section, coplanar_pads

from layout.superconducting.microwave import feed_crosssection
from layout.superconducting.phononics import phononic_tether, phononic_shield, phononic_cap


@gf.cell
def stub(
    feed_spec: CrossSectionSpec = feed_crosssection,
    # phononic_spec: CrossSectionSpec = None,
    ground_width=1,
    ground_gap=11,
    ground_pad=150,
    stub_width=2.5,
    stub_length=100,
    coupler_gap=2,
    coupler_length=100,
):
    c = gf.Component()

    # Phononic calcs
    phononic_spec = None
    if phononic_spec is None:
        phononic_width = 40
        phononic_offset = 10
        phononic_layer = Layers.wg_doubleetch

    # phononic_width = 100


    # Feedline ports
    feedline_length = phononic_width + 2 * ground_pad
    e1 = c.add_port(name="e1", port_type="electrical", cross_section=feed_spec, orientation=90, center=(0, feedline_length/2))
    e2 = c.add_port(name="e2", port_type="electrical", cross_section=feed_spec, orientation=-90, center=(0, -feedline_length/2))

    # Feedline signal
    feedline_signal_width = feed_spec.width
    e1.rotated(180).extend(feedline_length, add_to_component=c)

    # Feedline ground
    feedline_ground_width = feed_spec.sections[1].width
    feedline_ground_offset = feed_spec.sections[1].offset-feedline_ground_width/2
    e1.rotated(180).copy(width=feedline_ground_width).translated((-feedline_ground_offset-feedline_ground_width/2, 0)).extend(feedline_length, add_to_component=c)

    # Feedline ground pads
    for i in [-1, 1]:
        c.add_ref(
            gf.components.rectangle(size=(ground_pad, ground_pad), centered=True, layer=Layers.metal1)
        ).move((feedline_ground_offset + ground_pad/2, i*(feedline_length/2 - ground_pad/2)))



    # Stub
    stub_port = gf.Port(
        name="stub",
        center=(feedline_signal_width/2, (stub_width + coupler_gap)/2),
        width=stub_width,
        orientation=0,
        layer=Layers.metal1,
        port_type="electrical",
    )
    stub_port = stub_port.extend(stub_length, add_to_component=c)
    coupler_port0 = stub_port.copy(layer=Layers.metal2)
    coupler_port0 = coupler_port0.translated((0, -(stub_width + coupler_gap)))

    # Coupler
    stub_port = stub_port.extend(coupler_length, add_to_component=c)
    coupler_port = coupler_port0.extend(coupler_length, add_to_component=c)
    c.add_port(name="r1", port=coupler_port)

    # Circles at the ends of the stub and coupler
    c.add_ref(gf.components.circle(radius=stub_width/2, layer=Layers.metal1)).move(stub_port.center)
    c.add_ref(gf.components.circle(radius=stub_width/2, layer=Layers.metal2)).move(coupler_port0.center)



    # Ground wires around stub
    for i in [-1, 1]:
        num = 1 + (i+1)//2
        g = gf.Port(
            name=f"g{num}",
            center=(stub_port.center[0], i*(ground_gap + ground_width)/2),
            width=ground_width,
            orientation=180,
            layer=Layers.metal2,
            port_type="electrical",
        )
        gc = gf.Port(
            name="gc",
            center=(feedline_ground_offset + ground_width/2, i*(phononic_width+20)/2),
            width=ground_width,
            orientation=-90 * i,
            layer=Layers.metal2,
            port_type="electrical",
        )

        connect(g, gc, method="intersection", bend=gf.components.bend_circular, radius=10, add_to_component=c)
        c.add_port(name=f"g{num}", port=g.flipped())


    # Phononic port
    phononic_port = gf.Port(
        name="p1",
        center=(feedline_ground_offset+phononic_offset, 0),
        width=phononic_width,
        orientation=0,
        layer=phononic_layer,
        port_type="phononic",
    )
    c.add_port(name="p1", port=phononic_port)


    return c

# Alp group standard
ALP_PAD_PITCH = 2000 #1860

# def resonator_straight(
#     length=7500,
#     crosssection_spec=None,
#     phononic_shield_spec=phononic_shield,
# ):
#     pass

# def resonator_180(
#     radius=200,
#     crosssection_spec=None,
#     phononic_shield_spec=phononic_shield,
# ):
#     pass


@gf.cell
def resonator(
    wire_width=.2,
    transition_length=50,
    stub_spec=stub,
    phononic_shield_spec=phononic_shield,
    phononic_shield_bend_spec=phononic_shield,
    length=6000,
    radius=100,
):
    c = gf.Component()

    s = c.add_ref(stub_spec())
    # for port in s.ports:
        # c.add_ports(s.ports)
    c.add_port(name="e1", port=s.ports["e1"])
    c.add_port(name="e2", port=s.ports["e2"])

    # Transition from stub to wire
    coupler = s.ports["r1"]
    wire = coupler.copy(width=wire_width).translated((transition_length, -coupler.center[1]))
    connect(coupler, wire.flipped(), method="circular", taper_length=None, add_to_component=c)

    phononics = s.ports["p1"]
    phononic_length = (wire.center[0] - phononics.center[0])
    c.add_ref(phononic_shield_spec(phononic_length)).move(phononics.center)

    g1 = s.ports["g1"]
    g1 = g1.extend((wire.center[0] - g1.center[0]), add_to_component=c)

    g2 = s.ports["g2"]
    g2 = g2.extend((wire.center[0] - g2.center[0]), add_to_component=c)




    # Actual resonator

    g1 = s.ports["g1"]

    s0 = gf.Section(width=wire_width, offset=0, layer=Layers.metal2, port_names=("o1", "o2"))

    s1 = gf.Section(width=g1.width, offset=g1.center[1], layer=Layers.metal2)
    s2 = gf.Section(width=g1.width, offset=-g1.center[1], layer=Layers.metal2)

    wg_width = 1
    w1 = gf.Section(width=wg_width, offset=5.5/2, layer=Layers.wg)
    w2 = gf.Section(width=wg_width, offset=-5.5/2, layer=Layers.wg)

    cs = gf.CrossSection(
        sections=(s0, s1, s2, w1, w2),
    )


    N = 9

    for i in range(N):
        first_length = 200 if i == 0 else 0
        c.add_ref(phononic_shield_spec(length+first_length)).rotate(wire.orientation).move(wire.center)
        wire = wire.extend(length+first_length, add_to_component=c, cross_section=cs)

        if i != N-1:
            ang = 90 * (-1)**i
            wire2 = wire.flipped().translated(0, 2*radius)
            path = connect(wire, wire2.flipped(), method="circular", add_to_component=False)
            c.add_ref(phononic_shield_bend_spec(path))
            c.add_ref(gf.path.extrude(path, cross_section=cs))
            wire = wire2

    c.add_ref(phononic_cap()).rotate(wire.orientation).move(wire.center)




    # Labeling

    text_x = -450
    text_height = 50
    text_shift = text_height/2
    text_y = 100

    str_tether = "p=500nm"
    str_wg = "a=1000nm"
    str_wire = "w=100nm"
    str_coupler = "c=100um"

    c.add_ref(text(str_wg,    size=text_height, justify="center", layer=Layers.wg)).move((text_x, 1*text_y-text_shift))
    c.add_ref(text(str_tether,  size=text_height, justify="center", layer=Layers.wg_doubleetch)).move((text_x, 0*text_y-text_shift))
    c.add_ref(text(str_coupler, size=text_height, justify="center", layer=Layers.metal1)).move((text_x, -2*text_y-text_shift))
    c.add_ref(text(str_wire,      size=text_height, justify="center", layer=Layers.metal2)).move((text_x, -1*text_y-text_shift))

    logo_width = 3*text_y
    c.add_ref(get_harq(logo_width)).move((text_x, 2.5*text_y))
    c.add_ref(get_cal(.5*logo_width)).move((text_x, -3.5*text_y))

    logo_x = 250
    logo_y = 50
    logo_width = 75
    c.add_ref(get_harq(logo_width)).move((logo_x, logo_y))
    c.add_ref(get_cal(.5*logo_width)).move((logo_x, -logo_y))


    return c


@gf.cell
def resonator_coupled(
    resonator_spec=resonator,
    pads_spec=partial(coplanar_pads, width=350, length=500, gap=130),
):
    c = gf.Component()

    # c.add_ref(gf.components.rectangle(size=(2000, 4000), centered=True, layer=Layers.outline))
    # c.add_ref(gf.components.rectangle(size=(10000, 2000), centered=True, layer=Layers.outline)).move((4000, 1000))

    s = c.add_ref(resonator_spec()).move((500, 200))

    # Hook up to coplanar pads
    pads_ = partial(pads_spec, coplanar_spec=feed_crosssection)
    for i, j in zip([-1, 1], [2,1]):
        ref = c.add_ref(pads_()).move((0, i*ALP_PAD_PITCH/2))

        connect(ref.ports["rf1"], s.ports[f"e{j}"], method="intersection", radius=400, cross_section=feed_crosssection, taper_length=None, add_to_component=c)


    return c



@gf.cell
def resonator_pair(
    resonator_coupled_spec1=resonator_coupled,
    resonator_coupled_spec2=resonator_coupled,
):
    c = gf.Component()

    # c.add_ref(gf.components.rectangle(size=(2000, 4000), centered=True, layer=Layers.outline))
    c.add_ref(gf.components.rectangle(size=(10000, 4000), centered=True, layer=Layers.outline))

    c.add_ref(resonator_coupled_spec1()).move((-4000, 0))
    c.add_ref(resonator_coupled_spec2()).rotate(180).move((4000, 0))

    c.add_ref(qrcode_array(
        array_shape=(3,2),
        array_pitch=(2000, 1000),
        array_offset=(0, 1000),
        pattern_name="2607_duv_harq",
    ))

    return c
