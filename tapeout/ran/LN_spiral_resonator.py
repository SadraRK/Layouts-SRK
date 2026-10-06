import numpy as np
from functools import partial

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core import GDS
from layout.core.markers import marker_ebl
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, bend_towards, route0, extend
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.ports import Port
from layout.core.routing import connect

from layout.resonators.spiral import spiral_ring


import gdsfactory as gf

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

@gf.cell
def offset_coupling_waveguide(
    length_main: float = 50,
    width_coupler: float = 0.8,
    gap: float = 0.5,
    layer=Layers.wg,
    length_couple: float = 50,
    width_ring: float = 1.5,
):
    """
    Straight coupling waveguide with a virtual alignment port.

    The actual waveguide is horizontal.
    The alignment port is center_offset below the waveguide center.
    """
    c = gf.Component()

    height_coupler: float = 20
    length_coupler_arm: float = height_coupler*5

    cs_coupler = gf.CrossSection(
        sections=[
            gf.Section(
                width=width_coupler,
                offset=0,
                layer=layer,
                port_names=("o1", "o2"),                
            )
        ]
    )

    straight_main = c << gf.components.straight(
        length=length_main,
        cross_section=cs_coupler,
    )

    straight_main.rotate(90)

    straight_couple_up = c << gf.components.straight(
        length=length_couple,
        cross_section=cs_coupler,
    )

    straight_couple_low = c << gf.components.straight(
        length=length_couple,
        cross_section=cs_coupler,
    )

    straight_couple_low.rotate(90)
    straight_couple_up.rotate(90)
    straight_couple_up.move((-height_coupler, length_coupler_arm + (length_main+length_couple)/2))
    straight_couple_low.move((-height_coupler, -length_coupler_arm - (length_main+length_couple)/2))

    connect(straight_couple_up.ports["o1"], straight_main.ports["o2"], method="ata", radius=100, add_to_component=c)
    connect(straight_couple_low.ports["o2"], straight_main.ports["o1"], method="ata", radius=100, add_to_component=c)
 
    p = straight_couple_up.ports["o2"]
    p = p.bend_east(add_to_component=c) 
    p = p.bend_north(add_to_component=c) 
    p = p.bend_west(add_to_component=c)   
 
    p2 = straight_couple_low.ports["o1"]
    p2 = p2.bend_east(add_to_component=c) 
    p2 = p2.bend_south(add_to_component=c) 

    # Real optical ports of the coupling waveguide
    c.add_port("o1", port=p)
    c.add_port("o2", port=p2)

    # Virtual port located below the center of the real waveguide.
    # This port creates no geometry. It is only an alignment marker.
    main_o1 = straight_main.ports["o1"]
    main_o2 = straight_main.ports["o2"]

    x_main = (main_o1.center[0] + main_o2.center[0]) / 2
    y_main = (main_o1.center[1] + main_o2.center[1]) / 2

    align_center = (
        x_main - (gap + height_coupler + width_coupler/2),
        y_main,
    )

    c.add_port(
        name="align",
        center=align_center,
        width=width_ring,
        orientation=0,
        layer=layer,
        port_type="placement",
    )

    return c

gf.gpdk.PDK.activate()

spirl = gf.Component("BASE")
width_ring = 1.5
width_coupler = 0.8
gap = 0.5
length_ring = 1000000
length_contact_spiral = 100

ring = spirl.add_ref(
    spiral_ring(width_ring = width_ring, length_contact_spiral=length_contact_spiral, 
                length_ring=length_ring)
)

coupler = spirl.add_ref(
    offset_coupling_waveguide(width_coupler = width_coupler, gap=gap)
)

coupler.connect(
    "align",
    ring.ports["ring_coupler_center"],
)

spirl.write_gds(os.path.join(GDS, "spiral_ring.gds"))
