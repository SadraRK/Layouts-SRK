"""
MMIs, Y-junctions, directional couplers, X-crossings, edge couplers, mode transformers, etc.
"""
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import CrossSectionSpec

from layout.core.routing import smoothing, bend_towards, bend_north, bend_south, bend_west, bend_east, bend_by
from layout.core.layers import Layers

@gf.cell
def crossing(
    layer=Layers.wg,
    width=2,
    base_width=.8,
    length=14,
    taper_length=4,
    base_length=50,
):
    x = np.array([-base_length/2, -length/2-taper_length, -length/2, length/2, length/2+taper_length, base_length/2])
    y = np.array([base_width/2, base_width/2, width/2, width/2, base_width/2, base_width/2])

    x = np.concatenate((x, -x))
    y = np.concatenate((y, -y))

    c = gf.Component()

    c.add_polygon(
        list(zip(x, y)),
        layer=layer
    )
    c.add_polygon(
        list(zip(y, x)),
        layer=layer
    )

    for i in range(4):
        c.add_port(
            name=f"o{i+1}",
            center=(np.cos(i*np.pi/2)*base_length/2, np.sin(i*np.pi/2)*base_length/2),
            width=base_width,
            orientation=i*90,
            layer=layer
        )

    return c

@gf.cell
def crossing_tapered(
    crossing=crossing,
    configuration="X", # "X" or "+"
    taper=gf.components.taper,
):
    c = gf.Component()
    cross = c.add_ref_off_grid(crossing()).drotate(45)

    pl = []

    c.add_port(f"o1", port=bend_north(cross.ports[f"o1"], add_to_component=c, pathlength_list=pl))
    c.add_port(f"o2", port=bend_north(cross.ports[f"o2"], add_to_component=c))
    c.add_port(f"o3", port=bend_south(cross.ports[f"o3"], add_to_component=c))
    c.add_port(f"o4", port=bend_south(cross.ports[f"o4"], add_to_component=c))

    print("X pl", pl)
    print("X tot", 2*pl[0] + 14)
    # if configuration == "X":
    #     for port_name in cross.ports:
    #         port = cross.ports[port_name]
    #         tap = c.add_ref(
    #             taper(
    #                 length=10,
    #                 width1=port.width,
    #                 width2=2,
    #             )
    #         )
    #         tap.connect("o1", port)
    # elif configuration == "+":
    #     for port_name in ["o1", "o2"]:
    #         port = cross.ports[port_name]
    #         tap = c.add_ref(
    #             taper(
    #                 length=10,
    #                 width1=port.width,
    #                 width2=2,
    #             )
    #         )
    #         tap.connect("o1", port)
    # else:
    #     raise ValueError(f"configuration={configuration!r} not in ['X', 'L']")
    # c.add_ports(cross.ports)

    return c

@gf.cell
def y_junction(
    layer=Layers.wg,
    width=2,
    base_width=2,
    taper_length=4,
):
    c = gf.Component()
    coupler = gf.components.coupler(
        gap=1,
        length=58.5,
        # cross_section=
    )
    c.add_ref(coupler)

    return c

@gf.cell
def directional_coupler(
    layer=Layers.wg,
    width=.8,
    gap=1,
    length=58.5,
    radius=100,
    bend_angle=10,
):
    c = gf.Component()
    # coupler = gf.components.coupler(
    #     gap=1,
    #     length=58.5,
    #     dx=20,
    #     dy=10,
    #     cross_section=gf.CrossSection(
    #         width=width,
    #         layer=layer,
    #     )
    # )
    # c.add_ref(coupler)
    # c.add_ports(coupler.ports)

    # gf.components.straight
    # gf.path.arc()

    P = gf.Path()
    P.append([
        gf.path.straight(length=length/2, npoints=2),
        gf.path.arc(radius=radius, angle=bend_angle)
    ])
    P.movey((gap + width)/2)

    E = P.extrude(width=width, layer=layer)

    # lr = c.add_ref(E)
    # ur = c.add_ref(E).mirror_y()
    # ul = c.add_ref(E).rotate(180)
    # ll = c.add_ref(E).rotate(180).mirror_y()

    ur = c.add_ref(E)
    ul = c.add_ref(E).mirror_y()
    lr = c.add_ref(E).rotate(180)
    ll = c.add_ref(E).rotate(180).mirror_y()

    print(ur.ports)

    c.add_port("o1", port=lr.ports["o2"])
    c.add_port("o2", port=ll.ports["o2"])
    c.add_port("o3", port=ur.ports["o2"])
    c.add_port("o4", port=ul.ports["o2"])

    # c.add_port("lr", port=ur.ports["o2"])
    # c.add_port("ll", port=ll.ports["o2"])
    # c.add_port("ur", port=ul.ports["o2"])
    # c.add_port("ul", port=lr.ports["o2"])

    c.add_port("ur", port=ur.ports["o2"])
    c.add_port("ul", port=ll.ports["o2"])
    c.add_port("lr", port=ul.ports["o2"])
    c.add_port("ll", port=lr.ports["o2"])

    return c

@gf.cell
def directional_coupler_straight(
    directional_coupler_spec=directional_coupler,
    dy=None,
    angle_out=0,
    sides=[-1, 1],
) -> gf.Component:
    c = gf.Component()
    cross = c.add_ref(directional_coupler_spec())

    # c.add_port(f"o1", port=bend_north(cross.ports[f"o1"], add_to_component=c))
    # c.add_port(f"o2", port=bend_north(cross.ports[f"o2"], add_to_component=c))
    # c.add_port(f"o3", port=bend_south(cross.ports[f"o3"], add_to_component=c))
    # c.add_port(f"o4", port=bend_south(cross.ports[f"o4"], add_to_component=c))

    lr = cross.ports[f"lr"]
    ll = cross.ports[f"ll"]
    ur = cross.ports[f"ur"]
    ul = cross.ports[f"ul"]

    if dy is None:

        lr = bend_by(lr, angle_out, add_to_component=c)
        ll = bend_by(ll, -angle_out, add_to_component=c)
        ur = bend_by(ur, -angle_out, add_to_component=c)
        ul = bend_by(ul, angle_out, add_to_component=c)

        c.add_port(f"lr", port=bend_east(lr, add_to_component=c))
        c.add_port(f"ll", port=bend_west(ll, add_to_component=c))
        c.add_port(f"ur", port=bend_east(ur, add_to_component=c))
        c.add_port(f"ul", port=bend_west(ul, add_to_component=c))

        return c

    else:
        raise RuntimeError("TODO")