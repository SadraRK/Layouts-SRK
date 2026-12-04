import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.core import GDS, load_tapeout, start_tapeout
from layout.core.layers import Layers
from layout.core.routing import bend_euler, connect
from layout.core.ports import Port
from layout.pdk import load_component

name = start_tapeout(__file__)
print(name)

PITCH = 200
HEIGHT = 16
ANGLE = np.arctan(HEIGHT / (PITCH * np.sqrt(2))) + np.pi / 4


@gf.cell
def tile(device_spec, angle=ANGLE, pitch=(PITCH, PITCH), copies=(8, 8)):
    """Unturned copies of a device on a ``pitch`` grid turned by ``angle`` about the origin.

    Parameters
    ----------
    angle : float
        Turn of the grid, in radians.
    pitch : (float, float)
        Grid pitch, in microns; each cell also gets an outline of this size, turned with the
        grid, about the device origin.
    copies : (int, int)
        Number of copies along the two grid axes.
    """
    c = gf.Component()
    device = device_spec()
    outline = gf.components.rectangle(size=pitch, centered=True, layer=Layers.outline)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for i in range(-copies[0], copies[0]):
        for j in range(-copies[1], copies[1]):
            x, y = np.round(turn @ (i * pitch[0], j * pitch[1]), 3)
            c.add_ref(device).move((x, y))
            c.add_ref_off_grid(outline).rotate(np.degrees(angle)).move((x, y))
    c.insert_vinsts()  # the outlines turn with the grid, off grid
    return c


@gf.cell
def pm(
    grating_spec=partial(load_component, "ln300/etch150/cladAir", "gc_780nm_invdes_f200"),
    length=1.85e3,
    width=1.5,
    metal_width=2,
    metal_space=3,
    metal_space_nowaveguide=1,
    routing_space=200,
    taper_length=50,
    grating_angle=np.pi/2-ANGLE - 5*np.pi/180,
    output_angle=4*ANGLE,
):
    """Phase modulator: a guide out along one electrode gap and back along another.

    The east grating sits at the origin and the west grating at :math:`(-100\\sqrt{2}, 0)`,
    turned about the origin by ``output_angle``. Four electrodes, numbered 1 to 4 from the
    bottom and centered on y = 0, run from x = ``routing_space`` for ``length``; under them
    the guide runs in the gaps between electrodes 1 and 2 and between 3 and 4, tapered at
    each end to the grating port width.

    Parameters
    ----------
    length : float
        Electrode length and the length of each gap guide, tapers included, in microns.
    width : float
        Guide width in the electrode gaps between the tapers, in microns.
    metal_width, metal_space : float
        Electrode width and the gap between electrodes that holds a guide, in microns.
    metal_space_nowaveguide : float
        Gap between electrodes 2 and 3, which holds no guide, in microns.
    routing_space : float
        Bend radius of the routes to the gratings and of the far-end turnaround, in microns.
    taper_length : float
        Length of each taper between the grating port width and ``width``, in microns.
    grating_angle : float
        Facing of the east grating port, in degrees; the west grating port faces its negative.
    output_angle : float
        Turn of the west grating, port and position together, about the origin, in degrees.
    """
    c = gf.Component()
    grating_spec = partial(
        grating_spec,
        adiabat=10,
    )
    PITCH = 200
    pitch = PITCH / 2

    east = c.add_ref_off_grid(grating_spec()).rotate(np.degrees(grating_angle) + 45 - 180)
    west = c.add_ref_off_grid(grating_spec()).rotate(np.degrees(grating_angle) - 45 - 180)
    west.move((-np.sqrt(2) * pitch, 0)).rotate(output_angle, center=(0, 0))
    # west.move((-np.sqrt(2) * 100, 0)).rotate(output_angle)
    for side, ref in (("east", east), ("west", west)):
        origin = ref.dcplx_trans.disp
        c.add_label(f"{side}", (origin.x, origin.y), layer=(Layers.wg[0], 1))

    gaps = (metal_space, metal_space_nowaveguide, metal_space)
    lows = np.cumsum([0.0, *(metal_width + gap for gap in gaps)])
    lows -= (lows[-1] + metal_width) / 2
    electrode = gf.components.rectangle(size=(length, metal_width), layer=Layers.metal1)
    for low in lows:
        c.add_ref(electrode).move((routing_space, low))

    xs = gf.cross_section.cross_section(width=width, layer=Layers.wg)
    narrow = east.ports["o1"].width
    taper = gf.components.taper(taper_length, width1=narrow, width2=width, cross_section=xs)
    guide = gf.Component()
    start = guide.add_ref(taper)
    middle = guide.add_ref(gf.components.straight(length - 2 * taper_length, cross_section=xs))
    middle.connect("o1", start.ports["o2"])
    end = guide.add_ref(taper)
    end.connect("o2", middle.ports["o2"])
    guide.add_port("o1", port=start.ports["o1"])
    guide.add_port("o2", port=end.ports["o1"])

    guides = []
    for k in (0, 2):
        y = lows[k] + metal_width + metal_space / 2
        guides.append(c.add_ref(guide).move((routing_space, y)))

    lower, upper = guides
    R = 15
    bend = partial(bend_euler, p=0.2)

    w = west.ports["o1"]
    e = east.ports["o1"]

    w = w.bend_east(add_to_component=c, bend=bend, radius=R)
    e = e.bend_east(add_to_component=c, bend=bend, radius=R)
    RR = np.sqrt(2) * pitch
    # ee = w.copy(center=(
    #     RR * np.cos(ANGLE) + w.center[0], 
    #     RR * np.sin(ANGLE) + w.center[1], 
    # ))

    base = west.dcplx_trans.disp

    ee = w.copy(center=(
        w.center[0]-2*base.x, 
        w.center[1]-2*base.y, 
    ))

    ee = w.copy(center=(
        -base.x, 
        -base.y, 
    ))

    # ee.extend(10, add_to_component=c)

    ee = w.copy(center=(
        base.x, 
        base.y, 
    ))

    # ee.extend(10, add_to_component=c)

    p = 4

    l1 = lower.ports["o1"]
    u1 = upper.ports["o1"]

    p1 = l1.copy(center=(
        l1.center[0]-100, l1.center[1]-3
    ))

    p2 = p1.copy(center=(
        p1.center[0]-175, p1.center[1]
    ))

    p3 = e.copy(center=(
        e.center[0], e.center[1]+p
    ))

    p4 = p1.copy(center=(
        p1.center[0]+5, p1.center[1]+p
    ))

    route = partial(connect, method="circular", bend=bend, radius=R, add_to_component=c)
    # route(west.ports["o1"], lower.ports["o1"])
    route(e, p1)
    route(p1.flipped(), lower.ports["o1"])

    route(w, p2)
    p2 = p2.flipped().extend(25, add_to_component=c)
    # route(p2.flipped(), p3.flipped())
    route(p2, p3.flipped())
    route(p3, p4)
    route(p4.flipped(), u1)
    # p2 = p2.extend(50, add_to_component=c)
    # route(p2, ee)


    route = partial(connect, method="ata", bend=bend, radius=R, add_to_component=c)


    # Far-end bulb: each guide bends out to R off the gaps' midline, a half circle joins them.
    x = lower.ports["o2"].center[0] + 2 * R
    middle = (lower.ports["o2"].center[1] + upper.ports["o2"].center[1]) / 2
    R2 = HEIGHT / 2 - 1
    l2 = lower.ports["o2"].copy(center=(x, middle - 2*R + R2))
    u2 = upper.ports["o2"].copy(center=(x, middle + R2))
    route(lower.ports["o2"], l2.flipped(), method="circular")
    route(l2, u2)
    route(u2.flipped(), upper.ports["o2"], method="circular")
    c.insert_vinsts()  # the gratings sit at any angle, off grid
    return c


fin = gf.Component(name)
fin.add_ref(pm())
fin.add_ref(tile(pm))
# fin.add_ref(tile(pm, copies=(3, 3)))

fin.write_gds(os.path.join(GDS, f"{name}.gds"))
