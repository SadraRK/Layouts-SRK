import os

import numpy as np
from functools import partial

from layout.core import GDS
from layout.electrooptics.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_crosssection
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.couplers import crossing, y_junction, directional_coupler, crossing_tapered
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, route0
# layout.rf import coplanar, coplanar_pads, coplanar_waveguide
from layout.electrooptics.modulators import am_pm_pm

from layout.core.logos import get_cal
from layout.core.layers import Layers

import gdsfactory as gf

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

pad_pitch = 1.35e3
chip_shape = (3e4+900, 8e3)

fin = gf.Component(name)

@gf.cell
def YFAv8(version="recycling"):
    c = gf.Component()

    # Chip outline
    c.add_ref(gf.c.rectangle(size=chip_shape, centered=True, layer=(0,0))).move((0,0))
    c.add_ref(gf.c.rectangle(size=(5e3,3e3), centered=True, layer=(0,0))).move((2.2e3-3e4/2,-2e3))

    # Main devices
    if version == "base":
        timelens = c.add_ref(am_pm_pm(crossing_spec=crossing_tapered, recycling_length=0))
    elif version == "recycling":
        timelens = c.add_ref(am_pm_pm(crossing_spec=crossing_tapered))
    elif version == "storage" or version == "q-switch":
        timelens = c.add_ref(am_pm_pm(crossing_spec=crossing_tapered))
    # elif version == "q-switch":
    #     timelens = c.add_ref(am_pm_pm(crossing_spec=crossing_tapered))

    bragg = c.add_ref(
        dispersive_element()
    ).move("o1", (-1e4, -1*pad_pitch))

    supercontinuum = c.add_ref(
        gf.components.spiral_racetrack(
            cross_section=gf.cross_section.strip(width=1.6, layer=Layers.wg),
            spacings=tuple(20 * np.ones(5)),
            min_radius=200,
            straight_length=3e4-6500
        )
    ).move((-1e4+300, -1.5*pad_pitch))

    # Device connections
    route0(c, timelens.ports["o2"].rotate(180), bragg.ports["o2"])
    route0(c, supercontinuum.ports["o2"], bragg.ports["o1"])

    # Edge couplers
    ec_width = 3
    ec_length = 1e3
    ec_cs = gf.cross_section.strip(width=ec_width, layer=Layers.wg)

    ec_bottom0 = gf.Port(
        name="bottom", center=(timelens.ports["o3"].center[0]-400, ec_length-chip_shape[1]/2),
        orientation=-90, width=ec_width, layer=Layers.wg
    )
    ec_top0 = gf.Port(
        name="top", center=(timelens.ports["o5"].center[0]+200, chip_shape[1]/2-ec_length),
        orientation=90, width=ec_width, layer=Layers.wg
    )

    straight = partial(gf.components.straight, length=ec_length, cross_section=ec_cs)
    ec_bottom = c.add_ref(gf.components.straight_array(n=4, spacing=50, straight=straight)).connect("o2", ec_bottom0)
    ec_top = c.add_ref(gf.components.straight_array(n=2, spacing=50, straight=straight)).connect("o2", ec_top0)

    # Edge coupler connections
    taper_length=200
    route0(c, ec_bottom.ports["o4"], timelens.ports["o3"], taper_length=taper_length)
    route0(c, ec_bottom.ports["o3"], bragg.ports["o3"], taper_length=taper_length)
    route0(c, ec_bottom.ports["o2"], bragg.ports["o4"], taper_length=taper_length)
    route0(c, ec_bottom.ports["o1"], supercontinuum.ports["o1"], taper_length=taper_length)

    route0(c, ec_top.ports["o2"], timelens.ports["o6"], taper_length=taper_length)
    route0(c, ec_top.ports["o1"], timelens.ports["o5"], taper_length=taper_length)

    # Logos
    for x in [-1, 0, 1]:
        c.add_ref(get_cal(width=200, layer=Layers.metal1)).move((x * 15e3, pad_pitch/2))

    return c

# fin.add_ref(YFAv8(version="recycling")).move((0,-8e3))
fin.add_ref(YFAv8(version="recycling")).move((0,0))
# fin.add_ref(YFAv8(version="recycling")).move((0,8e3))

fin.show()
fin.write_gds(os.path.join(GDS, name + ".gds"))  # write it to a GDS file. You can open it in klayout.