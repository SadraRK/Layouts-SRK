import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.routing import connect, bend_circular
from layout.core.logos import get_mj, get_alp
from layout.core.ports import Port

from layout.components.pdk import load_component
from layout.components.resonators import racetrack
from layout.components.testing import test_grating
from layout.components.couplers import directional_coupler_straight
from layout.components.interferometers import mzi
from layout.components.coiled import coiled
from layout.components.ppln import ppln_electrode


### Setup and fiducials

name = __file__.split("/")[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

fin.add_ref(gf.components.rectangle(size=(30e3, 20e3), centered=True, layer=(0, 0)))
fin.add_ref(gf.components.rectangle(size=(40e3, 30e3), centered=True, layer=(0, 0)))

fin.add_ref(
    calipermarker_array(
        (30e3, 20e3),
        layer1=Layers.poleelectrode,
        layer2=Layers.polewindow,
    )
)
fin.add_ref(
    calipermarker_array(
        (10e3, 20e3),
        layer1=Layers.poleelectrode,
        layer2=Layers.polewindow,
    )
)

# Coiled
base_period = 4.3846
period = 1
chirp = 0.01
chirped = (base_period * period * (1 + chirp/2), base_period * period * (1 - chirp/2))

YY = np.arange(31) * 600.
YY = YY - YY.mean()

for i, y in enumerate(YY):
    wg = fin.add_ref(coiled(width=2, length=20e4, arm_length=28e3)).move(
        (0, y)
    )
    for p in ["o1", "o2"]:
        p2 = wg.ports[p].extend(500, new_width=3, add_to_component=fin)
        p2.extend(1e3, new_width=3, add_to_component=fin)
    fin.add_ref(ppln_electrode(
        period=chirped,
        range_x=10e3,
        name=f"selfref_{i}",
        label_text=dict(
            name=f"selfref_{i}",
            # width=1.6,
            cladding="Air",
            etch=.4,
            period=chirped,
            # lambda1=2.3,
        )
    )).move(
        (4e3, y)
    )


# Test electrodes
W = 1. + .1*np.arange(31)
for j, (x, g) in enumerate(zip([-2.5e3, 0, 2.5e3], [5, 12.5, 20])):
    for i, (y, w) in enumerate(zip(YY, W)):
        y0 = 0.

        fin.add_ref(ppln_electrode(
            period=w,
            electrode_gap=g,
            range_x=2e3,
            name=f"test_{i}_p={w:.1f}_g={g:.1f}",
            label_text=dict(
                name=f"test_{i}",
                period=w,
                electrode_gap=g,
            )
        )).move(
            (x-11e3, y+100)
        )

pattern_name = name

for array_offset in [(15000, 0), (-15000, 0)]:
    fin.add_ref(qrcode_array(
        array_shape=(1, 10),
        array_pitch=(2000, 2000),
        array_offset=array_offset,
        pattern_name=pattern_name,
        layer=(32, 0),
    ))
for array_offset in [(0, 10000), (0, -10000)]:
    fin.add_ref(qrcode_array(
        array_shape=(15, 1),
        array_pitch=(2000, 2000),
        array_offset=array_offset,
        pattern_name=pattern_name,
        layer=(32, 0),
    ))

fin.add_ref(get_alp(width=3000, layer=(32, 0)))

fin.write_gds(f"gds/{name}.gds")
