import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.diagnostics import lines_n_gaps
from layout.core.logos import get_cal, get_mj

from layout.components.resonators import ring_point
from layout.components.testing import sweep, test_grating
from layout.components.gratings import grating
from layout.components.pdk import load_component

name = __file__.split("/")[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

for polarity in ["pos", "neg"]:
    name_ = name
    if polarity == "pos":
        name_ += "_pos"

    fin = gf.Component(name_)

    # Chip outline
    chip_shape = (2e3, 3e3)
    fin.add_ref(
        gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0))
    )

    # QR codes for grating coupled coordinate alignment
    label_layer = Layers.label if polarity == "neg" else Layers.wg
    fin.add_ref(
        qrcode_array(
            array_shape=(2, 3),
            array_offset=(0, 0),
            array_pitch=(1000, 1000),
            pattern_name=name_,
            layer=label_layer,
        )
    )

    # Alignment marks in case there needs to be an MLA write or something
    fin.add_ref(
        calipermarker_array(
            chip_shape=(chip_shape[0]-400, chip_shape[1]-400),
            arm_length=100,
            layer1=Layers.wg,
            layer2=None,    # If this layer is filled in caliper verniers will also be drawn
        )
    )

    # Sweep of ring resonators
    M = 9
    N = 3

    gaps = np.arange(M) * .1 + 0.5
    widths = np.arange(N) * .5 + 0.5

    invdes_dir = "ln600/etch300/cladSiO2/"

    for i, wl, invdes_file in zip(range(2), [1.3, 1.55], ["gc_1300nm_invdes_f300.json", "gc_1550nm_invdes_f300.json"]):
        invdes = partial(load_component, invdes_dir, invdes_file)

        # invdes_grating = partial(
        #     grating,
        #     # wavelength=wl,
        #     layer=Layers.wg,
        # )

        fin.add_ref(
            sweep(
                partial(
                    test_grating,
                    device_spec=partial(
                        ring_point,
                        width=1.0,
                        radius=150,
                        bus_length=50,
                    ),
                    grating_spec=invdes,
                    ports=("o2", "o1"),
                    bend_kwargs=dict(radius=50, taper_length=40),
                ),
                pitch=(1e3/3, 1e3/3),
                sweep=({"width": widths}, {"gap": gaps}),
                label=name_+(f"\n" + f"wavelength={wl}"),
            )
        ).move((500*(2*i-1), 0))

    fin.add_ref(get_cal(layer=label_layer)).move((1e3/6,0))
    fin.add_ref(get_mj(width=150, layer=label_layer)).move((-1e3/6,0))

    fin.add_ref(lines_n_gaps(support=+1)).rotate(90).move(( 5*1e3/6,0))
    fin.add_ref(lines_n_gaps(support=-1)).rotate(90).move((-5*1e3/6,0))

    # For this .gds, we also want to export a version compatible with positive resist.
    if polarity == "pos":
        subtract_from = gf.components.rectangle(
            size=chip_shape, centered=True, layer=Layers.wg
        )
        subtract_with = fin

        fin = gf.boolean(
            A=subtract_from,
            B=subtract_with,
            operation="not",
            layer=Layers.wg
        )
        fin.name = name_

    fin.write_gds(f"gds/{name_}.gds")