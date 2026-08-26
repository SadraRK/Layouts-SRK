import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.diagnostics import lines_n_gaps
from layout.core.logos import get_cal, get_mj

from layout.resonators.rings import ring_point
from layout.devices.bragg import bragg
from layout.core.sweep import sweep
from layout.coupling.testing import connect_grating_couplers
from layout.coupling.grating import grating
from layout.pdk import load_component

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

for polarity in ["neg", "pos"]:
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
            chip_shape=(chip_shape[0]-400, chip_shape[1]-1000),
            arm_length=100,
            layer1=Layers.wg,
            layer2=None,    # If this layer is filled in caliper verniers will also be drawn
        )
    )

    # Sweep of ring resonators
    M = 6
    N = 3

    gaps = np.arange(M) * .1 + 0.6
    widths = np.arange(N) * .5 + 0.5

    invdes_dir = "ln600/etch300/cladSiO2/"

    files = {
        1.0 : "gc_1000nm_invdes_f250_bw100.json",
        1.3 : "gc_1300nm_invdes_f250_bw100.json",
        1.55 : "gc_1550nm_invdes_f300_bw100.json",
    }

    for i, (wl, invdes_file) in enumerate(files.items()):
        invdes = partial(load_component, invdes_dir, invdes_file)

        # Rings
        fin.add_ref(
            sweep(
                partial(
                    connect_grating_couplers,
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
                sweep=({"gap": gaps}, {"width": widths}),
                label=name_+(f"\n" + f"wavelength={wl}"),
            )
        ).move((0, 1e3 * (i-1)))

        # fin.add_ref(
        #     connect_grating_couplers(
        #         grating_spec=invdes,
        #         bend_kwargs=dict(radius=40),
        #     )
        # )

        # Gratings
        fin.add_ref(
            sweep(
                partial(
                    connect_grating_couplers,
                    device_spec=None,
                    grating_spec=invdes,
                    # ports=("o2", "o1"),
                    bend_kwargs=dict(radius=60),
                ),
                pitch=(1e3/3, 2e3/3),
                sweep=({"bias_gap": (np.arange(6)-3)*0.01}, {"bias_tooth": [0, 0.02]}),
                label=name_+(f"_grating\n" + f"wavelength={wl}"),
            )
        ).move((0, 1e3 * (i-1)))

    # Logos and fiducials
    fin.add_ref(get_cal(layer=label_layer)).move((1e3/6,0))
    fin.add_ref(get_mj(width=150, layer=label_layer)).move((-1e3/6,0))

    fin.add_ref(lines_n_gaps(support=+1, length=50, gap=.6)).rotate(90).move(( 5*1e3/6, 50))
    fin.add_ref(lines_n_gaps(support=-1, length=50, gap=.6)).rotate(90).move((-5*1e3/6, 50))

    fin.add_ref(lines_n_gaps(support=+1, length=50)).rotate(90).move(( 5*1e3/6, -55))
    fin.add_ref(lines_n_gaps(support=-1, length=50)).rotate(90).move((-5*1e3/6, -55))

    for i in [-1, 1]:
        l = -3.5
        for pert in (np.arange(3)*0.1 + 0.2):
            for d_c in [0.25, 0.5]:
                fin.add_ref(
                    bragg(
                        perturbation=pert,
                        duty_cycle=d_c,
                        length=50,
                        markers=False,
                    )
                ).move((i*5*1e3/6-25, -l*5))
                l += 1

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

    fin.write_gds(os.path.join(GDS, f"{name_}.gds"))