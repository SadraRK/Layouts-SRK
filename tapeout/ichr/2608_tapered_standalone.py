import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.paths import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.routing import connect, bend_circular

from layout.components.pdk import load_component
from layout.components.resonators import racetrack
from layout.components.testing import grating_sweep
from layout.components.couplers import directional_coupler_straight
from layout.components.interferometers import mzi
from layout.components.tapered import (
    tapered_fiber_device,
    tapered_fiber_test,
    tapered_fiber_coupler,
    tapered_fiber_3d,
    tapered_fiber_linear
)


### Setup and fiducials

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

# Chip outline
for yy in [-5000, 5000]:
    y = yy - 200
    chip_shape = (22e3, 2e3)
    fin.add_ref(
        gf.components.rectangle(size=(chip_shape[0]-1e3, chip_shape[1]), centered=True, layer=(0, 0))
    ).move((0, y))
    # fin.add_ref(
    #     gf.components.rectangle(size=(chip_shape[0]+20e3, chip_shape[1]+4e3), centered=True, layer=(0, 0))
    # )

    # Alignment marks in case there needs to be an MLA write or something
    fin.add_ref(
        calipermarker_array(
            chip_shape=(chip_shape[0]-1000, chip_shape[1]-1000),
            arm_length=50,
            layer1=Layers.wg,
            layer2=None,    # If this layer is filled in caliper verniers will also be drawn
        )
    ).move((0, y))
    fin.add_ref(
        calipermarker_array(
            chip_shape=(chip_shape[0]-4000, chip_shape[1]-1000),
            arm_length=80,
            layer1=Layers.wg,
            layer2=None,    # If this layer is filled in caliper verniers will also be drawn
        )
    ).move((0, y))

### Tapered device setup
tapers = {
    "100:NIR:NL" : partial(load_component, "taperedfiber/ln100", "tf_1300+1550nm_coopt_f494_TE.json"),
    "100:VIS:NL" : partial(load_component, "taperedfiber/ln100", "tf_780nm_f206_TE.json"),
    "250:NIR:NL" : partial(load_component, "taperedfiber/ln250", "tf_1300+1550nm_coopt_f200_TE.json"),
    "100:NIR:L" : partial(tapered_fiber_linear, width1=.98, width2=.2, length=45, taper_length=10),
    "100:VIS:L" : partial(tapered_fiber_linear, width1=.5, width2=.2, length=70),
    "250:NIR:L" : partial(tapered_fiber_linear, width1=.68, width2=.2, length=65, taper_length=40),
}
couplers = {
    key: partial(
        tapered_fiber_coupler,
        tapered_fiber_spec=partial(
            tapered_fiber_3d,
            taper_spec=spec
        ),
        label=key,
    )
    for key, spec in tapers.items()
}
if True:
    fsr_nm = 20
    wl_nm = 1550
    wl_m = 1550e-9
    fsr = (3e8 / wl_m) * (fsr_nm / wl_nm)
    n_g = 2.275
    L_unbalance_um = 1e6 * 3e8 / fsr / n_g
    print(f"Unbalanced length: {L_unbalance_um:.2f} um")

    device1 = partial(
        directional_coupler_straight,
        coupler_spec=partial(
            mzi,
            unbalance_length=-L_unbalance_um,
        )
    )

    mux_spec = partial(
        load_component,
        "ln600/etch300/cladSiO2/",
        "mux_780+1550nm_adiabatic.json",
        bias_width=0.1,
    )

    ### Single waveguide case

    # s=30

    # fin.add_ref(
    #     tapered_fiber_device(label2="SQZ:0.8", tapered_fiber_spec2=couplers["250:NIR:NL"])
    # ).move((0, -950+2*s))

    # fin.add_ref(
    #     tapered_fiber_device(label2="SQZ:1.5", tapered_fiber_spec2=couplers["250:NIR:NL"])
    # ).move((0, -650-150+s))

    # fin.add_ref(
    #     tapered_fiber_device(label2="SQZ:2.0", tapered_fiber_spec2=couplers["250:NIR:NL"])
    # ).move((0, -650))

    # fin.add_ref(
    #     tapered_fiber_device(label2="SQZ:0.8", tapered_fiber_spec2=couplers["250:NIR:L"])
    # ).move((0, 950))

    # fin.add_ref(
    #     tapered_fiber_device(label2="SQZ:1.5", tapered_fiber_spec2=couplers["250:NIR:L"])
    # ).move((0, 650+150+s))

    fin.add_ref(
        tapered_fiber_device(label2="SQZ:2.0", tapered_fiber_spec2=couplers["250:NIR:L"])
    ).move((0, 5000))

    ### Actual devices

    fin.add_ref(
        tapered_fiber_device(
            label2="DFG",
            tapered_fiber_spec1=couplers["100:VIS:NL"],
            tapered_fiber_spec2=couplers["100:NIR:NL"],
            device_spec=mux_spec,
        )
    ).move((0, -5000))

    # fin.add_ref(
    #     tapered_fiber_device(
    #         label2="SQZ:SFG",
    #         tapered_fiber_spec1=couplers["100:VIS:NL"],
    #         tapered_fiber_spec2=couplers["100:VIS:NL"],
    #         device_spec=device1,
    #         taper_same_side=300,
    #     )
    # ).move((0, -350))


fin.write_gds(os.path.join(GDS, f"{name}.gds"))
