import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.markers import calipermarker_array

from layout.components.pdk import load_component
from layout.components.tapered import (
    tapered_fiber_inout,
    tapered_fiber_coupler,
    tapered_fiber_3d,
    tapered_fiber_linear,
    tapered_fiber_tethered_device,
    tapered_fiber_imported_tethered_device,
    tapered_fiber_imported_tethered_device_straight_full,
    tapered_fiber_imported_tethered_device_full,
    tether_up,
    tether_tbone,
    tether_curve,
    tether_gus_sym,
    tether_gus
)

### Setup and fiducials

name = __file__.split("/")[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

# Chip outline
y = 0
chip_shape = (4e3, 10e3)
fin.add_ref(
    gf.components.rectangle(size=(chip_shape[0], chip_shape[1]), centered=True, layer=(0, 0))
).move((0, y))

# Alignment marks in case there needs to be an MLA write or something
fin.add_ref(
    calipermarker_array(
        chip_shape=(chip_shape[0], chip_shape[1]-1000),
        arm_length=50,
        layer1=Layers.wg,
        layer2=None,    # If this layer is filled in caliper verniers will also be drawn
    )
).move((0, y))
fin.add_ref(
    calipermarker_array(
        chip_shape=(chip_shape[0]-1000, chip_shape[1]-1000),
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


# N = 1
# # TODO: Reshma sweep
# for y in np.arange(-N, N+1) * 500.:
#     fin.add_ref(
#         tapered_fiber_inout(
#             chip_length=chip_shape[0],
#             tapered_fiber_spec=couplers["250:NIR:L"],
#         )
#     ).move((0, y))

N = 15

styles = [
    "curve",
    "gus",
    "gus_sym",
    "tbone",
    "diy"
]

spacing = 500.

y_positions = (np.arange(N) - (N - 1) / 2) * spacing

for i, y in enumerate(y_positions):

    style = styles[i % len(styles)]

    fin.add_ref(
        tapered_fiber_imported_tethered_device(
            tapered_fiber_spec=couplers["250:NIR:L"],
            style=style,
        )
    ).move((0, y))

fin.write_gds(f"gds/{name}.gds")
