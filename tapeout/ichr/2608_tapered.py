import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.core import GDS, start_tapeout
from layout.core.layers import Layers
from layout.core.markers import marker_caliper_array
from layout.core.qrcodes import qrcode_array
from layout.core.routing import bend_circular, connect
from layout.coupling.tapered import (
    tapered_fiber_3d,
    tapered_fiber_coupler,
    tapered_fiber_device,
    tapered_fiber_linear,
    tapered_fiber_test,
)
from layout.coupling.testing import connect_grating_couplers
from layout.devices.couplers import directional_coupler_straight
from layout.devices.interferometers import mzi
from layout.pdk import load_component
from layout.resonators.racetracks import racetrack

### Setup and fiducials

name = start_tapeout(__file__)
print(name)

fin = gf.Component(name)

# Chip outline
chip_shape = (22e3, 2e3)
fin.add_ref(
    gf.components.rectangle(size=(chip_shape[0] - 1e3, chip_shape[1]), centered=True, layer=(0, 0))
)
fin.add_ref(
    gf.components.rectangle(
        size=(chip_shape[0] + 20e3, chip_shape[1] + 4e3), centered=True, layer=(0, 0)
    )
)

# QR codes for grating coupled coordinate alignment
label_layer = Layers.label
fin.add_ref(
    qrcode_array(
        array_shape=(8, 2),
        array_offset=(0, 0),
        array_pitch=(2000, 1000),
        pattern_name=name,
        layer=label_layer,
    )
)

# Alignment marks in case there needs to be an MLA write or something
fin.add_ref(
    marker_caliper_array(
        chip_shape=(chip_shape[0] - 1000, chip_shape[1] - 1000),
        arm_length=50,
        layer1=Layers.wg,
        layer2=None,  # If this layer is filled in caliper verniers will also be drawn
    )
)
fin.add_ref(
    marker_caliper_array(
        chip_shape=(chip_shape[0] - 4000, chip_shape[1] - 1000),
        arm_length=80,
        layer1=Layers.wg,
        layer2=None,  # If this layer is filled in caliper verniers will also be drawn
    )
)

### Tapered device setup
tapers = {
    "100:NIR:NL": partial(load_component, "taperedfiber/ln100", "tf_1300+1550nm_coopt_f494_TE"),
    "100:VIS:NL": partial(load_component, "taperedfiber/ln100", "tf_780nm_f206_TE"),
    "250:NIR:NL": partial(load_component, "taperedfiber/ln250", "tf_1300+1550nm_coopt_f200_TE"),
    "100:NIR:L": partial(tapered_fiber_linear, width1=0.98, width2=0.2, length=45, taper_length=10),
    "100:VIS:L": partial(tapered_fiber_linear, width1=0.5, width2=0.2, length=70),
    "250:NIR:L": partial(tapered_fiber_linear, width1=0.68, width2=0.2, length=65, taper_length=40),
}
couplers = {
    key: partial(
        tapered_fiber_coupler,
        taper_spec=partial(tapered_fiber_3d, taper_spec=spec, overhang=50, release_width=6),
        label=key,
        label2="test",
        suspension_window_offset=40,
        suspension_window_width=6,
        suspension_window_flare=3,
    )
    for key, spec in tapers.items()
}
if True:
    fsr_nm = 20  # This value is incorrect, it should be 40 nm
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
        ),
    )

    mux_spec = partial(
        load_component,
        "ln600/etch300/cladSiO2/",
        "mux_780+1550nm_adiabatic",
        bias_width=0.1,
    )

    ### Single waveguide case

    s = 30

    fin.add_ref(
        tapered_fiber_device(label2="SQZ:0.8", tapered_fiber_spec2=couplers["250:NIR:NL"])
    ).move((0, -950 + 2 * s))

    fin.add_ref(
        tapered_fiber_device(label2="SQZ:1.5", tapered_fiber_spec2=couplers["250:NIR:NL"])
    ).move((0, -650 - 150 + s))

    fin.add_ref(
        tapered_fiber_device(label2="SQZ:2.0", tapered_fiber_spec2=couplers["250:NIR:NL"])
    ).move((0, -650))

    fin.add_ref(
        tapered_fiber_device(label2="SQZ:0.8", tapered_fiber_spec2=couplers["250:NIR:L"])
    ).move((0, 950))

    fin.add_ref(
        tapered_fiber_device(label2="SQZ:1.5", tapered_fiber_spec2=couplers["250:NIR:L"])
    ).move((0, 650 + 150 + s))

    fin.add_ref(
        tapered_fiber_device(label2="SQZ:2.0", tapered_fiber_spec2=couplers["250:NIR:L"])
    ).move((0, 650 + 2 * s))

    ### Actual devices

    fin.add_ref(
        tapered_fiber_device(
            label2="DFG",
            tapered_fiber_spec1=couplers["100:VIS:NL"],
            tapered_fiber_spec2=couplers["100:NIR:NL"],
            device_spec=mux_spec,
            ports=("o2", "o3"),
        )
    ).move((0, 200))

    fin.add_ref(
        tapered_fiber_device(
            label2="SQZ:SFG",
            tapered_fiber_spec1=couplers["100:VIS:NL"],
            tapered_fiber_spec2=couplers["100:VIS:NL"],
            device_spec=device1,
            taper_same_side=300,
        )
    ).move((0, -350))

### Test mux and etch
if True:

    @gf.cell
    def mux_rep(
        mux_spec=mux_spec,
        bias_width=0,
        bias_spacing=0,
        small_join=False,
        cross=True,
    ):
        c = gf.Component()

        mux_spec_ = partial(
            mux_spec,
            bias_width=bias_width,
            bias_spacing=bias_spacing,
        )

        mux = c.add_ref(mux_spec_()).mirror_y()

        # print(mux.ports)

        length = mux.xmax - mux.xmin
        gap = 60

        mux.move((-(length + gap) / 2, 0))

        mux2 = c.add_ref(mux_spec_()).mirror_x().mirror_y().move(((length + gap) / 2, 0))

        port_join = "o4" if small_join == cross else "o3"
        port_dump1 = "o3" if small_join == cross else "o4"
        port_dump2 = "o1" if small_join else "o2"
        port_export = "o2" if small_join else "o1"

        connect(
            mux.ports[port_join],
            mux2.ports[port_join],
            method="linear",
            add_to_component=c,
        )

        S = [1, -1] if small_join else [-1, 1]
        for s, dev in zip(S, [mux, mux2]):
            for s2, p in zip([1 if cross else -1, 1], [port_dump1, port_dump2]):
                p = dev.ports[p]
                p = p.bend_by(
                    -20 * s * s2, bend=partial(bend_circular, radius=40), add_to_component=c
                )
                p.extend(10, new_width=0.1, add_to_component=c)

        for i, dev in enumerate([mux, mux2]):
            c.add_port("o" + str(i + 1), port=dev.ports[port_export])

        return c

    gratings = {
        0.78: partial(
            load_component,
            "ln600/etch300/cladSiO2/",
            "gc_780nm_invdes_f200_bw100",
        ),
        1.0: partial(
            load_component,
            "ln600/etch300/cladSiO2/",
            "gc_1000nm_invdes_f250_bw100",
        ),
        1.3: partial(
            load_component,
            "ln600/etch300/cladSiO2/",
            "gc_1300nm_invdes_f250_bw100",
        ),
        1.55: partial(
            load_component,
            "ln600/etch300/cladSiO2/",
            "gc_1550nm_invdes_f300_bw100",
        ),
    }
    test = {
        "etch1": 1,
        "etch0.66": 0.66,
        "etch0.33": 0.33,
        "etch0": 0,
        "mux_plus": partial(
            mux_rep,
            bias_width=0,
            bias_spacing=0.1,
        ),
        "mux_zero": partial(
            mux_rep,
            bias_width=0,
            bias_spacing=0,
        ),
        "mux_minus": partial(
            mux_rep,
            bias_width=0,
            bias_spacing=-0.1,
        ),
    }

    X = np.arange(7) * 2000.0
    X -= np.mean(X)
    Y = [-500.0, -200.0, 340.0, 580.0]

    i = 0
    for y, (wl, gr_spec) in enumerate(gratings.items()):
        for x, (label_type, dev_spec) in enumerate(test.items()):
            if np.isscalar(dev_spec):
                dev_spec_ = None
                deep_etch = dev_spec
            else:
                dev_spec_ = dev_spec
                deep_etch = 0

                if wl < 1.2:
                    dev_spec_ = partial(
                        dev_spec_,
                        cross=False,
                    )

            fin.add_ref(
                connect_grating_couplers(
                    device_spec=partial(
                        racetrack,
                        length=3200,
                        radius=100,
                        device_spec=dev_spec_,
                        deep_etch=deep_etch,
                        also_via=False,
                    ),
                    grating_spec=gr_spec,
                    shift_grating_x=-100,
                    bend_kwargs=dict(radius=40, taper_length=5),
                    label=f"dev={i}\ntype={label_type}\nwavelength={wl}um",
                )
            ).move((X[x], Y[y]))

            i += 1

for i, (key, value) in enumerate(couplers.items()):
    fin.add_ref(
        tapered_fiber_test(
            tapered_fiber_spec=value,
            spacing_y=250,
        )
    ).move((7500 - 150 + 700 * i, 450))

fin.write_gds(os.path.join(GDS, f"{name}.gds"))


fin2 = gf.Component(name + "_test")

# Chip outline
chip_shape = (42e3, 42e3)
fin2.add_ref(gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0)))
chip_shape = (2e3, 2e3)
fin2.add_ref(gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0)))

# Alignment marks in case there needs to be an MLA write or something
fin2.add_ref(
    marker_caliper_array(
        chip_shape=(chip_shape[0] - 500, chip_shape[1] - 600),
        arm_length=50,
        layer1=Layers.wg,
        layer2=None,  # If this layer is filled in caliper verniers will also be drawn
    )
)

for j, o in enumerate([-0.05, 0, 0.05]):
    for i, (key, value) in enumerate(list(couplers.items())[:3]):
        fin2.add_ref(
            tapered_fiber_test(
                tapered_fiber_spec=value,
                spacing_y=250,
            )
        ).move(((i - 1) * 700 - 50, 700 * (j - 1)))

fin2.write_gds(os.path.join(GDS, f"{name}_test.gds"))
