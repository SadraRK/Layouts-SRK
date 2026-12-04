import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.core import GDS, start_tapeout
from layout.core.diagnostics import lines_n_gaps
from layout.core.fill import fill
from layout.core.layers import Layers
from layout.core.logos import get_cal, get_mj
from layout.core.markers import marker_caliper_array
from layout.core.qrcodes import qrcode_array
from layout.core.sweep import sweep
from layout.coupling.testing import connect_grating_couplers
from layout.devices.bragg import bragg
from layout.pdk import load_component
from layout.resonators.rings import ring_point
from layout.resonators.racetracks import racetrack

name = start_tapeout(__file__)
print(name)

for race in [False, True]:
    for fill_ in [
        None,
    ]:  # "fill", "solid"]:
        name_ = name
        if race:
            name_ += "_racetrack"
        if fill_ is not None:
            name_ += "_" + fill_

        fin = gf.Component(name_)

        # Chip outline
        chip_shape = (4e3 if race else 2e3, 3e3)

        rect_shape = chip_shape
        if not fill_ is None:
            rect_shape = (chip_shape[0] + 1e3, chip_shape[1] + 1e3)

        fin.add_ref(gf.components.rectangle(size=rect_shape, centered=True, layer=(0, 0)))

        # QR codes for grating coupled coordinate alignment
        label_layer = Layers.label
        fin.add_ref(
            qrcode_array(
                array_shape=((4 if race else 2), 3),
                array_offset=(0, 0),
                array_pitch=(1000, 1000),
                pattern_name=name_,
                layer=label_layer,
            )
        )

        # Alignment marks in case there needs to be an MLA write or something
        fin.add_ref(
            marker_caliper_array(
                chip_shape=(chip_shape[0] - 400, chip_shape[1] - 1000),
                arm_length=100,
                layer1=Layers.wg,
                layer2=None,  # If this layer is filled in caliper verniers will also be drawn
            )
        )

        # Define gratings.
        invdes_dir = "ln600/etch300/cladSiO2/"

        files = {
            1.0: "gc_1000nm_invdes_f250_bw100.json",
            1.3: "gc_1300nm_invdes_f250_bw100.json",
            1.55: "gc_1550nm_invdes_f300_bw100.json",
        }

        if race:
            # Sweep of race resonators.
            for i, (wl, invdes_file) in enumerate(files.items()):
                invdes = partial(load_component, invdes_dir, invdes_file)

                lengths = np.array([2e3, 4e3, 8e3])

                for j in [
                    0,
                ]:  # range(2):
                    # Rings
                    fin.add_ref(
                        sweep(
                            partial(
                                connect_grating_couplers,
                                device_spec=partial(
                                    racetrack,
                                    # width=1.0,
                                    arm_width=2.0,
                                    radius=150 - 10 * j,
                                    # bus_length=50,
                                ),
                                shift_grating_x=0,
                                grating_spec=invdes,
                                ports=("o2", "o1"),
                                bend_kwargs=dict(radius=50, taper_length=10),
                            ),
                            pitch=(1e3 / 3, 1e3 / 3),
                            sweep=(
                                None,
                                {"length": lengths - 200 * j},
                            ),  # {"width": widths}),
                            label=name_ + ("\nsmall=" + f"{j}" + f"wavelength={wl}"),
                        )
                    ).move((0, 1e3 * (i - 1)))
        else:
            # Sweep of ring resonators.
            M = 6
            N = 3

            gaps = np.arange(M) * 0.1 + 0.6
            widths = [0.8, 1, 1.5]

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
                        pitch=(1e3 / 3, 1e3 / 3),
                        sweep=({"gap": gaps}, {"width": widths}),
                        label=name_ + ("\n" + f"wavelength={wl}"),
                    )
                ).move((0, 1e3 * (i - 1)))

                # Small rings
                fin.add_ref(
                    sweep(
                        partial(
                            connect_grating_couplers,
                            device_spec=partial(
                                ring_point,
                                width=1.0,
                                radius=100,
                                bus_length=20,
                            ),
                            grating_spec=invdes,
                            ports=("o2", "o1"),
                            bend_kwargs=dict(radius=50, taper_length=5),
                        ),
                        pitch=(1e3 / 3, 2e3 / 3),
                        sweep=({"gap": gaps}, {"width": [widths[0], widths[2]]}),
                        label=name_ + ("\nsmall=1" + f"wavelength={wl}"),
                    )
                ).move((0, 1e3 * (i - 1)))

        # Logos and fiducials
        fin.add_ref(get_cal(layer=label_layer)).move((1e3 / 6, 0))
        fin.add_ref(get_mj(width=150, layer=label_layer)).move((-1e3 / 6, 0))

        fin.add_ref(lines_n_gaps(support=+1, length=50, gap=0.6)).rotate(90).move((5 * 1e3 / 6, 50))
        fin.add_ref(lines_n_gaps(support=-1, length=50, gap=0.6)).rotate(90).move(
            (-5 * 1e3 / 6, 50)
        )

        fin.add_ref(lines_n_gaps(support=+1, length=50)).rotate(90).move((5 * 1e3 / 6, -55))
        fin.add_ref(lines_n_gaps(support=-1, length=50)).rotate(90).move((-5 * 1e3 / 6, -55))

        for i in [-1, 1]:
            l = -3.5
            for pert in np.arange(3) * 0.1 + 0.2:
                for d_c in [0.25, 0.5]:
                    fin.add_ref(
                        bragg(
                            perturbation=pert,
                            duty_cycle=d_c,
                            length=50,
                            markers=False,
                        )
                    ).move((i * 5 * 1e3 / 6 - 25, -l * 5))
                    l += 1

        if fill_ is "fill":
            fill(fin, Layers.label)
        if fill_ is "solid":
            fill(
                fin,
                Layers.label,
                keepout=5.0,
                size=(5.0, 5.0),
                gap=0.0,
                tiling="grid",
                pattern="rect",
            )

        fin.write_gds(os.path.join(GDS, f"{name_}.gds"))
