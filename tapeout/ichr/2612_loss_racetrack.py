import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial
from itertools import product

import gdsfactory as gf
import numpy as np

from layout.core import GDS, start_tapeout
from layout.core.diagnostics import lines_n_gaps
from layout.core.layers import Layers
from layout.core.logos import get_cal, get_mj
from layout.core.qrcodes import qrcode_array
from layout.coupling.testing import connect_grating_couplers
from layout.devices.bragg import bragg
from layout.pdk import load_component
from layout.resonators.racetracks import racetrack

name = start_tapeout(__file__)
print(name)

for polarity in ["neg",]:
    name_ = name
    if polarity == "pos":
        name_ += "_pos"

    fin = gf.Component(name_)

    # Chip outline
    chip_shape = (4e3, 3e3)
    fin.add_ref(gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0)))

    # QR codes for grating coupled coordinate alignment
    label_layer = Layers.label if polarity == "neg" else Layers.wg
    fin.add_ref(
        qrcode_array(
            array_shape=(4, 3),
            array_offset=(0, 0),
            array_pitch=(1000, 1000),
            pattern_name=name_,
            layer=label_layer,
        )
    )

    # Racetracks coupled from inside the loop, gratings inside too, each nesting a shorter one
    # of 10 um smaller radius in its right side, ending 10 um inside it; each coupling loop is
    # raised to wrap a QR code column. Coupler lengths scale the 1 cm critical-coupling ones by
    # sqrt(length / 1 cm).
    invdes = partial(
        load_component, "ln600/etch300/cladSiO2/", "gc_1550nm_invdes_f300_bw100"
    )
    # Ring length and radius, where the coupler's center goes, and the coupling loop's height
    # (lowered in the smallest ring to clear its upper arm).
    racetracks = {
        "": (dict(length=8e3, radius=150), -1350, 150),
        "_nested": (dict(length=6e3, radius=140), -350, 140),
        "_nested2": (dict(length=4e3, radius=130), 650, 130),
        "_nested3": (dict(length=2e3, radius=120), 1500, 112),
    }
    for i, (width, gap) in enumerate(product([2, 3, 4], [0.4, 0.7, 1.0])):
        right = None
        for suffix, (kw, x_coupler, loop_height) in racetracks.items():
            length = {2: 40, 3: 115, 4: 240}[width] * np.sqrt(kw["length"] / 1e4)
            kw = dict(
                kw,
                arm_width=width,
                bend_width=width,
                coupler_length=round(length / 5) * 5,
                s_bend_offset=20,
            )
            ref = racetrack(straight_coupling=1, **kw)
            x = 0 if right is None else right - 10 - ref.dbbox().right
            right = x + ref.dbbox().right
            o = ref.ports
            fin.add_ref(
                connect_grating_couplers(
                    device_spec=partial(
                        racetrack,
                        gap=-gap,
                        straight_coupling=2 * (x_coupler - x) / (o["o1"].x + o["o2"].x),
                        **kw,
                    ),
                    grating_spec=invdes,
                    bend_kwargs=dict(radius=50, taper_length=10, method="ata"),
                    loop_height=loop_height,
                    label=f"{name_}{suffix}\nlength={kw['length']:.0f}\narm_width={width}\ngap={gap}",
                )
            ).move((x, 1e3 / 3 * (4 - i)))

    # Gratings
    # fin.add_ref(
    #     sweep(
    #         partial(
    #             connect_grating_couplers,
    #             device_spec=None,
    #             grating_spec=invdes,
    #             bend_kwargs=dict(radius=60),
    #         ),
    #         pitch=(1e3 / 3, 2e3 / 3),
    #         sweep=({"bias_gap": (np.arange(6) - 3) * 0.01}, {"bias_tooth": [0, 0.02]}),
    #         label=name_ + "_grating\nwavelength=1.55",
    #     )
    # ).move((0, 1e3))

    # Logos and fiducials
    fin.add_ref(get_cal(layer=label_layer)).move((1e3 / 6, 0))
    fin.add_ref(get_mj(width=150, layer=label_layer)).move((-1e3 / 6, 0))

    fin.add_ref(lines_n_gaps(support=+1, length=50, gap=0.6)).rotate(90).move((5 * 1e3 / 6, 50))
    fin.add_ref(lines_n_gaps(support=-1, length=50, gap=0.6)).rotate(90).move((-5 * 1e3 / 6, 50))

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
                        width=0.2,
                        bus_width=0.8,
                        markers=False,
                    )
                ).move((i * 5 * 1e3 / 6 - 25, -l * 5))
                l += 1

    # For this .gds, we also want to export a version compatible with positive resist.
    if polarity == "pos":
        subtract_from = gf.components.rectangle(size=chip_shape, centered=True, layer=Layers.wg)
        subtract_with = fin

        fin = gf.boolean(A=subtract_from, B=subtract_with, operation="not", layer=Layers.wg)
        fin.name = name_

    fin.write_gds(os.path.join(GDS, f"{name_}.gds"))
