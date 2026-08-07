import numpy as np
from functools import partial
import tqdm

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.diagnostics import lines_n_gaps
from layout.core.logos import get_cal, get_mj

from layout.components.bragg import bragg
from layout.components.resonators import racetrack, ring_point
from layout.components.testing import sweep, test_grating
from layout.components.couplers import crossing, directional_coupler, directional_coupler_straight
from layout.components.interferometers import mzi
from layout.components.pdk import load_component

import gdsfactory as gf

name = __file__.split("/")[-1].split(".")[0]

gf.gpdk.PDK.activate()

# Allow duplicate names since we have a lot of repeated structures for testing
gf.config.allow_duplicate_cell_names = True

def get_chip_outline(chip_shape=(2e3, 3e3), name="chip_outline"):
    fin = gf.Component(name+"_outline")

    # Chip outline
    fin.add_ref(
        gf.components.rectangle(size=chip_shape, centered=True, layer=(0, 0))
    )

    # QR codes for grating coupled coordinate alignment
    fin.add_ref(
        qrcode_array(
            array_shape=(chip_shape[0]//1000, chip_shape[1]//1000),
            array_offset=(0, 0),
            array_pitch=(1000, 1000),
            pattern_name=name,
            layer=Layers.label,
        )
    )

    return fin


def test_bragg():
    # 1550 and 1300
    name_ = name + "_bragg"
    c = gf.Component(name_)

    c.add_ref(get_chip_outline(chip_shape=(2e3, 2e3), name=name_))

    invdes_dir = "ln600/etch300/cladSiO2/"
    invdes_file = ["gc_1550nm_invdes_f300.json", "gc_1300nm_invdes_f300.json"]
    period_base = [0.407, 0.407 * 1.55 / 1.3]

    # c.add_ref(
    #     bragg()
    # )
    k = 0
    sides = [[-1, -1], [-1, 1], [1, -1], [1, 1]]

    perturbations = (1 + np.arange(5)) * 0.1

    for j, s in enumerate(sides):
        invdes = partial(load_component, invdes_dir, invdes_file[j//2])
        periods = period_base[j//2] + np.arange(-2,3) * 0.01
        duty_cycle = 0.25 * (1 + (j % 2))

        for i in range(25):
            k += 1
            X = 250 + i * 30

            perturbation = perturbations[i % 5]
            period = periods[i // 5]

            kwargs = dict(
                length=50,
                duty_cycle=duty_cycle,
                perturbation=perturbation,
                period=period,
                width=0.8,
            )
            kwargs_wl = dict(
                wavelength=1.55 if j//2==0 else 1.3,
                dev=k,
            )
            kwargs_wl.update(kwargs)

            label_ = name_ + "".join(f"\n{key}={value:.3f}" for key, value in kwargs_wl.items())

            c.add_ref(
                test_grating(
                    device_spec=partial(
                        bragg,
                        **kwargs,
                    ),
                    grating_spec=invdes,
                    shape=(X, X),
                    bend_kwargs={"radius": 50, "taper_length": 10},
                    label=label_,
                )
            ).move((s[0]*500, s[1]*500))

    # for wl in [1.55, 1.3]:
    #     c.add_ref(
    #         test_grating(
    #             wavelength=wl,
    #             layer=Layers.wg,
    #         )
    #     )

    return c

# @gf.cell
def test_dc_grating():
    # 1550 (chunho), 1550, 1300, 1000
    # 300: 1000, 780
    pass
    name_ = name + "_dc_grating"
    c = gf.Component(name_)

    pdk = {
        "600/300/1500nm(old)" : [
            "ln600/etch300/cladSiO2",
            "gc_1550nm_invdes_f300.json",
            directional_coupler_straight,
        ],
        "600/300/1500nm" : [
            "ln600/etch300/cladSiO2",
            "gc_1550nm_invdes_f300.json",
            "dc_1550nm_magic_f419_TE_tolerant.json",
        ],
        "600/300/1300nm" : [
            "ln600/etch300/cladSiO2",
            "gc_1300nm_invdes_f300.json",
            "dc_1550nm_magic_f419_TE_tolerant.json",
        ],
        "600/300/1000nm" : [
            "ln600/etch300/cladSiO2",
            "gc_1000nm_invdes_f250.json",
            "dc_1550nm_magic_f419_TE_tolerant.json",
        ],
        "300/150/780nm" : [
            "ln300/etch150/cladSiO2",
            "gc_780nm_invdes_f200.json",
            "dc_780nm_magic_f292_TE.json",
        ],
        "300/150/780nm" : [
            "ln300/etch150/cladSiO2",
            "gc_780nm_invdes_f200.json",
            "dc_780nm_magic_f200_TE.json",
        ],
    }

    Y = np.arange(7) * 1000.
    Y -= np.mean(Y)

    c.add_ref(get_chip_outline(chip_shape=(2e3, 7e3), name=name_))

    for j, (name__, (invdes_dir, invdes_file, directional_coupler_file)) in enumerate(pdk.items()):
        grating = partial(load_component, invdes_dir, invdes_file)
        if callable(directional_coupler_file):
            coupler = directional_coupler_file
        else:
            # coupler = partial(load_component, invdes_dir, directional_coupler_file)
            # coupler = None
            coupler = directional_coupler_straight

        # XX = np.arange(2) * 400.
        # XX -= np.mean(XX)
        XX = [-800., -200., 200., 800.]
        YY = np.arange(5) * 200.
        YY -= np.mean(YY)

        for i, xx in enumerate(XX):
            for k, yy in enumerate(YY):
                c.add_ref(
                    test_grating(
                        device_spec=partial(
                            partial(
                                mzi,
                                coupler_spec=coupler,
                            ),
                            type="vertical",
                            bend_kwargs=dict(radius=50, taper_length=10, method="ata"),
                        ),
                        grating_spec=grating,
                        ports=("o2", "o3"),
                        bend_kwargs={"radius": 50, "taper_length": 10},
                    )
                ).move((xx, yy+Y[j]))

    return c

# @gf.cell
def test_xing():
    # 1550 and 1300
    name_ = name + "_xing"
    c = gf.Component(name_)

    c.add_ref(get_chip_outline(chip_shape=(2e3, 2e3), name=name_))

    # c.add_ref(
    #     test_grating(
    #         device_spec=partial(
    #             racetrack,
    #             length=2000,
    #             # width=1.0,
    #             # radius=150,
    #         ),
    #     )
    # )

    for i, wl in enumerate([1.55, 1.3]):
        for j, s in enumerate(range(2)):
            c.add_ref(
                sweep(
                    partial(
                        test_grating,
                        device_spec=partial(
                            racetrack,
                            length=2000,
                            test_device_spec=partial(
                                crossing,
                            ),
                            arm_width=None,
                            # width=1.0,
                            # radius=150,
                        ),
                    ),
                    pitch=(1000, 1e3/3),
                    sweep=(None, {"test_device_num": np.flip(np.arange(3)*3)}),
                    label=name_ + f"\nwavelength={wl}\ns={s}",
                )
            ).move((500*(2*i-1), 500*(2*j-1)))

    return c


# @gf.cell
# def test_racetrack_loss():
#     # Future
#     pass

fin = gf.Component(name)

fin.add_ref(test_xing()).move((0, 7000/2+1000))
fin.add_ref(test_dc_grating()).move((0, 0))
fin.add_ref(test_bragg()).move((0, -7000/2-1000))

fin.write_gds("gds/{}.gds".format(name))