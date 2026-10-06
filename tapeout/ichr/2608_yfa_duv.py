from importlib.metadata import files

import numpy as np
from functools import partial
import tqdm

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.diagnostics import lines_n_gaps
from layout.core.logos import get_cal, get_mj

from layout.devices.bragg import bragg
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point
from layout.core.sweep import sweep
from layout.coupling.testing import connect_grating_couplers
from layout.devices.couplers import crossing, directional_coupler, directional_coupler_straight
from layout.devices.interferometers import mzi
from layout.pdk import load_component

import gdsfactory as gf

name = __file__.split(os.sep)[-1].split(".")[0]

gf.gpdk.PDK.activate()

# Allow duplicate names since we have a lot of repeated structures for testing
gf.config.allow_duplicate_cell_names = True

# Whether in a 2 x 11 mm 1-column or 8 x 3 mm 4-column layout.
VERTICAL_ORIENTATION = True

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

    c.add_ref(get_chip_outline(chip_shape=(2e3, 3e3), name=name_))

    files = {
        1.0 : "gc_1000nm_invdes_f250_bw100.json",
        1.3 : "gc_1300nm_invdes_f250_bw100.json",
        1.55 : "gc_1550nm_invdes_f300_bw100.json",
    }
    invdes_dir = "ln600/etch300/cladSiO2/"
    wl = np.array(list(files.keys()))
    invdes_file = list(files.values())
    period_base = 0.407 * 1.55 / wl
    # c.add_ref(
    #     bragg()
    # )
    l = 0
    # sides = [[-1, -1], [-1, 1], [1, -1], [1, 1]]

    perturbations = (1 + np.arange(5)) * 0.1

    duty_cycles = [0.25, 0.5]

    for j in range(3):
        for k in range(2):
            invdes = partial(load_component, invdes_dir, invdes_file[j//2])
            periods = period_base[j] + np.arange(-2,3) * 0.01
            duty_cycle = duty_cycles[k]

            for i in range(25):
                l += 1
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
                    wavelength=wl[j],
                    dev=l,
                )
                kwargs_wl.update(kwargs)

                label_ = name_ + "".join(f"\n{key}={value:.3f}" for key, value in kwargs_wl.items())

                c.add_ref(
                    connect_grating_couplers(
                        device_spec=partial(
                            bragg,
                            **kwargs,
                        ),
                        grating_spec=invdes,
                        shape=(X, X),
                        bend_kwargs={"radius": 50, "taper_length": 10},
                        label=label_,
                    )
                ).move(((k-.5)*1000, (j-1)*1000))

    # for wl in [1.55, 1.3]:
    #     c.add_ref(
    #         connect_grating_couplers(
    #             wavelength=wl,
    #             layer=Layers.wg,
    #         )
    #     )

    return c

# @gf.cell
def test_dc_grating(vertical=True):
    # 1550 (chunho), 1550, 1300, 1000
    # 300: 1000, 780
    pass
    name_ = name + "_dc_grating" + ("" if vertical else "_grid")
    c = gf.Component(name_)

    pdk = {
        "600/300/1500nm(old)" : [
            "ln600/etch300/cladSiO2",
            "gc_1550nm_invdes_f300_bw100.json",
            directional_coupler_straight,
        ],
        "600/300/1500nm" : [
            "ln600/etch300/cladSiO2",
            "gc_1550nm_invdes_f300_bw100.json",
            "dc_1550nm_magic_f547_TE.json",
        ],
        "600/300/1300nm" : [
            "ln600/etch300/cladSiO2",
            "gc_1300nm_invdes_f250_bw100.json",
            "dc_1300nm_magic_f380_TE.json",
        ],
        "600/300/1000nm" : [
            "ln600/etch300/cladSiO2",
            "gc_1000nm_invdes_f250_bw100.json",
            "dc_1064nm_magic_f385_TE.json",
        ],
        "600/300/780nm" : [
            "ln600/etch300/cladSiO2",
            "gc_780nm_invdes_f200_bw100.json",
            "dc_780nm_magic_f367_TE.json",
        ],
        # "300/150/1000nm" : [
        #     "ln300/etch150/cladSiO2",
        #     "gc_1000nm_invdes_f200.json",
        #     "dc_1000nm_f292_TE.json",
        # ],
        "300/150/780nm" : [
            "ln300/etch150/cladSiO2",
            "gc_780nm_invdes_f200_bw100.json",
            "dc_780nm_magic_f292_TE.json",
        ],
    }

    if vertical:
        Y = np.arange(6) * 1000.
        Y -= np.mean(Y)
        X = 0 * Y
        c.add_ref(get_chip_outline(chip_shape=(2e3, 6e3), name=name_))
    else:
        Y = [-1000, 0, 1000, -1000, 0, 1000]
        X = [-1000, -1000, -1000, 1000, 1000, 1000]

        c.add_ref(get_chip_outline(chip_shape=(4e3, 3e3), name=name_))

    l = 0

    for j, (name__, (invdes_dir, invdes_file, directional_coupler_file)) in enumerate(pdk.items()):
        invdes = partial(load_component, invdes_dir, invdes_file)
        if callable(directional_coupler_file):
            coupler = directional_coupler_file
            unbalance_length = 120
        else:
            coupler = partial(load_component, invdes_dir, directional_coupler_file)
            unbalance_length = 300
            # coupler = None
            # coupler = directional_coupler_straight

        # XX = np.arange(2) * 400.
        # XX -= np.mean(XX)
        XX = [-800., -200., 200., 800.]
        YY = np.arange(5) * 200.
        YY -= np.mean(YY)

        dd = np.arange(-1, 3) * .1

        da = np.arange(5) * .05
        da -= np.mean(da)

        for i, xx in enumerate(XX):
            for k, yy in enumerate(YY):
                bias_width = da[k]
                bias_spacing = dd[i]
                c.add_ref(
                    connect_grating_couplers(
                        device_spec=partial(
                            partial(
                                mzi,
                                coupler_spec=partial(
                                    coupler,
                                    bias_width=bias_width,
                                    bias_spacing=bias_spacing,
                                ),
                                unbalance_length=unbalance_length,
                                unbalance_width=0.8,
                            ),
                            arrangement="vertical",
                            distance=150,
                            bend_kwargs=dict(radius=40, taper_length=10, method="ata"),
                        ),
                        grating_spec=invdes,
                        ports=("o2", "o3"),
                        bend_kwargs={"radius": 40, "taper_length": 10},
                        label=(
                            name_ +
                            f"\nwavelength={name__}"
                            f"\nunbalance={unbalance_length}"
                            f"\ndev={l}"
                            f"\nbias_width={bias_width}"
                            f"\nbias_spacing={bias_spacing}"
                        )
                    )
                ).move((xx+X[j], yy+Y[j]))
                l += 1

        # Gratings
        for s in [-1, 1]:
            c.add_ref(
                sweep(
                    partial(
                        connect_grating_couplers,
                        device_spec=None,
                        grating_spec=invdes,
                        # ports=("o2", "o1"),
                        bend_kwargs=dict(radius=40),
                    ),
                    pitch=(1e3, 1e3/6),
                    sweep=({"bias_tooth": [0, 0.02]}, {"bias_gap": (2*s + np.array([-1, 0]))*0.01}),
                    label=name_+(f"_grating\n" + f"wavelength={name__}" + "\n" + f"s={s}"),
                )
            ).move((X[j], Y[j] + s*300))

    return c

# @gf.cell
def test_xing():
    # 1550 and 1300
    name_ = name + "_xing"
    c = gf.Component(name_)

    c.add_ref(get_chip_outline(chip_shape=(2e3, 2e3), name=name_))

    # c.add_ref(
    #     connect_grating_couplers(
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
            width = 2 + 0.5 * s
            c.add_ref(
                sweep(
                    partial(
                        connect_grating_couplers,
                        grating_spec=partial(
                            load_component,
                            "ln600/etch300/cladSiO2/",
                            f"gc_{int(wl*1e3)}nm_invdes_f300.json"
                        ),
                        device_spec=partial(
                            racetrack,
                            length=2000,
                            device_spec=partial(
                                crossing,
                                width=width,
                            ),
                            arm_width=None,
                        ),
                        bend_kwargs=dict(radius=50, taper_length=10, method="ata"),
                    ),
                    pitch=(1000, 1e3/3),
                    sweep=(None, {"num_devices": np.flip(np.arange(3)*3)}),
                    label=name_ + f"\nwavelength={wl}\nxwidth={width}",
                )
            ).move((500*(2*i-1), 500*(2*j-1)))

    return c


# @gf.cell
# def test_racetrack_loss():
#     # Future
#     pass

fin = gf.Component(name)

if VERTICAL_ORIENTATION:
    fin.add_ref(test_xing()).move((0, 7000/2+1000))
    fin.add_ref(test_dc_grating()).move((0, 500))
    fin.add_ref(test_bragg()).move((0, -7000/2-1000+500))
else:
    fin.add_ref(test_xing()).move((-3e3,500))
    fin.add_ref(test_dc_grating(VERTICAL_ORIENTATION)).move((0, 0))
    fin.add_ref(test_bragg()).move((3e3,0))


fin.write_gds(os.path.join(GDS, "{}.gds".format(name + ("" if VERTICAL_ORIENTATION else "_horz"))))