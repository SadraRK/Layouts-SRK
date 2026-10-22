import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import csv
from functools import partial
from pathlib import Path
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.text import text
from layout.core.logos import get_alp, get_mj

from layout.resonators.rings import ring_point
from layout.coupling.grating import grating
from layout.devices.interferometers import mzi
from layout.coupling.testing import connect_grating_couplers
from layout.core.sweep import sweep
from layout.pdk import load_component

from layout.superconducting.transducers import transducer
from layout.superconducting.resonators import stub, resonator, resonator_coupled, resonator_pair
from layout.acoustics.phononics import phononic_test, phononic_shield, phononic_cap, phononic_tether

gf.gpdk.PDK.activate()

# Devices from the microwave solver

DEVICES_CSV = Path(__file__).with_name("resonator_devices_combined.csv")
STUB_LENGTH = 520


def load_devices(path=DEVICES_CSV):
    """Solver device table as a list of dicts, one per device; floats but for ``device``.
    """
    with open(path, newline="") as f:
        devices = [{k: v if k == "device" else float(v) for k, v in row.items()}
                   for row in csv.DictReader(f)]

    return devices

def get_device(name, devices=None):
    """Return the device dict for ``name`` from the list of ``devices``."""
    if devices is None:
        devices = load_devices()
    for d in devices:
        if d["device"] == name:
            return d
    raise ValueError(f"Device {name} not found in {len(devices)} devices.")

def device_resonator(device, phononic_shield_spec, str_tether=None):
    """`resonator` spec carrying one device row's geometry.
    """
    signal_width = device["signal_width_nm"] / 1000
    # device["coupler_slab_width_um"] = 15 # Force always 15.
    device["slab_width_um"] = 15 # Force always 15.
    slab = partial(phononic_shield_spec, slab_width=device["slab_width_um"])

    return partial(
        resonator,
        label=device["device"].split("_")[1],
        wire_width=signal_width,
        length=device["resonator_length_um"],
        stub_spec=partial(
            stub,
            ground_width=device["ground_width_um"],
            ground_gap=signal_width + 2 * device["gap_um"],
            stub_width=device["coupler_stub_width_um"],
            stub_length=STUB_LENGTH,
            coupler_gap=device["coupler_gap_um"],
            coupler_length=device["coupler_length_um"],
        ),
        phononic_shield_spec=slab,
        phononic_shield_bend_spec=slab,
        phononic_shield_coupler_spec=slab,
        phononic_cap_spec=partial(phononic_cap, slab_width=device["slab_width_um"]),
        str_tether=str_tether,
    )

def device_pairs(devices, ground_widths=(1., 15.)):
    """The two ground-width variants of each (signal width, Qe) design, narrow first."""
    variants = {}
    for device in devices:
        key = (device["signal_width_nm"], device["Qe_target"])
        variants.setdefault(key, {})[device["ground_width_um"]] = device

    return [tuple(v[g] for g in ground_widths)
            for v in variants.values() if all(g in v for g in ground_widths)]

@gf.cell
def resonator_pair_chip(
    resonator_coupled_spec1,
    resonator_coupled_spec2,
):
    """Two resonators side by side, for a single device pair."""
    c = gf.Component()

    # Main device
    c.add_ref(
        resonator_pair(
            resonator_coupled_spec1=resonator_coupled_spec1,
            resonator_coupled_spec2=resonator_coupled_spec2,
        )
    )

    # Chip outline
    c.add_ref(gf.components.rectangle(size=(10000, 3500), centered=True, layer=Layers.outline))

    # Very important Alp (decided against for etch layer...)
    # c.add_ref(get_alp(width=100, layer=Layers.wg_doubleetch))

    # Fiducials
    c.add_ref(qrcode_array(
        array_shape=(3,2),
        array_pitch=(2000, 2000),
        array_offset=(0, 0),
        pattern_name="2607_harq_duv",
        scale=5,
    ))
    c.add_ref(qrcode_array(
        array_shape=(2,1),
        array_pitch=(2000, 2000),
        array_offset=(0, 0),
        pattern_name="2607_harq_duv",
        scale=5,
    ))

    layers = [Layers.metal1, Layers.wg, Layers.wg_doubleetch]

    for i in range(len(layers)-1):
        c.add_ref(
            calipermarker_array(
                chip_shape=(5000+500-500*i, 2000),
                arm_length=50,
                layer1=layers[i],
                layer2=layers[i+1],
            )
        )

    grating_400_300 = partial(
        load_component,
        "ln400/etch300/cladAir",
        "gc_1300nm_invdes_f250.json",
    )
    grating_600_500 = partial(
        load_component,
        "ln600/etch500/cladAir",
        "gc_1300nm_invdes_f250.json",
    )

    coupler_400_300 = partial(
        load_component,
        "ln400/etch300/cladAir",
        "dc_1300nm_magic_f476_TE.json",
    )
    coupler_600_500 = partial(
        load_component,
        "ln600/etch500/cladAir",
        "dc_1300nm_magic_f384_TE.json",
    )

    gratings = {
        400: grating_400_300,
        300: grating,
        600: grating_600_500,
    }


    # MZI sweeps
    if True:
        @gf.cell
        def get_mzi_sweep(version):
            c = gf.Component()

            N = 5
            M = 3

            bias_spacing = np.arange(N) * .05
            bias_spacing -= np.mean(bias_spacing)

            bias_width = np.arange(M) * .05
            bias_width -= np.mean(bias_width)

            c.add_ref(
                sweep(
                    partial(
                        connect_grating_couplers,
                        device_spec=partial(
                            mzi,
                            coupler_spec=partial(
                                (coupler_400_300 if version == 400 else coupler_600_500),
                                # bias_width=bias_width,
                                # bias_spacing=bias_spacing,
                            ),
                            arrangement="vertical",
                            distance=140,
                            unbalance_length=200,
                            unbalance_width=1.0,
                            bend_kwargs=dict(radius=40, taper_length=10, method="ata"),
                        ),
                        grating_spec=(grating_400_300 if version == 400 else grating_600_500),
                        ports=("o2", "o3"),
                        bend_kwargs=dict(radius=40, taper_length=10),
                    ),
                    pitch=(450, 200),
                    sweep=({"bias_width": bias_width}, {"bias_spacing": bias_spacing}),
                    label=f"MZI\nversion={version}nm",
                )
            )

            return c

        # mzi_sweeps = (
        #     (400, (0,-1000)),
        #     (600, (0,1000)),
        # )

        mzi_sweeps = (
            (400, (-1200,-600)),
            (400, ( 1200,-600)),
            (600, (-1200,600)),
            (600, ( 1200,600)),
        )

        for version, position in mzi_sweeps:
            c.add_ref(
                get_mzi_sweep(version)
            ).move(position)


    # Grating sweeps
    if True:
        @gf.cell
        def get_grating_sweep(version):
            c = gf.Component()

            N = 5
            M = 9

            bias_tooth = np.arange(N) * .02
            bias_tooth -= np.mean(bias_tooth)

            bias_gap = np.arange(M) * .02
            bias_gap -= np.mean(bias_gap)

            c.add_ref(
                sweep(
                    partial(
                        connect_grating_couplers,
                        device_spec=None,
                        grating_spec=gratings[version],
                        ports=("o2", "o1"),
                        bend_kwargs=dict(radius=50),
                    ),
                    pitch=(200, 200),
                    sweep=({"bias_tooth": bias_tooth}, {"bias_gap": bias_gap}),
                    label=f"Grating\nversion={version}nm",
                )
            )

            return c

        grating_sweeps = (
            (400, (-2400, 0)),
            (300, (0, 0)),
            (600, (2400, 0)),
        )

        for version, position in grating_sweeps:
            c.add_ref(
                get_grating_sweep(version)
            ).move(position)

    # Resonator sweeps
    if True:
        @gf.cell
        def get_metal_sweep(metal):
            c = gf.Component()

            for i, grating, grating_spec in zip([-1, 1], ["400", "600"], [grating_400_300, grating_600_500]):
                c.add_ref(
                    sweep(
                        partial(
                            connect_grating_couplers,
                            device_spec=partial(
                                ring_point,
                                bus_width=0.5,
                                width=1.0,
                                metal=metal,
                                metal_width=1.0,
                                metal_angle=180,
                                radius=100,
                                # bus_width=1.0,
                                bus_length=20,
                            ),
                            grating_spec=grating_spec,
                            ports=("o2", "o1"),
                            bend_kwargs=dict(radius=50, taper_length=10),
                        ),
                        pitch=(250, 250),
                        sweep={"gap": list(np.arange(.5, 1.3, 0.1))},
                        label=f"Ring\nthick={grating}\nmetal={metal}",
                    )
                ).move((1000*i, 0))

            return c

        metal_sweeps = (
            (-5, (-2000, 1570)),
            (-4, (2000, 1570)),
            (-3, (2000, -1570)),
        )

        for metal, position in metal_sweeps:
            c.add_ref(
                get_metal_sweep(metal)
            ).move(position)

    return c

from layout.acoustics.phononics import phononic_test, phononic_shield, phononic_tether

gf.cell()
def pnc_tests():
    c = gf.Component()

    # c.extract()

    c.add_ref(
        gf.components.rectangle(
            size=(14000, 1000),
            centered=True,
            layer=Layers.outline
        )
    )

    length = 3000

    pitch = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    min_feature = [0.15, 0.20, 0.25, 0.30]

    dy = 90

    # k = 0

    for i, p in enumerate(pitch):
        for j, mf in enumerate(min_feature):
            k = 10*i + j

            name = f"PnC\ndev={k:02}\nP={p}um\nMF={int(mf*1000)}nm"

            c.add_ref(
                phononic_test(
                    length=length,
                    phononic_shield_spec=partial(
                        phononic_shield,
                        tether_spec=partial(
                            phononic_tether, width=mf, gaps=mf
                        ),
                        pitch=p,
                    ),
                )
            ).move(((j-1.5)*3500, i*dy - 400))

            c.add_label(
                text=name,
                layer=(Layers.label[0], 1),
                position=((j-1.5)*3500, i*dy - 400),
            )

            c.add_ref(
                text(
                    text=name,
                    layer=Layers.wg_doubleetch,
                    position=((j-1.5)*3500-3100+1400, i*dy - 400),
                )
            )
            # k+=1

    return c

# Main HARQ patterns
if True:
    devices = device_pairs(load_devices())
    (narrow, wide) = devices[-1]

    pnc_pitch = [1, 5, 25]  # Same as before.
    tethers = {             # S - short, L - long (placeholder).
        "S" : (0.626, 0.6, 0.56, 0.54, 0.516, 0.504),
        "L" : (0.626, 0.6, 0.56, 0.54, 0.516, 0.504, 0.626, 0.6, 0.56, 0.54, 0.516, 0.504),
    }
    aspects = [1, 1.5, 2]   # Encoded as 2, 3, 4 in the labels to be one character.

    # PnC patterns
    for p in pnc_pitch:
        for tn, t in tethers.items():
            for a in aspects:
                if p == 1:
                    if a > 1:
                        continue

                p_name = f"{p}um{int(a*2)}{tn}"

                kwargs = dict(
                    phononic_shield_spec=partial(
                        phononic_shield,
                        tether_spec=partial(
                            phononic_tether,
                            segments=t,
                            aspect=a,
                        ),
                        pitch=p,
                        minimal=0 if p == 1 else 0.25
                    ),
                    str_tether="p=" + p_name
                )

                dev = resonator_pair_chip(
                    resonator_coupled_spec1=partial(
                        resonator_coupled, resonator_spec=device_resonator(
                            narrow, **kwargs
                        )
                    ),
                    resonator_coupled_spec2=partial(
                        resonator_coupled, resonator_spec=device_resonator(
                            wide, **kwargs
                        )
                    ),
                )

                dev.write_gds(os.path.join(GDS, f"2610_harq_duv_PnC_P{p_name}.gds"))


    # pnc_tests().write_gds(os.path.join(GDS, f"2610_harq_duv_PnC_tests.gds"))