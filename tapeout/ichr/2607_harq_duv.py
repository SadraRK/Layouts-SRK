import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import csv
from functools import partial
from pathlib import Path
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.paths import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.core.asml import save_asml_mask, ASML_SHAPE_PATTERN, asml_metadata
from layout.core.markers import calipermarker_array
from layout.core.text import text

from layout.components.resonators import ring_point
from layout.components.gratings import grating
from layout.components.interferometers import mzi
from layout.components.testing import grating_sweep, sweep

from layout.components.superconducting.transducers import transducer
from layout.components.superconducting.resonators import stub, resonator, resonator_coupled, resonator_pair
from layout.components.superconducting.phononics import phononic_test, phononic_shield, phononic_cap

gf.gpdk.PDK.activate()


def import_gds(path, prefix=None):
    """Import a GDS, prefixing the ``Unnamed_N`` cell names it arrives with.

    gdsfactory names its own anonymous cells ``Unnamed_<cell index>``, and a GDS
    written by an earlier run brings thousands of those along — 2603_phc_sin_250
    alone carries 2207 — so eventually a cell generated here lands on one of them
    and klayout refuses to write the layout.
    """
    c = gf.import_gds(path)

    prefix = prefix or Path(path).stem.replace(".", "_")
    layout = c.kcl.layout
    for i in c.called_cells():
        cell = layout.cell(i)
        if cell.name.startswith("Unnamed_"):
            cell.name = f"{prefix}_{cell.name}"

    return c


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

def device_resonator(device, pnc_pitch=1.0):
    """`resonator` spec carrying one device row's geometry.
    """
    signal_width = device["signal_width_nm"] / 1000
    # device["coupler_slab_width_um"] = 15 # Force always 15.
    device["slab_width_um"] = 15 # Force always 15.
    slab = partial(phononic_shield, slab_width=device["slab_width_um"], pitch=pnc_pitch)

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
                        grating_sweep,
                        device_spec=partial(
                            mzi,
                            distance=130,
                            unbalance_length=200,
                            unbalance_width=1.0,
                            bend_kwargs=dict(radius=40, taper_length=10.0, method="ata"),
                        ),
                        ports=("o3", "o1"),
                        bend_kwargs=dict(radius=40, taper_length=10.),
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

            bias_period = np.arange(N) * .05
            bias_period -= np.mean(bias_period)

            bias_gap = np.arange(M) * .05
            bias_gap -= np.mean(bias_gap)

            c.add_ref(
                sweep(
                    partial(
                        grating_sweep,
                        device_spec=None,
                        ports=("o2", "o1"),
                        bend_kwargs=dict(radius=60),
                    ),
                    pitch=(200, 200),
                    sweep=({"bias_period": bias_period}, {"bias_gap": bias_gap}),
                    label=f"Grating\nversion={version}nm",
                )
            )

            return c

        grating_sweeps = (
            (400, (-2400, 0)),
            (500, (0, 0)),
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

            c.add_ref(
                sweep(
                    partial(
                        grating_sweep,
                        device_spec=partial(
                            ring_point,
                            width=1.0,
                            metal=metal,
                            metal_width=1.0,
                            metal_angle=180,
                            radius=100,
                            bus_length=50,
                        ),
                        ports=("o2", "o1"),
                        bend_kwargs=dict(radius=50),
                    ),
                    pitch=(250, 250),
                    sweep={"gap": list(np.arange(.4, 1.2, 0.05))},
                    label=f"Ring\nmetal={metal}um",
                )
            )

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

from layout.components.superconducting.phononics import phononic_test, phononic_shield, phononic_tether

gf.cell()
def pnc_tests():
    c = gf.Component()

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

    dy = 100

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

fin = gf.Component("BASE")

# Main HARQ patterns
if True:
    # Two columns
    PAIR_COLUMNS = 2
    PAIR_PITCH = (12000, 3500)
    PAIR_BASE = (-PAIR_PITCH[0]/2, -PAIR_PITCH[1]*3-250)

    devices = device_pairs(load_devices())#[-2:]
    pnc_pitch = [1, 5, 25]

    # SC patterns
    for i, (narrow, wide) in enumerate(devices):
        name = narrow["device"]

        dev = resonator_pair_chip(
            resonator_coupled_spec1=partial(resonator_coupled, resonator_spec=device_resonator(narrow)),
            resonator_coupled_spec2=partial(resonator_coupled, resonator_spec=device_resonator(wide)),
        )

        print(name)

        if name in ["S500_Qe10000", "S500_Qe500"]:
            # print()
            dev.write_gds(os.path.join(GDS, f"2607_harq_duv_{name}.gds"))    # Monitor patterns with all patterns together.

        row, column = divmod(i+3, PAIR_COLUMNS)
        fin.add_ref(
            asml_metadata(dev, name, layer=Layers.metal1)
        ).move((PAIR_BASE[0] + column*PAIR_PITCH[0], PAIR_BASE[1] + row*PAIR_PITCH[1]))


    # Waveguide patterns
    res_longest1 = device_resonator(narrow)
    res_longest2 = device_resonator(wide)

    dev = resonator_pair_chip(
        resonator_coupled_spec1=partial(resonator_coupled, resonator_spec=res_longest1),
        resonator_coupled_spec2=partial(resonator_coupled, resonator_spec=res_longest2),
    )

    row, column = divmod(12, PAIR_COLUMNS)
    fin.add_ref(
        asml_metadata(dev, "WG", layer=Layers.wg)
    ).move((PAIR_BASE[0] + column*PAIR_PITCH[0], PAIR_BASE[1] + row*PAIR_PITCH[1]))


    # PnC patterns
    for i, p in enumerate(pnc_pitch):
        res_longest1 = device_resonator(narrow, pnc_pitch=p)
        res_longest2 = device_resonator(wide, pnc_pitch=p)

        dev = resonator_pair_chip(
            resonator_coupled_spec1=partial(resonator_coupled, resonator_spec=res_longest1),
            resonator_coupled_spec2=partial(resonator_coupled, resonator_spec=res_longest2),
        )

        row, column = divmod(i, PAIR_COLUMNS)
        fin.add_ref(
            asml_metadata(dev, f"PnC_P{p}", layer=Layers.wg_doubleetch)
        ).move((PAIR_BASE[0] + column*PAIR_PITCH[0], PAIR_BASE[1] + row*PAIR_PITCH[1]))


# Photonic tests
fin.add_ref(
    asml_metadata(pnc_tests(), "PnC_Test", layer=Layers.wg_doubleetch)
).move((0, -13000))


# PhC
if True:
    phc = import_gds(os.path.join(GDS, "2603_phc_sin_250.v3.gds")).rotate(90)
    phc = asml_metadata(phc, "PhC", layer=(1,0))

    y = 13000. - 1750. - 250.
    fin.add_ref(phc).move((3500., y))
    fin.add_ref(phc).move((6500., y))

# Loss
if True:
    loss = import_gds(os.path.join(GDS, "2607_loss.gds"))
    loss = asml_metadata(loss, "Loss_neg", layer={Layers.wg, Layers.label})

    fin.add_ref(loss).move((500., 9500))

    loss = import_gds(os.path.join(GDS, "2607_loss_pos.gds"))
    loss = asml_metadata(loss, "Loss_pos", layer=Layers.wg)

    # fin.add_ref(loss).move((0., 7500))
    fin.add_ref(loss).move((9500., 9500))

# fin.add_ref(
#     transducer()
# ).move((0, 20000.))

if True:
    save_asml_mask(fin, os.path.join(GDS, "2607_harq_duv.gds"), name="2607_harq")
    # save_asml_mask(fin, os.path.join(GDS, "2607_harq_duv_compiled.gds"), name="2607_harq", compile=True)