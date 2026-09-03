import numpy as np
from functools import partial

import sys, os

import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..',  '..', 'cavitypipeline')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'cavitypipeline')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'cavitypipeline')))

from layout.core.qrcodes import add_coordinate_qrcode, qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.routing import route0, extend, route, bend_towards
from layout.core.text import text

from layout.resonators.rings import ring_point
from layout.coupling.grating import grating, grating_loopback
from layout.pdk import load_component
from layout.resonators.phc import (
    _index2hex,
    _get_class_name,
    get_modified_cavity,
    cavity_bank,
    edge_cavity,
    fanout,
    grating_test,
    thru_waveguide
)

# from cavitypipeline.cavity import Cavity, Cavity_Tidy
# from cavitypipeline.cavities import Cavity, Cavity_Tidy
# from cavitypipeline.mirrors import construct_mirrors, get_mirror_name, render_mirror

from cavitypipeline.TAPEOUT_0326.cavities import Cavity, Cavity_Tidy
from cavitypipeline.TAPEOUT_0326.mirrors import construct_mirrors, get_mirror_name, render_mirror

import gdsfactory as gf
gf.gpdk.PDK.activate()

import tidy3d as td

invdes_dir = "sin150/cladAir/"
invdes_file = "gc_780nm_invdes_f120.json"
invdes = partial(load_component, invdes_dir, invdes_file)


# Setup
name = __file__.split("/")[-1].split(".")[0]
print(name)

fname = os.path.join(os.path.dirname(__file__), '..', '..', 'gds', f"{name}.gds")

fin = gf.Component("TOP")
# Cavities

# Change period (normalized fraction)
period_perturb_norm = .01

# Change dilation (microns)
dilation_perturb_um = .01


# Fanout
fiber_pitch = 127


# Chip-level stuff
shape = (4700, 2700)

# Make a square on layer 100 to mark the chip bounds
fin.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(100,1)))
fin.add_ref(gf.components.rectangle(size=tuple([s+300 for s in shape]), centered=True, layer=(0,0)))

# for x in np.array([-1, 1]) * 1750:
#     for y in np.array([-1, 1]) * 800:
#         add_coordinate_qrcode(fin, (x, y), pattern_name=name, scale=5, layer=(1,0))

fin.add_ref(qrcode_array(array_shape=(2, 2), array_pitch=(3400, 1400), pattern_name=name, scale=5, layer=(1,0)))
fin.add_ref(calipermarker_array((3600, 1800), arm_length=100, layer1=(1,0), layer2=None))

# Main fanout
main_fanout = ["3", "4", "A", "B"]
if True:
    for i, r in enumerate([0, 180]):
        s = 50
        bank = partial(
            cavity_bank,
            cavity_spec=partial(get_modified_cavity, class_name=main_fanout[i], location=f"f"),
            edge_mapping_spec=partial(edge_cavity, flip_cavity=True)
        )
        fin.add_ref(fanout(
            bank=bank,
            bank_shift=(1600, s+100), coupler_shift=(-2050, fiber_pitch*4)
        )).rotate(r).move((0, 0))

        bank = partial(
            cavity_bank,
            cavity_spec=partial(get_modified_cavity, class_name=main_fanout[i+2], location=f"f"),
            edge_mapping_spec=partial(edge_cavity, flip_cavity=True)
        )
        fin.add_ref(fanout(
            bank=bank,
            bank_shift=(1600, s-100), coupler_shift=(-2050, -fiber_pitch*4)
        )).rotate(r).move((0, 0))


# Edge coupled cavities
XX = np.arange(-2200, 2250+1, 100)
edge_coupled_class = ["A", "3", "B"]

if True:
    # for i, s in enumerate([1, -1]):
        for j, x in enumerate(XX):
            y = 1250+70-20
            N = len(XX)//3

            # 3 x 5
            k = (j % N) % 3
            l = (j % N) // 3

            kwargs = {
                "class_name":edge_coupled_class[j// N],
                "coupling_perturb": k,
                "dilation_perturb": l-2,
                # "period_perturb": 0,
            }
            print(kwargs["class_name"])
            bank = cavity_bank(
                cavity_spec=partial(get_modified_cavity, location=f"e", **kwargs),
                edge_mapping_spec=partial(edge_cavity, flip_cavity=True),
                name=_get_class_name(**kwargs)[:-1]
            )
            fin.add_ref(bank).rotate(90).move((float(x), y))

# Gratings
X = np.arange(-1500, 1500+1, 200)
ymax = 1000
Y = np.concatenate((np.arange(-ymax, -250, 15), np.arange(250-15, ymax-15, 15)))

if True:
    t = tqdm.tqdm(total=len(X)*len(Y), desc="Gratings")

    for i, x in enumerate(X):
        height = 20

        for y in [-220., 200.]:
            label = text(
                text=hex(i)[2:].upper(),
                size=height,
                layer=(1, 0),
                justify="center",
            )
            fin.add_ref(label).move((float(x), y))
        for j, y in enumerate(Y):
                N = len(Y) // 2
                ii = i // 5
                jj = j // N

                # 5 * 50
                iii = i % 5
                jjj = j % N

                # 5*10
                kk = jjj % 5 - 2
                ll = jjj // 5 - 5

                t.update(1)

                if i < 15:
                    kwargs = {
                        "class_name":edge_coupled_class[ii],
                        "coupling_perturb": iii,
                        "dilation_perturb": ll,
                        "period_perturb": kk*2,
                    }
                    cav = partial(
                        get_modified_cavity,
                        location="g",
                        **kwargs
                    )
                    fin.add_ref(
                        grating_test(
                            cavity=cav,
                            # grating=invdes,
                        )
                    ).move((float(x), float(y)))
                else:
                    N = 10
                    M = 10
                    k = (j % N) - N//2
                    l = ((j // N) % M) - M//2

                    fin.add_ref(
                        grating_test(
                            cavity=None,
                            grating=partial(
                                grating,
                                bias_period=k*0.01,
                                bias_gap=l*0.01,
                            ),
                            name="gt"+_index2hex(k)+_index2hex(l)
                        )
                    ).move((float(x), float(y)))

# Thru waveguide
x = 2350
y = 1030
wg = thru_waveguide()
for s in [1, -1]:
    fin.add_ref(wg).move((0, s*y))

print(f"grating cavities: {len(X) * len(Y)} ({len(X)} x {len(Y)})")
print(f"edge cavities: {len(XX) * 2 * 9}")
print(f"fanout cavities: 40")

gf.kcl.dbu = 0.001    # 1 nm precision required by PDK
fin.write_gds(fname)