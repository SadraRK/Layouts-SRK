import numpy as np
from functools import partial
import tqdm

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core.markers import marker_ebl, calipermarker, calipermarker_array
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, bend_towards, route0, extend
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode, add_coordinate_qrcode, qrcode_array

from layout.electrooptics.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_crosssection
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.couplers import crossing, y_junction, directional_coupler, directional_coupler_straight, crossing_tapered
from layout.electrooptics.modulators import am_pm_pm, pm_pm, am_bent
from layout.electrooptics.weaving import pm_pm_trap, q_switch, am_bent_qswitch_test
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point
from layout.coupling.grating import grating, grating_loopback
from layout.nonlinear.ppln import ppln_electrode_2layer, ppln_electrode

import gdsfactory as gf

gf.gpdk.PDK.activate()

# Allow duplicate names since we have a lot of repeated structures for testing
gf.config.allow_duplicate_cell_names = True

version = 1
name = __file__.split("/")[-1].split(".")[0] + f".v{version}"
print(name)

padding = 5000
shape = (3e4, 2e4)
outer_shape = (shape[0]+2*padding, shape[1]+2*padding)

ppln_device = 0

ec_width = 3
ec_length = 1000
ec_taper = 500

def edge_coupler(
    length=1000,
    width=3,
):
    c = gf.Component()

    c.add_ref(gf.components.rectangle(size=(length, width), centered=True, layer=Layers.wg))

    for x in [1, 2]:
        c.add_port(
            name=f"o{x}",
            center=((2*x-3)*length/2, 0),
            orientation=180 * (x-2),
            width=width,
            layer=Layers.wg
        )

    return c

def ec_test(
    length=2e4,
    shift=0,
    dy=800,
    device=racetrack,
    coupler=edge_coupler,
):
    c = gf.Component()

    ec = coupler()

    dev = c.add_ref(device()).move((shift, dy/2))

     # Add couplers and route to device ports
    for x in [0, 1]:
        ec_this = c.add_ref(ec).rotate(x*180).move((-(2*x-1)*(length/2), dy*(1-x)))
        port1 = ec_this.ports["o1"]
        port2 = dev.ports[f"o{x+1}"]
        port1 = extend(port1, distance=ec_taper, new_width=0.8, add_to_component=c)
        # print(-x)
        # port2 = dev_ports[-x]
        route0(c, port1, port2)

    return c

@gf.cell
def racetrack_ppln(
    racetrack=racetrack,
    ppln=ppln_electrode,
    name="",
):
    c = gf.Component()

    racetrack_ref = c.add_ref(racetrack())
    # ppln = ppln()

    for port in ["u", "d"]:
        c.add_ref(
            ppln(pad_offset=((-200 if port == "u" else 200), 0), name=name+f"_{port}")
        ).move((0, racetrack_ref.ports[port].center[1]))

    c.add_ports(racetrack_ref.ports)

    return c

@gf.cell
def selfref(
    length=shape[0],
    ppln_length=5e3,
    width=1.6,
    mirror=False,
    **kwargs
) -> gf.Component:
    c = gf.Component()

    # Waveguide
    if length > 0:
        ports = []
        ec = edge_coupler()
        for x in [-1, 1]:
            this_ec = c.add_ref(ec).rotate(90-x*90).move((x*length/2, 0))

            ports.append(extend(this_ec.ports["o1"], distance=ec_taper, new_width=width, add_to_component=c))

        # Connect the two ports
        route0(c, ports[0], ports[1], width=width, layer=Layers.wg)

    # PPLN
    if ppln_length > 0:
        mirrored = (-1 if mirror else 1) * (ppln_length-length+ec_length+2*ec_taper)/2
        if length <= 0:
            mirrored = 0
        c.add_ref(
            ppln_electrode(
                range_x=(-ppln_length/2, ppln_length/2),
                **kwargs
            )
        ).move((mirrored, 0))

    return c

selfref_spacing = 250.

@gf.cell
def selfref_set(**kwargs):
    c = gf.Component()

    c.add_ref(selfref(**kwargs, mirror=False)).move((0, 0))
    c.add_ref(selfref(**kwargs, mirror=True)).move((0, selfref_spacing*.5))

    kwargs2 = kwargs.copy()
    kwargs2.update({"length" : 0})
    c.add_ref(selfref(**kwargs2, mirror=False)).move((0, selfref_spacing*.25))

    kwargs.update({"ppln_length" : 0})
    c.add_ref(selfref(**kwargs, mirror=False)).move((0, selfref_spacing*.75))

    name = kwargs.get("name", "unnamed")

    th = 20
    text = gf.components.text(
        text=name,
        size=th,
        layer=Layers.label,
        # justify="center",
    )
    for x in [-1, 1]:
        c.add_ref(text).move((x * (shape[0]/2 - 500-250) - text.bbox().width()/2., 75-th/2 - 20*x))

    return c

ppln_length = shape[0]

@gf.cell
def lcoln_adapt_chip(
    center_wav=1550,
    two_step=False,
    sub_shape=(shape[0], 5000),
    **kwargs
) -> gf.Component:
    c = gf.Component()

    y_pos = np.arange(12) * 180.
    y_pos -= np.mean(y_pos)
    y_pos += 400


    c.add_ref(gf.components.rectangle(size=sub_shape, centered=True, layer=(0,0)))
    c.add_ref(marker_ebl((sub_shape[0] + 1000, sub_shape[1])))
    c.add_ref(calipermarker_array(chip_shape=(sub_shape[0]-5000, sub_shape[1]-1000), layer1=Layers.wg, layer2=Layers.metal1))
    # c.add_ref(calipermarker_array(chip_shape=(sub_shape[0]-20000, sub_shape[1]-1000), layer1=Layers.wg, layer2=(100,0)))

    global ppln_device

    for i, y in enumerate(y_pos):

        kwargs = {
            "electrode_support_y": 20,
            "pad_size": (150, 75),
            "pad_offset": (100 if (i % 2) else -100, -20),
        }

        kwstr = "\n".join([f"{k}={v}" for k, v in kwargs.items()])

        c.add_ref(
            ppln_electrode(
                range_x=(-ppln_length/2, ppln_length/2),
                name=f"Dev {ppln_device}",
                label_text=f"lambda1={center_wav}" + "\n" + kwstr,
                **kwargs
            )
        ).move((0, y))
        ppln_device += 1

    return c



fin = gf.Component("TOP")
fname = name
fname_out = "gds/" + fname + ".gds"

# Pattern outline
fin.add_ref(gf.components.rectangle(size=outer_shape, centered=True, layer=(0,0)))
fin.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(0,0)))


sub_shape = (shape[0], 5000.)
y_pos = np.arange(4) * sub_shape[1]
y_pos -= np.mean(y_pos)

for i, y in enumerate(y_pos):

    j = i - 1
    two_step = False
    if j == 2:
        j = 0
        two_step = True

    fin.add_ref(lcoln_adapt_chip(
        center_wav=1550 + j*20,
        two_step=two_step,
        shape=sub_shape,
        # name=f"lcoln_{1550 + i*50}nm",
        # width=1.6 + i*0.2,
        # period=(4.368020 * (1 + i*0.005), 4.368020 * (1 - i*0.005)),
        # chirp=0.002 * i,
    )).move((0, y))



# Markers and QRs
# for x in [-10500, -3300, 3300, 10500]:
#     fin.add_ref(qrcode_array(
#         array_size=(1,7),
#         array_pitch=(3e3,3.35e3),
#         array_offset=(x,0),
#         scale=5,
#         pattern_name=fname, # + "\nlayer=bot",
#         layer=Layers.poleelectrode,
#     ))
# fin.add_ref(calipermarker_array(marker_x=5000, marker_y=10000, layer1=Layers.wg, layer2=(0,0)))

# Add PPLN
DY = 500
base_period = 4.368020
width_sweep = [1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0]
period_perturb = [.995, 1, 1.005]
# period_perturb = [.5, 1, 1.5]
chirp_sweep = [0, .002, .004]
# chirp_sweep = [0, .2, .4]
if False:

    w, c, p = np.meshgrid(width_sweep, chirp_sweep, period_perturb, indexing="ij")

    Y = selfref_spacing * np.arange(len(w.flatten()))
    Y -= np.mean(Y)
    Y += DY

    for i, y in tqdm.tqdm(enumerate(Y), total=len(Y), desc="Drawing PPLN"):
        j = i

        wval = j // (len(period_perturb) * len(chirp_sweep))

        width = w.flatten()[j]
        period = p.flatten()[j]
        chirp = c.flatten()[j]

        name = f"w{width:.1f}_p{period*100:.1f}_c{chirp*100:.1f}"

        example = selfref_set(
            width=width,
            ppln_length=5e3,
            pad_offset_x=(-200 if j % 2 == 0 else 200),
            period=(base_period * period * (1 + chirp/2), base_period * period * (1 - chirp/2)),
            name=name # + f"_{i % 2}",
        )

        fin.add_ref(example).move((0, y + (wval-4) * 1100))


# Resonators
# fin.add_ref(racetrack(coupler_length=100)).move((1000, 0))
# fin.add_ref(ring_point()).move((0, 0))

if False:
    Y = np.arange(7) * 3350.
    Y -= np.mean(Y)
    Y += DY

    base_period = 4.235562
    period_perturb = [1, 1.005, .995]
    coupler_perturb = [100, 50]
    point_coupler_perturb = .6 + np.arange(7) * .1

    for j, y in tqdm.tqdm(enumerate(Y), total=len(Y), desc="Drawing Resonators"):
        x = 0
        # y = 0
        dy = 20.
        dx = 2350.
        Nx = 7
        X = -np.arange(Nx) * dx
        X -= np.mean(X)

        width = width_sweep[j % len(width_sweep)]

        for i, x in enumerate(X):
            period = period_perturb[i % len(period_perturb)]
            coupler_length = coupler_perturb[(i // len(period_perturb)) % len(coupler_perturb)]
            point_coupler_gap = point_coupler_perturb[i % len(point_coupler_perturb)]
            name = f"w{width:.1f}_p{period*100:.1f}_c{coupler_length}"

            yy = y + i * 2*dy + 140
            # fin.add_ref(ec_test(shift=x, device=partial(racetrack, arm_width=width, coupler_length=100))).move((0, yy))
            fin.add_ref(ec_test(shift=x, device=partial(
                racetrack_ppln,
                racetrack=partial(racetrack, arm_width=width, coupler_length=coupler_length),
                ppln=partial(ppln_electrode, range_x=(-700, 700), period=base_period*period),
                name=name,
            ))).move((0, yy))
            fin.add_ref(ec_test(shift=x-dy-1150, device=partial(ring_point, gap=point_coupler_gap))).move((0, yy+dy))

            if i == 0:
                for k in range(2):
                    name = f"w{width:.1f}_test{k}"
                    test = ppln_electrode(range_x=(-700, 700), period=base_period, name=name)

                    fin.add_ref(test).move((9.25e3*(2*k-1), yy + 500))

# gf.kcl.dbu = 0.0001
fin.write_gds(fname_out)