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

from layout.components.resonators import ring_point
from layout.components.gratings import grating, test_grating
from layout.components.pdk import load_component

# from cavitypipeline.cavity import Cavity, Cavity_Tidy
# from cavitypipeline.cavities import Cavity, Cavity_Tidy
# from cavitypipeline.mirrors import construct_mirrors, get_mirror_name, render_mirror

from cavitypipeline.TAPEOUT_0326.cavities import Cavity, Cavity_Tidy
from cavitypipeline.TAPEOUT_0326.mirrors import construct_mirrors, get_mirror_name, render_mirror

import gdsfactory as gf
gf.gpdk.PDK.activate()

import tidy3d as td

invdes_dir = "sin250/cladAir/"
invdes_file = "gc_1324nm_invdes_f200.json"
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


def _index2hex(index):
    """
    E = -2
    F = -1
    0 = 0
    1 = 1
    2 = 2
    """
    if not isinstance(index, int):
        raise ValueError("Index must be an integer")
    if index < -6 or index > 10:
        raise ValueError("Index must be between -6 and 10")

    if index < 0:
        return hex(int(16 + index))[2:].upper()
    else:
        return hex(int(index))[2:].upper()
    # return hex(int(10 + index))[2:].upper()

def _get_class_name(class_name="A", coupling_perturb=0, dilation_perturb=0, period_perturb=0):
    return class_name + _index2hex(coupling_perturb) + _index2hex(dilation_perturb) + _index2hex(period_perturb)

def get_modified_cavity(class_name="6", coupling_perturb=0, dilation_perturb=0, period_perturb=0, location=""):
    name = location + _get_class_name(
        class_name=class_name,
        coupling_perturb=coupling_perturb,
        dilation_perturb=dilation_perturb,
        period_perturb=period_perturb
    )
    c0 = td.constants.C_0

    # if True:
    if class_name == "6":       # GOOD
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25  # µm  (slab thickness)
        width = 0.6  # µm  (nanobeam width)
        n_beam    = 2            # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.57, "hole_params": [0.2, 0.2]}
        mirror_params_r = {"lattice": 0.57, "hole_params": [0.2, 0.2]}

        # Defect (taper center)
        defect_params = {"lattice": 0.52, "hole_params": [0.2, 0.2]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.525, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.525, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left  = 10
        n_mirrors_right = 40
        n_tapered       = 40       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0
    if class_name == "3":       # Has Qs same all sides.
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25           # µm  (slab thickness)
        width = 0.7           # µm  (nanobeam width)
        n_beam    = 2            # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.6, "hole_params": [0.35, 0.35]}
        mirror_params_r = {"lattice": 0.6, "hole_params": [0.35, 0.35]}

        # Defect (taper center)
        defect_params = {"lattice": 0.54, "hole_params": [0.35, 0.35]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.498, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.498, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left  = 1
        n_mirrors_right = 40
        n_tapered       = 40       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0
    if class_name == "4":       # GOOD
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25           # µm  (slab thickness)
        width     = 0.7           # µm  (nanobeam width)
        n_beam    = 2            # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.6, "hole_params": [0.35, 0.35]}
        mirror_params_r = {"lattice": 0.6, "hole_params": [0.35, 0.35]}

        # Defect (taper center)
        defect_params = {"lattice": 0.54, "hole_params": [0.35, 0.35]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.498, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.498, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left  = 1
        n_mirrors_right = 50
        n_tapered       = 30       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0
    if class_name == "5":       # GOOD
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25           # µm  (slab thickness)
        width     = 0.6           # µm  (nanobeam width)
        n_beam    = 2            # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.6, "hole_params": [0.3, 0.3]}
        mirror_params_r = {"lattice": 0.6, "hole_params": [0.3, 0.3]}

        # Defect (taper center)
        defect_params = {"lattice": 0.55, "hole_params": [0.3, 0.3]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.52, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.52, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left  = 5
        n_mirrors_right = 50
        n_tapered       = 25       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0
    if class_name == "8":       # (not high Q, but very outcoupled)
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25 # µm  (slab thickness)
        width     = 1           # µm  (nanobeam width)
        n_beam    = 2            # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.5, "hole_params": [0.25, 0.25]}
        mirror_params_r = {"lattice": 0.5, "hole_params": [0.25, 0.25]}

        # Defect (taper center)
        defect_params = {"lattice": 0.47, "hole_params": [0.25, 0.25]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.48, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.48, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left = 10
        n_mirrors_right = 60
        n_tapered       = 20       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0
    if class_name == "9":       # GOOD
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25 # µm  (slab thickness)
        width = 0.75 # µm  (nanobeam width)
        n_beam = 2 # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.55, "hole_params": [0.25, 0.25]}
        mirror_params_r = {"lattice": 0.55, "hole_params": [0.25, 0.25]}

        # Defect (taper center)
        defect_params = {"lattice": 0.52, "hole_params": [0.3, 0.3]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.48, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.48, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left = 10
        n_mirrors_right = 50
        n_tapered       = 30       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0
    if class_name == "A":       # Modification of 3
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25           # µm  (slab thickness)
        width = 0.7           # µm  (nanobeam width)
        n_beam    = 2            # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.6, "hole_params": [0.35, 0.35]}
        mirror_params_r = {"lattice": 0.6, "hole_params": [0.35, 0.35]}

        # Defect (taper center)
        defect_params = {"lattice": 0.54, "hole_params": [0.35, 0.35]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.498, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.498, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left  = 1
        n_mirrors_right = 30
        n_tapered       = 50       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0
    if class_name == "B":       # Modification of 3
        wavelength = 1.324
        freq0 = c0 / wavelength
        fwidth = freq0 * 0.01

        thickness = 0.25           # µm  (slab thickness)
        width = 0.7           # µm  (nanobeam width)
        n_beam    = 2            # refractive index of the nanobeam material

        # Mirror region
        mirror_params_l = {"lattice": 0.6, "hole_params": [0.35, 0.35]}
        mirror_params_r = {"lattice": 0.6, "hole_params": [0.35, 0.35]}

        # Defect (taper center)
        defect_params = {"lattice": 0.54, "hole_params": [0.35, 0.35]}

        # Linear taper targets (outermost holes)
        linear_taper_params_l = {"lattice": 0.498, "hole_params": [0.1, 0.1]}
        linear_taper_params_r = {"lattice": 0.498, "hole_params": [0.01, 0.01]}

        # Counts
        n_mirrors_left  = 1
        n_mirrors_right = 20
        n_tapered       = 60       # defect taper holes (odd → includes centre hole)
        n_lin_taper_l   = 5
        n_lin_taper_r   = 0

    # if True:
    #     # Counts
    #     n_mirrors_left  = 5
    #     n_mirrors_right = 5
    #     n_tapered       = 5       # defect taper holes (odd → includes centre hole)
    #     n_lin_taper_l   = 3
    #     n_lin_taper_r   = 3

    dp = 1 + period_perturb * period_perturb_norm
    dd = dilation_perturb * dilation_perturb_um
    # print(f"Class {class_name} with coupling perturbation {coupling_perturb}, dilation perturbation {dilation_perturb}, period perturbation {period_perturb} → dp={dp}, dd={dd}")

    # Apply coupling perturbation by changing the number of holes on the left mirror
    n_mirrors_left += coupling_perturb**2
    n_mirrors_left = max(n_mirrors_left, 0)  # Ensure non-negative number of holes

    # Apply period perturbation by changing the lattice constant of the holes
    mirror_params_l["lattice"] *= dp
    mirror_params_r["lattice"] *= dp
    defect_params["lattice"] *= dp
    linear_taper_params_l["lattice"] *= dp
    linear_taper_params_r["lattice"] *= dp

    # Apply dilation perturbation by changing the width of the beam and the holes
    width += dd
    mirror_params_l["hole_params"] = [h - dd for h in mirror_params_l["hole_params"]]
    mirror_params_r["hole_params"] = [h - dd for h in mirror_params_r["hole_params"]]
    defect_params["hole_params"] = [h - dd for h in defect_params["hole_params"]]
    linear_taper_params_l["hole_params"] = [h - dd for h in linear_taper_params_l["hole_params"]]
    linear_taper_params_r["hole_params"] = [h - dd for h in linear_taper_params_r["hole_params"]]

    # Construct the cavity using Cavity_Tidy and render it to a gdsfactory component
    ct = Cavity_Tidy(
        freq0=freq0,
        fwidth=fwidth,
        polarization="Ey",
        thickness=thickness,
        width=width,
        nanobeam_medium=n_beam,
        geometry="ellipse",
        sidewall_angle=0,
        n_mirrors_left=n_mirrors_left,
        n_mirrors_right=n_mirrors_right,
        n_tapered_structures=n_tapered,
        n_linear_taper_left=n_lin_taper_l,
        n_linear_taper_right=n_lin_taper_r,
        parameters_mirrors_left=mirror_params_l,
        parameters_mirrors_right=mirror_params_r,
        parameters_taper_center=defect_params,
        parameters_linear_taper_left=linear_taper_params_l,
        parameters_linear_taper_right=linear_taper_params_r,
        mode='dielectric'
    )

    # print(name)
    # raise

    c = Cavity.from_cavity_tidy(ct)
    return c.render_gdsfactory(name=name)

    # c = Cavity(
    #     n_mirrors={
    #         "left_taper" : 0,
    #         "left" : 20,
    #         "defect" : 20,
    #         "right" : 2,
    #         "right_taper" : 10,
    #     },
    #     mirrors=construct_mirrors(),
    # )
    # c.generate_path()
    # test_cavity = c.render_gdsfactory(name=name)
    # print(test_cavity.name)


# fin.add_ref(test_cavity).move((0, 0))

@gf.cell
def make_taper(w_max=.8, w_min=.2, length=10, extend=0):
    """
    Quadratic taper from w_min to w_max over the given length.
    """
    c = gf.Component()

    dx = 1
    x = np.arange(-length-extend, dx, dx)
    x[-1] = 0
    r = ((x+length) / length)
    r = np.clip(r, 0, 1)
    w = w_min + (w_max - w_min) * r ** 2

    points = np.hstack((np.vstack((x, w/2)), np.vstack((np.flip(x), -np.flip(w)/2)))).T
    c.add_polygon(points, layer=(1, 0))

    c.add_port(
        name="freespace",
        center=(-length, 0),
        width=w_min,
        orientation=180,
        layer=(1, 0),
    )
    c.add_port(
        name="waveguide",
        center=(0, 0),
        width=w_max,
        orientation=0,
        layer=(1, 0),
    )

    return c

@gf.cell
def edge_cavity(cavity=get_modified_cavity(), waveguide_x=200, taper_x=30, flip_cavity=False):
    c = gf.Component()

    if cavity is None:
        waveguide = gf.components.straight(
            length=waveguide_x,
            width=1,
        )
        c.add_ref(waveguide).connect(
            "o1",
            gf.port.Port(center=(0, 0), width=1, orientation=180, layer=1)
        )
    else:
        # print(cavity)
        # cav_cell = cavity
        cav = c.add_ref(cavity)

        if flip_cavity:
            cav.rotate(180)

        taper_direction = "right" if not flip_cavity else "left"
        waveguide_direction = "left" if not flip_cavity else "right"

        taper = make_taper(
            w_max=cav.ports[taper_direction].width,
            length=taper_x-cav.ports[taper_direction].center[0]
        )
        c.add_ref(taper).connect("waveguide", cav.ports[taper_direction])

        # taper = gf.components.straight(
        #     length=10,
        #     width=cav.ports[taper_direction].width,
        # )
        # c.add_ref(taper).connect("o1", cav.ports[taper_direction])

        waveguide = gf.components.straight(
            length=waveguide_x+cav.ports[waveguide_direction].center[0],
            width=cav.ports[waveguide_direction].width,
        )
        c.add_ref(waveguide).connect("o1", cav.ports[waveguide_direction])

        c.add_port(
            name="freespace",
            center=(taper_x, 0),
            width=taper.ports["freespace"].width,
            # width=taper.ports["o2"].width,
            orientation=0,
            layer=(1, 0),
        )
        c.add_port(
            name="waveguide",
            center=(-waveguide_x, 0),
            width=waveguide.ports["o2"].width,
            orientation=180,
            layer=(1, 0),
        )

    return c

@gf.cell
def cavity_bank(cavity=get_modified_cavity, edge_mapping=edge_cavity, dy=10, N=9, name=""):
    c = gf.Component()

    NN = np.arange(N) - (N-1)/2

    # Main cavities
    this_cav = None
    for i, y in enumerate(NN):
        cav = cavity(period_perturb=i-N//2)
        edge_cav = edge_mapping(cavity=cav)

        this_cav = c.add_ref(edge_cav)
        this_cav.move((0, y*dy))
        c.add_port(
            name=f"cavity_{i}",
            center=this_cav.ports["waveguide"].center,
            width=this_cav.ports["waveguide"].width,
            orientation=180,
            layer=(1, 0),
        )

    # Makers above and below
    # marker_straight = gf.components.straight(length=100, width=1)
    marker_straight = edge_mapping(cavity=None, waveguide_x=230)
    for i in [-(N-1)/2-1, (N-1)/2+1]:
        c.add_ref(marker_straight).move((0, i*dy))

    # Label on the gds with 20 um tall letters
    # if name is None:
    #     print("NAME:", cav.name)
    #     name = cav.name[-5:-1]  # Remove the last character which is the period perturbation index
    if name != "":
        height = 20

        label = text(
            text=name,
            size=height,
            layer=(1, 0),
            justify="center",
        )

        c.add_ref(label).rotate(90).move((-220, 0))

    # Add a layer for HF
    HF_start = -100
    HF_end = 200
    c.add_ref(
        gf.components.rectangle(size=(HF_end - HF_start, dy*N + 200), centered=True, layer=(200,0))
    ).move((HF_start + (HF_end - HF_start)/2, 0))

    return c

# Fanout
fiber_pitch = 127

@gf.cell
def edge_couplers(coupler=partial(make_taper, length=300), N=9, dy=fiber_pitch):
    c = gf.Component()

    for i, y in enumerate(np.arange(-(N-1)/2*dy, (N-1)/2*dy+1, dy)):
        cref = c.add_ref(coupler(extend=40)).move((0, y))
        c.add_port(
            name=f"coupler_{i}",
            center=cref.ports["waveguide"].center,
            width=cref.ports["waveguide"].width,
            orientation=0,
            layer=(1, 0),
        )

    return c

@gf.cell
def fanout(N=8, bank=cavity_bank, coupler=edge_couplers, bank_shift=(2250, 0), coupler_shift=(-2250, 0)):
    c = gf.Component()

    bref = c.add_ref(bank(edge_mapping=partial(edge_cavity, flip_cavity=False, taper_x=40), N=N, name="")).move(bank_shift)
    cref = c.add_ref(coupler(N=N)).move(coupler_shift)

    for i in range(N):
        begin_port = bref.ports[f"cavity_{i}"]
        end_port = cref.ports[f"coupler_{i}"]

        begin_port2 = extend(
            begin_port,
            distance=100,
            new_width=end_port.width,
            add_to_component=c,
        )

        mid_port = extend(
            begin_port2,
            distance=bank_shift[0] - coupler_shift[0] - 500-100,
            add_to_component=c,
        )

        dport = np.array(mid_port.center) - np.array(end_port.center)
        # dport = dport / np.linalg.norm(dport)
        dport[0] -= 200
        print(dport)
        dport_orientation = np.arctan2(dport[1], dport[0]) * 180 / np.pi - 180

        j = i

        if coupler_shift[1] > 0:
            j = N - 1 - i

        mid_port2 = bend_towards(
            mid_port,
            orientation=dport_orientation,
            add_to_component=c,
            bend=partial(gf.components.bend_euler_all_angle, radius=100+j*10, p=.1)
        )

        route0(
            c,
            mid_port2,
            end_port,
            bend=partial(gf.components.bend_euler_all_angle, radius=100, p=.1)
        )

    return c

@gf.cell
def grating_test(cavity=get_modified_cavity, grating=grating, dx=180, dy=30, name=""):
    c = gf.Component()

    width = .6

    if cavity is not None:
        cav_cell = cavity()
        cav = c.add_ref(cav_cell).move((0, 0))
        c.add_ref(gf.components.rectangle(size=(70, 15), centered=True, layer=(201,0)))
        left = cav.ports["left"]
        right = cav.ports["right"]
        width = left.width
    else:
        left = gf.port.Port(center=(0, 0), width=width, orientation=180, layer=1)
        right = gf.port.Port(center=(0, 0), width=width, orientation=0, layer=1)

        c.add_label(
            text=name,
            position=(0, 0),
            layer=(1, 2),
        )

    g1 = c.add_ref_off_grid(grating(layer=1, width=width)).rotate(135).move((-dx/2, dy))
    g2 = c.add_ref_off_grid(grating(layer=1, width=width)).rotate(45).move((dx/2, dy))

    R = 40

    route0(
        c,
        left,
        g1.ports["o1"], taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=.1)
    )
    route0(
        c,
        right,
        g2.ports["o1"], taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=.1)
    )


    # Label on the gds with 20 um tall letters
    # print(cav_cell.name)
    # name = cav_cell.name[:-1]  # Remove the last character which is the period perturbation index
    # if name != "":
    #     height = 5

    #     text = gf.components.text(
    #         text=name,
    #         size=height,
    #         layer=(1, 0),
    #         justify="right",
    #     )

    #     c.add_ref(text).move((35, -5-height))

    # c.add_ref(route(cav.ports["right"], g1.ports["o1"]))

    # g1.flatten()
    # g2.flatten()

    return c

@gf.cell
def thru_waveguide(length=4700):
    c = gf.Component()

    ec = make_taper(length=300, extend=40)

    e1 = c.add_ref(ec).move((-length/2+300, 0))
    e2 = c.add_ref(ec).rotate(180).move((length/2-300, 0))

    route0(
        c,
        e1.ports["waveguide"],
        e2.ports["waveguide"],
    )

    return c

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
            cavity=partial(get_modified_cavity, class_name=main_fanout[i], location=f"f"),
            edge_mapping=partial(edge_cavity, flip_cavity=True)
        )
        fin.add_ref(fanout(
            bank=bank,
            bank_shift=(1600, s+100), coupler_shift=(-2050, fiber_pitch*4)
        )).rotate(r).move((0, 0))

        bank = partial(
            cavity_bank,
            cavity=partial(get_modified_cavity, class_name=main_fanout[i+2], location=f"f"),
            edge_mapping=partial(edge_cavity, flip_cavity=True)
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
                cavity=partial(get_modified_cavity, location=f"e", **kwargs),
                edge_mapping=partial(edge_cavity, flip_cavity=True),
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