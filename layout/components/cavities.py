import numpy as np
from functools import partial

import sys, os

import tqdm

from layout.core.qrcodes import add_coordinate_qrcode, qrcode_array
from layout.core.markers import calipermarker_array
from layout.core.routing import route0, extend, route, bend_towards
from layout.core.text import text

from layout.components.resonators import ring_point
from layout.components.gratings import grating, test_grating

from cavitypipeline.cavity import Cavity
from cavitypipeline.workflow import Workflow
# from cavitypipeline.cavities import Cavity, Cavity_Tidy
# from cavitypipeline.mirrors import construct_mirrors, get_mirror_name, render_mirror

# from cavitypipeline.TAPEOUT_0326.cavities import Cavity, Cavity_Tidy
# from cavitypipeline.TAPEOUT_0326.mirrors import construct_mirrors, get_mirror_name, render_mirror

import gdsfactory as gf
gf.gpdk.PDK.activate()

import tidy3d as td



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

def _as_params(p):
    """Normalise a {lattice, hole_params} dict to the array form Cavity expects."""
    return {"lattice": float(p["lattice"]),
            "hole_params": np.asarray(p["hole_params"], dtype=float)}

def _get_class_name(class_name="A", coupling_perturb=0, dilation_perturb=0, period_perturb=0):
    return class_name + _index2hex(coupling_perturb) + _index2hex(dilation_perturb) + _index2hex(period_perturb)

def get_modified_cavity(class_name="3", coupling_perturb=0, dilation_perturb=0, period_perturb=0, location="", **kwargs):
    name = location + _get_class_name(
        class_name=class_name,
        coupling_perturb=coupling_perturb,
        dilation_perturb=dilation_perturb,
        period_perturb=period_perturb
    )
    c0 = td.constants.C_0

    if class_name in ["3", "4", "5", "6", "8", "9"]: # Old formalism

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

        # Construct the cavity and render it to a gdsfactory component.
        # Cavity's interface groups what Cavity_Tidy took as flat kwargs into
        # n_cells / parameters / context. The linear tapers are the outer
        # sections, interpolating from their adjacent mirror out to these params.
        c = Cavity(
            n_cells={
                "N_left_taper":   n_lin_taper_l,
                "N_left_mirror":  n_mirrors_left,
                "N_defect":       n_tapered,
                "N_right_mirror": n_mirrors_right,
                "N_right_taper":  n_lin_taper_r,
            },
            parameters={
                "parameters_taper_left":    _as_params(linear_taper_params_l),
                "parameters_mirrors_left":  _as_params(mirror_params_l),
                "parameters_defect":        _as_params(defect_params),
                "parameters_mirrors_right": _as_params(mirror_params_r),
                "parameters_taper_right":   _as_params(linear_taper_params_r),
            },
            context={
                "freq0": freq0,
                "fwidth": fwidth,
                "thickness": thickness,
                "width": width,
                # `medium` takes a refractive index or a dispersion-file path;
                # n_beam is an index, so it maps straight across.
                "medium": n_beam,
                "polarization": "Ey",
                "mode": "dielectric",
                "sidewall_angle": 0,
                "geometry": "ellipse",
            },
        )
    else:   # New formalism.
        # raise ValueError(f"Unknown class_name {class_name}")

        thickness = 0.25
        wavelength = 0.78

        if class_name == "s1":
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       27,
                "N_right_mirror": 52,
                "N_right_taper":   1,
            }
            save_name = 'Design1'
            folder = 'Solinide'
            tidy_directory = '780_250_thickness'
            cav = Workflow(save_name, folder, tidy_directory, taskID=False)
            cav.general_setup(mldx=0.14, mldy=0.14, mrdx=0.14, mrdy=0.14, ddx=0.14, ddy=0.14,
                                ml_lattice=0.29, mr_lattice=0.29, defect_lattice=0.26,
                                width=0.4, thickness=thickness, num_cells=n_cells,
                                wavelength=wavelength, run_time=5e-12)
            c = cav.cavity
        elif class_name == "s2":
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   5,
                "N_defect":       23,
                "N_right_mirror": 52,
                "N_right_taper":   1,
            }
            save_name = 'Design2'
            folder = 'Solinide'
            tidy_directory = '780_250_thickness'
            cav = Workflow(save_name, folder, tidy_directory, taskID=False)
            cav.general_setup(mldx=0.12, mldy=0.12, mrdx=0.12, mrdy=0.12, ddx=0.12, ddy=0.12,
                                ml_lattice=0.30, mr_lattice=0.30, defect_lattice=0.26,
                                width=0.36, thickness=thickness, num_cells=n_cells,
                                wavelength=wavelength, run_time=5e-12)
            c = cav.cavity

    return c.render_gdsfactory(name=name, **kwargs)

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
def make_taper(w_max=.8, w_min=.2, length=10, extend=0, layer=(1, 0)):
    """
    Quadratic taper from w_min to w_max over the given length.
    """
    c = gf.Component()

    dx = 1
    print(length, extend, dx)
    x = np.arange(-length-extend, dx, dx)
    x[-1] = 0
    r = ((x+length) / length)
    r = np.clip(r, 0, 1)
    w = w_min + (w_max - w_min) * r ** 2

    points = np.hstack((np.vstack((x, w/2)), np.vstack((np.flip(x), -np.flip(w)/2)))).T
    c.add_polygon(points, layer=layer)

    c.add_port(
        name="freespace",
        center=(-length, 0),
        width=w_min,
        orientation=180,
        layer=layer,
    )
    c.add_port(
        name="waveguide",
        center=(0, 0),
        width=w_max,
        orientation=0,
        layer=layer,
    )

    return c

@gf.cell
def edge_cavity(cavity=get_modified_cavity, layer=(1, 0), waveguide_x=100, taper_x=30, flip_cavity=True):
    c = gf.Component()

    if cavity is None:
        width = 0.5
        # waveguide = gf.components.straight(
        #     length=waveguide_x,
        #     width=width,
        #     layer=layer,
        # )
        c.add_polygon(
            points=np.array([
                [-waveguide_x, width/2],
                [0, width/2],
                [0, -width/2],
                [-waveguide_x, -width/2],
            ]),
            layer=layer,
        )
    else:
        cav = c.add_ref(cavity(layer=layer, label_layer=(layer[0], layer[1]+1)))

        if flip_cavity:
            cav.rotate(180)

        taper_direction = "right" if not flip_cavity else "left"
        waveguide_direction = "left" if not flip_cavity else "right"

        taper = make_taper(
            w_max=cav.ports[taper_direction].width,
            w_min=0.05,
            length=taper_x-cav.ports[taper_direction].center[0],
            layer=layer,
        )
        c.add_ref(taper).connect("waveguide", cav.ports[taper_direction])

        # taper = gf.components.straight(
        #     length=10,
        #     width=cav.ports[taper_direction].width,
        # )
        # c.add_ref(taper).connect("o1", cav.ports[taper_direction])

        port = cav.ports[waveguide_direction]
        width = port.width

        c.add_polygon(
            points=np.array([
                [port.center[0], width/2],
                [-waveguide_x, width/2],
                [-waveguide_x, -width/2],
                [port.center[0], -width/2],
            ]),
            layer=layer,
        )
        # waveguide = gf.components.straight(
        #     length=waveguide_x+cav.ports[waveguide_direction].center[0],
        #     # width=cav.ports[waveguide_direction].width,
        #     cross_section=gf.CrossSection(
        #         sections=[gf.Section(width=cav.ports[waveguide_direction].width, layer=layer)]
        #     ),
        # )
        # c.add_ref(waveguide).connect("o1", cav.ports[waveguide_direction])

        c.add_port(
            name="freespace",
            center=(taper_x, 0),
            width=taper.ports["freespace"].width,
            # width=taper.ports["o2"].width,
            orientation=0,
            layer=layer,
        )
        c.add_port(
            name="waveguide",
            center=(-waveguide_x, 0),
            width=width,
            orientation=180,
            layer=layer,
        )

    return c

@gf.cell
def cavity_bank(cavity=get_modified_cavity, edge_mapping=edge_cavity, layer=(1, 0), dy=10, N=9, name="", center_markers=True):
    c = gf.Component()

    NN = np.arange(N) - (N-1)/2

    # Main cavities
    this_cav = None
    for i, y in enumerate(NN):
        cav = partial(cavity, period_perturb=i-N//2, layer=layer, label_layer=(layer[0], layer[1]+1))
        edge_cav = edge_mapping(cavity=cav, layer=layer)

        this_cav = c.add_ref(edge_cav)
        this_cav.move((0, y*dy))
        c.add_port(
            name=f"cavity_{i}",
            # center=(0, y*dy),
            # width=1,
            center=this_cav.ports["waveguide"].center,
            width=this_cav.ports["waveguide"].width,
            orientation=180,
            layer=layer,
        )

    # Makers above and below
    # marker_straight = gf.components.straight(length=100, width=1)
    if center_markers:
        marker_straight = edge_mapping(cavity=None, layer=layer)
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
    HF_start = -30
    HF_end = 50
    c.add_ref(
        gf.components.rectangle(size=(HF_end - HF_start, dy*(N+1)), centered=True, layer=(200,0))
    ).move((HF_start + (HF_end - HF_start)/2, 0))

    return c
