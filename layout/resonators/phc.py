"""
Photonic-crystal nanobeam cavities and the banks that sweep them.

:func:`get_modified_cavity` picks one of a set of hardcoded cavity designs and
perturbs the older ones along three independent axes -- coupling, dilation and
period -- each an integer step; :func:`edge_cavity` gives one cavity a
free-space taper and a bus waveguide, and :func:`cavity_bank` stacks a sweep of
them.

The cavity geometry itself comes from ``cavitypipeline`` (``Cavity`` for the
older parameter set, ``Workflow`` for the newer one) and is rendered to a
``gf.Component`` by ``Cavity.render_gdsfactory``; ``tidy3d`` supplies the
physical constants.  Neither is a declared dependency of this package, so this
module does not import in a stock environment.
"""
import numpy as np
from functools import partial

from layout.core.text import text
from layout.core.routing import connect

from layout.coupling.grating import grating

from cavitypipeline.cavity import Cavity
from cavitypipeline.workflow import Workflow

import gdsfactory as gf

import tidy3d as td


# Change period (normalized fraction)
period_perturb_norm = .01
dilation_perturb_um = .01


def _index2hex(index):
    """A perturbation index as one hex digit, negatives counting down from ``F``.

    ``F`` is -1, ``E`` is -2 and so on, so a three-axis perturbation names a
    cavity class in three characters.
    """
    if not isinstance(index, int):
        raise ValueError("Index must be an integer")
    if index < -6 or index > 9:
        raise ValueError("Index must be between -6 and 9")

    if index < 0:
        return hex(int(16 + index))[2:].upper()
    else:
        return hex(int(index))[2:].upper()

def _as_params(p):
    """Normalize a {lattice, hole_params} dict to the array form Cavity expects."""
    return {
        "lattice": float(p["lattice"]),
        "hole_params": np.asarray(p["hole_params"], dtype=float)
    }

def _get_class_name(class_name="A", coupling_perturb=0, dilation_perturb=0, period_perturb=0):
    """``class_name`` followed by one hex digit per perturbation axis."""
    return class_name + _index2hex(coupling_perturb) + _index2hex(dilation_perturb) + _index2hex(period_perturb)

def get_modified_cavity(class_name="3", coupling_perturb=0, dilation_perturb=0, period_perturb=0, location="", **kwargs):
    r"""One of the hardcoded cavity designs, perturbed along three axes.

    Each perturbation is an integer step, and the three indices become one hex digit
    each (:func:`_index2hex`), so the rendered cell is named ``location`` + class +
    three characters.  Only the numbered classes read the perturbations; the
    ``s*``/``a*`` designs take their geometry from ``Workflow`` alone, so an index
    there names the cell without moving anything in it.

    Parameters
    ----------
    class_name : str
        Selects the design: the numbered classes carry a full hole-by-hole parameter
        set (mirror, defect and linear-taper lattices, hole sizes and counts) built
        here, while the ``s*``/``a*`` classes hand a shorter description to ``Workflow``
        instead.
    coupling_perturb : int
        Adds ``p**2`` holes to the left mirror, so a larger magnitude means weaker
        outcoupling on that side.
    dilation_perturb : int
        Widens the beam by ``p * dilation_perturb_um`` and shrinks every hole by the
        same amount, following the litho bias.
    period_perturb : int
        Scales every lattice constant by ``1 + p * period_perturb_norm``.
    location : str
        Prefix for the rendered cell name.
    **kwargs
        Forwarded to ``Cavity.render_gdsfactory`` (``layer``, ``label_layer``).
    """
    name = location + _get_class_name(
        class_name=class_name,
        coupling_perturb=coupling_perturb,
        dilation_perturb=dilation_perturb,
        period_perturb=period_perturb
    )
    c0 = td.constants.C_0

    if class_name in ["3", "4", "5", "6", "8", "9", "A", "B"]: # Old formalism

        if class_name == "6":       # GOOD
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25  # um  (slab thickness)
            width = 0.6  # um  (nanobeam width)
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
            n_tapered       = 40       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0
        if class_name == "3":       # Has Qs same all sides.
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25           # um  (slab thickness)
            width = 0.7           # um  (nanobeam width)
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
            n_tapered       = 40       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0
        if class_name == "4":       # GOOD
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25           # um  (slab thickness)
            width     = 0.7           # um  (nanobeam width)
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
            n_tapered       = 30       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0
        if class_name == "5":       # GOOD
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25           # um  (slab thickness)
            width     = 0.6           # um  (nanobeam width)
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
            n_tapered       = 25       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0
        if class_name == "8":       # (not high Q, but very outcoupled)
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25 # um  (slab thickness)
            width     = 1           # um  (nanobeam width)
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
            n_tapered       = 20       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0
        if class_name == "9":       # GOOD
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25 # um  (slab thickness)
            width = 0.75 # um  (nanobeam width)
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
            n_tapered       = 30       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0
        if class_name == "A":       # Modification of 3
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25           # um  (slab thickness)
            width = 0.7           # um  (nanobeam width)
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
            n_tapered       = 50       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0
        if class_name == "B":       # Modification of 3
            wavelength = 1.324
            freq0 = c0 / wavelength
            fwidth = freq0 * 0.01

            thickness = 0.25           # um  (slab thickness)
            width = 0.7           # um  (nanobeam width)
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
            n_tapered       = 60       # defect taper holes (odd -> includes center hole)
            n_lin_taper_l   = 5
            n_lin_taper_r   = 0

        dp = 1 + period_perturb * period_perturb_norm
        dd = dilation_perturb * dilation_perturb_um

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

        # The linear tapers are the outermost sections, interpolating out from their mirror.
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
                # `medium` takes a refractive index or a dispersion-file path; n_beam is an index.
                "medium": n_beam,
                "polarization": "Ey",
                "mode": "dielectric",
                "sidewall_angle": 0,
                "geometry": "ellipse",
            },
        )
    else:   # New formalism.
        thickness = 0.25
        wavelength = 0.78

        folder = ""
        if class_name[0] == "s":
            folder = 'Solinide'
        elif class_name[0] == "a":
            folder = 'ANT'

        if class_name == "s1":
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       27,
                "N_right_mirror": 52,
                "N_right_taper":   1,
            }
            save_name = 'Design1'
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
            tidy_directory = '780_250_thickness'
            cav = Workflow(save_name, folder, tidy_directory, taskID=False)
            cav.general_setup(mldx=0.12, mldy=0.12, mrdx=0.12, mrdy=0.12, ddx=0.12, ddy=0.12,
                                ml_lattice=0.30, mr_lattice=0.30, defect_lattice=0.26,
                                width=0.36, thickness=thickness, num_cells=n_cells,
                                wavelength=wavelength, run_time=5e-12)
            c = cav.cavity
        elif class_name == "a10":   # 40
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       40,
                "N_right_mirror": 40,
                "N_right_taper":   1,
            }

            save_name = 'ANT/Design1'
            directory = '780_150_thickness'
            d1 = Workflow(save_name, folder, directory)
            d1.general_setup(mldx=0.15, mldy=0.15, mrdx=0.15, mrdy=0.15, ddx=0.15, ddy=0.15,
                                ml_lattice=0.32, mr_lattice=0.33, defect_lattice=0.3,
                                width=0.4, thickness=thickness, num_cells=n_cells,
                                wavelength=wavelength, run_time=5e-12)
            c = d1.cavity
        elif class_name == "a11":   # 40
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       40,
                "N_right_mirror": 40,
                "N_right_taper":   1,
            }

            save_name = 'ANT/Design1_2'
            directory = '780_150_thickness'
            d1 = Workflow(save_name, directory)
            d1.general_setup(mldx=0.15, mldy=0.15, mrdx=0.15, mrdy=0.15, ddx=0.15, ddy=0.15,
                                ml_lattice=0.3, mr_lattice=0.31, defect_lattice=0.28,
                                width=0.53, thickness=thickness, num_cells=n_cells,
                                wavelength=wavelength, run_time=5e-12)
            c = d1.cavity
        elif class_name == "a20":   # 34
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       34,
                "N_right_mirror": 40,
                "N_right_taper":   1,
            }

            save_name = 'ANT/Design2'
            directory = '780_150_thickness'
            d1 = Workflow(save_name, folder, directory)
            d1.basic_setup(dx=0.14, dy=0.14,
                            mirror_lattice=0.34, defect_lattice=0.3,
                            width=0.38, thickness=thickness, num_cells=n_cells,
                            wavelength=wavelength, run_time=5e-12)
            c = d1.cavity
        elif class_name == "a21":   # 36
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       36,
                "N_right_mirror": 40,
                "N_right_taper":   1,
            }

            save_name = 'Design2_1'
            directory = '780_150_thickness'
            d1 = Workflow(save_name, folder, directory)
            d1.vary_lattice(dx=0.14, dy=0.14,
                            ml_lattice=0.31, mr_lattice=0.31, defect_lattice=0.28,
                            width=0.5, thickness=thickness, num_cells=n_cells,
                            wavelength=wavelength, run_time=5e-12)
            c = d1.cavity
        elif class_name == "a31":   # 41
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       41,
                "N_right_mirror": 40,
                "N_right_taper":   1,
            }

            save_name = 'ANT/Design3_1'
            directory = '780_150_thickness'
            d1 = Workflow(save_name, folder, directory)
            d1.basic_setup(dx=0.13, dy=0.13,
                            mirror_lattice=0.33, defect_lattice=0.3,
                            width=0.39, thickness=thickness, num_cells=n_cells,
                            wavelength=wavelength, run_time=5e-12)
            c = d1.cavity
        elif class_name == "a33":   # 42
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       42,
                "N_right_mirror": 40,
                "N_right_taper":   1,
            }

            save_name = 'ANT/Design3_3'
            directory = '780_150_thickness'
            d1 = Workflow(save_name, folder, directory)
            d1.vary_lattice(dx=0.13, dy=0.13,
                            ml_lattice=0.305, mr_lattice=0.305, defect_lattice=0.28,
                            width=0.5, thickness=thickness, num_cells=n_cells,
                            wavelength=wavelength, run_time=5e-12)

            c = d1.cavity
        elif class_name == "a41":   # 41
            n_cells = {
                "N_left_taper":    5,
                "N_left_mirror":   1,
                "N_defect":       40,
                "N_right_mirror": 40,
                "N_right_taper":   1,
            }

            save_name = 'ANT/Design4_1'
            directory = '780_150_thickness'
            d1 = Workflow(save_name, directory)
            d1.vary_lattice(dx=0.125, dy=0.125,
                            ml_lattice=0.31, mr_lattice=0.32, defect_lattice=0.29,
                            width=0.43, thickness=thickness, num_cells=n_cells,
                            wavelength=wavelength, run_time=1e-11)

            c = d1.cavity
        else:
            raise ValueError(
                f"get_modified_cavity: unknown class_name {class_name!r}; expected one of "
                "3, 4, 5, 6, 8, 9, A, B (old formalism) or s1, s2, a<>, ... (new)")

    return c.render_gdsfactory(name=name, **kwargs)

def _cavity_resolution_test_cav(holes, width, gaps, name="cavity_test", layer=(1, 0)):
    """One beam whose cells sweep hole size against gap, for a resolution test.

    Parameters
    ----------
    holes : array
        Hole sizes, in microns; those wider than *width* are dropped.
    width : float
        Waveguide width, in microns.
    gaps : float or array
        Gap between holes, in microns. An array is meshgridded with `holes`, so the
        single cavity sweeps every hole size once per gap value (gaps vary fastest).
    layer : tuple, optional
        GDS layer for the cavity.

    Returns
    -------
    gf.Component
        The rendered beam.
    np.ndarray
        The x position starting each hole-size group.
    """
    holes1 = holes[holes < width]

    # meshgrid holes against gaps, then flatten into one linear beam
    gaps1 = np.atleast_1d(gaps)
    holes_, gaps_ = np.meshgrid(holes1, gaps1, indexing="ij")
    holes_, gaps_ = holes_.ravel(), gaps_.ravel()

    period = holes_ + gaps_
    period_ = period - np.concatenate(([0], np.diff(period))) / 2
    x = np.cumsum(period_)

    xx = x[::len(gaps1)]

    cav = Cavity()
    cav.beam_layout["positions"] = x
    cav.beam_layout["lattice"] = period
    cav.beam_layout["hole_params"] = np.vstack((holes_, holes_)).T
    cav.context["width"] = width
    cav.context["geometry"] = "ellipse"

    cav.n_cells = {
        "N_left_taper":   0,
        "N_left_mirror":  0,
        "N_defect":       len(x),
        "N_right_mirror": 0,
        "N_right_taper":  0,
    }

    return cav.render_gdsfactory(
        name=name, layer=layer, label_layer=(1, 1)
    ), xx

@gf.cell
def cavity_resolution_test():
    """Litho resolution test: one beam per waveguide width, each sweeping hole size
    against gap, with numbered tick marks along the sweep."""
    c = gf.Component()

    X = np.arange(6) * 10 + 10
    W = [.3, .4, .5, .6, .7, .8]
    G = np.arange(18) * .02

    # Test 45 um long?
    dh = .02
    H = np.arange(dh, .4+dh, dh)

    layer = (2, 1)
    z = 100

    for x, w in zip(X, W):
        code = f"w={w:.2f}"

        cav, xx = _cavity_resolution_test_cav(
            H, w, G, name=code, layer=layer # {name}
        )
        tg = 3.
        tl = .5
        tw = 0.2
        iii = 0
        jjj = 0
        for xxx in xx:
            for s in [-1,]:
                cav.add_polygon(
                    [
                        [xxx-tw/2, s*(tg)],
                        [xxx+tw/2, s*(tg)],
                        [xxx+tw/2, s*(tg+tl)],
                        [xxx-tw/2, s*(tg+tl)]
                    ],
                    layer=layer
                )
                if iii % 2 == 0:
                    cav.add_ref(
                        text(str(jjj), size=2, layer=layer, justify="center")
                    ).move((xxx, -6))
                    jjj += 1
                iii += 1

        c.add_ref(cav).move((float(z), float(x)))

        c.add_ref(
            text(code, size=2, layer=layer, justify="center")
        ).move((z-10, float(x)-1))

    return c

@gf.cell
def make_taper(w_max=.8, w_min=.2, length=10, extend=0, layer=(1, 0)):
    """Quadratic taper between two waveguide widths.

    Parameters
    ----------
    w_max, w_min : float
        Waveguide width, in microns, at the wide and narrow ends.
    length : float
        Taper length, in microns.
    extend : float
        Extra length of the ``w_min`` width prepended before the taper, in microns,
        clipped flat rather than continuing the quadratic.

    Returns
    -------
    gf.Component
        Ports ``freespace`` (narrow end) and ``waveguide`` (wide end).
    """
    c = gf.Component()

    if length <= 0:
        raise ValueError(f"make_taper: length must be positive, got {length:g} um")
    dx = 1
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
def edge_cavity(cavity_spec=get_modified_cavity, layer=(1, 0), waveguide_x=100, taper_x=30, flip_cavity=True):
    """One cavity between a free-space taper (east) and a bus waveguide (west).

    Parameters
    ----------
    cavity_spec : callable, optional
        Factory called with ``layer``/``label_layer``; ``None`` draws a plain straight
        of ``waveguide_x`` instead -- the marker :func:`cavity_bank` puts above and
        below its stack.
    waveguide_x, taper_x : float
        Bus and taper extents, in microns; the taper stays on the east side and ends
        at ``taper_x``.
    flip_cavity : bool
        Turn the cavity end-for-end so the other mirror faces the taper.

    Returns
    -------
    gf.Component
        Ports ``freespace``/``waveguide`` as in :func:`make_taper`, or none when
        *cavity_spec* is ``None``.
    """
    c = gf.Component()

    if cavity_spec is None:
        width = 0.5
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
        cav = c.add_ref(cavity_spec(layer=layer, label_layer=(layer[0], layer[1]+1)))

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

        c.add_port(
            name="freespace",
            center=(taper_x, 0),
            width=taper.ports["freespace"].width,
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
def cavity_bank(cavity_spec=get_modified_cavity, edge_mapping_spec=edge_cavity, layer=(1, 0), dy=10, N=9, name="", center_markers=True):
    """A column of ``N`` cavities on a ``dy`` pitch, sweeping ``period_perturb``.

    The sweep runs ``period_perturb`` up from ``-N//2`` -- symmetric about zero for odd
    ``N``, half a step low for even -- and an HF undercut window is drawn over the whole
    bank.  A ``cavity_spec`` on an ``s*``/``a*`` class ignores it, leaving ``N`` identical
    cavities on the pitch.

    Parameters
    ----------
    cavity_spec : callable
        Cavity factory (:func:`get_modified_cavity` by default).
    edge_mapping_spec : callable
        Wraps each cavity with its taper and bus waveguide.
    dy : float
        Column pitch, in microns.
    name : str
        Written beside the column as a rotated GDS label.
    center_markers : bool
        Bracket the column with plain straights.

    Returns
    -------
    gf.Component
        Each cavity's bus end, exposed as ``cavity_{i}``.
    """
    c = gf.Component()

    # _index2hex names a class in one hex digit, so the sweep bottoms out at -6.
    if N > 13:
        raise ValueError(
            f"cavity_bank: N={N} sweeps period_perturb below the -6 that "
            "_index2hex can name; use N <= 13")
    NN = np.arange(N) - (N-1)/2

    # Main cavities
    this_cav = None
    for i, y in enumerate(NN):
        cav = partial(cavity_spec, period_perturb=i-N//2, layer=layer, label_layer=(layer[0], layer[1]+1))
        edge_cav = edge_mapping_spec(cavity_spec=cav, layer=layer)

        this_cav = c.add_ref(edge_cav)
        this_cav.move((0, y*dy))
        c.add_port(
            name=f"cavity_{i}",
            center=this_cav.ports["waveguide"].center,
            width=this_cav.ports["waveguide"].width,
            orientation=180,
            layer=layer,
        )

    # Markers above and below
    if center_markers:
        marker_straight = edge_mapping_spec(cavity_spec=None, layer=layer)
        for i in [-(N-1)/2-1, (N-1)/2+1]:
            c.add_ref(marker_straight).move((0, i*dy))

    # Label on the gds with 20 um tall letters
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



@gf.cell
def edge_couplers(coupler=partial(make_taper, length=300), N=9, pitch=127):
    """Column of ``N`` edge couplers on a fiber-array ``pitch``, exposed as ``coupler_{i}``."""
    c = gf.Component()

    for i, y in enumerate(np.arange(-(N-1)/2*pitch, (N-1)/2*pitch+1, pitch)):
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
    """A `cavity_bank` routed out to an `edge_couplers` column, one guide per cavity."""
    c = gf.Component()

    bref = c.add_ref(bank(edge_mapping_spec=partial(edge_cavity, flip_cavity=False, taper_x=40), N=N, name="")).move(bank_shift)
    cref = c.add_ref(coupler(N=N)).move(coupler_shift)

    for i in range(N):
        begin_port = bref.ports[f"cavity_{i}"]
        end_port = cref.ports[f"coupler_{i}"]

        begin_port2 = begin_port.extend(
            distance=100,
            new_width=end_port.width,
            add_to_component=c,
        )

        mid_port = begin_port2.extend(
            distance=bank_shift[0] - coupler_shift[0] - 500-100,
            add_to_component=c,
        )

        dport = np.array(mid_port.center) - np.array(end_port.center)
        dport[0] -= 200
        dport_orientation = np.arctan2(dport[1], dport[0]) * 180 / np.pi - 180

        j = i

        if coupler_shift[1] > 0:
            j = N - 1 - i

        mid_port2 = mid_port.bend_towards(
            orientation=dport_orientation,
            add_to_component=c,
            bend=partial(gf.components.bend_euler_all_angle, radius=100+j*10, p=.1)
        )

        connect(
            mid_port2,
            end_port,
            bend=partial(gf.components.bend_euler_all_angle, radius=100, p=.1),
        add_to_component=c,
        )

    return c

@gf.cell
def grating_test(cavity=get_modified_cavity, grating=grating, dx=180, dy=30, name=""):
    """One cavity read out through a grating coupler at each end; ``cavity=None`` draws
    the pair of gratings alone, labeled with ``name``."""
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
        left = gf.port.Port(center=(0, 0), width=width, orientation=180, layer=gf.get_layer((1, 0)))
        right = gf.port.Port(center=(0, 0), width=width, orientation=0, layer=gf.get_layer((1, 0)))

        c.add_label(
            text=name,
            position=(0, 0),
            layer=(1, 2),
        )

    g1 = c.add_ref_off_grid(grating(layer=(1, 0), width=width)).rotate(135).move((-dx/2, dy))
    g2 = c.add_ref_off_grid(grating(layer=(1, 0), width=width)).rotate(45).move((dx/2, dy))

    R = 40

    connect(
        left,
        g1.ports["o1"], taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=.1),
        add_to_component=c,
    )
    connect(
        right,
        g2.ports["o1"], taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=.1),
        add_to_component=c,
    )

    return c

@gf.cell
def thru_waveguide(length=4700):
    """Straight guide of ``length`` between two edge-coupler tapers, as a loss reference."""
    c = gf.Component()

    ec = make_taper(length=300, extend=40)

    e1 = c.add_ref(ec).move((-length/2+300, 0))
    e2 = c.add_ref(ec).rotate(180).move((length/2-300, 0))

    connect(
        e1.ports["waveguide"],
        e2.ports["waveguide"],
        add_to_component=c,
    )

    return c