"""
Photonic-crystal nanobeam cavities and the banks that sweep them.

:func:`get_modified_cavity` picks one of a set of hardcoded cavity designs and
perturbs it along three independent axes -- coupling, dilation and period --
each an integer step; :func:`edge_cavity` gives one cavity a free-space taper
and a bus waveguide, and :func:`cavity_bank` stacks a sweep of them.

The cavity geometry itself comes from ``cavitypipeline`` (``Cavity`` for the
older parameter set, ``Workflow`` for the newer one) and is rendered to a
``gf.Component`` by ``Cavity.render_gdsfactory``; ``tidy3d`` supplies the
physical constants.  Neither is a declared dependency of this package, so this
module does not import in a stock environment.
"""
import numpy as np
from functools import partial

from layout.core.text import text

from cavitypipeline.cavity import Cavity
from cavitypipeline.workflow import Workflow

import gdsfactory as gf
gf.gpdk.PDK.activate()

import tidy3d as td


# Per-step size of the period (normalized fraction) and dilation (µm) perturbations.
period_perturb_norm = .01
dilation_perturb_um = .01


def _index2hex(index):
    """A perturbation index as one hex digit, negatives counting down from ``F``.

    ``F`` is -1, ``E`` is -2 and so on, so a three-axis perturbation names a
    cavity class in three characters.
    """
    if not isinstance(index, int):
        raise ValueError("Index must be an integer")
    if index < -6 or index > 10:
        raise ValueError("Index must be between -6 and 10")

    if index < 0:
        return hex(int(16 + index))[2:].upper()
    else:
        return hex(int(index))[2:].upper()

def _as_params(p):
    """Normalise a {lattice, hole_params} dict to the array form Cavity expects."""
    return {"lattice": float(p["lattice"]),
            "hole_params": np.asarray(p["hole_params"], dtype=float)}

def _get_class_name(class_name="A", coupling_perturb=0, dilation_perturb=0, period_perturb=0):
    """``class_name`` followed by one hex digit per perturbation axis."""
    return class_name + _index2hex(coupling_perturb) + _index2hex(dilation_perturb) + _index2hex(period_perturb)

def get_modified_cavity(class_name="3", coupling_perturb=0, dilation_perturb=0, period_perturb=0, location="", **kwargs):
    r"""One of the hardcoded cavity designs, perturbed along three axes.

    ``class_name`` selects the design; the numbered classes carry a full
    hole-by-hole parameter set (mirror, defect and linear-taper lattices, hole
    sizes and counts) built here, while ``s1``/``s2`` hand a shorter
    description to ``Workflow`` instead.  Each perturbation is an integer step:

    * ``coupling_perturb`` -- adds ``p**2`` holes to the left mirror, so a
      larger magnitude means weaker outcoupling on that side;
    * ``dilation_perturb`` -- widens the beam by ``p * dilation_perturb_um``
      and shrinks every hole by the same amount, following the litho bias;
    * ``period_perturb`` -- scales every lattice constant by
      ``1 + p * period_perturb_norm``.

    The three indices become one hex digit each (:func:`_index2hex`), so the
    rendered cell is named ``location`` + class + three characters.  Remaining
    ``**kwargs`` go to ``Cavity.render_gdsfactory`` (``layer``, ``label_layer``).
    """
    name = location + _get_class_name(
        class_name=class_name,
        coupling_perturb=coupling_perturb,
        dilation_perturb=dilation_perturb,
        period_perturb=period_perturb
    )
    c0 = td.constants.C_0

    if class_name in ["3", "4", "5", "6", "8", "9"]: # Old formalism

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
            n_tapered       = 40       # defect taper holes (odd -> includes centre hole)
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
            n_tapered       = 40       # defect taper holes (odd -> includes centre hole)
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
            n_tapered       = 30       # defect taper holes (odd -> includes centre hole)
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
            n_tapered       = 25       # defect taper holes (odd -> includes centre hole)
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
            n_tapered       = 20       # defect taper holes (odd -> includes centre hole)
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
            n_tapered       = 30       # defect taper holes (odd -> includes centre hole)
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

        # The linear tapers are the outermost sections, interpolating from
        # their adjacent mirror out to these params.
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
        else:
            raise ValueError(
                f"get_modified_cavity: unknown class_name {class_name!r}; expected one of "
                "3, 4, 5, 6, 8, 9 (old formalism) or s1, s2 (new)")

    return c.render_gdsfactory(name=name, **kwargs)


@gf.cell
def make_taper(w_max=.8, w_min=.2, length=10, extend=0, layer=(1, 0)):
    """Quadratic taper from ``w_min`` to ``w_max`` over ``length``.

    ``extend`` prepends that much more of the ``w_min`` tip, which is clipped
    flat rather than continuing the quadratic.  ``freespace`` is the narrow end
    and ``waveguide`` the wide one.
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

    ``cavity_spec`` is a factory called with ``layer``/``label_layer``, and
    ``cavity_spec=None`` draws a plain straight of ``waveguide_x`` instead -- the
    marker :func:`cavity_bank` puts above and below its stack.  ``flip_cavity``
    turns the cavity end-for-end so the other mirror faces the taper; the taper
    stays on the east side either way, ending at ``taper_x``.  Exposes the same
    ``freespace``/``waveguide`` ports as :func:`make_taper`.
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

    ``cavity_spec`` is a factory (:func:`get_modified_cavity` by default) that
    ``edge_mapping_spec`` wraps with its taper and bus waveguide; the sweep runs
    ``period_perturb`` symmetrically about zero.  ``center_markers`` brackets
    the column with plain straights, ``name`` writes a rotated GDS label beside
    it, and an HF undercut window is drawn over the whole bank.  Each cavity's
    bus end is exposed as ``cavity_{i}``.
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
