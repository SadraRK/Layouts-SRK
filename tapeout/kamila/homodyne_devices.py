r"""
Homodyne test devices around a photonic-crystal cavity, to place in any mask script.

* :func:`homodyne_unbal` -- the unbalanced device: an 80:20 splitter, a 5 cm LO delay coil, a
  50:50 tap into a reflection-mode cavity and a 50:50 combiner (from 261118_homo_unbal).
* :func:`homodyne_bal` -- the balanced device: a 50:50 Michelson with the cavity in one arm
  and a plain mirror made from its back end in the other, a tap before each and a 50:50
  combiner for the balanced pair (from 261118_homo_bal).

Both take ``design``, the photonic-crystal cavity to use, named as in
tapeout/ichr/2603_phc_sin_250.py -- e.g. ``"g3000"``, ``"g4000"``, ``"g3F10"`` (see
:func:`parse_design` and :data:`CAVITY_CLASSES`). Everything is on the 250 nm SiN / SiO2
stack at 1324 nm (``sin250/cladSiO2`` in the PDK)::

    import os, sys
    sys.path.append("/path/to/layout/tapeout/kamila")  # this folder
    from homodyne_devices import homodyne_bal, homodyne_unbal

    c = gf.Component("TOP")
    c.add_ref(homodyne_bal(design="g4000"))
    c.add_ref(homodyne_unbal(design="g3000")).move((2000, 0))

Needs only this repo (``pip install -e .`` at its root) and gdsfactory 9: the cavity
geometry is ported in from cavitypipeline, so neither it nor tidy3d is required.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(_HERE, "..", "..")))
import copy
import functools
import re
from functools import partial

import gdsfactory as gf
import numpy as np
from kfactory import kdb

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.routing import connect, route0
from layout.core.text import text
from layout.devices.coils import coiled
from layout.pdk import _draw_ribbons, load_component, load_element

gf.gpdk.PDK.activate()

# 250 nm SiN, fully etched, SiO2 above and below -- the stack the cavity was designed for.
TECH = "sin250/cladSiO2"

# Inverse-designed grating at the cavity wavelength, 200 nm minimum feature (fiber_angle -8 deg).
grating_spec = partial(load_component, TECH, "gc_1324nm_invdes_f200")

# Magic-width 50:50 directional coupler for this stack, 1324 nm, designed with R = 80 um fans.
COUPLER_STEM = "dc_1324nm_magic_f498_TE"
coupler_5050_spec = partial(load_component, TECH, COUPLER_STEM)

# Waveguide width everywhere a guide is drawn here: the coupler's (magic) port width.
WG_WIDTH = coupler_5050_spec().ports["o1"].width


# --- Couplers ----------------------------------------------------------------------------------


@gf.cell
def coupler_stretched(pdk_name=TECH, stem=COUPLER_STEM, cross=0.2):
    """A PDK magic-width coupler with its straight section lengthened to a target cross ratio.

    The element's own ``design`` gives the supermode index split ``Dn`` and the cross-section
    length ``L_c_xsec`` that makes it 50:50 (straight ``L_c`` plus what the fan-in/out
    contributes). Coupled-mode theory, ``cross = sin^2(pi * Dn * L_eff / wavelength)``, then
    gives the extra straight length. The fans alone already exceed some small ratios (~45%
    for the SiN 1324 nm element), so those use the next branch: past full transfer and back down.

    This is an analytic estimate from the 50:50 design -- simulate or sweep it before trusting
    the ratio.

    Parameters
    ----------
    cross : float
        Target cross-coupled power fraction (``o1 -> o3`` / ``o2 -> o4``). ``0.2`` makes the
        bar port carry 80%.
    """
    data = load_element(pdk_name, stem)
    design, wavelength = data["design"], data["wavelength"][0]
    dn, l_c, l_xsec = design["Dn"], design["L_c"], design["L_c_xsec"]

    phase = np.arcsin(np.sqrt(cross))
    l_eff = wavelength * phase / (np.pi * dn)
    if l_eff < l_xsec - l_c:  # shorter than the fans alone: take the next branch
        l_eff = wavelength * (np.pi - phase) / (np.pi * dn)
    extra = l_eff - l_xsec

    # Rows east of the center move east; the guides are straight and parallel there, so the
    # gap the move opens is drawn as a straight. Recentered on the origin.
    ribbons = copy.deepcopy(data["geometry"]["ribbons"])
    for ribbon in ribbons:
        xyw = np.asarray(ribbon["xyw"], dtype=float)
        xyw[xyw[:, 0] > 0, 0] += extra
        xyw[:, 0] -= extra / 2
        ribbon["xyw"] = xyw.tolist()
    c = _draw_ribbons(ribbons, stem)
    c.info["cross"] = float(cross)
    c.info["extra_length"] = float(extra)
    return c


coupler_8020_spec = partial(coupler_stretched, cross=0.2)


# --- Absorber ---------------------------------------------------------------------------


@gf.cell
def absorber(width=WG_WIDTH, length=100, tip_width=0.1, layer=Layers.wg):
    """Adiabatic taper to a narrow tip: the mode leaks out instead of reflecting.

    Port ``o1`` at the origin facing west; the taper runs east.
    """
    c = gf.Component()
    c.add_polygon(
        [(0, width / 2), (length, tip_width / 2), (length, -tip_width / 2), (0, -width / 2)],
        layer=layer,
    )
    c.add_port("o1", center=(0, 0), width=width, orientation=180, layer=layer)
    return c


# --- Photonic-crystal cavities, by design name -------------------------------------------------
#
# Design names follow tapeout/ichr/2603_phc_sin_250.py: an optional location prefix, a class,
# then three perturbation digits -- coupling, dilation, period. "g3000" is location "g",
# class 3, unperturbed; "g3F10" is class 3 with coupling -1, dilation +1, period 0. Digits
# 0-9 are 0..9 and A-F are -6..-1 ("F" is -1, "E" is -2).

#: Base geometry of each cavity class (from 2603_phc_sin_250), all at 1324 nm in 250 nm SiN,
#: in microns: beam width; (lattice, hole) of the mirrors, of the defect center, and the
#: lattice of the left linear taper (its holes 0.1, the right taper's 0.01); hole counts.
CAVITY_CLASSES = {
    "3": dict(
        width=0.7,
        mirror=(0.6, 0.35),
        defect=(0.54, 0.35),
        taper=0.498,
        n_mirrors_left=1,
        n_mirrors_right=40,
        n_tapered=40,
    ),
    "4": dict(
        width=0.7,
        mirror=(0.6, 0.35),
        defect=(0.54, 0.35),
        taper=0.498,
        n_mirrors_left=1,
        n_mirrors_right=50,
        n_tapered=30,
    ),
    "5": dict(
        width=0.6,
        mirror=(0.6, 0.3),
        defect=(0.55, 0.3),
        taper=0.52,
        n_mirrors_left=5,
        n_mirrors_right=50,
        n_tapered=25,
    ),
    "6": dict(
        width=0.6,
        mirror=(0.57, 0.2),
        defect=(0.52, 0.2),
        taper=0.525,
        n_mirrors_left=10,
        n_mirrors_right=40,
        n_tapered=40,
    ),
    "8": dict(
        width=1.0,
        mirror=(0.5, 0.25),
        defect=(0.47, 0.25),
        taper=0.48,
        n_mirrors_left=10,
        n_mirrors_right=60,
        n_tapered=20,
    ),
    "9": dict(
        width=0.75,
        mirror=(0.55, 0.25),
        defect=(0.52, 0.3),
        taper=0.48,
        n_mirrors_left=10,
        n_mirrors_right=50,
        n_tapered=30,
    ),
}
CAVITY_WAVELENGTH = 1.324  # um, the design wavelength (for reference; not used in the geometry)
PERIOD_STEP = 0.01  # fractional change of every lattice constant per period step
DILATION_STEP = 0.01  # um added to the beam width, and taken off every hole, per dilation step

_DESIGN = re.compile(r"(?P<location>[a-z]*)(?P<cls>[0-9A-Z])(?P<digits>[0-9A-F]{3})")


def parse_design(design):
    """Split a cavity design name into its location, class and perturbation steps.

    Raises
    ------
    ValueError
        If the name breaks the scheme, or names a class not in :data:`CAVITY_CLASSES`.
    """
    match = _DESIGN.fullmatch(design)
    if match is None:
        raise ValueError(
            f"Cavity design {design!r} is not <location><class><3 hex digits>, e.g. 'g3000'."
        )
    if match["cls"] not in CAVITY_CLASSES:
        raise ValueError(
            f"Cavity design {design!r}: no class {match['cls']!r}; "
            f"known classes are {', '.join(sorted(CAVITY_CLASSES))}."
        )
    steps = [int(d, 16) - 16 if int(d, 16) >= 10 else int(d, 16) for d in match["digits"]]
    return {
        "location": match["location"],
        "cls": match["cls"],
        **dict(zip(("coupling", "dilation", "period"), steps)),
    }


# The hole layout below is ported from cavitypipeline (Tapeouts/TAPEOUT_0326: cavities.py's
# Cavity_Tidy.generate_beam_layout and Cavity's path helpers, and mirrors.py's render_mirror),
# keeping only the geometry, so this file needs neither cavitypipeline nor tidy3d.


def _smooth_step(mirror, center, index, n_tapered):
    """Hermite smooth-step from ``center`` (index 0) to ``mirror`` (half the taper away)."""
    x = index / (n_tapered // 2)
    blend = 2 * x**3 - 3 * x**2 + 1
    return (
        np.asarray(mirror, dtype=float)
        - (np.asarray(mirror, dtype=float) - np.asarray(center, dtype=float)) * blend
    )


def _taper_half(n_tapered, mirror_lattice, center_lattice, mirror_holes, center_holes):
    """One half of the defect taper: lattices, hole-center positions and holes, center outward."""
    indices = np.arange(1, n_tapered // 2 + 1)
    lattices = np.array(
        [_smooth_step(mirror_lattice, center_lattice, i, n_tapered) for i in indices]
    )
    holes = np.atleast_2d(
        np.array([_smooth_step(mirror_holes, center_holes, i, n_tapered) for i in indices])
    )
    return lattices, np.cumsum(lattices) - lattices / 2, holes


def _beam_layout(
    n_left,
    n_right,
    n_tapered,
    n_lt_left,
    n_lt_right,
    mirror_left,
    mirror_right,
    center,
    lt_left,
    lt_right,
    central_cavity=0.0,
):
    """Every hole's center, lattice constant and (hx, hy), left to right.

    Each of ``mirror_left``, ``mirror_right``, ``center``, ``lt_left`` and ``lt_right`` is
    ``(lattice, [hx, hy])``. Order, left to right: linear taper, left mirrors, defect taper,
    right mirrors, linear taper. Ported from cavitypipeline's ``generate_beam_layout``.
    """
    (lat_l, par_l), (lat_r, par_r), (lat_c, par_c) = (
        (float(a), np.asarray(h, dtype=float)) for a, h in (mirror_left, mirror_right, center)
    )
    right_lat, left_lat = np.full(n_right, lat_r), np.full(n_left, lat_l)
    right_par, left_par = np.tile(par_r, (n_right, 1)), np.tile(par_l, (n_left, 1))

    if n_tapered == 0:
        right_pos = np.arange(1, n_right + 1) * lat_r
        left_pos = np.arange(1, n_left + 1) * lat_l
        pos = np.concatenate([-left_pos[::-1], right_pos])
        lat = np.concatenate([left_lat[::-1], right_lat])
        par = np.concatenate([left_par[::-1], right_par])
    else:
        r_lat, r_pos, r_par = _taper_half(n_tapered, lat_r, lat_c, par_r, par_c)
        l_lat, l_pos, l_par = _taper_half(n_tapered, lat_l, lat_c, par_l, par_c)
        if n_tapered % 2:
            r_pos = r_pos + lat_c / 2
            l_pos = -(l_pos + lat_c / 2)
            t_pos = np.concatenate([l_pos[::-1], [0.0], r_pos])
            t_lat = np.concatenate([l_lat[::-1], [lat_c], r_lat])
            t_par = np.concatenate([l_par[::-1], np.atleast_2d(par_c), r_par])
        else:
            r_pos = r_pos + central_cavity / 2
            l_pos = -(l_pos + central_cavity / 2)
            t_pos = np.concatenate([l_pos[::-1], r_pos])
            t_lat = np.concatenate([l_lat[::-1], r_lat])
            t_par = np.concatenate([l_par[::-1], r_par])

        if n_right > 0:
            # Grouped as in cavitypipeline, so the floats (and the 1 nm grid) match exactly.
            right_pos = t_pos[-1] + ((t_lat[-1] + lat_r) / 2 + np.arange(n_right) * lat_r)
        else:
            right_pos = np.array([])
        if n_left > 0:
            left_pos = t_pos[0] - ((t_lat[0] + lat_l) / 2 + np.arange(n_left) * lat_l)
        else:
            left_pos = np.array([])
        pos = np.concatenate([left_pos[::-1], t_pos, right_pos])
        lat = np.concatenate([left_lat[::-1], t_lat, right_lat])
        par = np.concatenate([left_par[::-1], t_par, right_par])
    order = np.argsort(pos)
    pos, lat, par = pos[order], lat[order], par[order]

    def linear_taper(n, mirror_lat, mirror_par, target, edge_pos, edge_lat, step):
        """``n`` holes ramping from the mirror cell to ``target``, stepping out by ``step``."""
        if n == 0:
            return np.array([]), np.array([]), np.empty((0, par.shape[1]))
        t = np.linspace(0, 1, n)
        t_lat = mirror_lat + t * (float(target[0]) - mirror_lat)
        t_par = np.array(
            [mirror_par + ti * (np.asarray(target[1], dtype=float) - mirror_par) for ti in t]
        )
        t_pos = np.zeros(n)
        t_pos[0] = edge_pos + step * (edge_lat + t_lat[0]) / 2
        for i in range(1, n):
            t_pos[i] = t_pos[i - 1] + step * (t_lat[i] + t_lat[i - 1]) / 2
        return t_pos, t_lat, t_par

    ll_pos, ll_lat, ll_par = linear_taper(n_lt_left, lat_l, par_l, lt_left, pos[0], lat[0], -1)
    lr_pos, lr_lat, lr_par = linear_taper(n_lt_right, lat_r, par_r, lt_right, pos[-1], lat[-1], +1)
    positions = np.concatenate([ll_pos[::-1], pos, lr_pos])
    lattices = np.concatenate([ll_lat[::-1], lat, lr_lat])
    holes = np.concatenate([ll_par[::-1], par, lr_par])
    order = np.argsort(positions)
    return positions[order], lattices[order], holes[order]


class _Beam:
    """A nanobeam's cells: per-cell ``period``, ``width``, ``hx`` and ``hy`` in ``path``.

    The geometry half of cavitypipeline's ``Cavity``: ``get_path_x`` and ``get_mirror`` as
    there, with the cells counted by region in ``n_mirrors``.
    """

    def __init__(self, lattices, holes, width, n_mirrors):
        n = len(lattices)
        self.path = {
            "period": np.asarray(lattices, dtype=float),
            "width": np.full(n, float(width)),
            "hx": np.asarray(holes)[:, 0].astype(float),
            "hy": np.asarray(holes)[:, 1].astype(float),
        }
        self.n_mirrors = n_mirrors

    def __len__(self):
        return len(self.path["period"])

    def get_mirror(self, index):
        """Cell ``index``'s width, period, hx, hy, and its ends' widths (averaged with neighbours)."""
        p = {k: float(self.path[k][index]) for k in ("width", "period", "hx", "hy")}
        w = self.path["width"]
        p["width_left"] = p["width"] if index == 0 else float(p["width"] + w[index - 1]) / 2
        p["width_right"] = (
            p["width"] if index == len(self) - 1 else float(p["width"] + w[index + 1]) / 2
        )
        return p

    def get_path_x(self, edge=0):
        """Cell centers (``edge`` -1/+1 for their left/right ends), centered on the defect."""
        period = self.path["period"]
        x = np.concatenate(([0], np.cumsum(period[1:] + period[:-1]) / 2))
        m = self.n_mirrors
        di = m["left_taper"] + m["left"] + m["defect"] // 2
        x = x - (x[di] if m["defect"] % 2 else (x[di - 1] + x[di]) / 2)
        return x + edge * period / 2


def _cell_polygon(p):
    """One cell: the beam segment, its ends' widths averaged with its neighbours', and its
    elliptical hole (``hx`` by ``hy``) traced into it as one keyhole polygon. Ported from
    cavitypipeline's ``render_mirror``.
    """
    if p["hx"] <= 0 or p["hy"] <= 0:
        raise ValueError("Hole sizes must be positive.")
    if p["hx"] > p["period"]:
        raise ValueError("Hole size hx cannot exceed the cell's period.")
    if p["hy"] > p["width"]:
        raise ValueError("Hole size hy cannot exceed the beam width.")
    theta = np.linspace(0, 2 * np.pi, 50, endpoint=True)
    hole_x, hole_y = p["hx"] / 2 * np.sin(theta), p["hy"] / 2 * np.cos(theta)
    sy0, sy1, sy2 = (
        p.get("width_left", p["width"]) / 2,
        p["width"] / 2,
        p.get("width_right", p["width"]) / 2,
    )
    sx = p["period"] / 2
    square_x = np.array([0, sx, sx, 0, -sx, -sx, 0])
    square_y = np.array([sy1, sy2, -sy2, -sy1, -sy0, sy0, sy1])
    return np.column_stack(
        (np.concatenate([-square_x, hole_x]), np.concatenate([square_y, hole_y]))
    )


@functools.cache
def _cavity(design):
    """The nanobeam cells of a design name, perturbed as 2603_phc_sin_250 does.

    Coupling adds its square to the weak-side mirror's hole count; dilation widens the beam
    and shrinks every hole by ``DILATION_STEP`` per step; period scales every lattice
    constant by ``PERIOD_STEP`` per step. Five linear-taper holes lead into the weak side.
    """
    d = parse_design(design)
    base = CAVITY_CLASSES[d["cls"]]
    scale = 1 + d["period"] * PERIOD_STEP
    grow = d["dilation"] * DILATION_STEP

    def cells(lattice, hole):
        return lattice * scale, [hole - grow, hole - grow]

    n_left = max(base["n_mirrors_left"] + d["coupling"] ** 2, 0)
    n_lt_left, n_lt_right = 5, 0
    _, lattices, holes = _beam_layout(
        n_left,
        base["n_mirrors_right"],
        base["n_tapered"],
        n_lt_left,
        n_lt_right,
        cells(*base["mirror"]),
        cells(*base["mirror"]),
        cells(*base["defect"]),
        cells(base["taper"], 0.1),
        cells(base["taper"], 0.01),
    )
    n_mirrors = {
        "left_taper": n_lt_left,
        "left": n_left,
        "defect": base["n_tapered"],
        "right": base["n_mirrors_right"],
        "right_taper": n_lt_right,
    }
    return _Beam(lattices, holes, base["width"] + grow, n_mirrors)


def _mirror_cell(c, parameters, x, layer):
    """Draw one nanobeam cell (a beam period with its hole) centered at ``x``."""
    c.add_polygon(_cell_polygon(parameters) + np.array([x, 0.0]), layer=layer)


@gf.cell
def phc_cavity(design="g3000", layer=Layers.wg):
    """The photonic-crystal cavity named ``design``, drawn on ``layer``.

    Ports ``left`` (west, the weak-mirror side) and ``right`` (east, the strong back-end
    mirror). ``info["end_mirror"]`` holds the outermost back-end mirror cell's
    ``width``/``period``/``hx``/``hy``, and ``info["design"]`` the design name, which the
    devices placing it print beside it.
    """
    cav = _cavity(design)
    c = gf.Component()
    x = cav.get_path_x(edge=0)
    for i in range(len(cav)):
        _mirror_cell(c, cav.get_mirror(i), x[i], layer)

    period, width = cav.path["period"], cav.path["width"]
    c.add_port(
        "left",
        center=(x[0] - period[0] / 2, 0),
        width=float(width[0]),
        orientation=180,
        layer=layer,
    )
    c.add_port(
        "right",
        center=(x[-1] + period[-1] / 2, 0),
        width=float(width[-1]),
        orientation=0,
        layer=layer,
    )

    end = cav.get_mirror(len(cav) - 1)
    c.info["end_mirror"] = {k: float(end[k]) for k in ("width", "period", "hx", "hy")}
    c.info["design"] = design
    return c


@gf.cell
def phc_mirror(design="g3000", label="mirror", layer=Layers.wg):
    """A plain photonic-crystal mirror made from the back end of the cavity ``design``.

    Every cell of the cavity -- taper, defect and mirrors alike -- is replaced by its
    outermost back-end mirror cell (the same beam width, period and hole size), so it has the
    cavity's hole count but no defect: a uniform mirror with nothing to resonate. Ports
    ``left`` and ``right`` as in :func:`phc_cavity`; ``info["design"]`` is ``label``, printed
    beside it.
    """
    cav = _cavity(design)
    cell = cav.get_mirror(len(cav) - 1)
    period, width = float(cell["period"]), float(cell["width"])
    c = gf.Component()
    for i in range(len(cav)):
        _mirror_cell(c, cell, (i + 0.5) * period, layer)
    c.add_port("left", center=(0, 0), width=width, orientation=180, layer=layer)
    c.add_port("right", center=(len(cav) * period, 0), width=width, orientation=0, layer=layer)
    c.info["end_mirror"] = {k: float(cell[k]) for k in ("width", "period", "hx", "hy")}
    c.info["n_cells"] = len(cav)
    c.info["design"] = label
    return c


@gf.cell
def lo_mirror(cavity_spec=phc_cavity, n_periods=5, layer=Layers.wg):
    """``n_periods`` copies of the cavity's end-mirror cell, ports ``o1`` west and ``o2`` east."""
    m = cavity_spec().info["end_mirror"]
    c = gf.Component()
    for i in range(n_periods):
        _mirror_cell(c, m, (i + 0.5) * m["period"], layer)
    c.add_port("o1", center=(0, 0), width=m["width"], orientation=180, layer=layer)
    c.add_port(
        "o2", center=(n_periods * m["period"], 0), width=m["width"], orientation=0, layer=layer
    )
    return c


# --- Shared placement helpers ------------------------------------------------------------------


def _place(c, component, port, position, rotation=0):
    """Reference ``component`` rotated by ``rotation``, then moved so ``port`` lands on ``position``."""
    ref = c.add_ref_off_grid(component).rotate(rotation)
    ref.move(tuple(np.subtract(position, ref.ports[port].center)))
    return ref


def _teeth_center(grating):
    """Center of a grating's teeth in its own frame: midway from its feed taper's end to its far edge.

    Port ``o1`` is on the west and the teeth to the east; the feed taper is the polygon that
    starts at the port.
    """
    port_x = grating.ports["o1"].center[0]
    dbu = grating.kcl.dbu
    feed_end = max(
        p.bbox().right * dbu
        for polys in grating.get_polygons(by="tuple").values()
        for p in polys
        if abs(p.bbox().left * dbu - port_x) < 1e-3
    )
    return kdb.DPoint((feed_end + grating.dbbox().right) / 2, 0)


# --- Unbalanced device -----------------------------------------------------------------------


def _grating(c, grating_spec, rotation, heading, position, bend, center_x=None):
    """A grating whose port, once bent to ``heading``, lands on ``position``.

    The gratings keep their 45-degree fiber orientations; the one angled bend right at the
    grating turns the waveguide onto the axis-aligned grid. With ``center_x``, the grating
    instead slides along x so its teeth center sits there (``position`` then sets only y).

    Returns
    -------
    (numpy.ndarray, Port, kdb.DBox)
        The teeth center; the bent port (facing ``heading``, away from the grating) for the
        router to arrive at; and the bounding box of the grating with its bend.
    """
    grating = grating_spec()
    ref = c.add_ref_off_grid(grating).rotate(rotation)
    dry = ref.ports["o1"].bend_towards(heading, bend=bend)
    ref.move(tuple(np.subtract(position, dry.center)))
    center = ref.dcplx_trans * _teeth_center(grating)
    if center_x is not None:
        ref.move((center_x - center.x, 0))
        center = ref.dcplx_trans * _teeth_center(grating)
    bent = ref.ports["o1"].bend_towards(heading, bend=bend, add_to_component=c)
    box = ref.dbbox() + kdb.DBox(bent.center[0], bent.center[1], bent.center[0], bent.center[1])
    return np.array([center.x, center.y]), bent, box


def _grating_off_column(c, grating_spec, rotation, center, column, bend):
    """A grating with its teeth center at ``center``, fed up the vertical line ``x = column``.

    The feed leaves the column with one 45-degree bend and runs diagonally, along the
    grating's own axis, straight into it: the only angled piece is at the connection.
    Returns the port at the foot of that bend, facing south, for the router to arrive at.
    """
    grating = grating_spec()
    ref = c.add_ref_off_grid(grating).rotate(rotation)
    teeth = ref.dcplx_trans * _teeth_center(grating)
    ref.move((center[0] - teeth.x, center[1] - teeth.y))
    port = ref.ports["o1"]
    # Each micron of diagonal run moves the foot of the bend 1/sqrt(2) um across.
    run = (port.bend_towards(270, bend=bend).center[0] - column) * np.sqrt(2)
    if run < 0:
        raise ValueError(f"The grating at {center} sits {-run:.1f} um too far west of its feed.")
    if run > 0:
        port = port.extend(run, add_to_component=c)
    return port.bend_towards(270, bend=bend, add_to_component=c)


def _homodyne_unbal(
    coil_length,
    grating_spec,
    coupler_8020_spec,
    coupler_5050_spec,
    cavity_spec,
    absorber_spec,
    lo_coil_spec,
    lo_mirror_periods,
    grating_pitch,
    grating_height,
    g2_rise,
    lo_clearance,
    wrap_clearance,
    tap_depth,
    cavity_gap,
    absorber_gap,
    label_size,
    radius,
    taper_length,
    label,
):
    """One assembly of :func:`homodyne` with a ``coil_length`` LO coil; also its path lengths."""
    c = gf.Component()
    bend = partial(gf.components.bend_euler_all_angle, radius=radius, p=0.1)
    # One radius plus a hair: a corner placed at exactly one radius rounds the wrong way.
    turn = radius + 1
    drawn = {"add_to_component": c, "bend": bend}

    def route(port1, port2, **kwargs):
        """Manhattan route drawn into ``c``; returns its length."""
        r = connect(
            port1,
            port2,
            method="manhattan",
            bend=bend,
            radius=radius,
            taper_length=taper_length,
            **kwargs,
        )
        c.add_ref(r)
        return float(r.info["length"])

    # 80:20 splitter at the origin, fed on its east side: the bar (LO) leaves ul, the cross
    # (signal) leaves ll. Both arms leave west and go up, so the area under the couplers is
    # open to the south, and the unused lr turns down into an absorber pointing there.
    c82 = c.add_ref(coupler_8020_spec())
    dump82 = c82.ports["lr"].bend_south(**drawn)
    _place(c, absorber_spec(), "o1", dump82.center, rotation=-90)

    # G1 just east of the 80:20, one corner up from its ur input; G3 grating_pitch east of it
    # (teeth center to teeth center, same height), one corner up from the combiner's ul
    # output -- which fixes where the combiner goes.
    ur82 = c82.ports["ur"].center
    g1_center, g1, g1_box = _grating(
        c, grating_spec, 135, 270, (ur82[0] + turn, grating_height), bend
    )
    g3_center, g3, g3_box = _grating(
        c, grating_spec, 45, 270, (0, grating_height), bend, center_x=g1_center[0] + grating_pitch
    )
    c55_spec = coupler_5050_spec()
    c55 = c.add_ref(c55_spec).move((g3.center[0] + turn - c55_spec.ports["ul"].center[0], 0))

    # G2 directly above G3 (same teeth-center x, g2_rise higher). Its feed, from the
    # combiner's ll output, climbs the channel between G1's and G3's feeds (their gratings
    # lean away from it), then one 45-degree bend sends it diagonally into G2.
    channel = (g1.center[0] + g3.center[0]) / 2
    g2_center = g3_center + np.array([0.0, g2_rise])
    g2 = _grating_off_column(c, grating_spec, 45, g2_center, channel, bend)

    # 50:50 tap under the 80:20's ll corner turn. Rotated +90: lr top-right (in, from the
    # 80:20), ll bottom-right (through to the cavity), ur top-left (the cross-coupled return),
    # ul bottom-left (unused).
    ll82 = c82.ports["ll"].center
    tap = _place(c, coupler_5050_spec(), "lr", (ll82[0] - turn, -tap_depth), rotation=90)

    # Cavity under the tap's right guide, weak mirror up, then an absorber pointing down.
    cav = _place(c, cavity_spec(), "left", tap.ports["ll"].center - np.array([0, cavity_gap]), -90)
    a_cav = _place(
        c, absorber_spec(), "o1", cav.ports["right"].center - np.array([0, absorber_gap]), -90
    )
    # The design name beside the cavity, on the label layer, plus a GDS text label.
    design = cavity_spec().info["design"]
    cav_box = cav.dbbox()
    c.add_ref(text(text=design, size=label_size, justify="left", layer=Layers.label)).move(
        (cav_box.right + label_size, cav_box.center().y - label_size / 2)
    )
    c.add_label(text=design, position=(cav_box.center().x, cav_box.center().y), layer=(1, 2))
    # The tap's unused port turns west, its absorber pointing out of the device.
    dump_tap = tap.ports["ul"].bend_west(**drawn)
    _place(c, absorber_spec(), "o1", dump_tap.center, rotation=180)

    # LO coil over everything: entered at its top-left o1 from a riser just west of the 80:20
    # (40 um clear of the coil's outer bends), left at its bottom-right o2, its bottom arm
    # lo_clearance above the highest grating.
    coil = lo_coil_spec(length=coil_length)
    coil_left = coil.dbbox().left - coil.ports["o2"].center[0]
    riser = c82.ports["ul"].center[0] - radius
    lo = _place(c, coil, "o2", (riser + 40 - coil_left, c.dbbox().top + lo_clearance))
    lo_out = lo.ports["o2"]
    if lo_mirror_periods:
        mirror = _place(
            c, lo_mirror(cavity_spec=cavity_spec, n_periods=lo_mirror_periods), "o1", lo_out.center
        )
        lo_out = mirror.ports["o2"]

    # Input and outputs.
    route(c82.ports["ur"], g1)
    route(c55.ports["ul"], g3)
    route(c55.ports["ll"], g2)
    route(cav.ports["right"], a_cav.ports["o1"])

    # LO arm, 80:20 -> combiner: up the west side into the coil, then out of it and down into
    # the combiner's ur from the east. It leaves ur by turning north at once, so it never
    # runs alongside the signal arriving at lr just below it.
    ur55 = c55.ports["ur"]
    lo_up = ur55.bend_north(**drawn)
    lo_drop = lo_up.pathlength - ur55.pathlength + route(lo_up, lo_out)
    lo_routes = route(c82.ports["ul"], lo.ports["o1"]) + lo_drop
    lo_total = lo_routes + float(coil.info["length"])
    if lo_mirror_periods:
        lo_total += lo_out.center[0] - lo.ports["o2"].center[0]
    lo_riser = max(lo_out.center[0], lo_up.center[0]) + radius

    # Signal arm, 80:20 -> tap -> cavity and back -> tap -> combiner. The tap guide and the
    # tap-cavity leg are travelled twice; the reflection is counted at the cavity's left port.
    tap_guide = float(tap.ports["lr"].info["pathlength"])
    down = route(c82.ports["ll"], tap.ports["lr"])
    to_cavity = route(tap.ports["ll"], cav.ports["left"])
    # Return: west off the tap at once (away from its input), up outside the LO's riser, over
    # the coil, down outside the LO's east riser, and west into the combiner's lr.
    start = tap.ports["ur"]
    top = lo.dbbox().top + wrap_clearance
    east = max(lo.dbbox().right + wrap_clearance, lo_riser + turn + wrap_clearance)
    p = start.bend_west(**drawn).bend_north(**drawn)
    p = p.extend_to(y=top - turn, add_to_component=c).bend_east(**drawn)
    p = p.extend_to(x=east - turn, add_to_component=c).bend_south(**drawn)
    back = p.pathlength - start.pathlength + route(p, c55.ports["lr"])
    signal_total = down + 2 * tap_guide + 2 * to_cavity + back

    c.add_label(text=label, position=(0, 0), layer=(1, 2))
    # Name each grating in the GDS (non-printing text): G1..G3 clockwise from the top-left.
    gratings = (g1_center, g2_center, g3_center)
    for name, center in zip(("G1", "G2", "G3"), gratings):
        c.add_label(text=name, position=tuple(center), layer=(1, 2))
    lengths = {
        "lo": lo_total,
        "lo_routes": lo_total - coil_length,
        "signal": signal_total,
        "centers": gratings,
    }
    return c, lengths


#: The LO delay: an exact-length coiled spiral at the coupler width (layout.devices.coils).
#: Its innermost bend just clears the routing radius. 200 um arms give the smallest device
#: (scanned); 10 um between turns leaves ~e^-30 coupling for this guide in oxide at 1324 nm.
lo_coil_spec = partial(coiled, width=WG_WIDTH, arm_length=200, arm_gap=170, arm_spacing=10)


@gf.cell
def homodyne_unbal(
    design="g3000",
    grating_spec=grating_spec,
    coupler_8020_spec=coupler_8020_spec,
    coupler_5050_spec=coupler_5050_spec,
    cavity_spec=None,
    absorber_spec=absorber,
    lo_coil_spec=lo_coil_spec,
    path_difference=50e3,
    lo_mirror_periods=0,
    grating_pitch=180,
    grating_height=100,
    g2_rise=50,
    lo_clearance=40,
    wrap_clearance=20,
    tap_depth=85,
    cavity_gap=20,
    absorber_gap=20,
    label_size=10,
    radius=80,
    taper_length=10,
    label="homodyne",
):
    """Homodyne interferometer around a reflection-mode PhC cavity, with a long LO delay.

    G1 feeds an 80:20 splitter on its east side. The bar port sends the LO up the west side
    through a coiled delay and back down into a 50:50 combiner from the east; the combiner's
    west outputs go to G3 (ul) and G2 (ll). The cross port drops down through a vertical 50:50 tap into
    the cavity (weak mirror up); the cavity's reflection crosses over in that tap and returns
    around the outside of the coil into the combiner's other input, to beat against the LO.

    Both arms leave the couplers upward, so the interferometer's ring encloses only the coil:
    every absorber (the 80:20's unused port, the tap's, the one behind the cavity) points out
    of the device, at no waveguide. G1 and G3 face each other across the gap between the
    couplers, their teeth centers ``grating_pitch`` apart at the same height; G2 sits directly
    above G3, fed up the channel between their feeds. The cavity's design name is printed
    beside it.

    The coil's length is solved so the LO is exactly ``path_difference`` longer than the
    signal, both measured from the 80:20's outputs to the combiner's inputs (the two couplers
    are symmetric, so their guides cancel). The signal counts its tap guide and tap-to-cavity
    leg twice, for the reflection. The coil's size moves the routes around it, so the solve
    repeats until the lengths agree. The results land in ``info``: ``lo_length``,
    ``signal_length``, ``path_difference``, ``coil_length`` and the gratings' teeth centers
    ``g1_center``/``g2_center``/``g3_center``.

    Waveguides run horizontally and vertically; the only angled pieces are the 45-degree
    bends at each grating, and G2's short diagonal run into it. Every route starts at a coupler port, where the Manhattan router
    puts its first turn, so a coupler's two outputs separate at once instead of running
    alongside each other.

    Parameters
    ----------
    design : str
        The photonic-crystal cavity, named as in 2603_phc_sin_250 (see :func:`parse_design`),
        e.g. ``"g3000"``; printed beside it. Ignored when ``cavity_spec`` is given.
    grating_spec, coupler_8020_spec, coupler_5050_spec, cavity_spec, absorber_spec : callable
        Component factories. Couplers follow the 2x2 corner contract (``ul``/``ll``/``ur``/
        ``lr``); the cavity has ``left`` (weak mirror) and ``right`` ports; the absorber
        ``o1``. The tap reuses ``coupler_5050_spec``.
    lo_coil_spec : callable
        Delay factory called with ``length=``: ``o1`` west at its top-left, ``o2`` east at
        its bottom-right, ``info["length"]`` its path length (:func:`coiled`). Its
        ``arm_length`` trades width for height.
    path_difference : float
        LO minus signal physical path length, in microns. 5 cm of SiN is ~10 cm optical.
    lo_mirror_periods : int
        Periods of the cavity's end mirror inserted right after the coil; 0 for none.
    grating_pitch : float
        Horizontal distance between G1's and G3's teeth centers, in microns.
    grating_height : float
        Height above the couplers where G1's and G3's waveguides meet their gratings, in microns.
    g2_rise : float
        How far G2's teeth center sits above G3's, in microns. About 40 is the least that
        keeps the two gratings and G2's feed apart; 180 matches the G1-G3 pitch.
    lo_clearance : float
        Gap between the highest grating and the coil's bottom arm, in microns.
    wrap_clearance : float
        Gap between the coil (or the LO's east riser) and the signal return wrapped around
        it, in microns.
    tap_depth : float
        How far below the couplers the tap's top ports sit, in microns; 83 is the least the
        80:20's corner turn into it allows.
    cavity_gap, absorber_gap : float
        Straight lengths from the tap to the cavity and from the cavity to its absorber.
    label_size : float
        Height of the cavity's design-name text, in microns.
    radius : float
        Bend radius of every route and of the grating bends, in microns.
    taper_length : float
        Straight width tapers at ports of unequal width, in microns.
    """
    if cavity_spec is None:
        cavity_spec = partial(phc_cavity, design=design)
    params = dict(locals())
    del params["path_difference"], params["design"]
    coil_length = path_difference
    for _ in range(20):
        c, lengths = _homodyne_unbal(coil_length, **params)
        needed = path_difference + lengths["signal"] - lengths["lo_routes"]
        if abs(needed - coil_length) < 1e-3:
            break
        coil_length = needed
    else:
        raise RuntimeError("homodyne: the LO coil length did not converge.")

    c.info["lo_length"] = lengths["lo"]
    c.info["signal_length"] = lengths["signal"]
    c.info["path_difference"] = lengths["lo"] - lengths["signal"]
    c.info["coil_length"] = coil_length
    for name, center in zip(("g1", "g2", "g3"), lengths["centers"]):
        c.info[f"{name}_center"] = [float(v) for v in center]
    return c


# --- Routing at 45 degrees ---------------------------------------------------------------------


def _unit(degrees):
    """Unit vector at ``degrees``."""
    a = np.deg2rad(degrees)
    return np.array([np.cos(a), np.sin(a)])


def _bend_offset(template, heading, to_heading, bend):
    """Displacement of a bend turning travel from ``heading`` to ``to_heading``, in degrees.

    Measured on a dry-run copy of ``template`` (for its width and layer); nothing is drawn.
    """
    probe = template.copy(center=(0, 0), orientation=heading, pathlength=0)
    return np.array(probe.bend_towards(to_heading, bend=bend).center)


def _plan45(p, q, bend, fixed="s1", via=None):
    """Plan a route from outward-facing port ``p`` into ``q`` of straights and 45-degree bends.

    The route leaves ``p`` along its orientation and arrives head-on into ``q``, turning
    through at most one intermediate heading:

    * a 45-degree turn takes one bend, with a straight before (``s1``) and after (``s2``);
    * a 90-degree turn takes two 45s with a diagonal ``d`` between them;
    * no turn takes an S, out by 45 degrees toward ``q`` and back;
    * ``via`` forces the intermediate heading, e.g. out of a coupler heading down-right and a
      90-degree turn back up into a grating tilted up-right.

    With an intermediate heading there are three straights (``s1``, ``d``, ``s2``) and two
    equations; the one named by ``fixed`` is zero.

    Returns
    -------
    (list of float, list of str, dict)
        The headings travelled, the straight along each, and the solved straight lengths in
        microns -- negative when there is no room.
    """
    a = p.orientation % 360
    b = (q.orientation + 180) % 360  # travel direction arriving into q
    P, Q = np.array(p.center), np.array(q.center)
    turn = (b - a + 180) % 360 - 180
    if via is not None:
        headings = [a, via % 360, b]
    elif abs(turn) < 1e-6:  # S, out toward q's side and back
        ua, v = _unit(a), Q - P
        headings = [a, a + 45 * np.sign(ua[0] * v[1] - ua[1] * v[0]), b]
    elif abs(abs(turn) - 45) < 1e-6:
        headings = [a, b]
    elif abs(abs(turn) - 90) < 1e-6:
        headings = [a, a + turn / 2, b]
    else:
        raise ValueError(f"_plan45: a {turn:.1f}-degree turn needs a via heading.")

    names = ["s1", "d", "s2"] if len(headings) == 3 else ["s1", "s2"]
    bends = sum(_bend_offset(p, h0, h1, bend) for h0, h1 in zip(headings, headings[1:]))
    free = [n for n in names if n != fixed] if len(names) == 3 else names
    directions = dict(zip(names, (_unit(h) for h in headings)))
    solved = np.linalg.solve(np.column_stack([directions[n] for n in free]), Q - P - bends)
    lengths = {n: 0.0 for n in names}
    lengths.update({n: float(v) for n, v in zip(free, solved)})
    return headings, names, lengths


def _route45(c, p, q, bend, fixed="s1", via=None):
    """Draw the route :func:`_plan45` plans from ``p`` into ``q``.

    Returns
    -------
    (Port, float)
        The port reached (on ``q``), and the route's length in microns.
    """
    headings, names, lengths = _plan45(p, q, bend, fixed=fixed, via=via)
    # Ports sit on a 1 nm grid, so a straight that should be exactly zero can solve to a
    # hair below it; anything more than that is a real lack of room.
    if min(lengths.values()) < -1e-3:
        raise ValueError(f"_route45: no room from {p.center} to {q.center}; straights {lengths}.")
    port = p
    for i, name in enumerate(names):
        if lengths[name] > 1e-6:
            port = port.extend(lengths[name], add_to_component=c)
        if i + 1 < len(headings):
            port = port.bend_towards(headings[i + 1], bend=bend, add_to_component=c)
    miss = np.hypot(*(np.array(port.center) - np.array(q.center)))
    if miss > 1e-3:
        raise RuntimeError(f"_route45: the route ends {miss:.4f} um from its target.")
    return port, port.pathlength - p.pathlength


# --- Balanced device -------------------------------------------------------------------------


def _grating_feed(grating_spec, rotation, taper_length):
    """Where a grating rotated by ``rotation`` is fed, relative to its teeth center.

    Returns
    -------
    (numpy.ndarray, float)
        The end of its taper down to ``WG_WIDTH``, from the teeth center, and the direction
        that end faces (away from the grating), in degrees.
    """
    grating = grating_spec()
    ref = gf.Component().add_ref_off_grid(grating).rotate(rotation)
    port = ref.ports["o1"]
    center = ref.dcplx_trans * _teeth_center(grating)
    end = np.array(port.center) + taper_length * _unit(port.orientation)
    return end - np.array([center.x, center.y]), port.orientation


def _grating_at(c, grating_spec, rotation, center, taper_length):
    """A grating rotated by ``rotation`` with its teeth center at ``center``.

    Returns
    -------
    (numpy.ndarray, Port)
        The teeth center, and its feed port -- the end of a ``taper_length`` taper down to
        ``WG_WIDTH``, facing away from the grating -- to route to.
    """
    grating = grating_spec()
    ref = c.add_ref_off_grid(grating).rotate(rotation)
    teeth = ref.dcplx_trans * _teeth_center(grating)
    ref.move((center[0] - teeth.x, center[1] - teeth.y))
    port = ref.ports["o1"].extend(taper_length, new_width=WG_WIDTH, add_to_component=c)
    return np.array(center, dtype=float), port


def _label(c, ref, design, size):
    """Print ``design`` just west of ``ref`` on the label layer, plus a GDS text label on it."""
    box = ref.dbbox()
    t = c.add_ref(text(text=design, size=size, justify="left", layer=Layers.label))
    t.move((box.left - size - t.dbbox().right, box.center().y - t.dbbox().center().y))
    c.add_label(text=design, position=(box.center().x, box.center().y), layer=(1, 2))


@gf.cell
def homodyne_bal(
    design="g3000",
    grating_spec=grating_spec,
    splitter_spec=coupler_5050_spec,
    coupler_5050_spec=coupler_5050_spec,
    cavity_spec=None,
    mirror_spec=None,
    absorber_spec=absorber,
    grating_dx=180,
    row_pitch=40,
    route_gap=25,
    dump_clear=20,
    tap_rise=0,
    feed_lead=5,
    unbalance=40,
    cavity_gap=20,
    absorber_gap=20,
    label_size=10,
    radius=80,
    taper_length=10,
    label="homodyne_bal",
):
    """Balanced homodyne: a 50:50 Michelson, a PhC cavity in one arm and a PhC mirror in the other.

    The splitter sits at the origin; its right ports start the two arms, which turn up and down
    through 45 degrees into vertical 50:50 taps and on into the reflectors: the cavity above,
    weak mirror toward the tap, and the plain mirror (``mirror_spec``) below. Each tap's pickup
    -- the reflection crossed over -- turns back down to the axis, where the two meet in a
    50:50 combiner: the balanced pair's coupler.

    The gratings sit in two columns ``grating_dx`` apart that face each other across the top
    cavity: G1 and G5 rotated 45 (leaning up-right) on the left, G3, G4 and G2 rotated 135
    (leaning up-left) on the right. The couplers' outputs U-turn up into them, the inner
    route to the lower grating: the splitter's ul to G1 and ll (the input) to G5; the
    combiner's ur to G3 and lr to G4. G3 is as low as its route allows; G1 and G4 share the lowest row that G1's route and ``row_pitch`` above
    G3 allow; G5 is level with G2 at the top; and the right column is as close to the combiner
    as G3's route allows.

    The top tap's forward-coupled dump leaves on a diagonal, then runs east between G4 and G2
    into an absorber pointing out of the device; G2 sits above it, fed by the top cavity's
    transmission, which climbs, crosses east over everything, drops on the far side and runs
    back west over the dump to turn up into G2. The bottom tap's dump points east and the
    absorber behind the bottom mirror down, both out of the device; no absorber points at a
    waveguide.

    Everything is mirror-symmetric about the splitter's axis except G2's route, the top tap's
    dump and the bottom mirror, which sits ``unbalance`` further from its tap: the bottom arm
    is that much longer than the top (``info["arm_top"]``/``info["arm_bottom"]``, splitter to
    reflector, one way; ``info["unbalance"]``). The two pickups into the combiner are equal. The cavity and the
    mirror each carry their ``info["design"]`` name printed beside them.

    Parameters
    ----------
    design : str
        The photonic-crystal cavity, named as in 2603_phc_sin_250 (see :func:`parse_design`),
        e.g. ``"g3000"``; printed beside it. The bottom arm's mirror is built from this
        cavity's back end. Ignored for whichever of ``cavity_spec``/``mirror_spec`` is given.
    grating_spec, splitter_spec, coupler_5050_spec, cavity_spec, mirror_spec, absorber_spec : callable
        Component factories. Couplers follow the 2x2 corner contract (``ul``/``ll``/``ur``/
        ``lr``); the cavity and the mirror have ``left`` (facing the tap) and ``right`` ports
        and an ``info["design"]``; the absorber ``o1``. The taps and the combiner use
        ``coupler_5050_spec``; ``splitter_spec`` is the input splitter, the same PDK 50:50 by
        default (``coupler_8020_spec`` gives the stretched splitter estimate instead).
    grating_dx : float
        Horizontal distance between the two grating columns' teeth centers, in microns.
    row_pitch : float
        Least vertical distance from G3 up to G4 (and G1), in microns; the two sit on
        parallel 45-degree diagonals ``row_pitch / sqrt(2)`` apart.
    route_gap : float
        How much further the outer U-turn (to G5, to G4) runs out before climbing, in microns.
    dump_clear : float
        Clearance between the top tap's dump and G4 below it and G2's loop above it, in
        microns.
    tap_rise : float
        Extra 45-degree diagonal in each arm before its tap, in microns of rise; 0 puts the
        taps as close to the splitter as the bends allow.
    feed_lead : float
        Diagonal straight each grating keeps before its first bend, in microns.
    unbalance : float
        How much longer the bottom (mirror) arm is than the top (cavity) arm, one way, in
        microns: the mirror sits this much further from its tap. The round trip differs by
        twice this.
    cavity_gap, absorber_gap : float
        Straight (tapering) lengths from the top tap to its cavity (the bottom mirror sits
        ``unbalance`` further) and from the bottom mirror to its absorber, in microns.
    label_size : float
        Height of the reflectors' design-name text, in microns.
    radius : float
        Radius of every 45-degree and 90-degree bend, in microns.
    taper_length : float
        Taper from each grating's port down to the waveguide width, in microns.
    """
    if cavity_spec is None:
        cavity_spec = partial(phc_cavity, design=design)
    if mirror_spec is None:
        mirror_spec = partial(phc_mirror, design=design)
    c = gf.Component()
    bend = partial(gf.components.bend_euler_all_angle, radius=radius, p=0.1)
    drawn = {"bend": bend, "add_to_component": c}

    splitter = c.add_ref(splitter_spec())
    ur_s = splitter.ports["ur"]

    # Taps. Each arm climbs from the splitter through 45 degrees (E -> NE -> N, a tap_rise
    # diagonal between), and each pickup comes back down the same way (S -> SE -> E) onto the
    # axis, into the combiner -- tap_rise=0 puts the taps as close as those turns allow.
    # Rotated +90 the tap has ul bottom-left (arm in), ur top-left (to the cavity), ll
    # bottom-right (pickup), lr top-right (dump); the bottom tap is its mirror image, at -90.
    tap_spec = coupler_5050_spec()
    drop = _bend_offset(ur_s, 270, 315, bend) + _bend_offset(ur_s, 315, 0, bend)
    climb = _bend_offset(ur_s, 0, 45, bend) + _bend_offset(ur_s, 45, 90, bend)
    y_comb = tap_spec.ports["ul"].center[1]  # the combiner's input, on the axis
    y_tap = max(ur_s.center[1] + climb[1] + tap_rise, y_comb - drop[1])
    diagonal = y_tap - ur_s.center[1] - climb[1]  # its x (= y) extent
    x_tap = ur_s.center[0] + climb[0] + diagonal
    tap_top = _place(c, tap_spec, "ul", (x_tap, y_tap), rotation=90)
    tap_bot = _place(c, tap_spec, "ll", (x_tap, -y_tap), rotation=-90)

    # The cavity beyond the top tap, weak mirror toward it; the plain mirror beyond the bottom
    # tap, unbalance further away, then an absorber.
    cav_spec = cavity_spec()
    cav_width = cav_spec.ports["left"].width
    into = tap_top.ports["ur"].extend(cavity_gap, new_width=cav_width, add_to_component=c)
    cav_top = _place(c, cav_spec, "left", into.center, rotation=90)
    into = tap_bot.ports["lr"].extend(
        cavity_gap + unbalance, new_width=cav_width, add_to_component=c
    )
    mirror = mirror_spec()
    cav_bot = _place(c, mirror, "left", into.center, rotation=-90)
    out = cav_bot.ports["right"].extend(absorber_gap, new_width=WG_WIDTH, add_to_component=c)
    _place(c, absorber_spec(), "o1", out.center, rotation=-90)
    for ref, spec in ((cav_top, cav_spec), (cav_bot, mirror)):
        _label(c, ref, spec.info["design"], label_size)

    # 50:50 combiner on the axis, where the two pickups land: the two reflections
    # interfere here, and its outputs G3/G4 are the balanced pair.
    comb_spec = coupler_5050_spec()
    x_comb = tap_top.ports["ll"].center[0] + drop[0] - comb_spec.ports["ul"].center[0]
    comb = c.add_ref(comb_spec).move((x_comb, 0))
    _route45(c, tap_top.ports["ll"], comb.ports["ul"], bend, fixed="d")
    _route45(c, tap_bot.ports["ul"], comb.ports["ll"], bend, fixed="d")

    # Gratings: two columns grating_dx apart that face each other across the top cavity, the
    # left pair rotated 45 (leaning up-right, fed from below-left), the right three rotated 135
    # (leaning up-left, fed from below-right). Each coupler's two outputs U-turn up into them,
    # the inner route to the lower grating. Rows: G3 (right, the combiner's ur) as low as its
    # route allows; G1 (left, from the splitter's ul) and G4 (right, lr) level, at least
    # row_pitch above it; G2 (right, the top cavity's transmission) above the top tap's
    # dump, which runs east between G4 and G2; and G5 (left, ll, the input) level with G2.
    left_off, _ = _grating_feed(grating_spec, 45, taper_length)
    right_off, _ = _grating_feed(grating_spec, 135, taper_length)
    top_off = (
        grating_spec().dbbox().height() / 2 / np.sqrt(2) + 10
    )  # grating top above center, roughly
    lead = feed_lead / np.sqrt(2)  # x (= y) extent of each grating's diagonal lead
    ul_s, ll_s = splitter.ports["ul"], splitter.ports["ll"]
    urc, lrc = comb.ports["ur"], comb.ports["lr"]

    def turns(port, *headings):
        """Summed displacement of bends through ``headings`` (travel directions)."""
        return sum(_bend_offset(port, h0, h1, bend) for h0, h1 in zip(headings, headings[1:]))

    # Right column as far right as G3's inner route allows (E -> N -> NW, feed_lead into it);
    # left column grating_dx west of it. Lowest row: whichever inner route needs more height.
    feed3 = urc.center + turns(urc, 0, 90, 135) + lead * np.array([-1.0, 1.0])
    x_right = feed3[0] - right_off[0]
    x_left = x_right - grating_dx
    feed1 = ul_s.center + turns(ul_s, 180, 90, 0, 45) + lead * np.array([1.0, 1.0])
    if x_left + left_off[0] < feed1[0] - 1e-6:
        raise ValueError(
            f"grating_dx={grating_dx} puts the left column {feed1[0] - x_left - left_off[0]:.1f} um "
            "too close to the splitter for its U-turns; raise it."
        )
    # G3 as low as its route allows; G1 and G4 share the lowest row that both G1's route and
    # row_pitch above G3 allow.
    row3 = feed3[1] - right_off[1]
    row2 = max(feed1[1] - left_off[1], row3 + row_pitch)

    def place(center, rotation):
        return _grating_at(c, grating_spec, rotation, center, taper_length)

    g1_center, g1 = place((x_left, row2), 45)
    g3_center, g3 = place((x_right, row3), 135)
    g4_center, g4 = place((x_right, row2), 135)

    def u_turn_left(start, extra, grating):
        """Left U-turn: west by ``extra``, north, east, then up onto the grating's diagonal."""
        p = start.extend(extra, add_to_component=c) if extra else start
        p = p.bend_towards(90, **drawn)
        _route45(c, p, grating.extend(feed_lead, add_to_component=c), bend, via=0, fixed="s2")

    # ul turns north at once, the inner U-turn, into G1; ll's outer one (into G5, on G2's row)
    # is drawn once G2's row is known.
    u_turn_left(ul_s, 0.0, g1)

    # Right U-turns, mirrored: ur turns north at once (inner), lr runs route_gap further east;
    # each climbs and turns up-left onto its grating's diagonal.
    for start, extra, grating in ((urc, 0.0, g3), (lrc, route_gap, g4)):
        p = start.extend(extra, add_to_component=c) if extra else start
        _route45(c, p.bend_towards(90, **drawn), grating, bend)

    # The top tap's forward-coupled dump: up-right off the tap at once, along a diagonal to
    # dump_clear above G4, then east into an absorber that points out of the device between
    # G4 and G2 (and under G2's loop).
    y_dump = row2 + top_off + dump_clear
    p = tap_top.ports["lr"].bend_towards(45, **drawn)
    rise = y_dump - _bend_offset(p, 45, 0, bend)[1] - p.center[1]
    p = p.extend(rise * np.sqrt(2), add_to_component=c).bend_towards(0, **drawn)
    dumps = [_place(c, absorber_spec(), "o1", p.center)]
    # The bottom tap's dump turns east at once; nothing is below it.
    dumps.append(_place(c, absorber_spec(), "o1", tap_bot.ports["ur"].bend_east(**drawn).center))

    # G2, above the dump: its feed comes in from below-right, off a run west that passes
    # dump_clear over the dump; the top cavity's transmission climbs, crosses east over
    # everything, drops on the far side, runs west under G2 and turns up into it.
    y_under = y_dump + dump_clear
    up_left = _bend_offset(urc, 180, 135, bend)
    row1 = y_under + up_left[1] + lead - right_off[1]
    g2_center, g2 = place((x_right, row1), 135)
    g5_center, g5 = place((x_left, row1), 45)
    u_turn_left(ll_s, route_gap, g5)
    trans = cav_top.ports["right"].extend(taper_length, new_width=WG_WIDTH, add_to_component=c)
    y_top = max(
        row1 + top_off + dump_clear,  # clear over G2
        y_under + 2 * radius,  # room for the drop's two turns
        trans.center[1] + radius,
    )
    g2_turn = g2.center[0] + lead - up_left[0]  # where the run west ends
    x_drop = max(c.dbbox().right + dump_clear, g2_turn + radius)
    p = trans.extend(y_top - radius - trans.center[1], add_to_component=c).bend_towards(0, **drawn)
    p = p.extend_to(x=x_drop - radius, add_to_component=c).bend_towards(270, **drawn)
    _route45(c, p, g2.extend(feed_lead, add_to_component=c), bend, via=180, fixed="s2")

    # The arms, splitter -> tap -> reflector: mirror images up to the taps, then the bottom
    # one runs on unbalance further to its mirror.
    arms = {}
    for name, start, tap, port_in, gap in (
        ("arm_top", ur_s, tap_top, "ul", cavity_gap),
        ("arm_bottom", splitter.ports["lr"], tap_bot, "ll", cavity_gap + unbalance),
    ):
        _, length = _route45(c, start, tap.ports[port_in], bend)
        arms[name] = length + float(tap.ports[port_in].info["pathlength"]) + gap
    arms["unbalance"] = arms["arm_bottom"] - arms["arm_top"]

    c.add_label(text=label, position=(0, 0), layer=(1, 2))
    # Name each grating in the GDS (non-printing text): G1..G5 clockwise from the top-left.
    gratings = (g1_center, g2_center, g3_center, g4_center, g5_center)
    for name, center in zip(("G1", "G2", "G3", "G4", "G5"), gratings):
        c.add_label(text=name, position=tuple(center), layer=(1, 2))
    c.info.update({k: float(v) for k, v in arms.items()})
    for name, center in zip(("g1", "g2", "g3", "g4", "g5"), gratings):
        c.info[f"{name}_center"] = [float(v) for v in center]
    return c


# --- Grating-coupled PhC cavity, as in tapeout/ichr/2603_phc_sin_250.py --------------------
# Design name = location + class + 3 hex digits (coupling, dilation, period perturbs).
# "g3000" -> location "g", class "3", all perturbs 0.


@gf.cell
def grating_test(name="g3000", dx=180, dy=30, R=40, taper_length=5, grating_spec=grating_spec):
    """Cavity between two gratings, angled at 135/45 deg (as in 2603_phc_sin_250), with the inverse-designed grating."""
    c = gf.Component()
    cav = c.add_ref(phc_cavity())
    c.add_ref(gf.components.rectangle(size=(70, 15), centered=True, layer=(201, 0)))
    left, right = cav.ports["left"], cav.ports["right"]

    # Inverse-designed grating (0.99 um port) vs 0.7 um cavity: joined by a short linear taper.
    # Grating ports end up where the 2603 gratings' ports are (its port sits 23.8 um from the
    # origin, this one 38.32 um), so the routes keep the same shape.
    shift = (-grating_spec().ports["o1"].center[0] - 23.8) / 2**0.5
    dx, dy = dx + 2 * shift, dy + shift
    g1 = c.add_ref_off_grid(grating_spec()).rotate(135).move((-dx / 2, dy))
    g2 = c.add_ref_off_grid(grating_spec()).rotate(45).move((dx / 2, dy))

    bend = partial(gf.components.bend_euler_all_angle, radius=R, p=0.1)
    route0(c, left, g1.ports["o1"], taper_length=taper_length, bend=bend)
    route0(c, right, g2.ports["o1"], taper_length=taper_length, bend=bend)

    c.add_label(text=name, position=(0, 0), layer=(1, 2))
    return c
