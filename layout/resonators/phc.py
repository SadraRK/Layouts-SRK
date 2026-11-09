"""
Photonic-crystal nanobeam cavities and the banks that sweep them.

:func:`get_modified_cavity` draws one of a set of fixed cavity designs, perturbed
along three independent axes -- coupling, dilation and period -- each an integer
step; :func:`edge_cavity` gives one cavity a free-space taper and a bus waveguide,
and :func:`cavity_bank` stacks a sweep of them.

A design gives the beam width and, for each of the five sections of
``cavitypipeline``'s ``Cavity`` -- left taper, left mirror, defect, right mirror,
right taper -- a cell count, lattice constant and hole diameter.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from kfactory import kdb

from layout.core.routing import connect
from layout.core.text import text
from layout.coupling.grating import grating

# Change period (normalized fraction)
period_perturb_norm = 0.01
dilation_perturb_um = 0.01


def _workflow_design(width, n_cells, lattice, hole, n_eff):
    r"""A design as ``cavitypipeline``'s ``Workflow`` builds it.

    The taper holes shrink to 10 nanometers and the taper lattice ends at the band edge
    :math:`\lambda / (2 n_\text{eff})` of the 780 nanometer line.

    Parameters
    ----------
    lattice : tuple of float
        Lattice constants of the left mirror, defect and right mirror, in microns.
    hole : float
        Hole diameter through both mirrors and the defect, in microns.
    n_eff : float
        Mode index :math:`n_\text{eff}` setting the band edge.
    """
    edge = 0.78 / (2 * n_eff)
    return width, n_cells, (edge, *lattice, edge), (0.01, hole, hole, hole, 0.01)


#: Each class as ``(width, n_cells, lattice, hole)``, lengths in microns.
_DESIGNS = {
    # 1324 nm on 250 nm SiN.
    "3": (0.7, (5, 1, 40, 40, 0), (0.498, 0.6, 0.54, 0.6, 0.498), (0.1, 0.35, 0.35, 0.35, 0.01)),
    "4": (0.7, (5, 1, 30, 50, 0), (0.498, 0.6, 0.54, 0.6, 0.498), (0.1, 0.35, 0.35, 0.35, 0.01)),
    "5": (0.6, (5, 5, 25, 50, 0), (0.52, 0.6, 0.55, 0.6, 0.52), (0.1, 0.3, 0.3, 0.3, 0.01)),
    "6": (0.6, (5, 10, 40, 40, 0), (0.525, 0.57, 0.52, 0.57, 0.525), (0.1, 0.2, 0.2, 0.2, 0.01)),
    "8": (1.0, (5, 10, 20, 60, 0), (0.48, 0.5, 0.47, 0.5, 0.48), (0.1, 0.25, 0.25, 0.25, 0.01)),
    "9": (0.75, (5, 10, 30, 50, 0), (0.48, 0.55, 0.52, 0.55, 0.48), (0.1, 0.25, 0.3, 0.25, 0.01)),
    "A": (0.7, (5, 1, 50, 30, 0), (0.498, 0.6, 0.54, 0.6, 0.498), (0.1, 0.35, 0.35, 0.35, 0.01)),
    "B": (0.7, (5, 1, 60, 20, 0), (0.498, 0.6, 0.54, 0.6, 0.498), (0.1, 0.35, 0.35, 0.35, 0.01)),
    # 780 nm on 250 nm SiN (cavitypipeline Tapeouts/Solinide).
    "s1": _workflow_design(0.4, (5, 1, 27, 52, 1), (0.29, 0.26, 0.29), 0.14, 1.554409),
    "s2": _workflow_design(0.36, (5, 5, 23, 52, 1), (0.30, 0.26, 0.30), 0.12, 1.509818),
    # 780 nm on 150 nm SiN (cavitypipeline 780_cavities/150nm.ipynb).
    "a10": _workflow_design(0.4, (5, 1, 40, 40, 1), (0.32, 0.3, 0.33), 0.15, 1.378253),
    "a11": _workflow_design(0.53, (5, 1, 40, 40, 1), (0.3, 0.28, 0.31), 0.15, 1.468502),
    "a20": _workflow_design(0.38, (5, 1, 34, 40, 1), (0.34, 0.3, 0.34), 0.14, 1.328413),
    "a21": _workflow_design(0.5, (5, 1, 36, 40, 1), (0.31, 0.28, 0.31), 0.14, 1.452946),
    "a31": _workflow_design(0.39, (5, 1, 41, 40, 1), (0.33, 0.3, 0.33), 0.13, 1.368045),
    "a33": _workflow_design(0.5, (5, 1, 42, 40, 1), (0.305, 0.28, 0.305), 0.13, 1.437185),
    "a41": _workflow_design(0.43, (5, 1, 40, 40, 1), (0.31, 0.29, 0.32), 0.125, 1.405221),
}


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


def _get_class_name(class_name="A", coupling_perturb=0, dilation_perturb=0, period_perturb=0):
    """``class_name`` followed by one hex digit per perturbation axis."""
    return (
        class_name
        + _index2hex(coupling_perturb)
        + _index2hex(dilation_perturb)
        + _index2hex(period_perturb)
    )


def _beam(n_cells, lattice, hole):
    """Hole positions, lattice constants and diameters along the beam, as ``Cavity`` lays them out.

    Each taper runs linearly from its mirror out to its outermost cell, each half of the
    defect blends cubically from the defect cell out to its mirror, neighboring centers
    sit the mean of their lattice constants apart, and the defect is centered on zero.
    """
    n_tl, n_ml, n_d, n_mr, n_tr = n_cells
    tl, ml, d, mr, tr = np.transpose([lattice, hole])

    x = np.arange(1, n_d // 2 + 1)[:, None] / (n_d // 2)
    blend = 2 * x**3 - 3 * x**2 + 1
    cells = np.concatenate(
        [
            (ml + np.linspace(0, 1, n_tl)[:, None] * (tl - ml))[::-1],
            np.tile(ml, (n_ml, 1)),
            (ml - (ml - d) * blend)[::-1],
            np.tile(d, (n_d % 2, 1)),
            mr - (mr - d) * blend,
            np.tile(mr, (n_mr, 1)),
            mr + np.linspace(0, 1, n_tr)[:, None] * (tr - mr),
        ]
    )
    lattice, hole = cells.T

    positions = np.concatenate(([0], np.cumsum((lattice[1:] + lattice[:-1]) / 2)))
    i = n_tl + n_ml + n_d // 2
    center = positions[i] if n_d % 2 else positions[i] - lattice[i] / 2
    return positions - center, lattice, hole


def _nanobeam(positions, lattice, hole, width, layer, label_layer, label, extend=0):
    """A beam with its holes cut out, ported ``left``/``right`` *extend* microns past its end cells."""
    c = gf.Component()
    dbu = c.kcl.dbu

    ends = (positions[0] - lattice[0] / 2 - extend, positions[-1] + lattice[-1] / 2 + extend)
    beam = kdb.Region(kdb.DPolygon(kdb.DBox(ends[0], -width / 2, ends[1], width / 2)).to_itype(dbu))

    theta = np.linspace(0, 2 * np.pi, 128)
    holes = kdb.Region()
    for xi, di in zip(positions, hole):
        if di > 0:
            points = zip(xi + di / 2 * np.cos(theta), di / 2 * np.sin(theta))
            holes.insert(kdb.DPolygon([kdb.DPoint(px, py) for px, py in points]).to_itype(dbu))
    c.add_polygon(beam - holes, layer=layer)

    for name, end, orientation in zip(("left", "right"), ends, (180, 0)):
        c.add_port(name=name, center=(end, 0), width=width, orientation=orientation, layer=layer)
    c.add_label(text=label, layer=label_layer, position=(0, 0))

    return c


@gf.cell
def get_modified_cavity(
    class_name="3",
    coupling_perturb=0,
    dilation_perturb=0,
    period_perturb=0,
    location="",
    layer=(1, 0),
    label_layer=(1, 2),
):
    r"""One of the fixed cavity designs, perturbed along three axes.

    Each perturbation is an integer step, and the three indices become one hex digit
    each (:func:`_index2hex`), so the cavity is labeled ``location`` + class + three
    characters.

    Parameters
    ----------
    class_name : str
        Selects the design: the numbered classes resonate at 1324 nanometers in 250
        nanometers of SiN, ``s*`` at 780 in 250 and ``a*`` at 780 in 150.
    coupling_perturb : int
        Adds :math:`p^2` holes to the left mirror for index :math:`p`, so a larger
        index means weaker outcoupling on that side; negative indices are refused.
    dilation_perturb : int
        Widens the beam by the index times ``dilation_perturb_um`` and shrinks every
        hole by the same amount, following the litho bias; a hole shrunk to nothing is
        not drawn.
    period_perturb : int
        Scales every lattice constant by one plus the index times
        ``period_perturb_norm``.
    location : str
        Prefix for the label.
    layer : tuple
        Layer of the beam, its holes cut out.
    label_layer : tuple
        Layer of the text label.

    Returns
    -------
    gf.Component
        Ports ``left`` and ``right`` at the beam ends.
    """
    label = location + _get_class_name(
        class_name=class_name,
        coupling_perturb=coupling_perturb,
        dilation_perturb=dilation_perturb,
        period_perturb=period_perturb,
    )
    if class_name not in _DESIGNS:
        raise ValueError(
            f"get_modified_cavity: unknown class_name {class_name!r}; expected one of "
            f"{', '.join(_DESIGNS)}"
        )
    if coupling_perturb < 0:
        raise ValueError(
            f"get_modified_cavity: coupling_perturb must be >= 0, got {coupling_perturb}"
        )

    width, n_cells, lattice, hole = _DESIGNS[class_name]
    dd = dilation_perturb * dilation_perturb_um

    beam = _beam(
        (n_cells[0], n_cells[1] + coupling_perturb**2, *n_cells[2:]),
        np.multiply(lattice, 1 + period_perturb * period_perturb_norm),
        np.subtract(hole, dd),
    )
    return _nanobeam(*beam, width + dd, layer, label_layer, label)


def _cavity_resolution_test_cav(holes, width, gaps, name="cavity_test", layer=(1, 0)):
    """One beam whose cells sweep hole size against gap, for a resolution test.

    Parameters
    ----------
    holes : array
        Hole sizes, in microns; those not narrower than *width* are dropped.
    width : float
        Waveguide width, in microns.
    gaps : float or array
        Gap between holes, in microns. An array is meshgridded with *holes*, so the
        single cavity sweeps every hole size once per gap value (gaps vary fastest).
    name : str
        Text of the beam's label.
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

    xx = x[:: len(gaps1)]

    return _nanobeam(x, period, holes_, width, layer, (1, 1), name, extend=5), xx


@gf.cell
def cavity_resolution_test():
    """Litho resolution test: one beam per waveguide width, each sweeping hole size against gap.

    Numbered tick marks run along each sweep.
    """
    c = gf.Component()

    X = np.arange(6) * 10 + 10
    W = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    G = np.arange(18) * 0.02

    # Test 45 um long?
    dh = 0.02
    H = np.arange(dh, 0.4 + dh, dh)

    layer = (2, 1)
    z = 100

    for x, w in zip(X, W):
        code = f"w={w:.2f}"

        cav, xx = _cavity_resolution_test_cav(
            H,
            w,
            G,
            name=code,
            layer=layer,  # {name}
        )
        tg = 3.0
        tl = 0.5
        tw = 0.2
        for i, xxx in enumerate(xx):
            cav.add_polygon(
                [
                    [xxx - tw / 2, -tg],
                    [xxx + tw / 2, -tg],
                    [xxx + tw / 2, -(tg + tl)],
                    [xxx - tw / 2, -(tg + tl)],
                ],
                layer=layer,
            )
            if i % 2 == 0:
                cav.add_ref(text(str(i // 2), size=2, layer=layer, justify="center")).move(
                    (xxx, -6)
                )

        c.add_ref(cav).move((float(z), float(x)))

        c.add_ref(text(code, size=2, layer=layer, justify="center")).move((z - 10, float(x) - 1))

    return c


@gf.cell
def make_taper(w_max=0.8, w_min=0.2, length=10, extend=0, layer=(1, 0)):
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
        Ports ``freespace`` at the narrow end of the quadratic, *extend* short of the
        drawn tip, and ``waveguide`` at the wide end.
    """
    c = gf.Component()

    if length <= 0:
        raise ValueError(f"make_taper: length must be positive, got {length:g} um")
    dx = 1
    x = np.arange(-length - extend, dx, dx)
    x[-1] = 0
    r = (x + length) / length
    r = np.clip(r, 0, 1)
    w = w_min + (w_max - w_min) * r**2

    points = np.hstack((np.vstack((x, w / 2)), np.vstack((np.flip(x), -np.flip(w) / 2)))).T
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
def edge_cavity(
    cavity_spec=get_modified_cavity, layer=(1, 0), waveguide_x=100, taper_x=30, flip_cavity=True
):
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
            points=np.array(
                [
                    [-waveguide_x, width / 2],
                    [0, width / 2],
                    [0, -width / 2],
                    [-waveguide_x, -width / 2],
                ]
            ),
            layer=layer,
        )
    else:
        cav = c.add_ref(cavity_spec(layer=layer, label_layer=(layer[0], layer[1] + 1)))

        if flip_cavity:
            cav.rotate(180)

        taper_direction = "right" if not flip_cavity else "left"
        waveguide_direction = "left" if not flip_cavity else "right"

        taper = make_taper(
            w_max=cav.ports[taper_direction].width,
            w_min=0.05,
            length=taper_x - cav.ports[taper_direction].center[0],
            layer=layer,
        )
        c.add_ref(taper).connect("waveguide", cav.ports[taper_direction])

        port = cav.ports[waveguide_direction]
        width = port.width

        c.add_polygon(
            points=np.array(
                [
                    [port.center[0], width / 2],
                    [-waveguide_x, width / 2],
                    [-waveguide_x, -width / 2],
                    [port.center[0], -width / 2],
                ]
            ),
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
def cavity_bank(
    cavity_spec=get_modified_cavity,
    edge_mapping_spec=edge_cavity,
    layer=(1, 0),
    dy=10,
    N=9,
    name="",
    center_markers=True,
):
    """A column of ``N`` cavities on a ``dy`` pitch, sweeping ``period_perturb``.

    The sweep runs ``period_perturb`` up from ``-N//2`` -- symmetric about zero for odd
    ``N``, half a step low for even -- and an HF undercut window is drawn over the whole
    bank.

    Parameters
    ----------
    cavity_spec : callable
        Cavity factory (:func:`get_modified_cavity` by default).
    edge_mapping_spec : callable
        Wraps each cavity with its taper and bus waveguide.
    dy : float
        Column pitch, in microns.
    name : str
        Drawn beside the column as rotated text, 20 microns tall.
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
            "_index2hex can name; use N <= 13"
        )
    NN = np.arange(N) - (N - 1) / 2

    # Main cavities
    this_cav = None
    for i, y in enumerate(NN):
        cav = partial(
            cavity_spec,
            period_perturb=i - N // 2,
            layer=layer,
            label_layer=(layer[0], layer[1] + 1),
        )
        edge_cav = edge_mapping_spec(cavity_spec=cav, layer=layer)

        this_cav = c.add_ref(edge_cav)
        this_cav.move((0, y * dy))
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
        for i in [-(N - 1) / 2 - 1, (N - 1) / 2 + 1]:
            c.add_ref(marker_straight).move((0, i * dy))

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
        gf.components.rectangle(
            size=(HF_end - HF_start, dy * (N + 1)), centered=True, layer=(200, 0)
        )
    ).move((HF_start + (HF_end - HF_start) / 2, 0))

    return c


@gf.cell
def edge_couplers(coupler=partial(make_taper, length=300), N=9, pitch=127):
    """Column of ``N`` edge couplers on a fiber-array ``pitch``, exposed as ``coupler_{i}``."""
    c = gf.Component()

    for i, y in enumerate(np.arange(-(N - 1) / 2 * pitch, (N - 1) / 2 * pitch + 1, pitch)):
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
def fanout(
    N=8, bank=cavity_bank, coupler=edge_couplers, bank_shift=(2250, 0), coupler_shift=(-2250, 0)
):
    """A :func:`cavity_bank` routed out to an :func:`edge_couplers` column, one guide per cavity."""
    c = gf.Component()

    bref = c.add_ref(
        bank(edge_mapping_spec=partial(edge_cavity, flip_cavity=False, taper_x=40), N=N, name="")
    ).move(bank_shift)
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
            distance=bank_shift[0] - coupler_shift[0] - 500 - 100,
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
            bend=partial(gf.components.bend_euler_all_angle, radius=100 + j * 10, p=0.1),
        )

        connect(
            mid_port2,
            end_port,
            bend=partial(gf.components.bend_euler_all_angle, radius=100, p=0.1),
            add_to_component=c,
        )

    return c


@gf.cell
def grating_test(cavity=get_modified_cavity, grating=grating, dx=180, dy=30, name=""):
    """One cavity read out through a grating coupler at each end.

    Parameters
    ----------
    cavity : callable or None
        Cavity factory; None draws the pair of gratings alone.
    dx, dy : float
        Grating separation and the gratings' offset north of the cavity, in microns.
    name : str
        GDS label written when *cavity* is None.
    """
    c = gf.Component()

    width = 0.6

    if cavity is not None:
        cav_cell = cavity()
        cav = c.add_ref(cav_cell).move((0, 0))
        c.add_ref(gf.components.rectangle(size=(70, 15), centered=True, layer=(201, 0)))
        left = cav.ports["left"]
        right = cav.ports["right"]
        width = left.width
    else:
        left = gf.port.Port(
            name="left", center=(0, 0), width=width, orientation=180, layer=gf.get_layer((1, 0))
        )
        right = gf.port.Port(
            name="right", center=(0, 0), width=width, orientation=0, layer=gf.get_layer((1, 0))
        )

        c.add_label(
            text=name,
            position=(0, 0),
            layer=(1, 2),
        )

    g1 = c.add_ref_off_grid(grating(layer=(1, 0), width=width)).rotate(135).move((-dx / 2, dy))
    g2 = c.add_ref_off_grid(grating(layer=(1, 0), width=width)).rotate(45).move((dx / 2, dy))

    R = 40

    connect(
        left,
        g1.ports["o1"],
        taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=0.1),
        add_to_component=c,
    )
    connect(
        right,
        g2.ports["o1"],
        taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=0.1),
        add_to_component=c,
    )

    return c


@gf.cell
def thru_waveguide(length=4700):
    """Loss-reference straight between two edge-coupler tapers, ``freespace`` ports ``length`` microns apart."""
    c = gf.Component()

    ec = make_taper(length=300, extend=40)

    e1 = c.add_ref(ec).move((-length / 2 + 300, 0))
    e2 = c.add_ref(ec).rotate(180).move((length / 2 - 300, 0))

    connect(
        e1.ports["waveguide"],
        e2.ports["waveguide"],
        add_to_component=c,
    )

    return c
