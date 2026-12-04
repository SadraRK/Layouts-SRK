"""
Coplanar impedance and Klopfenstein tapers on ``metal1``.

:func:`cpw_impedance` is the quasi-static coplanar model with kinetic inductance;
:func:`klopfenstein_widths` inverts it into the width profile of a matched taper and
:func:`klopfenstein_taper` draws that profile, signal and ground, into a bond pad.
"""

import gdsfactory as gf
import numpy as np
from scipy.special import ellipk

from layout.core.layers import Layers
from layout.electrooptics.rf import get_rf_crosssection

feed_crosssection = get_rf_crosssection(
    width=160,  # Sized for NbTiN
    gap=5.6,
    ground=150,
    layer=Layers.metal1,
)


def get_wire_crosssection(wire_width, ground_width, ground_gap, wg_width) -> gf.CrossSection:
    """Nanowire cross section: the wire, a ground either side and an optical guide mid-gap.

    Parameters
    ----------
    wire_width, ground_width : float
        Signal wire and ground trace widths, in microns.
    ground_gap : float
        Opening between the grounds' inner edges, in microns.
    wg_width : float
        Width of each optical guide, in microns.

    Returns
    -------
    gf.CrossSection
        Five sections, the signal section named ``o1``/``o2``.
    """
    gap = (ground_gap - wire_width) / 2
    ground_offset = (ground_gap + ground_width) / 2
    wg_offset = wire_width / 2 + gap / 2

    s0 = gf.Section(width=wire_width, offset=0, layer=Layers.metal1, port_names=("o1", "o2"))

    s1 = gf.Section(width=ground_width, offset=ground_offset, layer=Layers.metal1)
    s2 = gf.Section(width=ground_width, offset=-ground_offset, layer=Layers.metal1)

    w1 = gf.Section(width=wg_width, offset=wg_offset, layer=Layers.wg)
    w2 = gf.Section(width=wg_width, offset=-wg_offset, layer=Layers.wg)

    return gf.CrossSection(sections=(s0, s1, s2, w1, w2))


def cpw_impedance(width, gap=5, permittivity=11.7, sheet_inductance=17e-12):
    r"""Characteristic impedance of a coplanar waveguide, with kinetic inductance.

    Zero-thickness, infinite-ground model with :math:`L_k/\ell = L_s/w` (uniform current
    in the center conductor, ignoring the ground return and edge crowding), so
    :math:`Z_0 = \sqrt{(L_g + L_k)/C}`. Monotonically decreasing in ``width``.

    Parameters
    ----------
    width, gap : float or np.ndarray
        Center-conductor width and gap to ground, in microns.
    sheet_inductance : float
        Sheet kinetic inductance :math:`L_s`, in henries per square; 0 for a normal metal.

    Returns
    -------
    float OR np.ndarray
        Impedance, in ohms.
    """
    k = width / (width + 2 * gap)
    permittivity_eff = (1 + permittivity) / 2
    impedance = 30 * np.pi / np.sqrt(permittivity_eff) * ellipk(1 - k**2) / ellipk(k**2)
    velocity = 299792458.0 / np.sqrt(permittivity_eff)
    return np.sqrt(
        (impedance / velocity + sheet_inductance / (width * 1e-6)) * impedance * velocity
    )


def _phi(u, a, terms=25):
    r"""Series for :math:`\phi(u, A) = \int_0^u I_1(A\sqrt{1-y^2})/(A\sqrt{1-y^2})\,dy`."""
    coefficient, integral, total = 1.0, u / 2, u / 2
    for n in range(1, terms):
        coefficient *= a**2 / (4 * n * (n + 1))
        integral = (u / 2 * (1 - u**2) ** n + 2 * n * integral) / (2 * n + 1)
        total = total + coefficient * integral
    return total


def klopfenstein_widths(
    length=4500,
    width=(2.5, 50),
    ground=(1, 150),
    gap=5,
    pad_gap=None,
    pad=(300, 200),
    transition_length=100,
    reflection=0.01,
    npoints=401,
    filename=None,
    **impedance_kwargs,
):
    r"""Width profile of a Klopfenstein CPW impedance taper terminated in a bond pad.

    Impedance endpoints follow from ``width`` through :func:`cpw_impedance`; the taper's
    own ends sit one ripple :math:`\Gamma_m` inside them, as the endpoint reflections are
    part of the Klopfenstein cancellation. A ``filename`` replaces the solved profile with
    a tabulated one, joined linearly between its points.

    Klopfenstein, *Proc. IRE* **44**, 31 (1956), doi:10.1109/JRPROC.1956.274847.

    Parameters
    ----------
    length : float
        Taper length, in microns, excluding ``transition_length`` and the pad.
    width, ground : tuple of float
        Signal and ground widths at the two ends of the taper, in microns, narrow end
        first -- the impedance inversion interpolates on a rising width. The ground
        follows the signal's normalized profile and then holds level through the
        transition and pad.
    gap, pad_gap : float
        Signal-to-ground gap, in microns, along the taper and at the pad; ``pad_gap=None`` holds
        ``gap`` all the way, anything else opens out over the same smoothstep as the pad.
        Only ``gap`` sets the taper's impedance profile -- the pad is not part of the match.
    pad : tuple of float
        Bond pad ``(length, width)``, in microns.
    transition_length : float
        Length of the smoothstep from the taper into the pad, in microns; 0 returns the
        bare taper.
    reflection : float
        In-band reflection ripple :math:`\Gamma_m`; must be below
        :math:`|\ln(Z_2/Z_1)|/2`.
    npoints : int
        Samples along the taper proper.
    filename : str OR Path, optional
        CSV of the whole profile, pad included, one header row then columns position,
        signal width, gap and ground width, in microns; further columns are ignored.
        Either end may be the pad. Every other argument is then unused.
    **impedance_kwargs
        Forwarded to :func:`cpw_impedance`.

    Returns
    -------
    x, width, ground, gap : np.ndarray
        Position along the taper and the local signal width, ground width and gap, in microns,
        narrow end at ``x = 0``.
    """
    if filename is not None:
        x, w, gp, g = np.loadtxt(filename, delimiter=",", skiprows=1, usecols=range(4)).T
        if w[0] > w[-1]:
            x, w, g, gp = x[-1] - x[::-1], w[::-1], g[::-1], gp[::-1]
        return x - x[0], w, g, gp

    if width[1] <= width[0]:
        raise ValueError(
            f"width={width} must run narrow end first; the impedance inversion below "
            "interpolates on a rising width and clamps flat on a falling one"
        )

    x = np.linspace(0, length, npoints)
    width_grid = np.linspace(*width, 1000)
    impedance = cpw_impedance(width_grid, gap, **impedance_kwargs)

    gamma = np.log(impedance[-1] / impedance[0]) / 2
    if reflection >= abs(gamma):
        raise ValueError(f"reflection={reflection} must be below |ln(Z2/Z1)|/2={abs(gamma):.4f}")

    a = np.arccosh(abs(gamma / reflection))
    log_target = np.log(impedance[0] * impedance[-1]) / 2 + (
        gamma / np.cosh(a) * a**2 * _phi(2 * x / length - 1, a)
    )

    w = np.interp(np.exp(log_target), impedance[::-1], width_grid[::-1])
    g = ground[0] + (ground[1] - ground[0]) * (w - w[0]) / (w[-1] - w[0])
    if pad_gap is None:
        pad_gap = gap
    if not transition_length:
        return x, w, g, np.full(x.size, gap)

    # Smoothstep into the pad, then the pad itself; the gap rides the same step.
    s = np.linspace(0, 1, npoints // 4)[1:]
    step = s**2 * (3 - 2 * s)
    x = np.r_[x, length + transition_length * s, length + transition_length + pad[0]]
    w = np.r_[w, w[-1] + (pad[1] - w[-1]) * step, pad[1]]
    g = np.r_[g, np.full(s.size + 1, g[-1])]
    gp = np.r_[np.full(npoints, gap), gap + (pad_gap - gap) * step, pad_gap]

    return x, w, g, gp


def taper_path(x, width, ground=0, gap=5, edge="gap", side=1, path=None) -> gf.Path:
    """Path along one edge of a coplanar taper, from the arrays of :func:`klopfenstein_widths`.

    Parameters
    ----------
    x : np.ndarray
        Position along the taper, in microns, increasing.
    ground, gap : float or np.ndarray
        Scalars, or per-point arrays as :func:`klopfenstein_widths` returns them.
    edge : str
        ``"signal"`` (signal edge), ``"gap"`` (gap center), ``"inner"`` or ``"outer"``
        (ground trace edges).
    side : int
        ``+1`` or ``-1``, which side of the center conductor; ``+1`` is port.
    path : gf.Path, optional
        Centerline the taper is swept along, ``x`` measured as length along it; the edge
        spans ``x[0]`` to ``x[-1]``, joined linearly between ``x`` and the path's own points.
        ``None`` is a straight centerline along the x axis.
    """
    offset = side * (
        width / 2 + {"signal": 0, "gap": gap / 2, "inner": gap, "outer": gap + ground}[edge]
    )
    if path is None:
        return gf.Path(np.c_[x, offset])

    points = path.points
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    keep = np.r_[True, np.diff(length) > 1e-9]
    points, length = points[keep], length[keep]
    heading = np.unwrap(np.arctan2(*np.diff(points, axis=0).T[::-1]))
    # Each vertex faces between its two segments; samples between vertices interpolate it.
    angle = np.r_[heading[0], (heading[:-1] + heading[1:]) / 2, heading[-1]]
    # Path points within a nanometer of a profile point would leave a segment with no direction.
    k = np.clip(np.searchsorted(x, length), 1, len(x) - 1)
    clear = np.minimum(np.abs(length - x[k - 1]), np.abs(length - x[k])) > 1e-3
    s = np.union1d(x, length[(length > x[0]) & (length < x[-1]) & clear])
    a = np.interp(s, length, angle)
    centerline = np.c_[np.interp(s, length, points[:, 0]), np.interp(s, length, points[:, 1])]
    offset = np.interp(s, x, np.broadcast_to(offset, np.shape(x)))
    return gf.Path(centerline + offset[:, None] * np.c_[-np.sin(a), np.cos(a)])


@gf.cell
def klopfenstein_taper(
    length=1000,
    width=(2.5, 50),
    ground=(1, 150),
    gap=5,
    pad_gap=None,
    pad=(300, 200),
    transition_length=100,
    reflection=0.01,
    filename=None,
    layer=Layers.metal1,
    **impedance_kwargs,
):
    r"""Klopfenstein CPW impedance taper terminated in a bond pad, signal and ground traces.

    The profile is :func:`klopfenstein_widths`, drawn on ``layer``.

    Parameters
    ----------
    length : float
        Taper length, in microns, excluding ``transition_length`` and the pad.
    width, ground : tuple of float
        Signal and ground widths at the two ends of the taper, in microns, narrow end
        first. The ground holds level through the transition and pad.
    gap, pad_gap : float
        Signal-to-ground gap, in microns, along the taper and at the pad; ``pad_gap=None``
        holds ``gap`` all the way. Only ``gap`` sets the impedance profile.
    pad : tuple of float
        Bond pad ``(length, width)``, in microns.
    transition_length : float
        Length of the smoothstep from the taper into the pad, in microns; 0 draws the
        bare taper.
    reflection : float
        In-band reflection ripple :math:`\Gamma_m`; must be below
        :math:`|\ln(Z_2/Z_1)|/2`.
    filename : str OR Path, optional
        Tabulated profile, pad included, as :func:`klopfenstein_widths` reads it; every other
        profile argument is then unused.
    layer : LayerSpec
        Layer of the signal and ground traces.
    **impedance_kwargs
        Forwarded to :func:`cpw_impedance`.

    Returns
    -------
    gf.Component
        Electrical ports ``e1`` at the narrow end, one Klopfenstein ripple inside
        ``width[0]``, and ``e2`` at the pad, at the pad width; both carry the whole drawn
        span as ``info["pathlength"]``. Only the signal section reads back off their
        ``cross_section``.
    """
    c = gf.Component()
    x, w, g, gp = klopfenstein_widths(
        length,
        width,
        ground,
        gap,
        pad_gap,
        pad,
        transition_length,
        reflection,
        filename=filename,
        **impedance_kwargs,
    )

    signal = taper_path(x, w, gap=gp, edge="signal").points
    c.add_polygon(np.vstack([signal, signal[::-1] * (1, -1)]), layer=layer)

    for side in [-1, 1]:
        inner = taper_path(x, w, g, gp, "inner", side).points
        outer = taper_path(x, w, g, gp, "outer", side).points
        c.add_polygon(np.vstack([inner, outer[::-1]]), layer=layer)

    for name, i, orientation in [("e1", 0, 180), ("e2", -1, 0)]:
        port = c.add_port(
            name=name,
            center=(x[i], 0),
            orientation=orientation,
            port_type="electrical",
            cross_section=get_rf_crosssection(
                width=gf.snap.snap_to_grid2x(w[i]),  # ports must sit on the 2 nm grid
                gap=gp[i],
                ground=gf.snap.snap_to_grid2x(g[i]),
                layer=layer,
            ),
        )
        port.info["pathlength"] = float(x[-1] - x[0])

    return c
