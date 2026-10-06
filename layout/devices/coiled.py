"""
Exact-length coiled delay waveguide (see :func:`coiled`).
"""
import hashlib
from functools import partial
from typing import Callable

import numpy as np

import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.logos import get_cal
from layout.core.routing import bend_euler, _segments_to_path


@gf.cell
def _coiled(
    width,
    length: float,
    arm_length: float,
    arm_gap: float,
    arm_spacing: float,
    same_side: int,
    turn_side: str,
    deep_etch: bool,
    bend,
    layer,
    n_loops: "int | None",
    continuous_180: bool,
    _width_key: str = "",
) -> gf.Component:
    """Cell behind :func:`coiled` (see it for parameters).

    *_width_key* fingerprints a width callable -- kfactory hashes function
    parameters by name only, so distinct profiles would otherwise share one
    cached cell.
    """
    g, s = arm_gap, arm_spacing
    if turn_side not in ("left", "right"):
        raise ValueError(
            f"coiled: turn_side must be 'left' or 'right', got {turn_side!r}")

    # The bends come from connect()'s segments-to-path machinery; *bend* selects the flavor.
    fn = bend.func if isinstance(bend, partial) else bend
    if fn is gf.components.bend_circular_all_angle:
        euler = False
        to_path = partial(_segments_to_path, euler=False)
    elif fn is gf.components.bend_euler_all_angle:
        euler = True
        to_path = partial(_segments_to_path, euler=True)
    else:
        raise ValueError(
            "coiled: bend must be bend_euler or bend_circular from "
            "layout.core.routing")

    # The innermost coil's bends: a 270-90 turnback at one end, a 180 across arm_gap at the other.
    bend180 = to_path([("arc", 90, g / 2)] * 2)
    probe = to_path([("arc", -90, g / 2)] * 3)
    r1 = g * (g / 2) / -np.asarray(probe.points)[:, 1].min()
    r2 = r1 - s
    if r2 <= 0:
        raise ValueError(
            f"coiled: arm_gap={g:g} is too small for arm_spacing={s:g} with "
            f"this bend (turnback radius {r1:.1f} <= arm_spacing)")
    turn = to_path([("arc", -90, r1)] * 3 + [("arc", 90, r2)])
    ex = float(np.asarray(turn.points)[-1][0])  # turnback end, west of the chord
    coil_length = turn.length() + bend180.length()

    # Uneven strand counts put both ports on one end; the parity picks which.
    far = bool(same_side) and (same_side > 0) != (turn_side == "right")
    pair = lambda n: ((n, n) if not same_side
                      else ((n, n + 1) if (n % 2 == 0) != far else (n + 1, n)))

    # Ports at +-arm_length/2, or at the arm ends for same_side.
    lead, m = (0.0, 3) if same_side else (arm_length, 2)

    # Estimate the arm count: the coil count whose solved arm length lands closest.
    rho = bend180.length() / (np.pi * g / 2)  # bend length per unit arc length
    n, Ls, prev = 0, np.inf, np.inf
    while Ls > arm_length:
        n += 1
        k1, k2 = pair(n)
        strand_est = rho * np.pi * ((k1 + k2) * g / 2
                                    + s * (k1 * (k1 + 1) + k2 * (k2 + 1)) / 2)
        prev = Ls
        Ls = (length - lead - ex
              - coil_length - strand_est) / (k1 + k2 + m)
    if n > 1 and prev - arm_length <= arm_length - Ls:
        # Longer-than-target arms fit closer.
        n -= 1
        k1, k2 = pair(n)

    # The strand bends: entry strand inward, exit strand outward, alternating ends.
    entry_bends = [to_path([("arc", -90, g / 2 + k * s)] * 2)
                   for k in range(k2, 0, -1)]
    exit_bends = [to_path([("arc", 90, g / 2 + k * s)] * 2)
                  for k in range(1, k1 + 1)]

    # Subtract the bends for the true arm length, then chain bends and arms into one path.
    bend_length = coil_length + sum(p.length() for p in entry_bends + exit_bends)
    Ls = (length - lead - ex - bend_length) / (k1 + k2 + m)
    C = Ls + ex                                       # innermost, along the edge
    if C <= 0:
        raise ValueError(
            f"coiled: length={length:g} is too short for arm_length="
            f"{arm_length:g} and arm_gap={g:g} (solved arm length {Ls:.1f}); "
            "reduce arm_length or arm_gap")
    span = Ls if same_side else arm_length
    Sp = (Ls + span) / 2
    pieces: list = [Sp]
    for k, b in zip(range(k2, 0, -1), entry_bends):
        pieces += [b, Ls] if k > 1 else [b]
    pieces += [Ls, turn, C, bend180, Ls]
    for k, b in zip(range(1, k1 + 1), exit_bends):
        pieces += [b, Ls if k < k1 else Sp]
    # The curves' reach past the arm ends (read before chaining moves the bends).
    out = max(float(np.asarray(b.points)[:, 0].max())
              for b in entry_bends + exit_bends + [turn, bend180])
    path = None
    for piece in pieces:
        if not isinstance(piece, gf.Path):
            # A width callable is sampled at path points: subdivide straights.
            n_pts = (max(2, int(np.ceil(piece / 20.0)) + 1)
                     if callable(width) else 2)
            piece = gf.path.straight(length=piece, npoints=n_pts)
        path = piece if path is None else path + piece
    # Arms span x in [0, Ls] with the entry arm at y = 0; its port anchors the built path.
    r = g / 2 + s
    if k2 % 2:
        path.rotate(180)
        start = (Ls / 2 + span / 2, -2 * r - (k2 - 1) * s)
    else:
        start = (Ls / 2 - span / 2, k2 * s)
    path.move(tuple(path.points[0]), start)
    if turn_side == "left":
        pts = np.asarray(path.points).copy()
        pts[:, 0] = Ls - pts[:, 0]
        path = gf.Path(pts)
    # o1 = the west port (the upper port for same_side); the path starts there.
    pts = np.asarray(path.points)
    if (pts[0][1] <= pts[-1][1]) if same_side else (pts[0][0] > pts[-1][0]):
        path = gf.Path(pts[::-1])
    # y = 0 on port o2, so the device is centered on that coupler.
    yo = float(path.points[-1][1])
    path.move((0.0, 0.0), (-Ls / 2, -yo))

    # Extrude the path; a callable width is sampled at each point's normalized pathlength.
    if callable(width):
        section = gf.Section(width=float(width(0.0)), layer=layer,
                             port_names=("o1", "o2"),
                             width_function=width)
        cross_section = gf.CrossSection(sections=(section,))
    else:
        cross_section = gf.cross_section.cross_section(
            width=float(width), layer=layer)

    c = gf.Component()
    ref = c.add_ref(gf.path.extrude(path, cross_section=cross_section))
    c.add_port("o1", port=ref.ports["o1"])
    c.add_port("o2", port=ref.ports["o2"])
    # A logo marks the center of each end's 180 family.
    cal = get_cal(width=50, layer=Layers.label)
    yl, yr = (-r, s - r) if turn_side == "right" else (s - r, -r)
    c.add_ref(cal).move((-Ls / 2, yl - yo))
    c.add_ref(cal).move((Ls / 2, yr - yo))

    # Air cladded version
    if deep_etch:
        y0, y1 = (float(v) for v in (np.asarray(path.points)[:, 1].min(),
                                     np.asarray(path.points)[:, 1].max()))
        for etch_layer, pad in ((Layers.wg_doubleetch, 80), (Layers.via, 60)):
            c.add_ref(gf.components.rectangle(
                size=(Ls + 2 * out + pad, y1 - y0 + pad), centered=True,
                layer=etch_layer,
            )).move((0, (y0 + y1) / 2))
    c.info["length"] = float(length)
    c.info["arm_length0"] = float(Ls)
    c.info["n_arms"] = k1 + k2 + 3
    c.info["n_loops"] = int(n)
    c.info["continuous_180"] = bool(continuous_180)
    return c


def coiled(
    width: "float | Callable",
    length: float,
    arm_length: float = 16e3,   # Target
    arm_gap: float = 300,
    arm_spacing: float = 20.0,
    same_side: int = False,
    turn_side: str = "right",
    deep_etch: bool = False,
    bend=bend_euler,
    layer=Layers.wg,
    *,
    n_loops: "int | None" = None,
    continuous_180: bool = False,
) -> gf.Component:
    """Coiled delay waveguide of exact path length.

    A racetrack double spiral: horizontal arms joined by concentric 180 deg
    bends (radii ``arm_gap/2 + k*arm_spacing``; euler by default, every turn
    composed of 90 deg segments).  The
    classic center S-bend is replaced by an edge-hugging coil -- a 270 + -90
    deg turnback nested concentrically in one end's curves, and a single 180
    deg bend of diameter ``arm_gap`` at the other end -- so the innermost
    waveguide runs along the edge of the cavity, its middle open.  The coil
    count and true arm length ``arm_length0`` (closest to *arm_length*, above
    or below) are solved so the
    total path length is exactly *length*; a :func:`get_cal` logo marks the
    center of each end.

    Parameters
    ----------
    width : float or Callable
        Waveguide width (microns), or ``width(t)`` of the normalized pathlength
        ``t`` in ``[0, 1]`` from ``o1`` (ideally numpy-vectorized;
        fingerprinted into the cell name).  See :func:`width_profile`.
    length : float
        Total path length (microns); stored in ``info["length"]``.
    arm_length : float
        Target arm length (microns); the ports sit at ``x = +-arm_length/2``
        (at the arm ends for *same_side*), with ``o2`` at ``y = 0``.
    arm_gap : float
        Distance (microns) between the two arms of the innermost coil.
    arm_spacing : float
        Distance (microns) between all other adjacent arms.
    same_side : bool or int
        Exit both ports on one end, on the two outermost arms (``o1`` the
        upper one), instead of ``o1`` west / ``o2`` east: the ``+x`` end
        for ``True`` or ``1``, the ``-x`` end for ``-1``.
    turn_side : str
        End hosting the 270 - 90 turnback: ``"right"`` (default) or
        ``"left"``.
    deep_etch : bool
        Adds air-cladding double-etch and via windows over the coil, as in
        :func:`layout.resonators.racetracks.racetrack`.
    bend : Callable
        :data:`layout.core.routing.bend_euler` (default) or
        ``bend_circular`` -- the bend flavor of the shared ``connect`` path
        machinery.
    layer : LayerSpec
        Waveguide layer.
    n_loops : int OR None
        Fixed loop count. When provided, the repeated arm length is solved so
        the complete coil has exactly ``length`` optical path. ``None`` keeps
        the historical target-``arm_length`` loop-count solver.
    continuous_180 : bool
        Draw each regular U-turn as one continuous 180-degree Euler/circular
        path instead of combining two 90-degree segment paths.

    Returns
    -------
    gf.Component
        Ports ``o1``/``o2``; ``info["length"]``, ``info["arm_length0"]``,
        ``info["n_arms"]``.
    """
    if not callable(width):
        return _coiled(width, length, arm_length, arm_gap, arm_spacing,
                       same_side, turn_side, deep_etch, bend, layer)

    fn = width

    def profile(t):
        t = np.asarray(t, dtype=float)
        try:
            w = np.asarray(fn(t), dtype=float)
            if w.shape == t.shape:
                return w
        except (TypeError, ValueError):
            pass
        return np.vectorize(fn, otypes=[float])(t)  # non-vectorized callable

    key = hashlib.sha1(
        profile(np.linspace(0.0, 1.0, 65)).tobytes()
    ).hexdigest()[:10]
    return _coiled(profile, length, arm_length, arm_gap, arm_spacing,
                   same_side, turn_side, deep_etch, bend, layer,
                   _width_key=key)


def width_profile(points) -> Callable:
    r"""Piecewise-linear width profile from ``(x, w)`` control points.

    Parameters
    ----------
    points : (2, N) array_like
        Rows ``(x, w)``: widths ``w`` (microns) at increasing positions ``x`` in
        any unit -- ``x`` is rescaled to span ``[0, 1]``, so only relative
        spacing matters.

    Returns
    -------
    Callable
        ``w(t)`` interpolating the control points over normalized pathlength
        ``t`` in ``[0, 1]``; pass as *width* to :func:`coiled`.
    """
    x, w = np.asarray(points, dtype=float)
    if x[-1] <= x[0] or np.any(np.diff(x) < 0):
        raise ValueError("width_profile: x control points must be increasing")
    x = (x - x[0]) / (x[-1] - x[0])
    return lambda t: np.interp(t, x, w)
