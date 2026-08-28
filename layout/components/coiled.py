"""Exact-length coiled delay waveguide (see :func:`coiled`)."""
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
    same_side: bool,
    turn_side: str,
    bend,
    layer,
    n_loops: "int | None",
    continuous_180: bool,
    _width_key: str = "",
) -> gf.Component:
    """Cell behind :func:`coiled` (see it for parameters).

    *_width_key* fingerprints a width callable — kfactory hashes function
    parameters by name only, so distinct profiles would otherwise share one
    cached cell.
    """
    g, s = arm_gap, arm_spacing
    if turn_side not in ("left", "right"):
        raise ValueError(
            f"coiled: turn_side must be 'left' or 'right', got {turn_side!r}")

    # The bends come from the segments-to-path machinery behind connect();
    # *bend* only selects its flavor.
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

    # (2) The innermost coil's bends, created first (the arm-count estimate
    #     needs their lengths); every turn is composed of 90 deg segments.
    #     A 270 - 90 turnback nested concentrically in one end's curves, at
    #     the radius that dips exactly arm_gap below the entry arm, and a
    #     180 of diameter arm_gap at the other end.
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

    # (1) Either estimate the loop count from a target arm length, or use a
    #     fixed loop count and solve the arm length from the exact total.
    rho = bend180.length() / (np.pi * g / 2)  # bend length per unit arc length
    if n_loops is not None:
        n = int(n_loops)
        if n < 1 or n != n_loops:
            raise ValueError("coiled: n_loops must be a positive integer")
        k1, k2 = ((n, n) if not same_side
                  else ((n, n + 1) if n % 2 == 0 else (n + 1, n)))
    else:
        n, Ls, prev = 0, np.inf, np.inf
        while Ls > arm_length:
            n += 1
            # Uneven strand counts put both ports on the east side.
            k1, k2 = ((n, n) if not same_side
                      else ((n, n + 1) if n % 2 == 0 else (n + 1, n)))
            strand_est = rho * np.pi * (
                (k1 + k2) * g / 2
                + s * (k1 * (k1 + 1) + k2 * (k2 + 1)) / 2
            )
            prev = Ls
            Ls = (length - arm_length - ex
                  - coil_length - strand_est) / (k1 + k2 + 2)
        if n > 1 and prev - arm_length <= arm_length - Ls:
            # Longer-than-target arms fit closer; ports stay at +-arm_length/2.
            n -= 1
            k1, k2 = ((n, n) if not same_side
                      else ((n, n + 1) if n % 2 == 0 else (n + 1, n)))

    # (2) The strand bends: entry strand inward, exit strand outward.  Strand
    #     bends alternate ends on their own, so each end's 180s stay
    #     concentric with gap arm_spacing.
    if continuous_180:
        turn180 = (
            lambda radius, angle: gf.path.euler(
                radius=radius,
                angle=angle,
                use_eff=True,
            )
            if euler
            else gf.path.arc(radius=radius, angle=angle)
        )
        entry_bends = [turn180(g / 2 + k * s, -180)
                       for k in range(k2, 0, -1)]
        exit_bends = [turn180(g / 2 + k * s, 180)
                      for k in range(1, k1 + 1)]
    else:
        entry_bends = [to_path([("arc", -90, g / 2 + k * s)] * 2)
                       for k in range(k2, 0, -1)]
        exit_bends = [to_path([("arc", 90, g / 2 + k * s)] * 2)
                      for k in range(1, k1 + 1)]

    # (3) Subtract the bends from the total length to get the true arm
    #     length, and combine bends and arms into one path (turnback on the
    #     right, mirrored later); the ports land at x = +-arm_length/2.
    bend_length = coil_length + sum(p.length() for p in entry_bends + exit_bends)
    if n_loops is None:
        Ls = (length - arm_length - ex - bend_length) / (k1 + k2 + 2)
    else:
        # Fixed loop count: all repeated straight units share the solved arm
        # length, giving k1+k2+3 units in the complete path.
        Ls = (length - ex - bend_length) / (k1 + k2 + 3)
        arm_length = Ls
    C = Ls + ex                                       # innermost, along the edge
    if C <= 0:
        raise ValueError(
            f"coiled: length={length:g} is too short for arm_length="
            f"{arm_length:g} and arm_gap={g:g} (solved arm length {Ls:.1f}); "
            "reduce arm_length or arm_gap")
    Sp = (Ls + arm_length) / 2
    pieces: list = [Sp]
    for k, b in zip(range(k2, 0, -1), entry_bends):
        pieces += [b, Ls] if k > 1 else [b]
    pieces += [Ls, turn, C, bend180, Ls]
    for k, b in zip(range(1, k1 + 1), exit_bends):
        pieces += [b, Ls if k < k1 else Sp]
    path = None
    for piece in pieces:
        if not isinstance(piece, gf.Path):
            # A width callable is sampled at path points: subdivide straights.
            n_pts = (max(2, int(np.ceil(piece / 20.0)) + 1)
                     if callable(width) else 2)
            piece = gf.path.straight(length=piece, npoints=n_pts)
        path = piece if path is None else path + piece
    # Arms span x in [0, Ls] with the entry arm at y = 0; the entry strand's
    # port (east side when its bend count is odd) anchors the built path.
    r = g / 2 + s
    if k2 % 2:
        path.rotate(180)
        start = (Ls / 2 + arm_length / 2, -2 * r - (k2 - 1) * s)
    else:
        start = (Ls / 2 - arm_length / 2, k2 * s)
    path.move(tuple(path.points[0]), start)
    if turn_side == "left":
        pts = np.asarray(path.points).copy()
        pts[:, 0] = Ls - pts[:, 0]
        path = gf.Path(pts)
    # o1 = the west port (the upper port for same_side); the path is oriented
    # to start there so a width profile runs o1 -> o2.
    pts = np.asarray(path.points)
    if (pts[0][1] <= pts[-1][1]) if same_side else (pts[0][0] > pts[-1][0]):
        path = gf.Path(pts[::-1])
    # y = 0 on port o2, so the device is centered on that coupler.
    yo = float(path.points[-1][1])
    path.move((0.0, 0.0), (-Ls / 2, -yo))

    # (4) Extrude the path; a callable width is sampled at each path point's
    #     normalized pathlength.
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
    same_side: bool = False,
    turn_side: str = "right",
    bend=bend_euler,
    layer=Layers.wg,
    *,
    n_loops: "int | None" = None,
    continuous_180: bool = False,
) -> gf.Component:
    """Coiled delay waveguide of exact path length, replacing ``gf.components.spiral``.

    A racetrack double spiral: horizontal arms joined by concentric 180 deg
    bends (radii ``arm_gap/2 + k*arm_spacing``; euler by default, every turn
    composed of 90 deg segments).  The
    classic center S-bend is replaced by an edge-hugging coil — a 270 + -90
    deg turnback nested concentrically in one end's curves, and a single 180
    deg bend of diameter ``arm_gap`` at the other end — so the innermost
    waveguide runs along the edge of the cavity, its middle open.  The coil
    count and true arm length ``arm_length0`` (closest to *arm_length*, above
    or below) are solved so the
    total path length is exactly *length*; a :func:`get_cal` logo marks the
    center of each end.

    Parameters
    ----------
    width : float OR Callable
        Waveguide width (um), or ``width(t)`` of the normalized pathlength
        ``t`` in ``[0, 1]`` from ``o1`` (ideally numpy-vectorized;
        fingerprinted into the cell name).  See :func:`width_profile`.
    length : float
        Total path length (um); stored in ``info["length"]``.
    arm_length : float
        Target arm length (um); the ports sit at ``x = +-arm_length/2``,
        with ``o2`` at ``y = 0``.
    arm_gap : float
        Distance (um) between the two arms of the innermost coil.
    arm_spacing : float
        Distance (um) between all other adjacent arms.
    same_side : bool
        Exit both ports on the turn-side end, on the two outermost bottom
        arms (``o1`` the upper one), instead of ``o1`` west / ``o2`` east.
    turn_side : str
        End hosting the 270 - 90 turnback: ``"right"`` (default) or
        ``"left"``.
    bend : Callable
        :data:`layout.core.routing.bend_euler` (default) or
        ``bend_circular`` — the bend flavor of the shared ``connect`` path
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
                       same_side, turn_side, bend, layer, n_loops,
                       continuous_180)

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
                   same_side, turn_side, bend, layer, n_loops,
                   continuous_180, _width_key=key)


@gf.cell
def coiled_same_x_facets(
    width: float = 0.5,
    spiral_length: float = 400e3,
    n_loops: int = 7,
    min_bend_radius: float = 300,
    radius_step: float = 20,
    end_extension_length: float = 900,
    facet_bend_radius: float = 300,
    input_straight_length: float = 3000,
    output_straight_length: float = 2000,
    layer=Layers.wg,
) -> gf.Component:
    """Exact-length Euler coil with vertical facets aligned at the same x.

    The coil uses a fixed loop count, solves its repeated arm length from
    ``spiral_length``, and draws every regular U-turn as a continuous 180-degree
    Euler curve. Equal horizontal extensions followed by opposite 90-degree
    Euler bends place the two vertical facet straights on the same x coordinate.

    ``spiral_length`` excludes the equal end extensions, facet bends, and
    terminal input/output straights. ``info["length"]`` includes all of them;
    ``info["length_excluding_input_output_straights"]`` excludes only the two
    terminal facet straights.
    """
    if min_bend_radius <= 0 or facet_bend_radius <= 0:
        raise ValueError("bend radii must be positive")
    if radius_step <= width:
        raise ValueError("radius_step must exceed the waveguide width")
    if end_extension_length < 0:
        raise ValueError("end_extension_length must be non-negative")
    if input_straight_length <= 0 or output_straight_length <= 0:
        raise ValueError("input/output straight lengths must be positive")

    xs = gf.cross_section.strip(width=width, layer=layer)
    spiral = coiled(
        width=width,
        length=spiral_length,
        n_loops=n_loops,
        arm_gap=2 * min_bend_radius,
        arm_spacing=radius_step,
        same_side=True,
        bend=bend_euler,
        layer=layer,
        continuous_180=True,
    )

    c = gf.Component()
    spiral_ref = c.add_ref(spiral)
    ports = list(spiral_ref.ports)
    upper = max(ports, key=lambda port: port.center[1])
    lower = min(ports, key=lambda port: port.center[1])

    upper_connection = upper
    lower_connection = lower
    if end_extension_length > 0:
        for source_port, is_upper in ((upper, True), (lower, False)):
            extension = c.add_ref(
                gf.components.straight(
                    length=end_extension_length,
                    cross_section=xs,
                )
            )
            extension.connect("o1", source_port)
            if is_upper:
                upper_connection = extension.ports["o2"]
            else:
                lower_connection = extension.ports["o2"]

    bend90 = partial(
        gf.components.bend_euler,
        radius=facet_bend_radius,
        angle=90,
        cross_section=xs,
    )
    input_bend = c.add_ref(bend90())
    input_bend.connect("o1", upper_connection)
    output_bend = c.add_ref(bend90())
    output_bend.connect("o1", lower_connection, mirror=True)

    input_straight = c.add_ref(
        gf.components.straight(
            length=input_straight_length,
            cross_section=xs,
        )
    )
    input_straight.connect("o1", input_bend.ports["o2"])
    output_straight = c.add_ref(
        gf.components.straight(
            length=output_straight_length,
            cross_section=xs,
        )
    )
    output_straight.connect("o1", output_bend.ports["o2"])

    c.add_port("o1", port=input_straight.ports["o2"])
    c.add_port("o2", port=output_straight.ports["o2"])

    bend90_length = float(bend90().info["length"])
    c.info["spiral_length"] = float(spiral.info["length"])
    c.info["end_extension_length"] = float(2 * end_extension_length)
    c.info["bend90_length"] = bend90_length
    c.info["input_straight_length"] = float(input_straight_length)
    c.info["output_straight_length"] = float(output_straight_length)
    c.info["n_loops"] = int(spiral.info["n_loops"])
    c.info["n_arms"] = int(spiral.info["n_arms"])
    c.info["arm_length"] = float(spiral.info["arm_length0"])
    c.info["length_excluding_input_output_straights"] = (
        c.info["spiral_length"]
        + 2 * end_extension_length
        + 2 * bend90_length
    )
    c.info["length"] = (
        c.info["length_excluding_input_output_straights"]
        + input_straight_length
        + output_straight_length
    )

    if abs(c.ports["o1"].center[0] - c.ports["o2"].center[0]) >= 1e-3:
        raise ValueError("coiled_same_x_facets: facet x coordinates do not match")
    if c.ports["o1"].orientation != 90 or c.ports["o2"].orientation != 270:
        raise ValueError("coiled_same_x_facets: facet orientations are incorrect")
    return c


def width_profile(points) -> Callable:
    r"""Piecewise-linear width profile from ``(x, w)`` control points.

    Parameters
    ----------
    points : (2, N) array_like
        Rows ``(x, w)``: widths ``w`` (um) at increasing positions ``x`` in
        any unit — ``x`` is rescaled to span ``[0, 1]``, so only relative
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
