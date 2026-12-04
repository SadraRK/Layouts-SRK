"""
Nanowire transducer swept along a path between two impedance tapers.

The through-line counterpart to :func:`layout.superconducting.resonators.resonator`:
the same shielded wire and its two optical waveguides, but driven from both ends through a
:func:`layout.superconducting.microwave.klopfenstein_taper` rather than coupled
off a feedline stub. :func:`transducer` sweeps the whole cross section, tapers included,
along any centerline; :func:`layout.devices.meanders.meander_path` is the default.
"""

import inspect
import warnings
from functools import partial

import gdsfactory as gf
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from layout.acoustics.phononics import phononic_shield
from layout.core.layers import Layers
from layout.core.routing import connect
from layout.core.text import text
from layout.devices.couplers import directional_coupler_straight, y_junction
from layout.devices.meanders import meander_path
from layout.superconducting.microwave import (
    get_wire_crosssection,
    klopfenstein_taper,
    klopfenstein_widths,
    taper_path,
)


def _taper_profile(taper_spec) -> dict:
    """The :func:`klopfenstein_widths` keywords ``taper_spec`` draws with, defaults included."""
    params = inspect.signature(taper_spec).parameters.values()
    profile = {p.name: p.default for p in params if p.kind is not p.VAR_KEYWORD}
    # Impedance keywords a partial binds sit under **kwargs, out of the signature.
    profile.update(getattr(taper_spec, "keywords", {}))
    del profile["layer"]  # draws the taper but never reaches the solver
    return profile


@gf.cell
def _wire_piece(path, wire_width, ground_width, ground_gap, wg_width, slab_width, shield_spec):
    """Bare wire swept along ``path``, guides in its gaps and the shield either side."""
    c = gf.Component()
    cs = get_wire_crosssection(wire_width, ground_width, ground_gap, wg_width)
    c.add_ref(gf.path.extrude(path, cross_section=cs))
    straight = len(path.points) == 2  # tiles the shield's unit cell rather than sweeping it
    c.add_ref(shield_spec(path.length() if straight else path, slab_width=slab_width))
    return c


def _place(c, path, factory, *args) -> None:
    """Add ``factory(path, *args)`` to ``c``, built from ``path`` moved to start at the origin.

    Pieces congruent up to a turn and a shift then share one cell. A start at a right angle
    rounds the turn exactly, so the copies hash alike and sit on grid.
    """
    p = path.points
    angle = float(np.degrees(np.arctan2(*(p[1] - p[0])[::-1])))
    square = abs(angle / 90 - round(angle / 90)) < 1e-9
    if square:
        angle = 90 * round(angle / 90)
    a = np.radians(angle)
    cos, sin = (round(np.cos(a)), round(np.sin(a))) if square else (np.cos(a), np.sin(a))
    local = (p - p[0]) @ np.array([[cos, -sin], [sin, cos]])
    ref = (c.add_ref if square else c.add_ref_off_grid)(factory(gf.Path(np.round(local, 6)), *args))
    ref.drotate(angle)
    ref.dmove(tuple(np.round(p[0], 3)) if square else tuple(p[0]))


def _arc_pair(offset, run):
    """Length and radius of two equal circular arcs stepping ``offset`` across ``run``."""
    if offset == 0:
        return run, np.inf
    theta = 2 * np.arctan(offset / run)
    radius = run / (2 * np.sin(theta))
    return 2 * radius * theta, radius


def _converge(step, radius, extra):
    """Run, in microns, over which two guides ``2 * step`` wider than a coupler's branches
    meet it on circular S-bends no tighter than ``radius``, and how far the left arm bows out
    at mid run to be ``extra`` longer.
    """
    run = np.sqrt(max(4 * step * radius - step**2, 0.0)) if step else 0.0
    if not extra:
        return run, 0.0
    while True:
        target = _arc_pair(step, run)[0] + extra

        def excess(bow, run=run, target=target):
            return _arc_pair(bow, run / 2)[0] + _arc_pair(step + bow, run / 2)[0] - target

        if excess(0.0) < 0 < excess(10 * run):
            bow = brentq(excess, 0.0, 10 * run)
            if min(_arc_pair(bow, run / 2)[1], _arc_pair(step + bow, run / 2)[1]) >= radius:
                return run, bow
        run += 10


def _warn_if_folded(path, s, half) -> None:
    """Warn where a cross section ``half`` wide either side of ``path`` would meet itself.

    ``half`` is the half width at each length ``s`` along the path. Two stretches meet when
    they come closer than their half widths together without being neighbors along the path;
    a bend folds its inner edge when it is tighter than the half width there.
    """
    points = path.points
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    t = np.arange(0, length[-1], float(np.min(half)) / 2)
    q = np.c_[np.interp(t, length, points[:, 0]), np.interp(t, length, points[:, 1])]
    h = np.interp(t, s, half)
    near = cKDTree(q).query_ball_point(q, 2 * h)
    i = np.repeat(np.arange(t.size), [len(n) for n in near])
    j = np.concatenate(near).astype(int)
    meet = (np.hypot(*(q[i] - q[j]).T) < h[i] + h[j]) & (
        np.abs(t[i] - t[j]) > np.pi * (h[i] + h[j])
    )
    if meet.any():
        k = int(np.argmax(meet))
        warnings.warn(
            f"transducer: the path brings the cross section onto itself near "
            f"({q[i[k], 0]:.0f}, {q[i[k], 1]:.0f}) um",
            stacklevel=3,
        )

    # Joins leave nanometer segments whose direction is noise; they carry no bend.
    real = np.r_[True, np.diff(length) > 1e-3]
    points, length = points[real], length[real]
    d = np.diff(points, axis=0)
    turn = np.maximum(np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))), 1e-12)
    bend = (np.hypot(*d.T)[:-1] + np.hypot(*d.T)[1:]) / 2 / turn
    tight = bend < np.interp(length[1:-1], s, half)
    if tight.any():
        k = int(np.argmax(tight))
        warnings.warn(
            f"transducer: a {bend[k]:.0f} um bend near ({points[k + 1, 0]:.0f}, "
            f"{points[k + 1, 1]:.0f}) um folds the inner edge of the cross section",
            stacklevel=3,
        )


@gf.cell
def transducer(
    path=None,
    wire_width=0.2,
    ground_width=1,
    ground_gap=11,
    wg_width=1,
    slab_width=15,
    radius=100,
    taper_spec=klopfenstein_taper,
    coupler_spec=y_junction,
    exit_turn=-90,
    exit_radius=None,
    exit_pitch=20,
    imbalance=0.0,
    ground_pad=None,
    legends=(),
    phononic_shield_spec=phononic_shield,
    shield_leads=True,
    label="",
    label_layer=Layers.metal1,
    str_tether=None,
):
    """Nanowire transducer swept along ``path``, an impedance taper into a bond pad at each end.

    The wire is the one :func:`resonator` carries -- signal and grounds on ``metal1``, an
    optical waveguide down the middle of each coplanar gap on ``wg``, phononic shield on
    ``wg_doubleetch`` -- run as a through line. The taper profile, pad first, covers the
    first and the last stretch of ``path`` as long as the profile, and the wire's own cross
    section the rest, so a taper follows whatever bends the path takes. Each guide runs down
    the center of its gap, rounded at ``radius`` (or less, where the profile's turns are too
    close together for it) with the signal edge moved to keep the gap centered on it. The
    shield runs a fixed distance outside each guide, set by ``slab_width`` at the wire, and
    stops before the pads. Beyond each pad the two guides turn by ``exit_turn`` together,
    then meet a coupler between them, so the two couplers close a Mach-Zehnder around the
    wire, or run on as two phase modulators without one.

    Parameters
    ----------
    path : gf.Path OR list of gf.Path, optional
        Centerline from the ``e1`` pad to the ``e2`` pad, longer than two taper profiles, or
        its pieces end to end. A piece that holds only wire is drawn once per shape and
        placed; a straight one tiles its shield.
        ``None`` is a :func:`meander_path` whose leads are as long as the profile and turn at
        twice the taper's widest half width.
    wire_width, ground_width : float
        Signal wire and ground trace widths, in microns, between the tapers.
    ground_gap : float
        Opening between the grounds' inner edges, in microns.
    wg_width : float
        Width of each optical waveguide, in microns.
    slab_width : float
        Opening between the two shield bands along the wire, in microns.
    radius : float
        Tightest bend radius of the optics past each pad, and of the rounded gap center the
        guides follow through each taper, in microns.
    taper_spec : callable
        :func:`klopfenstein_taper` or a partial of it, read for its profile only. Its narrow
        end and ``gap`` are overridden by the wire's cross section; a bound ``filename``
        profile is used as is and its narrow end must match the wire.
    coupler_spec : callable, optional
        :func:`y_junction`, or a 2x2 with the standard ``o1``-``o4`` numbering, joining the
        two guides past each pad, its fan-out straightened by
        :func:`directional_coupler_straight`; ``None`` leaves each guide its own output.
    exit_turn : float
        Turn, in degrees, every output takes past its pad, counterclockwise from the pad's
        outward direction; ``-90`` turns right.
    exit_radius : float, optional
        Radius of that turn, in microns; ``None`` is ``radius``.
    exit_pitch : float
        Spacing of the two guides after their turn, in microns; the outer one runs this much
        further before turning, so neither turn wraps the other.
    imbalance : float
        How much longer, in microns, the interferometer arm on the inner side of the turn at
        ``e2`` is end to end, guides included; the shorter arm past ``e2`` bows out on circular
        arcs to make it so, while the arms past ``e1`` run straight in.
    ground_pad : tuple of float, optional
        ``(length, width)`` of a rectangle, in microns, added to each ground at each pad,
        flush with the pad's end and the ground's inner edge.
    legends : sequence of tuple of float
        Centers of each copy of the legend -- ``label``, then waveguide width, tether pitch,
        wire width and wire length to the millimeter, each on its layer.
    phononic_shield_spec : callable
        Shield along each side, called on its inner edge.
    shield_leads : bool
        Whether the first and last pieces of a ``path`` list carry the shield.
    label : str
        First line of the legend; empty leaves it out.
    label_layer : LayerSpec
        Layer of that line.
    str_tether : str, optional
        Legend line describing the phononic tether; ``None`` writes the shield's pitch.

    Returns
    -------
    gf.Component
        Electrical ports ``e1``/``e2`` at the ends of ``path``; optical ports past ``e1`` and
        then ``e2``, facing ``exit_turn`` off their pads, numbered from ``o1`` -- one per end
        for a 1x2, two for a 2x2 or none. The wire between the tapers lands in
        ``info["length"]``.
    """
    # The guides and shield follow the profile solved from taper_spec's own keywords, so a
    # spec whose reshaping cannot be read would place them against a taper nobody is drawing.
    if not (
        taper_spec is klopfenstein_taper
        or (isinstance(taper_spec, partial) and taper_spec.func is klopfenstein_taper)
    ):
        raise TypeError(
            "transducer: taper_spec must be klopfenstein_taper or a functools.partial of it, "
            f"not {taper_spec!r}; the waveguides are placed from its solved profile."
        )

    c = gf.Component()

    gap = (ground_gap - wire_width) / 2
    profile = _taper_profile(taper_spec)
    x, w, g, gp = klopfenstein_widths(
        **{
            **profile,
            "width": (wire_width, profile["width"][1]),
            "ground": (ground_width, profile["ground"][1]),
            "gap": gap,
        }
    )
    # Tolerant by one Klopfenstein ripple, which sets the solved taper's end inside the wire.
    if not np.allclose((w[0], g[0], gp[0]), (wire_width, ground_width, gap), rtol=0.05):
        raise ValueError(
            f"transducer: taper narrow end (width {w[0]:g}, ground {g[0]:g}, gap {gp[0]:g}) "
            f"does not match the wire (width {wire_width:g}, ground {ground_width:g}, "
            f"gap {gap:g})"
        )
    w, g, gp = (np.r_[wire, v[1:]] for wire, v in ((wire_width, w), (ground_width, g), (gap, gp)))
    pad = int(np.argmax(np.isclose(w, w[-1], rtol=0, atol=1e-6)))
    if pad == x.size - 1:
        raise ValueError("transducer: the taper profile ends without a pad")
    pad_start = float(x[pad])

    # The guide is the gap center, sampled no closer than half a bend radius and rounded at
    # up to radius; the signal edge follows it at half a gap.
    keep = [0]
    for i in range(1, x.size):
        if x[i] - x[keep[-1]] >= radius / 2 or i in (pad, x.size - 1):
            keep.append(i)
    corners = np.c_[x[keep], (w + gp)[keep] / 2]
    d = np.diff(corners, axis=0)
    turn = np.maximum(np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))), 1e-12)
    room = np.minimum(*(np.hypot(*d.T)[k] for k in (slice(None, -1), slice(1, None)))) / 2
    fit = min(radius, float(np.min(room / np.tan(turn / 2))))
    center = gf.path.smooth(corners, radius=fit, bend=gf.path.arc).points
    g, gp = (np.interp(center[:, 0], x, v) for v in (g, gp))
    x, w = center[:, 0], 2 * center[:, 1] - gp
    metal = float(np.max(w / 2 + gp + g))

    run = float(x[-1])
    if path is None:
        path = meander_path(lead_length=run, lead_radius=2 * metal, lead_offset=6 * metal)
    pieces = [path] if isinstance(path, gf.Path) else list(path)
    starts = np.cumsum([0.0] + [float(piece.length()) for piece in pieces])
    total = float(starts[-1])
    if total <= 2 * run:
        raise ValueError(
            f"transducer: the {total:g} um path cannot hold two {run:g} um taper profiles"
        )
    whole = gf.Path(np.vstack([pieces[0].points, *(piece.points[1:] for piece in pieces[1:])]))

    # The profile along the whole path: pad, taper, wire, taper, pad.
    s = np.r_[run - x[::-1], total - run + x]
    w, g, gp = (np.r_[v[::-1], v] for v in (w, g, gp))

    wg_cs = gf.CrossSection(
        sections=(gf.Section(width=wg_width, offset=0, layer=Layers.wg, port_names=("o1", "o2")),),
    )
    shield_offset = slab_width / 2 - (wire_width + gap) / 2
    if shield_offset <= wg_width / 2:
        raise ValueError(
            f"transducer: slab_width={slab_width:g} um puts the shield on the waveguides"
        )
    tether_pitch = inspect.signature(phononic_shield_spec).parameters["pitch"].default
    shielded = (run - pad_start, total - run + pad_start)

    guides = {1: [None, None], -1: [None, None]}
    drawn = {1: 0.0, -1: 0.0}  # each guide's length end to end, for the couplers to balance
    for k, (piece, a, b) in enumerate(zip(pieces, starts[:-1], starts[1:])):
        if a >= run and b <= total - run:
            d = np.diff(piece.points, axis=0)
            turning = float(np.sum(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))))
            for side in (1, -1):
                drawn[side] += float(piece.length()) - side * (wire_width + gap) / 2 * turning
            _place(
                c,
                piece,
                _wire_piece,
                wire_width,
                ground_width,
                ground_gap,
                wg_width,
                slab_width,
                phononic_shield_spec,
            )
            continue

        inside = (s > a + 1e-9) & (s < b - 1e-9)
        t = np.r_[a, s[inside], b]
        wp, gq, gpq = (np.interp(t, s, v) for v in (w, g, gp))

        def edge(kind, side, lo=a, hi=b, out=0.0, t=t, wp=wp, gq=gq, gpq=gpq, piece=piece, a=a):
            """One edge along this piece, pushed ``out`` further from the wire."""
            keep = (t >= lo - 1e-9) & (t <= hi + 1e-9)
            return taper_path(
                t[keep] - a, wp[keep] + 2 * out, gq[keep], gpq[keep], kind, side, piece
            )

        signal = [edge("signal", side).points for side in (1, -1)]
        c.add_polygon(np.vstack([signal[0], signal[1][::-1]]), layer=Layers.metal1)
        for side in (1, -1):
            inner, outer = edge("inner", side).points, edge("outer", side).points
            c.add_polygon(np.vstack([inner, outer[::-1]]), layer=Layers.metal1)

            centerline = edge("gap", side)
            drawn[side] += float(centerline.length())
            guide = c.add_ref(gf.path.extrude(centerline, cross_section=wg_cs))
            if k == 0:
                guides[side][0] = guide.ports["o1"]
            if k == len(pieces) - 1:
                guides[side][1] = guide.ports["o2"]

            lo, hi = max(a, shielded[0]), min(b, shielded[1])
            lead = k in (0, len(pieces) - 1) and len(pieces) > 1
            if hi - lo >= tether_pitch and (shield_leads or not lead):
                c.add_ref(
                    phononic_shield_spec(
                        edge("gap", side, lo, hi, shield_offset),
                        slab_width=0.0,
                        side="left" if side > 0 else "right",
                    )
                )

    c.info["length"] = total - 2 * run
    _warn_if_folded(whole, s, np.maximum(w / 2 + gp + g, (w + gp) / 2 + shield_offset))

    level = (
        None if coupler_spec is None else directional_coupler_straight(coupler_spec=coupler_spec)
    )
    circular = gf.components.bend_circular_all_angle
    outputs = 0
    ends = [(whole.points[0], whole.start_angle + 180), (whole.points[-1], whole.end_angle)]
    for i, (center, facing) in enumerate(ends):
        c.add_port(
            name=f"e{i + 1}",
            center=tuple(center),
            width=gf.snap.snap_to_grid2x(w[0]),
            orientation=facing,
            layer=Layers.metal1,
            port_type="electrical",
        )
        out = np.array([np.cos(np.radians(facing)), np.sin(np.radians(facing))])
        left = np.array([-out[1], out[0]])
        if ground_pad is not None:
            depth, span = ground_pad
            inner = w[0] / 2 + gp[0]  # the ground's inner edge at the pad
            for side in (1, -1):
                corners = [(0, inner), (-depth, inner), (-depth, inner + span), (0, inner + span)]
                c.add_polygon(
                    [tuple(center + a * out + side * b * left) for a, b in corners],
                    layer=Layers.metal1,
                )

        def lateral(port, origin=center, left=left):
            return float(np.dot(np.asarray(port.center, float) - origin, left))

        # Both guides turn toward the edge on one radius, the outer one after exit_pitch more
        # straight so its turn lands just beside the inner one's; it then runs on level.
        right, left_side = sorted((1, -1), key=lambda sd: lateral(guides[sd][i]))
        inner_side, outer_side = (right, left_side) if exit_turn < 0 else (left_side, right)
        inner, outer = guides[inner_side][i], guides[outer_side][i]
        turn = radius if exit_radius is None else exit_radius
        inner = inner.bend_by(exit_turn, bend=circular, radius=turn, add_to_component=c)
        outer = outer.extend(exit_pitch, add_to_component=c)
        outer = outer.bend_by(exit_turn, bend=circular, radius=turn, add_to_component=c)
        heading = facing + exit_turn
        ahead = np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading))])
        aside = np.array([-ahead[1], ahead[0]])
        lag = float(np.dot(np.asarray(inner.center) - outer.center, ahead))
        outer = outer.extend(lag, add_to_component=c)
        # Both run on past the pad's metal, so nothing bows into it.
        reach = w[0] / 2 + gp[0] + (ground_pad[1] if ground_pad else g[0]) + 20
        clear = max(0.0, reach - float(np.dot(np.asarray(inner.center) - center, ahead)))
        inner = inner.extend(clear, add_to_component=c)
        outer = outer.extend(clear, add_to_component=c)
        middle = (np.asarray(inner.center) + outer.center) / 2

        def across(port, origin=middle, aside=aside):
            return float(np.dot(np.asarray(port.center, float) - origin, aside))

        if level is None:
            leaving = sorted((inner, outer), key=across)
        else:
            # Further on, the coupler sits between them. Past e1 the arms run straight in; past
            # e2 the shorter arm bows away from the other, by whatever leaves the whole
            # interferometer's inner arm there ``imbalance`` longer.
            drawn[outer_side] += exit_pitch + lag
            # Positive: the inner arm is short by that much; negative: the outer one is.
            extra = drawn[outer_side] - drawn[-outer_side] + imbalance if i == 1 else 0.0
            extra = 0.0 if abs(extra) < 0.01 else extra  # rounding in the length tally, not a delay
            delayed, other = (inner, outer) if extra >= 0 else (outer, inner)
            q = c.add_ref_off_grid(level)
            q.drotate(heading + 180)
            names = [n for n in ("o1", "o2", "o3", "o4") if n in q.ports]
            toward = [n for n in names if np.cos(np.radians(q.ports[n].orientation - heading)) < 0]
            toward = sorted(toward, key=lambda n: across(q.ports[n]))
            branch = (across(q.ports[toward[1]]) - across(q.ports[toward[0]])) / 2
            step = abs(across(outer) - across(inner)) / 2 - branch
            run, bow = _converge(step, radius, abs(extra))
            centre = (np.asarray(q.ports[toward[0]].center) + q.ports[toward[1]].center) / 2
            q.move(tuple(centre), tuple(middle + run * ahead))
            out_of = np.sign(across(delayed) - across(other))  # bows away from the other arm
            for guide in (inner, outer):
                name = min(toward, key=lambda n, g=guide: abs(across(q.ports[n]) - across(g)))
                if guide is delayed and extra:
                    via = middle + run / 2 * ahead + (across(guide) + out_of * bow) * aside
                    kw = {"width": guide.width, "layer": guide.layer, "name": "via"}
                    stop = gf.Port(center=tuple(via), orientation=heading + 180, **kw)
                    go = gf.Port(center=tuple(via), orientation=heading, **kw)
                    connect(
                        guide,
                        stop,
                        "circular",
                        bend=circular,
                        taper_length=None,
                        add_to_component=c,
                    )
                    connect(
                        go,
                        q.ports[name],
                        "circular",
                        bend=circular,
                        taper_length=None,
                        add_to_component=c,
                    )
                else:
                    connect(
                        guide,
                        q.ports[name],
                        "circular",
                        bend=circular,
                        taper_length=None,
                        add_to_component=c,
                    )
            leaving = sorted((q.ports[n] for n in names if n not in toward), key=across)

        for port in leaving:
            outputs += 1
            c.add_port(name=f"o{outputs}", port=port)

    c.insert_vinsts()  # the couplers may sit at any angle, off grid

    # The legend, as a resonator's: one line per parameter, each on the layer it describes,
    # centered on each point of ``legends``, and the label a line above them.
    if str_tether is None:
        str_tether = f"P={tether_pitch:g}um"
    lines = [
        (label, label_layer, 2.5),
        (f"a={1000 * wg_width:.0f}nm", Layers.wg, 1.5),
        (str_tether, Layers.wg_doubleetch, 0.5),
        (f"w={1000 * wire_width:.0f}nm", Layers.metal1, -0.5),
        (f"l={c.info['length'] / 1000:.0f}mm", Layers.metal1, -1.5),
    ]
    for x, y in legends:
        for line, layer, row in lines:
            if line:
                c.add_ref(text(line, size=50, justify="center", layer=layer)).move(
                    (x, y + 100 * row - 25)
                )

    return c
