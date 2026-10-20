"""
Mach-Zehnder interferometers built from a pair of couplers.
"""

import warnings

import gdsfactory as gf
import numpy as np

from layout.core.constants import c0, n_group_ln
from layout.core.layers import Layers
from layout.core.ports import Port, _baked_radius, get_pathlength
from layout.core.routing import connect
from layout.devices.couplers import directional_coupler_straight


def unbalance_fsr(
    fsr: float,
    wavelength: "float | None" = None,
    group_index: float = n_group_ln,
    is_thz: bool = False,
) -> float:
    r"""Unbalance length (microns) giving a free spectral range of *fsr*.

    *fsr* is a wavelength span in microns around *wavelength* (``None`` = 1.55 microns), or a
    frequency span in THz when *is_thz*, where a wavelength does not apply and giving
    one raises.

    :math:`\Delta L = c / (n_g \Delta\nu)`; a non-positive FSR raises ``ValueError``.
    """
    if np.any(np.asarray(fsr) <= 0):
        raise ValueError(f"fsr must be positive, got {fsr}")
    if is_thz:
        if wavelength is not None:
            raise ValueError(
                "unbalance_fsr: a THz free spectral range is already a frequency span, "
                f"so wavelength={wavelength!r} does not apply; drop it or unset is_thz"
            )
        fsr_hz = fsr * 1e12
    else:
        fsr_hz = c0 / ((1.55 if wavelength is None else wavelength) * 1e-6) ** 2 * fsr * 1e-6
    unbalance_length_m = c0 / (fsr_hz * group_index)
    return unbalance_length_m * 1e6


@gf.cell
def mzi(
    coupler_spec=directional_coupler_straight,
    coupler_spec2=None,
    arrangement="horizontal",
    distance=None,
    unbalance_length=150,
    unbalance_width=None,
    heater_width=None,
    heater_offset=0,
    bend_kwargs=None,
    **kwargs,
):
    """Mach-Zehnder interferometer: two couplers joined by two arms.

    Ports keep the couplers' standard 2x2 numbering (o1/ll, o2/ul, o3/ur,
    o4/lr), so a horizontal ``mzi`` can itself be passed as a ``coupler_spec``.
    Under ``"vertical"`` the names carry through from the couplers but every port
    leaves west, so there are no corners to alias and the device does not serve
    as a ``coupler_spec``.  A 1x2 side (a
    :func:`y_junction`, told apart by its missing ``o4``) contributes
    its stem alone, the ports numbering on west to east: a Y-Y ``mzi`` has
    ``o1``/``o2``, and a Y-2x2 one is itself a 1x2.

    Parameters
    ----------
    coupler_spec, coupler_spec2 : ComponentSpec
        The input and output couplers: a 2x2 carrying the standard numbering,
        or a 1x2 junction (``o1`` stem, ``o2``/``o3`` upper/lower branches)
        that is mirrored on the output side.  ``coupler_spec2`` defaults to
        ``coupler_spec``.
    arrangement : str
        ``"horizontal"`` sets the couplers side by side; ``"horizontal-1arm"``
        does too, but keeps every arm without an unbalance straight (a plain
        ``"ata"`` join) and tilts only the unbalanced arm; ``"vertical"``
        stacks them facing each other and loops the arms round to the right,
        so every port leaves westwards.
    distance : float, optional
        Center-to-center coupler separation, in microns, along x when horizontal and along
        y when vertical.  ``None`` fits the couplers back to back around
        whatever the arms need when horizontal, and when vertical leaves the
        inner loop just room for a clean U-turn at the route's radius, or for
        its heater contacts to peel in.
    unbalance_length : float or (float or None, float or None), optional
        ``(upper, lower)``: the straight each arm gets over a direct join, in
        microns; a negative entry raises.  A
        horizontal arm turns off the axis out of its coupler, rises by half of
        it, and is routed back over the top; a vertical one takes it in line.
        ``0`` still bends the arm and just adds nothing, so both arms bend the
        same way and their bends cancel out of the difference between them --
        given a *distance* wide enough for a clean ``ata`` route -- while
        ``None`` leaves an arm unbent, running straight across; a bent arm
        opposite it (>= 0) is solved, as for ``horizontal-1arm``, to beat it
        by exactly its unbalance.  A scalar reads as ``(u, 0)``, or
        ``(0, -u)`` when negative, and a bare ``None`` as ``(None, None)``.  A
        vertical arm always loops, so ``None`` counts as ``0``, and the lower
        loop nests inside the upper one: the upper arm must be longer by
        enough to clear it at the arms' spacing at the couplers, and anything
        less raises, naming that minimum.
        With ``arrangement="horizontal-1arm"`` the arms do not share their bends:
        ``0`` runs straight like ``None``, and a bent arm (entries must be
        >= 0) is solved -- 90 deg turnouts plus risers when the unbalance
        clears their built-in excess, else bisecting the turnout tilt -- so
        its drawn length beats its own direct join's by exactly the unbalance
        (an arm difference pushed off that by asymmetric couplers warns).
    unbalance_width : float, optional
        Width, in microns, the bent arms are drawn at -- the whole arm when horizontal, the
        unbalance riser alone when vertical -- tapered into over 10 microns
        wherever an arm reaches it at another width.  ``None`` takes the input
        coupler's width.
    heater_width : float, optional
        Width, in microns, of a metal2 strip run the length of each arm.  ``None`` draws no
        heater; anything but a scalar raises ``NotImplementedError``.
    heater_offset : float
        Clearance, in microns, from the waveguide centerline to the near edge of that strip.
        The strip sits on the side of its arm away from the other arm -- outward,
        but inward on a vertical inner loop, where it rides the inside of the
        U-turn and a ``heater_offset + heater_width`` past that turn's tightest
        radius raises ``ValueError`` -- and bends 90 deg away at each end (20
        microns radius) to reach its contact.
    bend_kwargs : dict, optional
        Forwarded to `connect` for the arm routes (``method="ata"`` unless
        given); its ``bend``, ``radius`` (which overrides the bend's own, as in
        `connect`, else 100) and ``cross_section`` also set how the arms turn out
        of their couplers.
    **kwargs
        Forwarded to both coupler specs.

    Returns
    -------
    gf.Component
        Optical ports o1..oN (two per 2x2 side, one per 1x2 side) with
        ll/ul/ur/lr corner aliases on a horizontal mzi's 2x2 sides, the two
        drawn arm lengths (couplers excluded) in ``info["arm_lengths"]``, plus
        electrical ports e1/e2 and e3/e4, one pair per arm, when a heater is
        drawn -- the +y and -y arms when horizontal, the outer and inner loops
        when vertical, where the arms are separated in x instead.
    """
    c = gf.Component()

    if coupler_spec2 is None:
        coupler_spec2 = coupler_spec

    contact_radius = 20  # of the 90 deg bend each heater end takes to its contact
    heater_cs = None
    if heater_width is not None:
        if not np.isscalar(heater_width):
            raise NotImplementedError("Only a scalar heater_width (strip width) is implemented")
        heater_cs = gf.CrossSection(
            sections=(
                gf.Section(
                    width=heater_width,
                    offset=heater_offset + heater_width / 2,
                    layer=Layers.metal2,
                    port_names=("o1", "o2"),
                ),
            )
        )

    # A scalar unbalance goes on one arm and 0 on the other, so both still bend.
    if unbalance_length is None or np.isscalar(unbalance_length):
        unbalance_length = (
            (None, None)
            if unbalance_length is None
            else (max(unbalance_length, 0), max(-unbalance_length, 0))
        )
    if any(u is not None and u < 0 for u in unbalance_length):
        raise ValueError(
            f"mzi: unbalance_length entries must be >= 0, got {unbalance_length}; "
            "put the excess on the other arm"
        )

    bent = [u is not None for u in unbalance_length]  # arms that turn off the axis
    one_arm = arrangement == "horizontal-1arm"
    if one_arm:
        bent = [bool(u) for u in unbalance_length]  # zero-unbalance arms run straight

    risers = [(u or 0) / 2 for u in unbalance_length]

    bend_kwargs = dict(bend_kwargs or {})
    bend_kwargs.setdefault("method", "ata")

    c1 = c.add_ref(coupler_spec(**kwargs))
    c2 = c.add_ref(coupler_spec2(**kwargs))

    def sides(ref, output):
        """A coupler's arm-side port names (upper, lower) and its outer ones."""
        if "o4" in {p.name for p in ref.ports}:
            return (("o2", "o1"), ("o3", "o4")) if output else (("o3", "o4"), ("o1", "o2"))
        if output:
            ref.mirror_x()  # branches face the arms, the stem leaves east
        return ("o2", "o3"), ("o1",)

    arms1, outer1 = sides(c1, False)
    arms2, outer2 = sides(c2, True)

    coupler_width = c1.ports[arms1[0]].width

    if unbalance_width is None:
        unbalance_width = coupler_width

    arm_widths = [c1.ports[n].width for n in arms1] + [c2.ports[n].width for n in arms2]
    unbalance_taper = 10 if any(bent) and any(w != unbalance_width for w in arm_widths) else 0

    # The arms turn out of their couplers at the radius `connect` routes them at.
    radius = bend_kwargs["radius"] = (
        bend_kwargs.get("radius") or _baked_radius(bend_kwargs.get("bend")) or 100
    )
    turn = dict(bend_kwargs, bend=bend_kwargs.get("bend") or radius, radius=radius)
    turn = {k: turn[k] for k in ("bend", "radius", "cross_section") if k in turn}

    if arrangement in ("horizontal", "horizontal-1arm"):

        def leave(p, i, j, angle=90, **kw):
            """Turn an arm out of its coupler: off the axis when it is bent."""
            if bent[i]:
                tilt = angle if j == 0 else 180 - angle
                return p.bend_towards(tilt if i == 0 else -tilt, **turn, **kw)
            return (p.bend_east if j == 0 else p.bend_west)(**turn, **kw)

        if distance is None:
            # Back to back: each coupler's reach along x, plus the route over the top.
            reach1 = max(leave(c1.ports[n], i, 0).center[0] for i, n in enumerate(arms1))
            reach2 = max(-leave(c2.ports[n], i, 1).center[0] for i, n in enumerate(arms2))
            over = 2 * Port().bend_north(**turn).center[0] if any(bent) else 0
            distance = reach1 + reach2 + over + 2 * unbalance_taper + 10

        c1 = c1.move((-distance / 2, 0))
        c2 = c2.move((distance / 2, 0))

        pairs = [[c1.ports[a], c2.ports[b]] for a, b in zip(arms1, arms2)]
        base = [[get_pathlength(p) for p in pair] for pair in pairs]

        # Each arm turns off the axis and rises by half its unbalance.
        def excursion(i, angle, riser, component=None):
            """Taper, tilt by *angle* and run *riser* at each end of arm *i*."""
            ends, anchors = [], []
            for j, p in enumerate(pairs[i]):
                if bent[i]:
                    p = p.extend(
                        unbalance_taper, new_width=unbalance_width, add_to_component=component
                    )
                p = leave(p, i, j, angle, add_to_component=component)
                anchors.append(p)  # a heater rides the arm from here on
                ends.append(p.extend(riser, add_to_component=component) if riser else p)
            return ends, anchors

        def arm_length(i, angle=None):
            """Dry-run drawn length of arm *i*: tilted by *angle*, or joined direct."""
            ends = pairs[i] if angle is None else excursion(i, angle, 0)[0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                route = connect(*ends, **bend_kwargs)
            return float(route.info["length"]) + sum(
                get_pathlength(q) - b for q, b in zip(ends, base[i])
            )

        heat = [[], []]
        for i, u in enumerate(unbalance_length):
            angle = 90
            if bent[i] and (one_arm or not bent[1 - i]):
                # Riser room above the 90 deg turnouts' excess, else bisect the tilt.
                target = (arm_length(i) if one_arm else arm_length(1 - i, 90)) + u
                over = arm_length(i, 90)
                if target >= over:
                    risers[i] = (target - over) / 2
                else:
                    lo, hi = 0.0, 90.0
                    for _ in range(60):
                        angle = (lo + hi) / 2
                        err = arm_length(i, angle) - target
                        if abs(err) < 1e-3:
                            break
                        lo, hi = (angle, hi) if err < 0 else (lo, angle)
                    if abs(err) >= 1e-3:
                        warnings.warn(
                            f"mzi: {arrangement} unbalance misses its target "
                            f"by {err:+.4f} um (the arm's port bends set a "
                            f"floor on its excess)",
                            stacklevel=2,
                        )
                    risers[i] = 0
            pairs[i], heat[i] = excursion(i, angle, risers[i], component=c)
    elif arrangement == "vertical":
        c2 = c2.rotate(180)
        if distance is None:
            # Room for the inner U-turn at the route's own radius, or for inner heater contacts.
            half = radius
            if heater_cs is not None:
                half = max(half, heater_offset + heater_width / 2 + contact_radius)
            top, bottom = (p.bend_east(**turn) for p in (c1.ports[arms1[1]], c2.ports[arms2[1]]))
            distance = 2 * half + 10 - (top.center[1] - bottom.center[1])

        c1 = c1.move((0, distance / 2))
        c2 = c2.move((0, -distance / 2))

        pairs = [[c1.ports[a], c2.ports[b]] for a, b in zip(arms1, arms2)]
        base = [[get_pathlength(p) for p in pair] for pair in pairs]
        # Every arm leaves east from one x, so the bends cancel off tilted or unlike couplers.
        pairs = [[p.bend_east(**turn, add_to_component=c) for p in pair] for pair in pairs]
        x = max(p.center[0] for pair in pairs for p in pair)
        pairs = [[p.extend_to(x=x, add_to_component=c) for p in pair] for pair in pairs]
        heat = [list(pair) for pair in pairs]  # a heater rides the arm from here on

        dy = [p[0].center[1] - p[1].center[1] for p in pairs]
        ddy = dy[0] - dy[1]

        # The lower arm loops inside the upper, which must clear it by the arms' own spacing.
        if risers[0] - risers[1] < ddy:
            raise ValueError(
                f"mzi: a vertical mzi nests its lower arm inside the upper one, so the upper "
                f"arm must be at least {2 * ddy:.3f} um longer; got "
                f"unbalance_length={unbalance_length}"
            )

        for i, (p1, p2) in enumerate(pairs):
            for j, p in enumerate((p1, p2)):
                if i == 1:
                    p = p.extend(ddy / 2, add_to_component=c)
                p = p.extend(unbalance_taper, new_width=unbalance_width, add_to_component=c)
                p = p.extend(risers[i], add_to_component=c)
                p = p.extend(unbalance_taper, new_width=coupler_width, add_to_component=c)
                pairs[i][j] = p

    # Connect the pairs of ports.
    arm_lengths = []
    for i, (p1, p2) in enumerate(pairs):
        route = connect(p1, p2, add_to_component=c, **bend_kwargs)
        arm_lengths.append(
            float(route.info["length"])
            + get_pathlength(p1)
            - base[i][0]
            + get_pathlength(p2)
            - base[i][1]
        )

        if heater_cs is not None:
            # The strip is extruded along the arm's own centerline, riser to riser.
            path = connect(p1, p2, add_to_component=False, **bend_kwargs)
            # A splice shorter than the grid has no direction to route along.
            if np.hypot(*(np.asarray(heat[i][0].center) - np.asarray(p1.center))) > c.kcl.dbu:
                # Spliced point-wise, else the join rotates the route off the arm.
                up = connect(heat[i][0], p1, method="linear", add_to_component=False)
                down = connect(p2, heat[i][1], method="linear", add_to_component=False)
                path = gf.Path(np.vstack([up.points[:-1], path.points, down.points[1:]]))

            # A section's offset is to the path's right, so the outward side is the left
            # wherever the arm's right faces the center.
            side = 1 if np.linalg.det([heat[i][0].direction, heat[i][0].position]) > 0 else -1
            if arrangement == "vertical" and i == 1:
                side = -side  # enclosed by the outer loop, it reaches out between the couplers
                # Inside the U, the strip's far edge folds past the U's tightest radius.
                tightest = 1 / np.abs(path.curvature()[1]).max()
                if heater_offset + heater_width > tightest:
                    raise ValueError(
                        f"mzi: a vertical inner heater rides the inside of the U-turn, so "
                        f"heater_offset + heater_width must stay within its tightest radius, "
                        f"{tightest:.3f} um; got {heater_offset + heater_width:g}"
                    )
            strip = c.add_ref(
                gf.path.extrude(path, cross_section=heater_cs.mirror() if side > 0 else heater_cs)
            )

            # Each end peels 90 deg away from the waveguide to its contact.
            for j, peel in enumerate((-side * 90, side * 90)):
                c.add_port(
                    f"e{2 * i + j + 1}",
                    port=strip.ports[j]
                    .bend_by(peel, bend=contact_radius, add_to_component=c)
                    .copy(port_type="electrical"),
                )

    # An unbalance is exact against its own arm's join; asymmetric couplers shift it.
    if one_arm and bent.count(True) == 1:
        i = bent.index(True)
        err = arm_lengths[i] - arm_lengths[1 - i] - unbalance_length[i]
        if abs(err) > 0.01:
            warnings.warn(
                f"mzi: horizontal-1arm arm difference is {err:+.3f} um off "
                "the requested unbalance (asymmetric couplers)",
                stacklevel=2,
            )

    c.info["arm_lengths"] = arm_lengths

    # Expose the outer ports west to east, numbered in turn, with corner aliases on the 2x2 sides.
    outer = [c1.ports[n] for n in outer1] + [c2.ports[n] for n in outer2]
    for k, p in enumerate(outer):
        c.add_port(f"o{k + 1}", port=p)
    aliases = ([("ll", 0), ("ul", 1)] if len(outer1) == 2 else []) + (
        [("ur", len(outer) - 2), ("lr", len(outer) - 1)] if len(outer2) == 2 else []
    )
    if arrangement == "vertical":
        aliases = []  # every port leaves west, so there are no corners to name
    for alias, k in aliases:
        c.add_port(alias, port=outer[k])

    return c
