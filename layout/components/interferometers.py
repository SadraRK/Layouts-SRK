"""
Mach-Zehnder interferometers built from a pair of couplers.
"""
import warnings
import numpy as np
from functools import partial
import gdsfactory as gf
from gdsfactory import logger

from layout.core.constants import c0, n_group_ln
from layout.core.layers import Layers
from layout.core.ports import Port, get_pathlength
from layout.core.routing import connect

from layout.components.couplers import directional_coupler_straight

def unbalance_fsr_nm(
    fsr_nm: float,
    wavelength_nm: float = 1550,
    group_index: float = n_group_ln,
) -> float:
    """Returns the unbalance length in microns for a given FSR in nm.

    Parameters
    ----------
    fsr_nm : float
        Free spectral range in nm.
    wavelength_nm : float
        Wavelength in nm.
    group_index : float
        Group index of the waveguide.

    Returns
    -------
    unbalance_length_um : float
        Unbalance length in microns.

    Raises
    ------
    ValueError
        If the FSR is not positive.
    """
    if np.any(np.asarray(fsr_nm) <= 0):
        raise ValueError(f"fsr_nm must be positive, got {fsr_nm}")
    fsr_hz = c0 / (wavelength_nm * 1e-9)**2 * fsr_nm * 1e-9
    unbalance_length_m = c0 / (fsr_hz * group_index)
    return unbalance_length_m * 1e6

def unbalance_fsr_thz(
    fsr_thz: float,
    group_index: float = n_group_ln,
) -> float:
    """Returns the unbalance length in microns for a given FSR in THz.

    Parameters
    ----------
    fsr_thz : float
        Free spectral range in THz.
    group_index : float
        Group index of the waveguide.

    Returns
    -------
    unbalance_length_um : float
        Unbalance length in microns.

    Raises
    ------
    ValueError
        If the FSR is not positive.
    """
    if np.any(np.asarray(fsr_thz) <= 0):
        raise ValueError(f"fsr_thz must be positive, got {fsr_thz}")
    unbalance_length_m = c0 / (fsr_thz * 1e12 * group_index)
    return unbalance_length_m * 1e6

@gf.cell
def mzi(
    coupler_spec=directional_coupler_straight,
    coupler_spec2=None,
    type="horizontal",
    distance=None,
    unbalance_length=150,
    unbalance_width=None,
    heater_crosssection=None,
    heater_offset=0,
    bend_kwargs={},
    **kwargs,
):
    """Mach-Zehnder interferometer: two couplers joined by two arms.

    Ports keep the couplers' standard 2x2 numbering (o1/ll, o2/ul, o3/ur,
    o4/lr), so an ``mzi`` can itself be passed as a ``coupler_spec``.  A 1x2
    side (a :func:`y_junction`, told apart by its missing ``o4``) contributes
    its stem alone, the ports numbering on west to east: a Y-Y ``mzi`` has
    ``o1``/``o2``, and a Y-2x2 one is itself a 1x2.

    Parameters
    ----------
    coupler_spec, coupler_spec2 : ComponentSpec
        The input and output couplers: a 2x2 carrying the standard numbering,
        or a 1x2 junction (``o1`` stem, ``o2``/``o3`` upper/lower branches)
        that is mirrored on the output side.  ``coupler_spec2`` defaults to
        ``coupler_spec``.
    type : str
        ``"horizontal"`` sets the couplers side by side; ``"horizontal-1arm"``
        does too, but keeps every arm without an unbalance straight (a plain
        ``"ata"`` join) and tilts only the unbalanced arm; ``"vertical"``
        stacks them facing each other and loops the arms round to the right,
        so every port leaves westwards.
    distance : float OR None
        Center-to-center coupler separation, along x when horizontal and along
        y when vertical.  ``None`` fits the couplers back to back around
        whatever the arms need.
    unbalance_length : float OR (float OR None, float OR None) OR None
        ``(upper, lower)``: the straight each arm gets over a direct join.  A
        horizontal arm turns off the axis out of its coupler, rises by half of
        it, and is routed back over the top; a vertical one takes it in line.
        ``0`` still bends the arm and just adds nothing, so both arms bend the
        same way and their bends cancel out of the difference between them,
        while ``None`` leaves an arm unbent, running straight across.  A scalar
        reads as ``(u, 0)``, or ``(0, -u)`` when negative, and a bare ``None``
        as ``(None, None)``.
        With ``type="horizontal-1arm"`` the arms no longer share their bends:
        ``0`` runs straight like ``None``, and a bent arm (entries must be
        >= 0) is solved — 90 deg turnouts plus risers when the unbalance
        clears their built-in excess, else bisecting the turnout tilt — so
        its drawn length beats its own direct join's by exactly the unbalance
        (an arm difference pushed off that by asymmetric couplers warns).
    unbalance_width : float OR None
        Width of the section an arm's unbalance is drawn at, tapered into over
        10 um at each end.  ``None`` keeps the coupler width and tapers
        nothing.
    heater_crosssection : float OR None
        Width of a metal2 strip run the length of each arm.  ``None`` draws no
        heater; anything but a scalar raises ``NotImplementedError``.
    heater_offset : float
        Clearance from the waveguide centerline to the near edge of that strip.
        The strip sits on the arm's outward side and bends 90 deg away at each
        end (20 um radius) to reach its contact.
    bend_kwargs : dict
        Forwarded to `connect` for the arm routes (``method="ata"`` unless
        given); its ``bend`` — or ``radius``, as bends duck-type one — and
        ``cross_section`` also set how the arms turn out of their couplers.
    **kwargs
        Forwarded to both coupler specs.

    Returns
    -------
    gf.Component
        Optical ports o1..oN (two per 2x2 side, one per 1x2 side) with
        ll/ul/ur/lr corner aliases on the 2x2 sides, the two
        drawn arm lengths (couplers excluded) in ``info["arm_lengths"]``, plus
        electrical ports e1/e2 (+y arm) and e3/e4 (-y arm) when a heater is
        drawn.
    """
    c = gf.Component()

    if coupler_spec2 is None:
        coupler_spec2 = coupler_spec

    if heater_crosssection is not None:
        if not np.isscalar(heater_crosssection):
            raise NotImplementedError("Only a scalar heater_crosssection (strip width) is implemented")
        heater_crosssection = gf.CrossSection(sections=(gf.Section(
            width=heater_crosssection, offset=heater_offset + heater_crosssection/2,
            layer=Layers.metal2, port_names=("o1", "o2")),))

    # A scalar unbalance goes on one arm and 0 on the other, so both still bend.
    if unbalance_length is None or np.isscalar(unbalance_length):
        unbalance_length = (None, None) if unbalance_length is None else (
            max(unbalance_length, 0), max(-unbalance_length, 0))

    bent = [u is not None for u in unbalance_length]  # arms that turn off the axis
    one_arm = type == "horizontal-1arm"
    if one_arm:
        bent = [bool(u) for u in unbalance_length]  # zero-unbalance arms run straight

    risers = [(u or 0) / 2 for u in unbalance_length]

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

    unbalance_taper = 10 if any(bent) and unbalance_width != coupler_width else 0

    if type in ("horizontal", "horizontal-1arm"):
        # The arms turn the way their routes are bent: connect takes a factory
        # plus a radius, bend_* takes either one as `bend`.
        turn = dict(bend_kwargs, bend=bend_kwargs.get("bend") or bend_kwargs.get("radius", 100))
        turn = {k: turn[k] for k in ("bend", "cross_section") if k in turn}

        def leave(p, i, j, angle=90, **kw):
            """Turn an arm out of its coupler: off the axis when it is bent."""
            if bent[i]:
                tilt = angle if j == 0 else 180 - angle
                return p.bend_towards(tilt if i == 0 else -tilt, **turn, **kw)
            return (p.bend_east if j == 0 else p.bend_west)(**turn, **kw)

        if distance is None:
            # Back to back: how far along x each coupler's turn reaches from its
            # center, plus the two the route over the top takes, plus 10 um.
            reach1 = max(leave(c1.ports[n], i, 0).center[0] for i, n in enumerate(arms1))
            reach2 = max(-leave(c2.ports[n], i, 1).center[0] for i, n in enumerate(arms2))
            over = 2 * Port().bend_north(**turn).center[0] if any(bent) else 0
            distance = reach1 + reach2 + over + 2*unbalance_taper + 10

        c1 = c1.move((-distance/2, 0))
        c2 = c2.move((distance/2, 0))

        pairs = [[c1.ports[a], c2.ports[b]] for a, b in zip(arms1, arms2)]
        base = [[get_pathlength(p) for p in pair] for pair in pairs]

        # Each arm turns off the axis and rises by half its unbalance; the route
        # between the two risers takes it over the top.
        def excursion(i, angle, riser, component=None):
            """Taper, tilt by *angle* and run *riser* at each end of arm *i*."""
            ends, anchors = [], []
            for j, p in enumerate(pairs[i]):
                if bent[i]:
                    p = p.extend(unbalance_taper, new_width=unbalance_width, add_to_component=component)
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
            return (float(route.info["length"])
                    + sum(get_pathlength(q) - get_pathlength(p)
                          for q, p in zip(ends, pairs[i])))

        heat = [[], []]
        for i, u in enumerate(unbalance_length):
            angle = 90
            if one_arm and bent[i]:
                if u < 0:
                    raise ValueError(
                        f"mzi: horizontal-1arm unbalance_length entries must be >= 0, got {u}")
                # Riser room above the 90 deg turnouts' excess, else bisect the tilt.
                target = arm_length(i) + u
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
                            f"mzi: horizontal-1arm unbalance misses its target "
                            f"by {err:+.4f} um (the arm's port bends set a "
                            f"floor on its excess)", stacklevel=2)
                    risers[i] = 0
            pairs[i], heat[i] = excursion(i, angle, risers[i], component=c)
    elif type == "vertical":
        if distance is None:
            distance = 150

        c1 = c1.move((0, distance/2))
        c2 = c2.rotate(180).move((0, -distance/2))

        pairs = [[c1.ports[a], c2.ports[b]] for a, b in zip(arms1, arms2)]
        base = [[get_pathlength(p) for p in pair] for pair in pairs]

        dy = [p[0].center[1] - p[1].center[1] for p in pairs]
        ddy = dy[0] - dy[1]

        if any(bent):
            for i, (p1, p2) in enumerate(pairs):
                for j, p in enumerate((p1, p2)):
                    if i == 1: p = p.extend(ddy/2, add_to_component=c)
                    if True: # unbalance_length[i]:
                        p = p.extend(unbalance_taper, new_width=unbalance_width, add_to_component=c)
                        p = p.extend(risers[i], add_to_component=c)
                        p = p.extend(unbalance_taper, new_width=coupler_width, add_to_component=c)

                    pairs[i][j] = p

        heat = pairs  # a heater rides the routed loop

    # Connect the pairs of ports.
    arm_lengths = []
    for i, (p1, p2) in enumerate(pairs):
        route = connect(p1, p2, add_to_component=c, **bend_kwargs)
        arm_lengths.append(float(route.info["length"])
                           + get_pathlength(p1) - base[i][0]
                           + get_pathlength(p2) - base[i][1])

        if heater_crosssection is not None:
            # The strip is extruded along the arm's own centerline — up its
            # riser, over the top, down the far riser — so its offset section
            # stays perpendicular to the waveguide the whole way round.
            path = connect(p1, p2, add_to_component=False, **bend_kwargs)
            if risers[i]:
                # Spliced point-wise, not with Path +, which would rotate the
                # route to meet the riser and drift its far end off the arm.
                up = connect(heat[i][0], p1, method="linear", add_to_component=False)
                down = connect(p2, heat[i][1], method="linear", add_to_component=False)
                path = gf.Path(np.vstack([up.points[:-1], path.points, down.points[1:]]))

            # A section's offset puts it to the right of the path; the outward
            # side is the left wherever the arm's right faces the center.
            side = 1 if np.linalg.det([heat[i][0].direction, heat[i][0].position]) > 0 else -1
            strip = c.add_ref(gf.path.extrude(
                path, cross_section=heater_crosssection.mirror() if side > 0
                else heater_crosssection))

            # Each end peels 90 deg away from the waveguide to its contact.
            for j, turn in enumerate((-side*90, side*90)):
                c.add_port(f"e{2*i + j + 1}", port=strip.ports[j]
                           .bend_by(turn, bend=20, add_to_component=c)
                           .copy(port_type="electrical"))

    # An unbalance is exact against its own arm's join; asymmetric couplers
    # (unequal widths, skewed joins) shift the arm difference off it.
    if one_arm and bent.count(True) == 1:
        i = bent.index(True)
        err = arm_lengths[i] - arm_lengths[1 - i] - unbalance_length[i]
        if abs(err) > 0.01:
            warnings.warn(
                f"mzi: horizontal-1arm arm difference is {err:+.3f} um off "
                "the requested unbalance (asymmetric couplers)", stacklevel=2)

    c.info["arm_lengths"] = arm_lengths

    # Expose the outer ports west to east, numbered in turn, with corner
    # aliases on the 2x2 sides.
    outer = [c1.ports[n] for n in outer1] + [c2.ports[n] for n in outer2]
    for k, p in enumerate(outer):
        c.add_port(f"o{k + 1}", port=p)
    aliases = ([("ll", 0), ("ul", 1)] if len(outer1) == 2 else []) + (
        [("ur", len(outer) - 2), ("lr", len(outer) - 1)] if len(outer2) == 2 else [])
    for alias, k in aliases:
        c.add_port(alias, port=outer[k])

    return c
