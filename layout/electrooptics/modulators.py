"""
Amplitude and phase modulators driven by :func:`~layout.electrooptics.rf.coplanar` electrodes.

:func:`am` closes one electrode's arm pair on a coupler at each end, and :func:`am_cascaded`
chains unbalanced stages under one electrode; :func:`am_bent` folds the pair back so all four
optical ports leave its west face. :func:`am_pm_pm` feeds an amplitude
section into two phase modulators on a pair of electrodes, and :func:`pm_pm` is the phase
modulators alone. :func:`recycler` is an unbalanced two-coupler loop that stands in for a 2x2
coupler in either amplitude section.

Optical arms run down the middle of each signal-ground gap, between the electrode's ``wg*``
ports, and each electrode's ``rf*`` ports are re-exported. Every ``*_spec`` is a factory,
customized with :func:`functools.partial`. Assemblies built on these live in
:mod:`layout.electrooptics.weaving`.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

from layout.devices.couplers import crossing, directional_coupler, directional_coupler_straight
from layout.devices.interferometers import mzi
from layout.core.routing import (
    _connect_intersection_strict,
    _FallbackToAta,
    bend_euler,
    connect,
    connect_intersection,
)
from layout.devices.couplers import crossing, directional_coupler
from layout.electrooptics.rf import coplanar, get_electrode_length

# Importing layout.core installs the port helpers (extend, bend_*, ...) on every gf.Port.


@gf.cell(check_instances="ignore")
def am_bent(
    coupler_spec=directional_coupler,
    coupler_spec2=directional_coupler,
    coplanar_spec=coplanar,
    arm_gap=400,
):
    """Folded amplitude modulator: a driven arm pair and an undriven return pair above it.

    Light enters the lower coupler, runs east down the electrode's two gaps, U-turns north,
    and returns west through the upper pair to the upper coupler. Both couplers sit 250
    microns west of the electrode's ``wg1``/``wg2``.

    Parameters
    ----------
    coupler_spec, coupler_spec2 : ComponentSpec
        2x2 couplers closing the upper (return) and lower (driven) pair; :func:`recycler`
        fits either.
    coplanar_spec : ComponentSpec
        Drive electrode.
    arm_gap : float
        Centerline gap between the driven pair's upper arm and the return pair's lower arm,
        in microns; the inner U-turn's diameter.

    Returns
    -------
    gf.Component
        ``o1``..``o4`` up the west face, ``o1``/``o2`` on ``coupler_spec2`` and ``o3``/``o4``
        on ``coupler_spec``; ``rf1``/``rf2`` drive the electrode.
    """
    c = gf.Component()

    # RF electrode and its drive ports
    pm1 = c.add_ref(coplanar_spec())
    c.add_port("rf1", port=pm1.ports["rf1"])
    c.add_port("rf2", port=pm1.ports["rf2"])

    # Waveguide ports
    p1 = pm1.ports["wg1"]
    p2 = pm1.ports["wg2"]

    dy = np.abs(p1.center[1] - p2.center[1])
    offset = -250
    offsety = arm_gap + dy

    p_inside1 = pm1.ports["wg4"].copy()
    p_outside1 = pm1.ports["wg3"].copy()

    p_inside2 = pm1.ports["wg3"].copy()
    p_inside2.center = (p_inside2.center[0], offsety - dy / 2)
    p_outside2 = pm1.ports["wg4"].copy()
    p_outside2.center = (p_outside2.center[0], offsety + dy / 2)

    p_inside1 = p_inside1.bend_north(add_to_component=c, radius=arm_gap / 2)
    connect(p_inside1, p_inside2, radius=arm_gap / 2, add_to_component=c)

    p_outside1 = p_outside1.extend(20, add_to_component=c).bend_north(add_to_component=c)
    connect_intersection(c, p_outside1, p_outside2)

    # Arms
    for y in [-dy / 2, dy / 2]:
        for y2 in [0, offsety]:
            p1 = pm1.ports["wg1"].flipped()
            p1.center = (p1.center[0], y2 + y)
            p2 = pm1.ports["wg3"].flipped()
            p2.center = (p2.center[0], y2 + y)
            connect_intersection(c, p1, p2, routing_width=2)

    # Directional Couplers
    dc_x = pm1.ports["wg1"].center[0] + offset

    dc1 = c.add_ref(coupler_spec())
    dc1.move((dc_x, offsety))

    dc2 = c.add_ref(coupler_spec2())
    dc2.rotate(180)
    dc2.move((dc_x, 0))

    p = pm1.ports["wg1"].copy()

    # Directional Coupler connections
    p.center = (p.center[0], offsety + dy / 2)
    connect_intersection(c, dc1.ports["ur"], p)
    p.center = (p.center[0], offsety - dy / 2)
    connect_intersection(c, dc1.ports["lr"], p)
    p.center = (p.center[0], +dy / 2)
    connect_intersection(c, dc2.ports["ll"], p)
    p.center = (p.center[0], -dy / 2)
    connect_intersection(c, dc2.ports["ul"], p)

    # Directional Coupler ports
    c.add_port("o4", port=dc1.ports["ul"])
    c.add_port("o3", port=dc1.ports["ll"])

    c.add_port("o2", port=dc2.ports["lr"])
    c.add_port("o1", port=dc2.ports["ur"])

    return c


@gf.cell(check_instances="ignore")
def am(
    coupler_spec=directional_coupler,
    coupler_spec2=None,
    coplanar_spec=coplanar,
    angle_out=0,
):
    """Amplitude modulator: a balanced :func:`~layout.devices.interferometers.mzi` whose arms run down one electrode.

    Each coupler is a :func:`~layout.devices.couplers.directional_coupler_straight` fanned out
    to the electrode's gap spacing, and the arms run straight between the electrode's ``wg*``
    ports.

    Parameters
    ----------
    coupler_spec, coupler_spec2 : ComponentSpec
        West and east couplers, each a 2x2 or a 1x2 :func:`~layout.devices.couplers.y_junction`.
        ``coupler_spec2`` defaults to ``coupler_spec``.
    coplanar_spec : ComponentSpec
        Drive electrode.
    angle_out : float
        Outward turn, in degrees, of the couplers' ports: the arm ports before the fan-out,
        and the outer ports, which leave at that angle as ``directional_coupler``'s do. A
        coupler whose ports are horizontal, such as a PDK coupler, needs one.

    Returns
    -------
    gf.Component
        The :func:`~layout.devices.interferometers.mzi` optical ports, so a 2x2-2x2 ``am`` is
        itself a ``coupler_spec``; ``rf1``/``rf2`` drive the electrode.
    """
    coupler_spec2 = coupler_spec2 or coupler_spec
    cpw = coplanar_spec()
    span = cpw.ports["wg3"].center[0] - cpw.ports["wg1"].center[0]
    dy = cpw.ports["wg2"].center[1] - cpw.ports["wg1"].center[1]

    # Fan out the face each coupler turns to the arms; mzi mirrors an output 1x2.
    face2 = -1 if "o4" in gf.get_component(coupler_spec2).ports else 1
    fan = partial(directional_coupler_straight, dy=dy, angle_out=angle_out)
    fan1 = partial(fan, coupler_spec, sides=(1,))
    fan2 = partial(fan, coupler_spec2, sides=(face2,))
    reach1 = fan1().ports["ur"].center[0]
    reach2 = face2 * fan2().ports["ul" if face2 < 0 else "ur"].center[0]

    c = gf.Component()
    interferometer = c.add_ref(
        mzi(
            coupler_spec=fan1,
            coupler_spec2=fan2,
            unbalance_length=None,
            distance=span + reach1 + reach2,
            bend_kwargs={"routing_width": 2},
        )
    )
    pm = c.add_ref(cpw).move(((reach1 - reach2) / 2, 0))
    bent = {}
    for p in interferometer.ports:
        xy = (round(p.center[0], 3), round(p.center[1], 3))
        if xy not in bent:
            turn = np.sign(p.center[1]) * np.sign(np.cos(np.deg2rad(p.orientation)))
            bent[xy] = p.bend_by(turn * angle_out, add_to_component=c) if angle_out else p
        c.add_port(p.name, port=bent[xy])
    c.add_port("rf1", port=pm.ports["rf1"])
    c.add_port("rf2", port=pm.ports["rf2"])

    return c


@gf.cell(check_instances="ignore")
def am_cascaded(
    coupler_spec=directional_coupler,
    coplanar_spec=coplanar,
    unbalance_length=(1e3, 2e3),
):
    """Cascade of unbalanced Mach-Zehnders whose arms share one electrode.

    The electrode's span is split evenly between the stages. The couplers between stages sit on
    the electrode's centerline, fanned out by
    :func:`~layout.devices.couplers.directional_coupler_straight` to its two gaps, so the arms
    weave out of the gaps at each coupler and back in. Each stage's unbalance is a trombone
    straight out across the ground plane and back, right after the stage's input coupler.

    Parameters
    ----------
    coupler_spec : ComponentSpec OR list of ComponentSpec
        One coupler for every position, or one per position, west to east. The two ends may
        be 1x2s; any position may be an unbalanced 2x2 such as
        :func:`~layout.devices.interferometers.mzi` to set its coupling ratio.
    coplanar_spec : ComponentSpec
        Drive electrode.
    unbalance_length : float OR list of float
        Each stage's extra path, in microns, one stage per entry. Positive draws the trombone
        on the upper arm, negative on the lower, ``0`` none.

    Returns
    -------
    gf.Component
        Optical ports numbered west to east as :func:`~layout.devices.interferometers.mzi`
        numbers them, ``info["arm_lengths"]`` the drawn (upper, lower) arms of each stage, and
        ``rf1``/``rf2`` driving the electrode.
    """
    unbalance = np.atleast_1d(unbalance_length)
    n = len(unbalance)
    specs = (
        list(coupler_spec) if isinstance(coupler_spec, (list, tuple)) else [coupler_spec] * (n + 1)
    )
    if len(specs) != n + 1:
        raise ValueError(f"am_cascaded: {n} stages take {n + 1} couplers, not {len(specs)}")

    c = gf.Component()
    pm = c.add_ref(coplanar_spec())
    c.add_port("rf1", port=pm.ports["rf1"])
    c.add_port("rf2", port=pm.ports["rf2"])
    x_west, x_east = pm.ports["wg1"].center[0], pm.ports["wg3"].center[0]
    dy = pm.ports["wg2"].center[1] - pm.ports["wg1"].center[1]

    # Couplers: each fans out the faces it turns to the arms; an output 1x2 is mirrored.
    refs, arms = [], []
    for k, spec in enumerate(specs):
        two_by_two = "o4" in gf.get_component(spec).ports
        if 0 < k < n and not two_by_two:
            raise ValueError(f"am_cascaded: coupler {k} sits between two stages and must be a 2x2")
        sides = (1,) if k == 0 or not two_by_two else (-1,) if k == n else (-1, 1)
        ref = c.add_ref(directional_coupler_straight(spec, dy=dy, sides=sides))
        west = ("ur", "lr") if k == n and not two_by_two else ("ul", "ll")
        if k == n and not two_by_two:
            ref.mirror_x()
        x = x_west + k * (x_east - x_west) / n
        if k == 0:
            x -= ref.ports["ur"].center[0]
        elif k == n:
            x -= ref.ports[west[0]].center[0]
        ref.move((x, 0))
        refs.append(ref)
        arms.append((west, ("ur", "lr")))

    # Arms, the unbalanced one taking its trombone off its input coupler.
    arm_lengths = []
    for k, u in enumerate(unbalance):
        lengths = []
        for i, (start, end) in enumerate(zip(arms[k][1], arms[k + 1][0])):
            p = refs[k].ports[start]
            length = 0
            if u and i == (0 if u > 0 else 1):
                out, back = (p.bend_north, p.bend_south) if u > 0 else (p.bend_south, p.bend_north)
                dry = out().bend_east()
                dry = (dry.bend_south if u > 0 else dry.bend_north)().bend_east()
                excess = dry.pathlength - p.pathlength - (dry.center[0] - p.center[0])
                if abs(u) < excess:
                    raise ValueError(
                        f"am_cascaded: unbalance_length={u:g} is shorter than the "
                        f"{excess:.0f} um a trombone's bends add"
                    )
                rise = (abs(u) - excess) / 2
                q = (
                    out(add_to_component=c)
                    .extend(rise, add_to_component=c)
                    .bend_east(add_to_component=c)
                )
                q = (q.bend_south if u > 0 else q.bend_north)(add_to_component=c)
                q = q.extend(rise, add_to_component=c).bend_east(add_to_component=c)
                length, p = q.pathlength - p.pathlength, q
            lengths.append(
                float(length + connect_intersection(c, p, refs[k + 1].ports[end], routing_width=2))
            )
        arm_lengths.append(lengths)
    c.info["arm_lengths"] = arm_lengths

    # Outer ports west to east; a 2x2 end keeps its corner names as aliases.
    ends = [(refs[0], ("ll", "ul")), (refs[-1], ("ur", "lr"))]
    outer = [
        (ref, name) for ref, names in ends for name in (names if "ul" in ref.ports else ("o1",))
    ]
    for k, (ref, name) in enumerate(outer):
        c.add_port(f"o{k + 1}", port=ref.ports[name])
        if name != "o1":
            c.add_port(name, port=ref.ports[name])

    return c


@gf.cell(check_instances="ignore")
def pm_pm(**kwargs):
    """Two phase modulators in series: :func:`am_pm_pm` with ``am_length=0``."""
    return am_pm_pm(am_length=0, **kwargs)


def _draw_recycling_delay(
    component, dc1, dc2, length, width, layer, side=1, fold=0, cap_side=1, lead=0, **kwargs
):
    """Draw the delay arm of a :func:`recycler` between its couplers ``dc1`` and ``dc2``.

    The arm leaves both couplers through 100 micron circular bends and is solved to a drawn
    length of ``length``.

    Parameters
    ----------
    component : gf.Component
        Drawn into.
    length : float
        Target drawn length, in microns, entry bends included.
    width : float
        Width of the guide, in microns.
    side : int
        ``1`` leaves through the couplers' upper inner ports, ``-1`` the lower.
    fold : int
        ``0`` folds the arm straight out; ``n`` turns the pair to run east, 20 microns
        apart, in ``n`` passes, each after the first doubling back outward; ``-n`` runs west.
    cap_side : int
        ``1`` bulges the closing turnback outward, ``-1`` back toward the couplers.
    lead : float
        Extra length of the first sideways pass, in microns.
    **kwargs
        Forwarded to each :func:`connect_intersection`.

    Returns
    -------
    float
        Drawn length of the arm, in microns.

    Raises
    ------
    ValueError
        On an invalid ``side``/``fold``/``cap_side``, or a ``length`` too short for the fold
        to close.
    """
    if side not in (-1, 1) or cap_side not in (-1, 1) or int(fold) != fold:
        raise ValueError(
            f"side and cap_side must be -1 or 1 and fold an integer, "
            f"not {side!r}, {cap_side!r}, {fold!r}"
        )
    direction, fold = int(np.sign(fold)), max(abs(int(fold)), 1)
    radius = 150

    out = 90 * side
    draw = dict(add_to_component=component, bend=partial(bend_euler, radius=radius))
    start1, start2 = (
        (dc1.ports["o3"], dc2.ports["o2"]) if side > 0 else (dc1.ports["o4"], dc2.ports["o1"])
    )
    # The bends off the couplers stay tight and circular so the two arms clear each other.
    away = partial(gf.components.bend_circular, radius=100)
    delay1 = start1.bend_towards(out, add_to_component=component, bend=away)
    delay2 = start2.bend_towards(out, add_to_component=component, bend=away)
    entry = delay1.pathlength - start1.pathlength + delay2.pathlength - start2.pathlength

    if direction == 0:
        delay_center = (np.array(delay1.center) + np.array(delay2.center)) / 2

        def draw_out(target, reach):
            near = gf.Port(
                "delay_bend",
                center=delay_center + np.array([-200, side * reach]),
                width=width,
                orientation=out,
                layer=layer,
            )
            far = near.bend_east(add_to_component=target).bend_towards(
                -out, add_to_component=target
            )
            near = near.flipped().bend_by(45 * side, add_to_component=target)
            far = far.bend_by(-45 * side, add_to_component=target)
            try:
                returns = _connect_intersection_strict(
                    target, delay1, near, **kwargs
                ) + _connect_intersection_strict(target, delay2, far, **kwargs)
            except _FallbackToAta as e:
                raise ValueError(
                    f"a delay arm of {length:g} um is too short to fold: {e}"
                ) from None
            return float(entry + near.pathlength + far.pathlength + returns)

        # Both arms grow one for one with the reach, so a scratch fold fixes it.
        scratch = gf.Component()
        # A seed past the final reach, so the scratch fold closes whenever the final one does.
        reach = length / 2
        reach += (length - draw_out(scratch, reach)) / 2
        scratch.delete()
        return draw_out(component, reach)

    # The arm on the far side turns first; the other climbs one gap further out to pass it.
    gap = 20
    heading = 0 if direction > 0 else 180
    inner, outer = (delay2, delay1) if direction > 0 else (delay1, delay2)

    inner_turn = inner.bend_towards(heading, **draw)
    rise = side * (
        inner_turn.center[1] + side * gap - outer.bend_towards(heading, bend=draw["bend"]).center[1]
    )
    outer_turn = outer.extend(rise, add_to_component=component).bend_towards(heading, **draw)
    turns = (inner_turn.pathlength - inner.pathlength) + (outer_turn.pathlength - outer.pathlength)

    # Each extra fold is a U-turn; the outer arm's larger radius keeps the pair gap apart.
    probe = gf.Port("probe", center=(0, 0), width=width, orientation=heading, layer=layer)
    euler = lambda r: partial(bend_euler, radius=r)
    height = abs(
        probe.bend_towards(90, bend=euler(radius))
        .bend_towards(heading + 180, bend=euler(radius))
        .center[1]
    )
    uturns = [euler(radius), euler(radius + 2 * gap * radius / height)]
    uturn = sum(
        probe.bend_towards(90, bend=b).bend_towards(heading + 180, bend=b).pathlength
        for b in uturns
    )

    # A 270 - 90 turnback closes the pair; the arm it lands on stops short by its setback.
    cap = side * cap_side
    h_last = heading + 180 * ((fold - 1) % 2)
    turn = cap * round(np.cos(np.deg2rad(h_last)))
    tip = gf.Port("tip", center=(0, 0), width=width, orientation=h_last, layer=layer)
    loop = (
        tip.bend_by(90 * turn, bend=euler(radius))
        .bend_by(90 * turn, bend=euler(radius))
        .bend_by(90 * turn, bend=euler(radius))
    )
    lateral = lambda r: cap * loop.bend_by(-90 * turn, bend=euler(r)).center[1]
    r_back = radius - gap
    r_back += (gap - lateral(r_back)) * gap / (lateral(r_back - gap) - lateral(r_back))
    turnback = loop.bend_by(-90 * turn, bend=euler(r_back))
    setback = abs(turnback.center[0])

    # Every pass after the first runs between x_back and x_back + direction*span.
    x_back = direction * (
        max(direction * inner_turn.center[0], direction * outer_turn.center[0]) + lead
    )
    fixed = entry + turns + (fold - 1) * uturn + turnback.pathlength
    span = (
        length
        - fixed
        - direction * (2 * x_back - inner_turn.center[0] - outer_turn.center[0])
        + setback
    ) / (2 * fold)
    if span <= 0:
        raise ValueError(f"length={length:g} is too short for fold={fold}")

    drawn = entry + turns + (fold - 1) * uturn
    arms = [outer_turn, inner_turn]
    for k in range(fold):
        h = heading + 180 * (k % 2)
        x_end = x_back + direction * span if k % 2 == 0 else x_back
        last = k == fold - 1
        capped = max(arms, key=lambda arm: cap * arm.center[1])
        targets = [
            gf.Port(
                f"pass{k}",
                center=(
                    x_end - (last and arm is capped) * np.cos(np.deg2rad(h)) * setback,
                    arm.center[1],
                ),
                width=width,
                orientation=h + 180,
                layer=layer,
            )
            for arm in arms
        ]
        drawn += sum(
            connect_intersection(component, arm, t, **kwargs) for arm, t in zip(arms, targets)
        )
        arms = [t.flipped() for t in targets]
        if last:
            break
        # The arm nearer the turn takes the tight bend.
        arms.sort(key=lambda arm: -side * arm.center[1])
        arms = [
            arm.bend_towards(out, add_to_component=component, bend=b).bend_towards(
                h + 180, add_to_component=component, bend=b
            )
            for arm, b in zip(arms, uturns)
        ]

    start = min(arms, key=lambda arm: cap * arm.center[1])
    end = (
        start.bend_by(90 * turn, add_to_component=component, bend=euler(radius))
        .bend_by(90 * turn, add_to_component=component, bend=euler(radius))
        .bend_by(90 * turn, add_to_component=component, bend=euler(radius))
        .bend_by(-90 * turn, add_to_component=component, bend=euler(r_back))
    )
    return float(drawn + end.pathlength - start.pathlength)


@gf.cell(check_instances="ignore")
def recycler(
    coupler_spec=directional_coupler,
    unbalance_length=2.8e3,
    pitch=300,
    unbalance_width=None,
    fold=0,
    cap_side=1,
    lead=0,
    **kwargs,
):
    """Unbalanced two-coupler loop: a short arm and a folded delay arm between two couplers.

    Parameters
    ----------
    coupler_spec : ComponentSpec
        2x2 coupler, called with ``bend_angle=12``.
    unbalance_length : float
        Drawn length of the delay arm over the short arm, in microns. Positive draws the
        delay above the couplers, negative below; the short arm takes the other side.
    pitch : float
        Center-to-center coupler spacing, in microns.
    unbalance_width : float, optional
        Width of the delay arm, in microns. ``None`` takes the coupler's port width.
    fold : int
        ``0`` folds the delay straight out; ``n`` runs it east in ``n`` passes, each after
        the first doubling back outward, and ``-n`` west. The coupler the delay runs away
        from sits at the origin.
    cap_side : int
        ``1`` bulges the closing turnback outward, ``-1`` back toward the couplers.
    lead : float
        Extra length of the first sideways pass, in microns.
    **kwargs
        Forwarded to every :func:`connect_intersection`, e.g. ``routing_width``.

    Returns
    -------
    gf.Component
        2x2 ports ``o1``..``o4`` with corner aliases, so it drops in as a ``coupler_spec``;
        ``info["unbalance_length"]`` holds the drawn arm difference, signed as given.

    Raises
    ------
    ValueError
        When ``unbalance_length`` is too short for the fold to close.
    """
    c = gf.Component()

    dc = coupler_spec(bend_angle=12)

    side = 1 if unbalance_length >= 0 else -1
    x0 = -pitch if fold < 0 else 0
    dc1 = c.add_ref(dc).move((x0, 0))
    dc2 = c.add_ref(dc).move((x0 + pitch, 0))

    # The short arm, on the side away from the delay.
    short1, short2 = (
        (dc1.ports["o4"], dc2.ports["o1"]) if side > 0 else (dc1.ports["o3"], dc2.ports["o2"])
    )
    connect_bend = partial(gf.components.bend_euler, radius=400)
    arm2 = connect_intersection(c, short1, short2, **{"bend": connect_bend, **kwargs})

    # Delay line: both entry bends sit on the long arm.
    arm1 = _draw_recycling_delay(
        c,
        dc1,
        dc2,
        abs(unbalance_length) + arm2,
        unbalance_width or dc1.ports["o1"].width,
        dc1.ports["o1"].layer,
        side,
        fold,
        cap_side,
        lead,
        **kwargs,
    )

    c.info["unbalance_length"] = float(side * (arm1 - arm2))
    logger.debug("recycler dl={}", c.info["unbalance_length"])

    # add_ports, not add_port: the latter drops each port's pathlength.
    c.add_ports(
        [
            dc1.ports["ul"].copy(name="ul"),
            dc1.ports["ll"].copy(name="ll"),
            dc2.ports["ur"].copy(name="ur"),
            dc2.ports["lr"].copy(name="lr"),
            dc1.ports["ll"].copy(name="o1"),
            dc1.ports["ul"].copy(name="o2"),
            dc2.ports["ur"].copy(name="o3"),
            dc2.ports["lr"].copy(name="o4"),
        ]
    )

    return c


@gf.cell(check_instances="ignore")
def am_pm_pm(
    coupler_spec=directional_coupler,
    crossing_spec=crossing,
    coplanar_spec=coplanar,
    am_length=500,
    am_unbalance=216 - 40,
    pad_pitch=1.35e3,
    coupler_spec2=recycler,
):
    """Time-lens modulator: an amplitude section feeding two phase modulators.

    The upper electrode carries the amplitude section on its west end and a phase-modulating
    pair east of it; the lower electrode carries the second pair. A crossing east of both
    electrodes swaps the pairs, so light traverses both.

    Parameters
    ----------
    coupler_spec : ComponentSpec
        Input coupler of the amplitude section, called with ``bend_angle=12``.
    crossing_spec : ComponentSpec
        Crossing that swaps the arm pairs between the electrodes.
    coplanar_spec : ComponentSpec
        Both electrodes.
    am_length : float
        Length of the amplitude section's arms, in microns. ``0`` drops the section and
        loops the upper electrode's arms back instead (:func:`pm_pm`).
    am_unbalance : float
        Extra straight drawn into one amplitude-section arm, in microns.
    pad_pitch : float
        Center-to-center electrode spacing, in microns.
    coupler_spec2 : ComponentSpec
        Output of the amplitude section, called with ``pitch`` and ``unbalance_width``;
        unused amplitude-section light returns through it to ``o3``. ``None`` leaves the
        amplitude-section arms open.

    Returns
    -------
    gf.Component
        ``o2`` the through output. ``o4`` is the input end when ``am_length=0`` and
        otherwise marks the upper electrode's ``wg2``, as ``o1`` marks its ``wg1``. With
        ``coupler_spec2``, ``o5``/``o6`` are the input coupler's free ports and ``o3`` the
        dump. ``rf1``/``rf2`` drive the upper electrode and ``rf3``/``rf4`` the lower.
    """
    if am_length == 0:
        coupler_spec2 = None

    c = gf.Component()

    cpw = coplanar_spec()

    # Electrode span the crossing and recycling couplers are placed against.
    length = get_electrode_length(cpw)

    pm1 = c.add_ref(cpw).move((0, pad_pitch / 2))
    X = c.add_ref(crossing_spec()).move((length / 2 + 260, 0))
    pm2 = c.add_ref(cpw).move((0, -pad_pitch / 2))

    arm_layer = pm1.ports["wg4"].layer
    c1wg3 = pm1.ports["wg3"]
    c2wg4 = pm2.ports["wg4"]

    # Bottom PM arms
    connect_intersection(c, pm2.ports["wg2"].flipped(), c2wg4.flipped(), routing_width=2)
    connect_intersection(c, pm2.ports["wg1"].flipped(), pm2.ports["wg3"].flipped(), routing_width=2)

    connect_intersection(c, pm1.ports["wg4"], X.ports["o1"])
    connect_intersection(c, X.ports["o3"], c2wg4)
    connect_intersection(c, X.ports["o2"], c1wg3)
    connect_intersection(c, X.ports["o4"], pm2.ports["wg3"])

    # Input (might be connected to AM later)
    p1 = pm1.ports["wg2"]
    c.add_port("o4", port=p1 if am_length else p1.copy(width=0.8))

    # Main output
    p2 = pm2.ports["wg1"]
    c.add_port("o2", port=p2)

    for i, pm in enumerate((pm1, pm2)):
        for j in (1, 2):
            c.add_port(f"rf{2 * i + j}", port=pm.ports[f"rf{j}"])

    if am_length == 0:
        # Top PM arms
        p3 = pm1.ports["wg3"].copy()
        pa = c.ports["o4"].flipped()
        pb = pm1.ports["wg4"].flipped()
        pc = pm1.ports["wg1"].flipped()
        pd = p3.flipped()

        connect_intersection(c, pa, pb, routing_width=2)
        connect_intersection(c, pc, pd, routing_width=2)

        # Loopback
        p3 = pm2.ports["wg2"].bend_north(add_to_component=c)
        loopback = (
            p3.pathlength
            - pm2.ports["wg2"].pathlength
            + connect_intersection(c, p3, pm1.ports["wg1"], routing_width=2)
        )

        logger.debug("loopback={}", loopback)
    else:
        dc_positions_recycling = [0, 250, 550 - 20, 800 + 200]
        yj_position = [0, 300, 600]

        # AM arms
        am_ur = pm1.ports["wg1"].translated(am_length, 0)
        am_lr = pm1.ports["wg2"].translated(am_length, 0)

        connect_intersection(c, am_ur, pm1.ports["wg1"].flipped(), routing_width=2)
        connect_intersection(c, am_lr, pm1.ports["wg2"].flipped(), routing_width=2)

        # Top PM arms
        arm1_1 = pm1.ports["wg1"].translated(am_length + 300, 0)
        arm0_1 = pm1.ports["wg2"].translated(
            am_length + (dc_positions_recycling[-1] if coupler_spec2 else yj_position[-1]), 0
        )
        connect_intersection(c, arm0_1.flipped(), pm1.ports["wg4"].flipped(), routing_width=2)
        connect_intersection(c, arm1_1.flipped(), c1wg3.flipped(), routing_width=2)

        # Top PM, lower arm connections
        r1 = arm1_1.bend_south(add_to_component=c)
        r2 = pm2.ports["wg2"].bend_north(add_to_component=c).bend_east(add_to_component=c)
        connect_intersection(c, r1, r2, routing_width=2)

        # Unbalance length; both arms climb am_rise more to meet the raised input coupler.
        am_rise = 200 if coupler_spec2 else 0
        unbalance_offset = 20
        unbalance_length = am_unbalance - 2 * unbalance_offset
        p3 = (
            pm1.ports["wg1"]
            .extend(unbalance_offset, add_to_component=c)
            .bend_north(add_to_component=c)
            .extend(unbalance_length + am_rise, add_to_component=c)
            .bend_east(add_to_component=c)
            .extend(unbalance_offset, add_to_component=c)
        )

        # AM connections
        if coupler_spec2:
            dc = coupler_spec(bend_angle=12)

            p1 = (
                p1.bend_north(add_to_component=c)
                .extend(am_rise, add_to_component=c)
                .bend_east(add_to_component=c)
            )
            dc0 = c.add_ref(dc).move(
                (np.array(p3.center) + np.array(p1.center)) / 2 + np.array([250, 0])
            )

            recycling_pitch = dc_positions_recycling[2] - dc_positions_recycling[1]
            rec = c.add_ref(coupler_spec2(pitch=recycling_pitch, unbalance_width=am_lr.width)).move(
                (-length / 2 + am_length + dc_positions_recycling[1], 0.5 * pad_pitch)
            )

            connect_bend = partial(gf.components.bend_euler, radius=300)

            # AM connections 1
            connect_intersection(c, p3, dc0.ports["o2"], bend=connect_bend)
            connect_intersection(c, p1, dc0.ports["o1"], bend=connect_bend)

            c.add_port("o5", port=dc0.ports["o4"])
            c.add_port("o6", port=dc0.ports["o3"])

            # AM connections 2
            connect_intersection(c, am_lr.flipped(), rec.ports["o2"], bend=connect_bend)
            connect_intersection(c, am_ur.flipped(), rec.ports["o1"], bend=connect_bend)

            # After delay line: one pitch past the second coupler's west face
            connect_bend = partial(gf.components.bend_euler, radius=400)
            port_after = rec.ports["o1"].translated(2 * recycling_pitch, 0)

            connect_intersection(c, rec.ports["o4"], port_after, bend=connect_bend)

            connect_intersection(c, arm0_1, port_after.flipped(), bend=connect_bend)

            port_dump = arm0_1.copy(width=rec.ports["o4"].width)
            port_dump.center = (port_dump.center[0] + 1000, port_dump.center[1] + 30)
            connect_intersection(c, port_dump, rec.ports["o3"])

            dump = gf.Port(
                "o3",
                center=(X.ports["o4"].center[0] + 20, pm2.ports["wg3"].center[1] + 300),
                width=port_dump.width,
                orientation=90,
                layer=arm_layer,
            )
            c.add_port("o3", port=dump.flipped())
            connect_intersection(c, dump, port_dump.flipped())

        c.add_port("o1", port=pm1.ports["wg1"])

    return c
