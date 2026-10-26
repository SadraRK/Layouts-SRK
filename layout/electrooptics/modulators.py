"""
Coplanar-driven amplitude and phase modulators.

Every device here is one or more coplanar electrodes
(:func:`layout.electrooptics.rf.coplanar`) with optical arms woven through their
gaps, so the RF port naming carries over unchanged: ``rf1``/``rf2`` terminate
an electrode and ``wg1``..``wg4`` (with the ``ll``/``ul``/``lr``/``ur``
aliases) only mark where a waveguide attaches.  Composite pieces take
``coupler_spec``/``crossing_spec``/``coplanar_spec`` factories in the
package's ``*_spec`` convention, customized with :func:`functools.partial`.

Woven assemblies built on these live in :mod:`layout.electrooptics.weaving`.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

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
    """Folded amplitude modulator: a driven arm pair and the return pair above it.

    Light runs east through the lower arm pair, down the electrode's two
    signal-ground gaps, then folds back and returns west through the upper pair,
    which sits clear of the ground planes and is undriven.  A directional coupler
    closes each pair at the west face, where all four optical ports sit.

    Parameters
    ----------
    coupler_spec, coupler_spec2 : callable
        Couplers closing the upper and lower arm pairs, called with no arguments;
        :func:`recycler` as ``coupler_spec2`` swaps a recycling loop in for the lower
        coupler.
    coplanar_spec : callable
        Driving electrode, called with no arguments.
    arm_gap : float
        Gap, in microns, between the facing arms of the two pairs; the inner fold turns
        at half of it.

    Returns
    -------
    gf.Component
        Optical ports ``o1``..``o4`` numbered up the west face -- ``o1``/``o2`` on the
        lower coupler, ``o3``/``o4`` on the upper -- and the electrode's ``rf1``/``rf2``.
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
def pm_pm(**kwargs):
    """:func:`am_pm_pm` with no amplitude section: the two phase modulators alone."""
    return am_pm_pm(am_length=0, **kwargs)


def _draw_recycling_delay(
    component,
    dc1,
    dc2,
    length,
    width,
    layer,
    direction=0,
    side=1,
    fold=1,
    radius=150,
    cap_side=1,
    lead=0,
    **kwargs,
):
    """Draw a delay arm between two couplers, returning its drawn length in microns.

    Parameters
    ----------
    component : gf.Component
        Component the arm is drawn into.
    dc1, dc2 : gf.ComponentReference
        The two couplers; the arm leaves their inner ports.
    length : float
        Target drawn length of the arm, in microns.
    width : float
        Width of the fold, in microns.
    layer : LayerSpec
        Layer of the fold.
    direction : int
        ``0`` folds the arm straight out; ``1``/``-1`` turn both arms over to run
        east/west 20 microns apart.
    side : int
        Side the arm leaves the couplers on: ``1`` above, ``-1`` below.
    fold : int
        Passes of a turned pair, which turns back on itself ``fold - 1`` times.
    radius : float
        Euler bend radius, in microns, of the sideways folds.
    cap_side : int
        The turnback closing a turned pair bulges outward (``1``) or back toward the
        couplers (``-1``).
    lead : float
        Extra length, in microns, of a turned pair's first pass.
    **kwargs
        Passed to each :func:`connect_intersection`.

    Raises
    ------
    ValueError
        If ``length`` is too short for the fold to close, ``fold > 1`` with
        ``direction=0``, or ``direction``, ``side``, ``cap_side`` or ``fold`` is out of
        range.
    """
    if (
        direction not in (-1, 0, 1)
        or side not in (-1, 1)
        or cap_side not in (-1, 1)
        or int(fold) != fold
        or fold < 1
    ):
        raise ValueError(
            f"direction must be -1, 0 or 1, side and cap_side -1 or 1 and fold a positive "
            f"integer, not {direction!r}, {side!r}, {cap_side!r}, {fold!r}"
        )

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
        if fold > 1:
            raise ValueError("fold > 1 needs direction 1 or -1")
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

    # Each extra fold turns the pair back on itself, outward; a U-turn's height scales
    # with its radius, so the outer arm's radius keeps the pair gap apart.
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

    # A 270 - 90 turnback closes the pair, bulging toward cap from one arm onto the
    # other, which stops short by the turnback's setback.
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
    direction=0,
    side=1,
    fold=1,
    radius=150,
    cap_side=1,
    swap_center=False,
    lead=0,
    **kwargs,
):
    """Unbalanced two-coupler loop that recirculates light through a delay arm.

    Two angled directional couplers are joined by a short arm and by a delay arm drawn
    by :func:`_draw_recycling_delay`, which leaves the couplers on 100-micron circular
    bends.  It drops in wherever a 2x2 coupler is expected, which is how
    :func:`am_bent` takes it as ``coupler_spec2``.

    Parameters
    ----------
    coupler_spec : callable
        Coupler factory, called with ``bend_angle=12``.
    unbalance_length : float
        Length, in microns, by which the delay arm runs longer than the short arm.
    pitch : float
        Separation of the two couplers, in microns.
    unbalance_width : float or None
        Width of the delay arm's fold, in microns; ``None`` takes the coupler's port
        width.
    direction : int
        ``0`` draws the delay arm straight out; ``1``/``-1`` turn it east/west.
    side : int
        Side the delay arm leaves the couplers on: ``1`` above, ``-1`` below.
    fold : int
        Passes of a turned delay arm.
    radius : float
        Euler bend radius, in microns, of the sideways folds.
    cap_side : int
        The end cap closing a turned delay arm bulges outward (``1``) or back toward
        the couplers (``-1``).
    swap_center : bool
        Puts the second coupler at the origin; otherwise the first sits there.
    lead : float
        Extra length, in microns, of a turned delay arm's first pass.
    **kwargs
        Passed to every :func:`connect_intersection`, e.g. ``routing_width``.

    Returns
    -------
    gf.Component
        Ports ``o1``..``o4`` with the ``ll``/``ul``/``ur``/``lr`` aliases in the
        package's corner convention; the arms' drawn difference in
        ``info["unbalance_length"]``.
    """
    c = gf.Component()

    dc = coupler_spec(bend_angle=12)

    x0 = -pitch if swap_center else 0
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
        unbalance_length + arm2,
        unbalance_width or dc1.ports["o1"].width,
        dc1.ports["o1"].layer,
        direction,
        side,
        fold,
        radius,
        cap_side,
        lead,
        **kwargs,
    )

    c.info["unbalance_length"] = float(arm1 - arm2)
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
    r"""Time-lens modulator: an amplitude section feeding two phase modulators.

    Two coplanar electrodes each carry an arm pair, and a crossing at their east end
    weaves the pairs together so light traverses both electrodes.

    Parameters
    ----------
    coupler_spec : callable
        Coupler opening the amplitude section, called with ``bend_angle=12``.
    crossing_spec : callable
        Crossing at the electrodes' east end, called with no arguments.
    coplanar_spec : callable
        Electrode factory, called with no arguments; both electrodes are one cell.
    am_length : float
        Length, in microns, of the amplitude section prepended on the upper electrode;
        ``0`` degenerates to the plain two-modulator device (:func:`pm_pm`) and ignores
        ``coupler_spec2``.
    am_unbalance : float
        Extra path, in microns, woven into the amplitude section's upper arm.
    pad_pitch : float
        Center-to-center separation of the two electrodes, in microns.
    coupler_spec2 : callable or None
        Closes the amplitude section: a :func:`recycler` called with this device's
        coupler ``pitch`` and arm width as ``unbalance_width``, whose loop returns
        unused amplitude-section light.  The section then opens on a coupler 250
        microns east of its arms, which climb 200 microns to meet it.  ``None`` leaves
        the section's arms open-ended.

    Returns
    -------
    gf.Component
        ``o2`` is the through output; with the loop, ``o5``/``o6`` are the free ends
        of the coupler the amplitude section opens on, and ``o3`` the loop's dump.
        ``o4`` sits on drawn waveguide, exported for the scripts that route to it, as
        does ``o1`` where there is an amplitude section -- ``am_length=0`` leaves that
        arm looped back and publishes no ``o1``.  ``rf1``/``rf2`` drive the upper
        electrode and ``rf3``/``rf4`` the lower.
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
