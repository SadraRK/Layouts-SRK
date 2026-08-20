"""
Mach-Zehnder interferometers built from a pair of 2x2 couplers.
"""
import warnings
import numpy as np
from functools import partial
import gdsfactory as gf
from gdsfactory import logger

from layout.core.constants import c0, n_group_ln
from layout.core.layers import Layers
from layout.core.ports import Port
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
    """Mach-Zehnder interferometer: two 2x2 couplers joined by two arms.

    Ports keep the couplers' standard 2x2 numbering (o1/ll, o2/ul, o3/ur,
    o4/lr), so an ``mzi`` can itself be passed as a ``coupler_spec``.

    Parameters
    ----------
    coupler_spec, coupler_spec2 : ComponentSpec
        The input and output couplers, both carrying the standard numbering;
        ``coupler_spec2`` defaults to ``coupler_spec``.
    type : str
        ``"horizontal"`` sets the couplers side by side; ``"vertical"`` stacks
        them facing each other and loops the arms round to the right, so all
        four ports leave westwards.
    distance : float OR None
        Center-to-center coupler separation, along x when horizontal and along
        y when vertical.  ``None`` fits the couplers back to back around
        whatever the arms need.
    type : str
        ``"horizontal"`` sets the couplers side by side; ``"vertical"`` stacks
        them facing each other and loops the arms round to the right, so all
        four ports leave westwards.
    unbalance_length : float OR (float OR None, float OR None) OR None
        ``(upper, lower)``: the straight each arm gets over a direct join.  A
        horizontal arm turns off the axis out of its coupler, rises by half of
        it, and is routed back over the top; a vertical one takes it in line.
        ``0`` still bends the arm and just adds nothing, so both arms bend the
        same way and their bends cancel out of the difference between them,
        while ``None`` leaves an arm unbent, running straight across.  A scalar
        reads as ``(u, 0)``, or ``(0, -u)`` when negative, and a bare ``None``
        as ``(None, None)``.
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
        Optical ports o1..o4 with their ll/ul/ur/lr corner aliases, plus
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

    c1 = c.add_ref(coupler_spec(**kwargs))
    c2 = c.add_ref(coupler_spec2(**kwargs))

    coupler_width = c1.ports["o1"].width

    if unbalance_width is None:
        unbalance_width = coupler_width

    unbalance_taper = 10 if any(bent) and unbalance_width != coupler_width else 0

    if type == "horizontal":
        # The arms turn the way their routes are bent: connect takes a factory
        # plus a radius, bend_* takes either one as `bend`.
        turn = dict(bend_kwargs, bend=bend_kwargs.get("bend") or bend_kwargs.get("radius", 100))
        turn = {k: turn[k] for k in ("bend", "cross_section") if k in turn}

        def leave(p, i, j, **kw):
            """Turn an arm out of its coupler: off the axis when it is bent."""
            if bent[i]:
                return (p.bend_north if i == 0 else p.bend_south)(**turn, **kw)
            return (p.bend_east if j == 0 else p.bend_west)(**turn, **kw)

        if distance is None:
            # Back to back: how far along x each coupler's turn reaches from its
            # center, plus the two the route over the top takes, plus 10 um.
            reach1 = max(leave(c1.ports[n], i, 0).center[0] for i, n in enumerate(("o3", "o4")))
            reach2 = max(-leave(c2.ports[n], i, 1).center[0] for i, n in enumerate(("o2", "o1")))
            over = 2 * Port().bend_north(**turn).center[0] if any(bent) else 0
            distance = reach1 + reach2 + over + 2*unbalance_taper + 10

        c1 = c1.move((-distance/2, 0))
        c2 = c2.move((distance/2, 0))

        pairs = [[c1.ports["o3"], c2.ports["o2"]], [c1.ports["o4"], c2.ports["o1"]]]

        # Each arm turns off the axis and rises by half its unbalance; the route
        # between the two risers takes it over the top.
        heat = [[], []]
        for i, u in enumerate(unbalance_length):
            for j, p in enumerate(pairs[i]):
                if bent[i]:
                    p = p.extend(unbalance_taper, new_width=unbalance_width, add_to_component=c)
                p = leave(p, i, j, add_to_component=c)
                heat[i].append(p)  # a heater rides the arm from here on
                pairs[i][j] = p.extend(u/2, add_to_component=c) if u else p
    elif type == "vertical":
        if distance is None:
            distance = 150

        c1 = c1.move((0, distance/2))
        c2 = c2.rotate(180).move((0, -distance/2))

        pairs = [[c1.ports["o3"], c2.ports["o2"]], [c1.ports["o4"], c2.ports["o1"]]]

        dy = [p[0].center[1] - p[1].center[1] for p in pairs]
        ddy = dy[0] - dy[1]

        if any(bent):
            for i, (p1, p2) in enumerate(pairs):
                for j, p in enumerate((p1, p2)):
                    if i == 1: p = p.extend(ddy/2, add_to_component=c)
                    if True: # unbalance_length[i]:
                        p = p.extend(unbalance_taper, new_width=unbalance_width, add_to_component=c)
                        p = p.extend((unbalance_length[i] or 0)/2, add_to_component=c)
                        p = p.extend(unbalance_taper, new_width=coupler_width, add_to_component=c)

                    pairs[i][j] = p

        heat = pairs  # a heater rides the routed loop

    bend_kwargs.setdefault("method", "ata")

    # Connect the pairs of ports.
    for i, (p1, p2) in enumerate(pairs):
        connect(p1, p2, add_to_component=c, **bend_kwargs)

        if heater_crosssection is not None:
            # The strip is extruded along the arm's own centerline — up its
            # riser, over the top, down the far riser — so its offset section
            # stays perpendicular to the waveguide the whole way round.
            path = connect(p1, p2, add_to_component=False, **bend_kwargs)
            if unbalance_length[i]:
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

    # Expose ports.
    c.add_port("o1", port=c1.ports["o1"])
    c.add_port("o2", port=c1.ports["o2"])
    c.add_port("o3", port=c2.ports["o3"])
    c.add_port("o4", port=c2.ports["o4"])

    # Corner aliases for the o-numbered ports.
    for alias, name in [("ur", "o3"), ("ul", "o2"), ("lr", "o4"), ("ll", "o1")]:
        c.add_port(alias, port=c.ports[name])

    return c
