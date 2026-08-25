"""
Bragg gratings and related structures.

:func:`dispersive_element` takes its grating and coupler as ``bragg_spec``/``coupler_spec``
callables (customise with ``functools.partial``) and follows the 2x2 port and pathlength
contract defined in :mod:`layout.components.couplers`.
"""
from functools import partial

import numpy as np

import gdsfactory as gf
from gdsfactory import logger

from layout.components.couplers import directional_coupler
from layout.core.layers import Layers

# Port helpers (bend_*, ...) are methods on every gf.Port; see layout.core.ports.

def bragg(
    width=0.8,
    perturbation=0.15,
    length=500,
    length_padding=1,
    ramp_length=10,
    period=.407,
    duty_cycle=0.25,
    layer=Layers.wg,
    markers=True,
):
    """Uniform Bragg grating: :func:`bragg_ramped_chirped` at zero period span."""
    return bragg_ramped_chirped(
        width=width,
        perturbation=perturbation,
        length=length,
        length_padding=length_padding,
        ramp_length=ramp_length,
        period_center=period,
        period_span=0,
        duty_cycle=duty_cycle,
        layer=layer,
        markers=markers,
    )

@gf.cell
def bragg_ramped_chirped(
    width=0.8,
    perturbation=0.15,
    length=1600,
    length_padding=1,
    ramp_length=50,
    period_center=.407,
    period_span=.02,
    duty_cycle=0.25,
    layer=Layers.wg,
    markers=True,
):
    r"""Apodised, linearly chirped Bragg grating drawn as one corrugated polygon.

    A *width*-wide waveguide carrying a fin of height *perturbation* on each side
    at every tooth, the tooth pitch ramping linearly across the grating over
    *period_span* about *period_center*.  The fin height is apodised to zero over
    *ramp_length* at each end, and *length_padding* scales both *length* and
    *period_span* so a design can be laid out oversized and trimmed.  ``o1``/``o2``
    face west/east and both report the full ``o1``-``o2`` span; *markers* adds a
    rectangle pair at each ramp end.
    """
    c = gf.Component()

    period_start = period_center - length_padding*period_span/2
    period_end = period_center + length_padding*period_span/2
    length = length_padding * length

    # Initial calculations
    period_avg = (period_start + period_end)/2

    fin_length = period_avg * duty_cycle

    num_periods = int(length / period_avg)
    ramp_periods = int(ramp_length / period_avg)
    if num_periods < 1:
        raise ValueError(
            f"bragg_ramped_chirped: length={length:g} um is shorter than one period "
            f"({period_avg:.4f} um); the grating has no periods to span.")
    if ramp_periods < 1:
        raise ValueError(
            f"bragg_ramped_chirped: ramp_length={ramp_length:g} um is shorter than one period "
            f"({period_avg:.4f} um); the apodisation ramp has no periods to span.")

    # Step size should be linear
    step_size = (period_end - period_start) / num_periods

    logger.debug(
        "bragg_ramped_chirped num_periods={} ramp_periods={} period_avg={:.4f}",
        num_periods, ramp_periods, period_avg)

    # Make the grating as one polygon
    i = np.arange(-ramp_periods, num_periods + ramp_periods)
    ramp = 1 - (np.clip(-i-1, 0, ramp_periods) + np.clip(i - num_periods, 0, ramp_periods)) / ramp_periods
    ramp = np.clip(ramp / .9, 0, 1)
    centers = period_start*i + step_size*(i*(i+1))/2

    x = np.zeros(len(centers)*4)
    x[0::4] = centers - fin_length/2
    x[1::4] = centers - fin_length/2
    x[2::4] = centers + fin_length/2
    x[3::4] = centers + fin_length/2

    y = width * np.ones(len(centers)*4)
    y[1::4] += 2 * perturbation * ramp
    y[2::4] += 2 * perturbation * ramp

    X = np.concatenate((x, x[::-1]))
    Y = np.concatenate((y, -y[::-1])) / 2

    c.add_polygon(list(zip(X, Y)), layer=layer)

    c.add_port("o1", center=(np.min(x), 0), orientation=180, layer=layer, width=width)
    c.add_port("o2", center=(np.max(x), 0), orientation=0, layer=layer, width=width)

    # o1-o2 is one straight (corrugated) waveguide spanning the grating.
    for name in ("o1", "o2"):
        c.ports[name].info["pathlength"] = float(np.max(x) - np.min(x))

    if markers:
        marker = gf.c.rectangle(size=(5, 1), centered=True, layer=layer)

        rampx = -np.min(x)

        for xpos in [0, np.max(x) - rampx]:
            for ypos in [-7, 7]:
                c.add_ref(marker).move((xpos, ypos))

    return c

@gf.cell
def dispersive_element(
    bragg_spec=bragg_ramped_chirped,
    coupler_spec=partial(directional_coupler, bend_angle=5),
    outcoupling="testing",
):
    """Directional coupler with a *bragg_spec* grating on each of its east arms.

    Keeps the coupler's 2x2 numbering, with ``o3``/``o4`` moved past their Bragg;
    *outcoupling* routes the west pair -- ``"left"`` both west, ``"updown"`` apart
    vertically, ``"testing"`` fanning ``o1`` south then east, or ``None`` to leave
    them bare.  Every port reports its whole waveguide: its own arm, its partner's
    across the coupler, and one full Bragg.  *coupler_spec* is called with no
    arguments, so a spec passed in keeps its own bend angle.
    """
    c = gf.Component()

    coup = c.add_ref(coupler_spec())

    p1 = coup.ports["o1"]
    p2 = coup.ports["o2"]
    p3 = coup.ports["o3"].bend_east(add_to_component=c)
    p4 = coup.ports["o4"].bend_east(add_to_component=c)
    # Fan-out bend length on each Bragg side (ports carry accumulated
    # pathlength; the coupler arm is subtracted back out).
    to_bragg_upper = p3.pathlength - coup.ports["o3"].pathlength
    to_bragg_lower = p4.pathlength - coup.ports["o4"].pathlength

    b = bragg_spec()

    b1 = c.add_ref(b).connect("o1", p3)
    p3 = b1.ports["o2"].copy()
    p3.name = "o3"

    b2 = c.add_ref(b).connect("o1", p4)
    p4 = b2.ports["o2"].copy()
    p4.name = "o4"

    if outcoupling is not None:
        if outcoupling == "left":
            p1 = coup.ports["o1"].bend_west(add_to_component=c)
            p2 = coup.ports["o2"].bend_west(add_to_component=c)
        elif outcoupling == "updown":
            p1 = coup.ports["o1"].bend_south(add_to_component=c)
            p2 = coup.ports["o2"].bend_north(add_to_component=c)
        elif outcoupling == "testing":
            p1 = (coup.ports["o1"]
                .bend_south(add_to_component=c)
                .bend_east(add_to_component=c))
            p2 = coup.ports["o2"].bend_west(add_to_component=c)
        else:
            raise ValueError(
                f"dispersive_element: unknown outcoupling {outcoupling!r}; "
                "expected 'left', 'updown', 'testing' or None")

    # A port's waveguide also includes what is drawn at its partner across
    # the coupler (o1-o4 share the lower arm, o2-o3 the upper) plus the
    # Bragg on the far side; p1/p2 already carry arm + their own bends.
    bragg_length = b.ports["o2"].pathlength
    lower = p1.pathlength + to_bragg_lower + bragg_length
    upper = p2.pathlength + to_bragg_upper + bragg_length

    logger.debug(
        "dispersive_element lower={:.4f} upper={:.4f} bragg_length={:.4f}",
        lower, upper, bragg_length)

    c.add_ports([
        p1.copy(pathlength=lower),
        p2.copy(pathlength=upper),
        p3.copy(pathlength=upper),
        p4.copy(pathlength=lower),
    ])

    return c