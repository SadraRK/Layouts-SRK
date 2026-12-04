"""
Bragg gratings and related structures.

:func:`dispersive_element` takes its grating and coupler as ``bragg_spec``/``coupler_spec``
callables (customize with ``functools.partial``) and follows the pathlength contract defined
in :mod:`layout.devices.couplers`; its corner aliases name the coupler corner each port leaves.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

from layout.core.layers import Layers
from layout.devices.couplers import directional_coupler

# Port helpers (bend_*, ...) are methods on every gf.Port; see layout.core.ports.


def bragg(
    width=0.8,
    bus_width=None,
    perturbation=0.15,
    length=500,
    length_padding=1,
    ramp_length=10,
    period=0.407,
    duty_cycle=0.25,
    layer=Layers.wg,
    markers=True,
):
    """Uniform Bragg grating: :func:`bragg_ramped_chirped` at zero period span."""
    return bragg_ramped_chirped(
        width=width,
        bus_width=bus_width,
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
    bus_width=None,
    perturbation=0.15,
    length=1600,
    length_padding=1,
    ramp_length=50,
    period_center=0.405,
    period_span=0.016,
    duty_cycle=0.25,
    layer=Layers.wg,
    markers=False,
):
    """Apodized, linearly chirped Bragg grating drawn as one corrugated polygon.

    Parameters
    ----------
    width : float
        Waveguide width under the grating, in microns.
    bus_width : float, optional
        Port width, in microns, tapered to *width* across each apodization ramp
        alongside the fin height. ``None`` keeps the guide at *width* throughout.
    perturbation : float
        Fin height on each side of the waveguide at every tooth, in microns.
    length : float
        Nominal grating length before *length_padding* scales it, in microns.
    length_padding : float
        Scales both *length* and *period_span*, so a design can be laid out
        oversized and trimmed to size.
    ramp_length : float
        Span at each end, in microns, over which the fin height is apodized to zero.
    period_center : float
        Tooth pitch, in microns, at the grating's midpoint.
    period_span : float
        Span, in microns, the tooth pitch ramps linearly across, centered on
        *period_center* (scaled by *length_padding* like *length*).
    duty_cycle : float
        Fraction of each period drawn as the fin.
    layer : LayerSpec
        Waveguide layer.
    markers : bool
        Draws a rectangle pair at each ramp end on *layer*; ``False`` moves them to
        ``Layers.outline``.

    Returns
    -------
    gf.Component
        Ports ``o1``/``o2`` face west/east; each reports the full ``o1``-``o2`` span.
    """
    c = gf.Component()

    period_start = period_center - length_padding * period_span / 2
    period_end = period_center + length_padding * period_span / 2
    length = length_padding * length

    period_avg = (period_start + period_end) / 2

    fin_length = period_avg * duty_cycle

    num_periods = int(length / period_avg)
    ramp_periods = int(ramp_length / period_avg)
    if num_periods < 1:
        raise ValueError(
            f"bragg_ramped_chirped: length={length:g} um is shorter than one period "
            f"({period_avg:.4f} um); the grating has no periods to span."
        )
    if ramp_periods < 1:
        raise ValueError(
            f"bragg_ramped_chirped: ramp_length={ramp_length:g} um is shorter than one period "
            f"({period_avg:.4f} um); the apodization ramp has no periods to span."
        )

    step_size = (period_end - period_start) / num_periods

    logger.debug(
        "bragg_ramped_chirped num_periods={} ramp_periods={} period_avg={:.4f}",
        num_periods,
        ramp_periods,
        period_avg,
    )

    i = np.arange(-ramp_periods, num_periods + ramp_periods)
    ramp = (
        1
        - (np.clip(-i - 1, 0, ramp_periods) + np.clip(i - num_periods, 0, ramp_periods))
        / ramp_periods
    )
    ramp = np.clip(ramp / 0.9, 0, 1)
    centers = period_start * i + step_size * (i * (i + 1)) / 2

    x = np.zeros(len(centers) * 4)
    x[0::4] = centers - fin_length / 2
    x[1::4] = centers - fin_length / 2
    x[2::4] = centers + fin_length / 2
    x[3::4] = centers + fin_length / 2

    if bus_width is None:
        bus_width = width
    y = np.repeat(bus_width + (width - bus_width) * ramp, 4)
    y[1::4] += 2 * perturbation * ramp
    y[2::4] += 2 * perturbation * ramp

    X = np.concatenate((x, x[::-1]))
    Y = np.concatenate((y, -y[::-1])) / 2

    c.add_polygon(list(zip(X, Y)), layer=layer)

    c.add_port("o1", center=(np.min(x), 0), orientation=180, layer=layer, width=bus_width)
    c.add_port("o2", center=(np.max(x), 0), orientation=0, layer=layer, width=bus_width)

    # o1-o2 is one straight (corrugated) waveguide spanning the grating.
    for name in ("o1", "o2"):
        c.ports[name].info["pathlength"] = float(np.max(x) - np.min(x))

    marker = gf.c.rectangle(size=(5, 1), centered=True, layer=layer if markers else Layers.outline)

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
    """Directional coupler with a Bragg grating on each of its east arms.

    Every port reports its whole waveguide: its own arm, its partner's across the coupler,
    and one full Bragg.

    Parameters
    ----------
    bragg_spec : callable
        Grating factory, called with no arguments; one copy goes on each east arm.
    coupler_spec : callable
        Coupler factory, called with no arguments, so a spec passed in keeps its own
        bend angle.
    outcoupling : str or None
        Routes the west pair: ``"left"`` sends both west, ``"updown"`` sends them apart
        vertically, ``"testing"`` fans ``o1`` south then east, or ``None`` leaves them bare.

    Returns
    -------
    gf.Component
        Ports ``o1``-``o4`` clockwise from the lower left for the route drawn, and the
        aliases ``ll``/``ul``/``ur``/``lr`` naming the coupler corner each one leaves, with
        ``ur``/``lr`` moved past their Bragg. ``ll`` is ``o1`` except where ``"updown"`` or
        ``"testing"`` turns it south, which makes it ``o4``.
    """
    c = gf.Component()

    coup = c.add_ref(coupler_spec())

    p1 = coup.ports["o1"]
    p2 = coup.ports["o2"]
    p3 = coup.ports["o3"].bend_east(add_to_component=c, radius=300)
    p4 = coup.ports["o4"].bend_east(add_to_component=c, radius=300)
    # Fan-out bend length on each Bragg side, net of the coupler arm.
    to_bragg_upper = p3.pathlength - coup.ports["o3"].pathlength
    to_bragg_lower = p4.pathlength - coup.ports["o4"].pathlength

    b = bragg_spec()

    b1 = c.add_ref(b).connect("o1", p3)
    p3 = b1.ports["o2"].copy(name="o3")

    b2 = c.add_ref(b).connect("o1", p4)
    p4 = b2.ports["o2"].copy(name="o4")

    if outcoupling is not None:
        if outcoupling == "left":
            p1 = coup.ports["o1"].bend_west(add_to_component=c)
            p2 = coup.ports["o2"].bend_west(add_to_component=c)
        elif outcoupling == "updown":
            p1 = coup.ports["o1"].bend_south(add_to_component=c)
            p2 = coup.ports["o2"].bend_north(add_to_component=c)
        elif outcoupling == "testing":
            p1 = coup.ports["o1"].bend_south(add_to_component=c).bend_east(add_to_component=c)
            p2 = coup.ports["o2"].bend_west(add_to_component=c)
        else:
            raise ValueError(
                f"dispersive_element: unknown outcoupling {outcoupling!r}; "
                "expected 'left', 'updown', 'testing' or None"
            )

    # A port's waveguide includes its partner across the coupler plus the far-side Bragg.
    bragg_length = b.ports["o2"].pathlength
    lower = p1.pathlength + to_bragg_lower + bragg_length
    upper = p2.pathlength + to_bragg_upper + bragg_length

    logger.debug(
        "dispersive_element lower={:.4f} upper={:.4f} bragg_length={:.4f}",
        lower,
        upper,
        bragg_length,
    )

    corners = {
        "ll": p1.copy(pathlength=lower),
        "ul": p2.copy(pathlength=upper),
        "ur": p3.copy(pathlength=upper),
        "lr": p4.copy(pathlength=lower),
    }
    order = ["ul", "ur", "lr", "ll"] if outcoupling in ("updown", "testing") else list(corners)
    c.add_ports([corners[k].copy(name=f"o{i + 1}") for i, k in enumerate(order)])
    c.add_ports([p.copy(name=k) for k, p in corners.items()])

    return c
