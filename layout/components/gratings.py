import numpy as np
import gdsfactory as gf
from functools import partial

from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods
from layout.components.couplers import directional_coupler_straight, directional_coupler
from layout.core.layers import Layers

@gf.cell
def grating(period=.8, bias_period=0, bias_gap=0, width=0.8, layer=Layers.wg):
    """Elliptical uniform grating coupler with a single ``o1`` waveguide port."""
    c = gf.Component()

    grating = c.add_ref(
        gf.components.grating_coupler_elliptical_uniform(
            period=period+bias_period,
            n_periods=12,
            taper_length=20,
            taper_angle=20,
            wavelength=1.55,
            bias_gap=bias_gap,
            cross_section=gf.cross_section.strip(width=width, layer=layer),
        )
    ).move((-24, 0))

    c.add_port(name="o1", port=grating.ports["o1"])

    return c

@gf.cell
def grating_loopback(
    grating=grating,
    device = None,
    reduce_etaloning: bool = True,
    separation = (-50, 50),
    label: "str | None" = None,
):
    """Grating-to-grating loopback test structure, optionally through *device*.

    With ``reduce_etaloning`` a short tap coupler with radiating tapers is
    inserted so reflections do not etalon between the gratings.
    """
    c = gf.Component()

    gra = grating()

    g1 = c.add_ref(gra).rotate(-90)
    g2 = c.add_ref(gra).rotate(180)

    g2_old = g2.center

    d = None

    bend = partial(gf.components.bend_euler, radius=100)

    separation = np.array(separation, dtype=float)

    if device is None:
        length = 160 if reduce_etaloning else 30
        old = g1.center
        g1.move(g1.ports["o1"].center, (0, -length/2))
        new = g1.center
        delta = np.array(new) - np.array(old)
        g2.move(delta-separation)
        p = g1.ports["o1"].extend(length, add_to_component=c)
        # connect_intersection(c, g1.ports["o1"], g2.ports["o1"])
    else:
        d = c.add_ref(device())
        old = g1.center
        g1.connect("o1", d.ports["o2"])
        new = g1.center

        delta = np.array(new) - np.array(old)
        g2.move(delta - separation)
        p = d.ports["o1"]
    p = (p
        .bend_by(-90, bend=bend, add_to_component=c)
        .bend_by(-90, bend=bend, add_to_component=c))

    if reduce_etaloning:
        dc = c.add_ref(
            directional_coupler_straight(
                partial(directional_coupler, length=10)
            )
        )
        dc.connect("ul", p)

        taper = gf.components.taper(length=20, width1=0.8, width2=0.2, layer=Layers.wg)

        c.add_ref(taper).connect("o1", dc.ports["ll"])
        c.add_ref(taper).connect("o1", dc.ports["ur"])

        p = dc.ports["lr"]
        # p = extend(p, distance=30, add_to_component=c)

    connect_intersection(c, g2.ports["o1"], p, bend=bend)

    if label is None:
        label = str(g1.name) + "\n" + (str(d.name) if d else "")

    c.add_label(
        label,
        np.array(g2.center) - np.array(g2_old),
        layer=(Layers.wg[0], 1),
    )

    return c

# Legacy name (pytest-collectable, so tests must alias it) — the tapeout
# scripts import this; remove once they migrate.
test_grating = grating_loopback