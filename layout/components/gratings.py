import numpy as np
import gdsfactory as gf
from functools import partial

from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods
from layout.components.couplers import directional_coupler_straight, directional_coupler
from layout.core.layers import Layers

@gf.cell
def grating(period=.8, bias_period=0, bias_gap=0, width=0.8, layer=Layers.wg):
    c = gf.Component(f"grating_bias_period={bias_period}_bias_gap={bias_gap}")

    grating = c.add_ref(
        gf.components.grating_coupler_elliptical_uniform(
            period=period+bias_period,
            n_periods=12,
            # width=.8,
            taper_length=20,
            taper_angle=20,
            wavelength=1.55,
            bias_gap=bias_gap,
            cross_section=gf.cross_section.strip(width=width, layer=layer),
            # neff=2.3,
            # nclad=(1.44+2.3)/2,
            # width=100,
            # height=100,
            # layer=layer,
            # layer_slab=(0,0),
        )
    ).move((-24, 0))

    # print(grating.ports)

    # raise NotImplementedError("Grating parameters need to be updated for new PDK")

    # c.add_label(
    #     "test",
    # )

    # c.add_ports(grating.ports)
    c.add_port(
        name="o1",
        port=grating["o1"],
        center=grating.ports["o1"].center,
        width=grating.ports["o1"].width,
        orientation=grating.ports["o1"].orientation,
        layer=layer,
    )

    return c

@gf.cell
def test_grating(
    grating=grating,
    device = None,
    reduce_etaloning: bool = True,
    separation = (-50, 50),
    label: str = None,
):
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