"""
Bragg gratings and related structures.
"""
import numpy as np
from functools import partial

import gdsfactory as gf

from layout.components.couplers import directional_coupler
from layout.core.routing import bend_west, bend_east, bend_north, bend_south
from layout.core.layers import Layers

@gf.cell
def ramped_chirped_bragg(
    layer=Layers.wg,
    base_width=0.8,
    perturbation=0.15,
    # length=1244,
    length=1600,
    length_padding=1,
    ramp_length=50,
    # period_center=.402,
    period_center=.407,
    # period_span=.016,
    period_span=.02,
    duty_cycle=0.25,
    # period_start=.394,
    # period_end=.410,
    # 0.397 0.417   1231.766
    # 0.394 0.41    1341
):
    c = gf.Component()

    period_start = period_center - length_padding*period_span/2
    period_end = period_center + length_padding*period_span/2
    length = length_padding * length

    # Initial calculations
    period_avg = (period_start + period_end)/2

    fin_length = period_avg * duty_cycle
    fin_width = base_width + 2*perturbation

    num_periods = int(length / period_avg)
    ramp_periods = int(ramp_length / period_avg)

    # Step size should be linear
    step_size = (period_end - period_start) / num_periods

    old = False
    if old:
        sequence = 0
        x = 0
        fin = gf.c.rectangle(size=(fin_length, fin_width), centered=True, layer=layer)
        for i in range(num_periods):
            sequence += i
            x = period_start*i + step_size*sequence
            c.add_ref(fin).move((x,0))

        for j in range(ramp_periods):
            ramp_fin_width = base_width + 2*perturbation * np.clip(0, 1, (1 - (j+1)/ramp_periods) / .9)

            xl = -(j+1)*period_start
            xr = x + (j+1)*period_end
            c.add_ref(gf.c.rectangle(size=(fin_length, ramp_fin_width), centered=True, layer=layer)).move((xl,0))
            c.add_ref(gf.c.rectangle(size=(fin_length, ramp_fin_width), centered=True, layer=layer)).move((xr,0))

        # c.add_port("o1", (xl, 0), orientation=180, layer=layer, width=base_width)
        # c.add_port("o2", (xr, 0), orientation=0, layer=layer, width=base_width)

    # Make the above in one polygon
    i = np.arange(-ramp_periods, num_periods + ramp_periods)
    ramp = 1 - (np.clip(-i-1, 0, ramp_periods) + np.clip(i - num_periods, 0, ramp_periods)) / ramp_periods
    ramp = np.clip(ramp / .9, 0, 1)
    centers = period_start*i + step_size*(i*(i+1))/2 # TODO FIX

    x = np.zeros(len(centers)*4)
    x[0::4] = centers - fin_length/2
    x[1::4] = centers - fin_length/2
    x[2::4] = centers + fin_length/2
    x[3::4] = centers + fin_length/2

    y = base_width * np.ones(len(centers)*4)
    y[1::4] += 2 * perturbation * ramp
    y[2::4] += 2 * perturbation * ramp

    X = np.concatenate((x, x[::-1]))
    Y = np.concatenate((y, -y[::-1])) / 2

    c.add_polygon(list(zip(X, Y)), layer=layer)

    c.add_port("o1", center=(np.min(x), 0), orientation=180, layer=layer, width=base_width)
    c.add_port("o2", center=(np.max(x), 0), orientation=0, layer=layer, width=base_width)

    marker = gf.c.rectangle(size=(1, 5), centered=True, layer=Layers.wg)

    rampx = -np.min(x)

    span = np.max(x) - 2*rampx
    mean = (np.max(x) + np.min(x)) / 2

    base_span = 0 # span / length_padding

    for xpos in [0, mean - .5*base_span, mean + .5*base_span, np.max(x) - rampx]:
        for ypos in [-30, 30]:
            c.add_ref(marker).move((xpos, ypos))

    return c

@gf.cell
def dispersive_element(
    bragg=ramped_chirped_bragg,
    coupler=directional_coupler,
    outcoupling="testing",
):
    c = gf.Component()

    coup = c.add_ref(coupler(bend_angle=5))

    p1 = coup.ports["o1"]
    p2 = coup.ports["o2"]
    p3 = bend_east(coup.ports["o3"], add_to_component=c)
    p4 = bend_east(coup.ports["o4"], add_to_component=c)

    b = bragg()

    b1 = c.add_ref(b).connect("o1", p3)
    p3 = b1.ports["o2"].copy()
    p3.name = "o3"

    b2 = c.add_ref(b).connect("o1", p4)
    p4 = b2.ports["o2"].copy()
    p4.name = "o4"

    if outcoupling is not None:
        if outcoupling == "left":
            p1 = bend_west(coup.ports["o1"], add_to_component=c)
            p2 = bend_west(coup.ports["o2"], add_to_component=c)
        elif outcoupling == "updown":
            p1 = bend_south(coup.ports["o1"], add_to_component=c)
            p2 = bend_north(coup.ports["o2"], add_to_component=c)
        elif outcoupling == "testing":
            p1 = bend_south(coup.ports["o1"], add_to_component=c)
            p1 = bend_east(p1, add_to_component=c)
            p2 = bend_west(coup.ports["o2"], add_to_component=c)

    # print(c.ports)

    print([p1, p2, p3, p4])

    c.add_ports([p1, p2, p3, p4])

    return c