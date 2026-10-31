"""Switching trees of modulators for :math:`1\times N` multiplexing."""

from functools import partial

# import inspect

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

from layout.core.routing import connect

from layout.electrooptics.modulators import am

# Importing layout.core installs the port helpers (extend, bend_*, ...) on every gf.Port.

def tree(
    layers=2,
    modulator_spec=am,
    pitch=None,
    length=None,
    via_size=5,
    # TODO RF input.
):
    c = gf.Component()

    if length is None:
        length = 1e3
    if pitch is None:
        pitch = 200
    #     length = inspect.

    modulator = modulator_spec()

    angle = 180 * ((layers+0) % 2)
    x = -length / 2
    y = 0 # -pitch / 2

    stack = []

    for l in range(layers):
        stack.append([])
        N = 2 ** l

        if l == layers - 1:
            x = length / 2
            y = 0
            angle = 0

        print(l, angle, y)

        if angle == 180:
            y -= (N+1)*pitch

        for _ in range(N):
            if angle == 180:
                y += pitch
            else:
                y -= pitch
            print(int(y))
            stack[l].append(c.add_ref(modulator).rotate(angle).move((x, y)))


        if angle == 180:
            y -= (N-1)*pitch

        angle = 180 if (angle == 0) else 0
        # y -= 5*pitch

    kwargs = {
        "radius" : 100,
        "method" : "ata",
    }

    # def connect_distance_aware(port1, port2)

    for l in range(layers-1):
        for i in range(len(stack[l])):

            # if l == layers - 2:
            out1 = 2*i
            out2 = 2*i+1

            # if l != layers - 2:
            #     _out1 = out1
            #     _out2 = out2
            #     N = 2 ** (l+1) - 1
            #     out1 = N - _out2
            #     out2 = N - _out1

            connect(
                stack[l][i].ports["o3"],
                stack[l+1][out1].ports["o2"],
                add_to_component=c,
                **kwargs,
            )

            connect(
                stack[l][i].ports["o4"],
                stack[l+1][out2].ports["o2"],
                add_to_component=c,
                **kwargs,
            )

    return c