r"""
Switching trees of modulators for :math:`1\times N` multiplexing.
"""

from functools import partial

# import inspect

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

from layout.core.layers import Layers
from layout.core.routing import connect

from layout.electrooptics.modulators import am

# Importing layout.core installs the port helpers (extend, bend_*, ...) on every gf.Port.


def tree(
    layers=2,
    modulator_spec=am,
    pitch=None,
    skip=None,
    length=None,
    via_size=5,
    adjacent=False,
    spacing=5,
    cross_section=None,
    column_pitch=600,
    side=-1,
):
    """Binary tree of modulators, each layer's block stacked under the last.

    Parameters
    ----------
    adjacent : bool
        Place the last layer beside the stack, facing it, rather than at its bottom.
    spacing : float
        Center-to-center spacing, in microns, between the risers of nested turnaround routes.
    cross_section : CrossSectionSpec, optional
        Coplanar cross-section of the electrode columns: each layer's signals are tied
        through ``via_size`` vias to one column at ``column_pitch`` from its neighbors,
        with four ground vias on the diagonals around each signal via, shared between
        neighboring modulators. ``None`` draws no columns.
    side : int
        Edge of the stack the columns run out past: ``-1`` south, ``1`` north.

    Returns
    -------
    gf.Component
        Optical input ``o1`` and outputs ``o2``, ``o3``, ... from top to bottom, all
        horizontal, the outputs at half the modulator ``pitch``; ``rf1``, ``rf2``, ... at
        the end of each layer's column, facing ``side``.
    """
    c = gf.Component()

    if length is None:
        length = 1e3
    if pitch is None:
        pitch = 200
    if skip is None:
        skip = pitch * 4
    #     length = inspect.

    modulator = modulator_spec()

    # The last layer of the stack faces east.
    angle = 180 * ((layers - 1 - adjacent) % 2)
    x = -length / 2
    y = pitch * layers / 2  # -pitch / 2

    stack = []

    for l in range(layers):
        stack.append([])
        N = 2**l

        y -= skip

        if adjacent and l == layers - 1:
            x = length / 2
            y = 0
            angle = 0

        print(l, angle, y)

        if angle == 180:
            y -= (N + 1) * pitch

        for _ in range(N):
            if angle == 180:
                y += pitch
            else:
                y -= pitch
            print(int(y))
            stack[l].append(c.add_ref(modulator).rotate(angle).move((x, y)))

        if angle == 180:
            y -= (N - 1) * pitch

        angle = 180 if (angle == 0) else 0
        # y -= 5*pitch

    kwargs = {
        "radius": 50,
        "method": "ata",
    }

    # def connect_distance_aware(port1, port2)

    def bend_horz(port, add_to_component=c):
        east = np.round(np.cos(np.deg2rad(port.orientation)), 6) >= 0
        return port.bend_towards(
            orientation=0 if east else 180,
            radius=kwargs["radius"] * 4,
            add_to_component=add_to_component,
        )

    for l in range(layers - 1):
        routes = []
        for i in range(len(stack[l])):
            # if l != layers - 2:
            #     _out1 = out1
            #     _out2 = out2
            #     N = 2 ** (l+1) - 1
            #     out1 = N - _out2
            #     out2 = N - _out1
            for name, out in (("o3", 2 * i), ("o4", 2 * i + 1)):
                routes.append(
                    [
                        bend_horz(stack[l][i].ports[name]),
                        bend_horz(stack[l + 1][out].ports["o2"]),
                    ]
                )

        # A turnaround nests its routes, each wider route stepping its riser out by spacing.
        east = np.cos(np.deg2rad(routes[0][0].orientation)) > 0
        if east == (np.cos(np.deg2rad(routes[0][1].orientation)) > 0):
            sign = 1 if east else -1
            x0 = sign * max(sign * p.center[0] for route in routes for p in route)
            spans = [abs(p1.center[1] - p2.center[1]) for p1, p2 in routes]
            for rank, k in enumerate(np.argsort(spans)):
                routes[k] = [
                    p.extend_to(x=x0 + sign * spacing * rank, add_to_component=c) for p in routes[k]
                ]

        for p1, p2 in routes:
            connect(p1, p2, add_to_component=c, **kwargs)

    c.add_port("o1", port=bend_horz(stack[0][0].ports["o2"]))
    # Each output runs on along its fan-out until one bend levels it onto a uniform pitch / 2;
    # an output that leaves horizontally S-bends there instead.
    outputs = sorted(
        (m.ports[name] for m in stack[-1] for name in ("o3", "o4")), key=lambda p: -p.center[1]
    )
    y0 = np.mean([p.center[1] for p in outputs])
    for k, p in enumerate(outputs):
        y = y0 + pitch / 2 * ((len(outputs) - 1) / 2 - k)
        tilt = np.sin(np.deg2rad(p.orientation))
        if abs(tilt) > 1e-6:
            rise = y - bend_horz(p, add_to_component=None).center[1]
            p = bend_horz(p.extend(rise / tilt, add_to_component=c))
        else:
            east = np.cos(np.deg2rad(p.orientation))
            end = p.copy(center=(p.center[0] + east * 2 * kwargs["radius"], y))
            connect(p, end.flipped(), add_to_component=c, **kwargs)
            p = end
        c.add_port(f"o{k + 2}", port=p)

    if cross_section is not None:
        cross_section = gf.get_cross_section(cross_section)
        signal = cross_section.sections[0]
        via = gf.components.rectangle(size=(via_size, via_size), layer=Layers.via, centered=True)
        ends = [side * m.ports["rf1"].center[1] for block in stack for m in block]
        end = side * (max(ends) + pitch)

        for l, block in enumerate(stack):
            ys = [m.ports["rf1"].center[1] for m in block]
            x = np.mean([block[0].ports[name].center[0] for name in ("rf1", "rf2")])
            x += (l - (layers - 1) / 2) * column_pitch

            for y in ys:
                c.add_ref(via).move((x, y))
            for y in {round(y + s * pitch / 2, 3) for y in ys for s in (-1, 1)}:
                for s in (-1, 1):
                    c.add_ref(via).move((x + s * pitch / 2, y))

            start = -side * (max(-side * y for y in ys) + pitch / 2 + via_size)
            column = gf.path.extrude(gf.path.straight(length=side * (end - start)), cross_section)
            c.add_ref(column).rotate(90 * side).move((x, start))
            c.add_port(
                name=f"rf{l + 1}",
                center=(x, end),
                width=signal.width,
                orientation=90 * side,
                layer=signal.layer,
                port_type="electrical",
            )

    return c
