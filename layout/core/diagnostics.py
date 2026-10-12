"""
Diagnostic structures for testing fabrication process feature size limits.
"""

import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.text import text


@gf.cell
def lines_n_gaps(
    dw: float = 0.02,
    s: float = 3.0,
    length: float = 100.0,
    steps: int = 20,
    gap: float = 0.0,
    padding: float = 2.0,
    support: float = 0.0,
    layer=Layers.wg,
) -> gf.Component:
    """Resolution test ladder ported from pGDSdevices linesNgaps.

    Rows ``i = 1..steps`` each draw a line/gap pair of width ``dw * i``, swept over
    Zeno-halved segment lengths to probe minimum feature continuity vs.
    aspect ratio. The line sits above the axis and the matching gap below
    it; every fifth row carries its width as text.

    Parameters
    ----------
    dw : float
        Line/gap width increment per row, in microns (row ``i`` has width ``dw * i``).
    s : float
        Vertical pitch between rows, in microns (also text size).
    length : float
        Longest Zeno segment is ``length / 2``, in microns.
    steps : int
        Number of rows.
    gap : float
        Feature-size offset, in microns, and a mode switch. At or below ``dw`` it
        widens every feature, so row i measures ``dw * i + gap``. Above ``dw`` the
        features stay ``dw * i`` and ``gap`` is drawn as its own reference feature --
        a line below the axis, the space splitting a pair of lines above it -- labeled
        ``<gap>=g``.
    padding : float
        Thickness of the two bars a gap is cut between, in microns; the line opposite
        them carries the row's own width instead.
    support : float
        Vertical ribs joining the segment ends, drawn from the axis out to
        ``support * (steps + 1) * s``; ``0`` omits them. The sign selects up or down
        and the magnitude scales the rib, so below 1 it stops short of the ladder it
        braces.
    layer : Layer
        Geometry and text layer.
    """
    c = gf.Component()
    w, g, basezeno, zeno = padding, 0.5, length / 2, 5
    sep = gap if gap > dw else 0.0

    def rect(p0, p1):
        (x0, y0), (x1, y1) = p0, p1
        if x0 != x1 and y0 != y1:
            c.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)

    def text_(t, pos):
        # Labels drop a leading "0" ("0.50" -> ".50"); "1.00" keeps its digit.
        c.add_ref(text(text=t.removeprefix("0"), size=s, layer=layer, justify="left")).move(pos)

    x = -length / 2
    for i in range(1, steps + 1):
        x = -length / 2
        for j in range(zeno):
            x2 = x + basezeno / 2**j
            if sep:
                rect((x2, -i * s + gap / 2), (x, -i * s - gap / 2))
                rect((x2, -i * (s + dw) - gap / 2), (x, -i * (s + dw) - w - gap / 2))
                rect((x2, -i * (s - dw) + w + gap / 2), (x, -i * (s - dw) + gap / 2))
                rect((x2, i * (s - dw) - gap / 2), (x, i * s - gap / 2))
                rect((x2, i * s + gap / 2), (x, i * (s + dw) + gap / 2))
            else:
                rect((x2, -i * (s + dw / 2) - gap / 2), (x, -i * (s + dw / 2) - w - gap / 2))
                rect((x2, -i * (s - dw / 2) + w + gap / 2), (x, -i * (s - dw / 2) + gap / 2))
                rect((x2, i * (s - dw / 2) - gap / 2), (x, i * (s + dw / 2) + gap / 2))
            x = x2 + g

        if i % 5 == 0:
            xe = x + 4
            if sep:
                rect((xe, -i * s + gap / 2), (x, -i * s - gap / 2))
                rect((xe, -i * (s + dw) - gap / 2), (x, -i * (s + dw) - w - gap / 2))
                rect((xe, -i * (s - dw) + w + gap / 2), (x, -i * (s - dw) + gap / 2))
                rect((xe, i * (s - dw) - gap / 2), (x, i * s - gap / 2))
                rect((xe, i * s + gap / 2), (x, i * (s + dw) + gap / 2))
            else:
                rect((xe, -i * (s + dw / 2) - gap / 2), (x, -i * (s + dw / 2) - w - gap / 2))
                rect((xe, -i * (s - dw / 2) + w + gap / 2), (x, -i * (s - dw / 2) + gap / 2))
                rect((xe, i * (s - dw / 2) - gap / 2), (x, i * (s + dw / 2) + gap / 2))

            t = f"{dw * i:.2f} + {gap:.3f}" if gap and not sep else f"{dw * i:.2f}"
            text_(t, (x + 5, i * s))
            text_(t, (x + 5, -i * s))

    if support:
        y = support * (steps + 1) * s
        x = -length / 2
        rect((x - g, 0), (x, y))
        for j in range(zeno):
            x2 = x + basezeno / 2**j
            rect((x2, 0), (x2 + g, y))
            x = x2 + g

    if sep:
        text_(f"{gap:.2f}=g", (x + 5, 0))

    return c
