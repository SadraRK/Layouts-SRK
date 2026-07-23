"""
Diagnostic structures for testing fabrication process feature size limits.
"""
import gdsfactory as gf

from layout.core.layers import Layers


@gf.cell
def lines_and_gaps(
    line_width: float = 1.0,
    gap_width: float = 1.0,
    num_periods: int = 10,
    length: float = 20.0,
    layer=Layers.wg,
) -> gf.Component:
    """
    Alternating lines and gaps for minimum feature size testing.

    Parameters
    ----------
    line_width : float
        Width of each filled line in um.
    gap_width : float
        Width of each gap (empty space) between lines in um.
    num_periods : int
        Number of line/gap pairs.
    length : float
        Length of the lines (perpendicular to pitch direction) in um.
    layer : Layer
        Layer to place the geometry on.

    Returns
    -------
    Component
        gdsfactory component centered at origin.
    """
    c = gf.Component()

    pitch = line_width + gap_width
    total_width = num_periods * pitch - gap_width

    for i in range(num_periods):
        x = i * pitch - total_width / 2
        c.add_ref(
            gf.components.rectangle(
                size=(line_width, length), centered=False, layer=layer
            )
        ).move((x, -length / 2))

    return c


@gf.cell
def lines_and_gaps_sweep(
    feature_sizes: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    num_periods: int = 10,
    length: float = 20.0,
    spacing: float = 10.0,
    layer=Layers.wg,
    label_layer=Layers.label,
) -> gf.Component:
    """
    Row of lines-and-gaps blocks at multiple feature sizes.

    Each block uses equal line width and gap width (1:1 duty cycle).
    Blocks are arranged horizontally with labels showing the feature size.

    Parameters
    ----------
    feature_sizes : tuple of float
        Feature sizes (line width = gap width) to test, in um.
    num_periods : int
        Number of line/gap pairs in each block.
    length : float
        Length of lines in each block in um.
    spacing : float
        Additional spacing between blocks in um.
    layer : Layer
        Layer for the line geometry.
    label_layer : Layer
        Layer for the text labels.

    Returns
    -------
    Component
        gdsfactory component centered at origin.
    """
    c = gf.Component()

    x = 0.0
    for w in feature_sizes:
        block = c.add_ref(
            lines_and_gaps(
                line_width=w,
                gap_width=w,
                num_periods=num_periods,
                length=length,
                layer=layer,
            )
        )
        block_width = num_periods * 2 * w - w
        block.movex(x + block_width / 2)

        label = c.add_ref(
            gf.components.text(
                text=f"{w:g}",
                size=min(w * 3, length * 0.3),
                layer=label_layer,
                justify="center",
            )
        )
        label.move((x + block_width / 2, -length / 2 - min(w * 3, length * 0.3) * 1.5))

        x += block_width + spacing

    return c


@gf.cell
def lines_n_gaps(
    dw: float = 0.05,
    s: float = 4.0,
    length: float = 100.0,
    steps: int = 10,
    add: float = 0.0,
    padding: float = 2.0,
    layer=Layers.wg,
    label_layer=Layers.label,
) -> gf.Component:
    """
    Resolution test ladder ported from pGDSdevices linesNgaps.

    Rows i=1..steps each draw a line/gap pair of width dw*i, swept over
    Zeno-halved segment lengths to probe minimum feature continuity vs.
    aspect ratio. ``add`` widens features; when add>dw, lines and gaps are
    separated by ``add`` and labelled with the gap size.

    Parameters
    ----------
    dw : float
        Line/gap width increment per row, in um (row i has width dw*i).
    s : float
        Vertical pitch between rows, in um (also text size).
    length : float
        Longest Zeno segment is length/2, in um.
    steps : int
        Number of rows.
    add : float
        Extra width added to features, in um.
    padding : float
        Line thickness (vertical extent) of each drawn feature, in um.
    layer, label_layer : Layer
        Geometry and text layers.
    """
    c = gf.Component()
    w, g, basezeno, zeno = padding, 0.5, length / 2, 5
    sep = add if add > dw else 0.0

    def rect(p0, p1):
        (x0, y0), (x1, y1) = p0, p1
        if x0 != x1 and y0 != y1:
            c.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)

    def text(t, pos):
        # Drop only a leading "0" ("0.50" -> ".50", the legacy C++ str+1
        # rendering) — labels >= 1 ("1.00") keep their first digit.
        c.add_ref(
            gf.components.text(text=t.removeprefix("0"), size=s, layer=label_layer, justify="left")
        ).move(pos)

    x = 0.0
    for i in range(1, steps + 1):
        x = 0.0
        for j in range(-1, zeno):
            x2 = x + (20 if j == -1 else basezeno / 2**j)
            if sep:
                rect((x2, -i * s + add / 2), (x, -i * s - add / 2))
                rect((x2, -i * (s + dw) - add / 2), (x, -i * (s + dw) - w - add / 2))
                rect((x2, -i * (s - dw) + w + add / 2), (x, -i * (s - dw) + add / 2))
                rect((x2, i * (s - dw) - add / 2), (x, i * s - add / 2))
                rect((x2, i * s + add / 2), (x, i * (s + dw) + add / 2))
            else:
                rect((x2, -i * (s + dw / 2) - add / 2), (x, -i * (s + dw / 2) - w - add / 2))
                rect((x2, -i * (s - dw / 2) + w + add / 2), (x, -i * (s - dw / 2) + add / 2))
                rect((x2, i * (s - dw / 2) - add / 2), (x, i * (s + dw / 2) + add / 2))
            x = x2 + g

        if i % 5 == 0:
            xe = x + 4
            if sep:
                rect((xe, -i * s + add / 2), (x, -i * s - add / 2))
                rect((xe, -i * (s + dw) - add / 2), (x, -i * (s + dw) - w - add / 2))
                rect((xe, -i * (s - dw) + w + add / 2), (x, -i * (s - dw) + add / 2))
                rect((xe, i * (s - dw) - add / 2), (x, i * s - add / 2))
                rect((xe, i * s + add / 2), (x, i * (s + dw) + add / 2))
            else:
                rect((xe, -i * (s + dw / 2) - add / 2), (x, -i * (s + dw / 2) - w - add / 2))
                rect((xe, -i * (s - dw / 2) + w + add / 2), (x, -i * (s - dw / 2) + add / 2))
                rect((xe, i * (s - dw / 2) - add / 2), (x, i * (s + dw / 2) + add / 2))

            t = f"{dw * i:.2f} + {add:.3f}" if add and not sep else f"{dw * i:.2f}"
            text(t, (x + 5, i * s))
            text(t, (x + 5, -i * s))

    if sep:
        text(f"{add:.2f}=g", (x + 5, 0))

    return c


@gf.cell
def concentric_rings(
    feature_size: float = 1.0,
    num_rings: int = 6,
    layer=Layers.wg,
) -> gf.Component:
    """
    Concentric alternating filled/empty rings — radial lines-and-gaps pattern.

    The central disc has radius = feature_size. Each subsequent filled ring
    and empty gap has radial width = feature_size, giving equal line/gap widths
    at every radius.

    Parameters
    ----------
    feature_size : float
        Radial width of each filled ring and each gap in um.
    num_rings : int
        Total number of filled rings including the central disc.
    layer : Layer
        Layer to place the geometry on.

    Returns
    -------
    Component
        gdsfactory component centered at origin.
    """
    c = gf.Component()

    # Central solid disc
    c.add_ref(gf.components.circle(radius=feature_size, layer=layer))

    # Alternating filled rings: filled at even multiples, gap at odd
    for i in range(1, num_rings):
        inner_r = 2 * i * feature_size
        outer_r = (2 * i + 1) * feature_size
        center_r = (inner_r + outer_r) / 2
        c.add_ref(
            gf.components.ring(
                radius=center_r,
                width=feature_size,
                layer=layer,
            )
        )

    return c


@gf.cell
def concentric_rings_sweep(
    feature_sizes: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    num_rings: int = 6,
    spacing: float = 10.0,
    layer=Layers.wg,
    label_layer=Layers.label,
) -> gf.Component:
    """
    Row of concentric-rings blocks at multiple feature sizes.

    Parameters
    ----------
    feature_sizes : tuple of float
        Feature sizes to test, in um. Each value sets the radial
        line width and gap width for one block.
    num_rings : int
        Number of filled rings (including central disc) in each block.
    spacing : float
        Gap between adjacent blocks in um.
    layer : Layer
        Layer for the ring geometry.
    label_layer : Layer
        Layer for text labels.

    Returns
    -------
    Component
        gdsfactory component centered at origin.
    """
    c = gf.Component()

    x = 0.0
    for w in feature_sizes:
        outer_radius = (2 * num_rings - 1) * w
        block = c.add_ref(
            concentric_rings(
                feature_size=w,
                num_rings=num_rings,
                layer=layer,
            )
        )
        block.movex(x + outer_radius)

        label = c.add_ref(
            gf.components.text(
                text=f"{w:g}",
                size=min(w * 3, outer_radius * 0.4),
                layer=label_layer,
                justify="center",
            )
        )
        label.move((x + outer_radius, -outer_radius - min(w * 3, outer_radius * 0.4) * 1.5))

        x += 2 * outer_radius + spacing

    return c


@gf.cell
def feature_size_test(
    feature_sizes: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    num_periods: int = 10,
    line_length: float = 20.0,
    num_rings: int = 6,
    row_spacing: float = 20.0,
    block_spacing: float = 10.0,
    layer=Layers.wg,
    label_layer=Layers.label,
) -> gf.Component:
    """
    Combined feature size test structure with lines-and-gaps and concentric rings.

    Places a row of lines-and-gaps blocks above a row of concentric-rings blocks,
    both sweeping the same set of feature sizes.

    Parameters
    ----------
    feature_sizes : tuple of float
        Feature sizes to sweep, in um.
    num_periods : int
        Number of line/gap pairs in each lines-and-gaps block.
    line_length : float
        Length of lines in the lines-and-gaps blocks in um.
    num_rings : int
        Number of filled rings in each concentric-rings block.
    row_spacing : float
        Vertical gap between the two rows in um.
    block_spacing : float
        Horizontal gap between adjacent blocks in um.
    layer : Layer
        Layer for pattern geometry.
    label_layer : Layer
        Layer for text labels.

    Returns
    -------
    Component
        gdsfactory component centered at origin.
    """
    c = gf.Component()

    lag = c.add_ref(
        lines_and_gaps_sweep(
            feature_sizes=feature_sizes,
            num_periods=num_periods,
            length=line_length,
            spacing=block_spacing,
            layer=layer,
            label_layer=label_layer,
        )
    )

    cr = c.add_ref(
        concentric_rings_sweep(
            feature_sizes=feature_sizes,
            num_rings=num_rings,
            spacing=block_spacing,
            layer=layer,
            label_layer=label_layer,
        )
    )

    # Stack rows: lines-and-gaps on top, concentric rings below
    lag_bb = lag.dbbox()
    cr_bb = cr.dbbox()

    lag.movey(-lag_bb.bottom + cr_bb.top + row_spacing)

    # Center both rows on x=0
    lag.movex(-(lag_bb.left + lag_bb.right) / 2)
    cr.movex(-(cr_bb.left + cr_bb.right) / 2)

    return c
