"""
Coplanar waveguide drive electrodes: cross-sections, segmented traces and bond pads.

:func:`get_rf_crosssection` builds the signal-plus-two-grounds cross-section every
component here extrudes; :func:`coplanar_waveguide` runs it over a length and loads it
with :func:`coplanar_segmented_electrode` fingers; :func:`coplanar_pads` lands it on GSG
bond pads, and :func:`coplanar` assembles the two.

**Port naming.** ``rf1``/``rf2`` are the electrical ports and terminate the coplanar
trace, which runs the full ``length``, so they report it as their pathlength.
``wg1``..``wg4`` and their ``ll``/``ul``/``lr``/``ur`` duplicates only mark where optical
waveguides pass down the middle of each signal-ground gap -- nothing is drawn at them, so
they are typed ``placement`` and stay at pathlength 0. :func:`get_electrode_length` reads
that span back off a built electrode.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory.cross_section import CrossSectionSpec

from layout.core.layers import Layers
from layout.core.routing import connect


@gf.cell
def coplanar_segmented_electrode(
    width=50,
    gap=17.7,
    segment_pitch=50,
    segment_space=5,
    segment_gap=3.7,
    segment_width=0.5,
    layer=Layers.metal1,
):
    """One period of a capacitively loaded trace.

    A finger grows from the trace edge and another from the ground plane, each ending in
    a crossbar, reaching into both signal-ground gaps; the two crossbars face each other
    at the middle of the gap, where the optical waveguide runs.

    Parameters
    ----------
    width, gap : float
        Signal trace width and its gap to each ground plane, in microns.
    segment_pitch : float
        Period of the loading, in microns.
    segment_space : float
        Space between the crossbars of adjacent periods, in microns, so the drawn bar is
        ``segment_pitch - segment_space`` long.
    segment_gap : float
        Gap between the two facing crossbars, in microns.
    segment_width : float
        Width of each finger and crossbar, in microns.
    """
    c = gf.Component()

    x1 = segment_width / 2
    x2 = (segment_pitch - segment_space) / 2

    y1 = segment_gap / 2
    y2 = y1 + segment_width
    y3 = gap / 2

    gap_center = (width + gap) / 2

    for m1 in [-1, 1]:
        for m2 in [-1, 1]:
            y = gap_center * m1
            c.add_polygon(
                [
                    (x2, y + m2 * y1),
                    (x2, y + m2 * y2),
                    (x1, y + m2 * y2),
                    (x1, y + m2 * y3),
                    (-x1, y + m2 * y3),
                    (-x1, y + m2 * y2),
                    (-x2, y + m2 * y2),
                    (-x2, y + m2 * y1),
                ],
                layer=layer,
            )

    return c


def get_rf_crosssection(
    width=50,
    gap=17.7,
    ground=125,
    layer=Layers.metal1,
) -> gf.CrossSection:
    """Coplanar RF cross section: a signal trace with a ground plane either side.

    Parameters
    ----------
    width, gap, ground : float
        Signal trace width, its gap to each ground plane, and each ground plane's
        width, in microns.

    Returns
    -------
    gf.CrossSection
        Signal section named ``o1``/``o2``.
    """
    offset = width / 2 + gap + ground / 2

    s0 = gf.Section(width=width, offset=0, layer=layer, port_names=("o1", "o2"))
    s1 = gf.Section(width=ground, offset=offset, layer=layer)
    s2 = gf.Section(width=ground, offset=-offset, layer=layer)

    cs = gf.CrossSection(
        sections=(s0, s1, s2),
    )
    return cs


rf_default = get_rf_crosssection()


def _coplanar_dims(cross_section):
    """Signal width, signal-to-ground gap and ground width of a coplanar cross-section.

    All three in microns; the gap is snapped to the grid.

    Raises
    ------
    ValueError
        If the cross-section has no ground section beside its signal.
    """
    xs = gf.get_cross_section(cross_section)
    if len(xs.sections) < 2:
        raise ValueError(
            f"cross-section {xs.name!r} has no ground beside its signal, so it is not coplanar "
            "(see get_rf_crosssection)"
        )
    width, ground = xs.sections[0].width, xs.sections[1].width
    gap = gf.snap.snap_to_grid(xs.sections[1].offset - width / 2 - ground / 2)
    return width, gap, ground


@gf.cell
def coplanar_waveguide(
    length,
    cross_section: CrossSectionSpec = rf_default,
    segment_spec=coplanar_segmented_electrode,
    inset=20,
    waveguide_width=2,
):
    """Coplanar trace centered on the origin, loaded with segmented-electrode fingers.

    The :func:`coplanar_segmented_electrode` fingers repeat at their own
    ``segment_pitch``. See the module docstring for the port contract.

    Parameters
    ----------
    length : float
        Trace length, in microns.
    cross_section : CrossSectionSpec
        Signal-plus-two-grounds cross-section, as :func:`get_rf_crosssection` builds.
    inset : float
        Distance, in microns, from each end of the trace to the ``wg*`` and corner ports.
    waveguide_width : float
        Width, in microns, of the ``wg*`` and corner ports.

    Returns
    -------
    gf.Component
        ``rf1``/``rf2`` terminating the trace; ``wg1``..``wg4`` and the corner ports mark
        where the two optical waveguides enter and leave.
    """
    cross_section = gf.get_cross_section(cross_section)

    c = gf.Component()
    # Center the trace on the origin so the ports below (at +-length/2) lie on the geometry.
    p = gf.path.straight(length=length)
    c.add_ref(gf.path.extrude(p, cross_section=cross_section)).move((-length / 2, 0))

    width, gap, _ = _coplanar_dims(cross_section)
    layer = cross_section.sections[0].layer
    offset = width / 2 + gap / 2

    if segment_spec is not None:
        segments = segment_spec(width=width, gap=gap, layer=layer)
        pitch = segments.settings["segment_pitch"]

        for x in np.arange(pitch / 2, length - pitch / 2 + 0.01, pitch):
            c.add_ref(segments).move((x - length / 2, 0))

    for x in [0, 1]:
        port = c.add_port(
            name=f"rf{x + 1}",
            center=(-(2 * x - 1) * length / 2, 0),
            cross_section=cross_section,
            width=width,
            orientation=x * 180,
            port_type="electrical",
        )
        # rf1/rf2 terminate the coplanar trace; the wg*/corner ports below stay at pathlength 0.
        port.info["pathlength"] = float(length)

    for x in [-1, 1]:
        for y in [-1, 1]:
            c.add_port(
                name=f"wg{(x + 1) // 2 * 2 + (y + 1) // 2 + 1}",
                center=(x * (length - inset * 2) / 2, y * offset),
                width=waveguide_width,
                orientation=(1 - (x + 1) // 2) * 180,
                layer=Layers.wg,
                port_type="placement",
            )

    for x, y, label in [
        (-1, -1, "ll"),
        (-1, 1, "ul"),
        (1, -1, "lr"),
        (1, 1, "ur"),
    ]:
        c.add_port(
            name=label,
            center=(x * (length - inset * 2) / 2, y * offset),
            width=waveguide_width,
            orientation=(1 - (x + 1) // 2) * 180,
            layer=Layers.wg,
            port_type="placement",
        )

    return c


@gf.cell
def coplanar_pads(
    gap=20,
    width=150,
    length=280,
    cross_section: CrossSectionSpec = rf_default,
    style: str = "round",
):
    r"""GSG bond pads west of the origin, fanning in to meet a coplanar trace at ``rf1``.

    Parameters
    ----------
    gap : float
        Clearance between the signal pad and each ground pad, in microns, for the square
        styles; the round style sets its ground circles on the trace's own signal gap.
    width : float
        Side of each square pad, in microns; the round style ignores it.
    length : float
        Distance, in microns, from ``rf1`` back to the square pads' centers; the round
        style sets its signal pad ``length / 2 + gap + 60`` back.
    cross_section : CrossSectionSpec
        Coplanar cross-section of the trace the pads meet.
    style : str
        Any string containing exactly one of ``"round"`` and ``"square"``; a ``"square"``
        style also containing ``"back"`` bridges the two ground pads behind the signal pad.

    Returns
    -------
    gf.Component
        Electrical port ``rf1`` at the origin, facing east.
    """
    if ("round" in style) == ("square" in style):
        raise ValueError(
            f"coplanar_pads: unrecognized style {style!r}; it must contain exactly one of "
            "'round' and 'square'."
        )

    cross_section = gf.get_cross_section(cross_section)

    c = gf.Component()

    layer = cross_section.sections[0].layer
    signal_width, signal_gap, ground_width = _coplanar_dims(cross_section)

    # Pads
    if "round" in style:
        back = -(length / 2 + gap)
        back -= 60
        g_rad = 10 + 250 / 2.0

        signal = gf.components.rectangle(size=(150, 100), centered=True, layer=layer)
        s_round = gf.components.circle(radius=150 / 2.0, angle_resolution=10, layer=layer)
        g_round = gf.components.circle(radius=g_rad, angle_resolution=10, layer=layer)
        c.add_ref(signal).move((back, 0))
        c.add_ref(s_round).move((back, 50))
        c.add_ref(s_round).move((back, -50))
        # Each ground circle touches the trace's ground edge, clear of the signal.
        g_y = signal_width / 2 + signal_gap + g_rad
        c.add_ref(g_round).move((0, g_y))
        c.add_ref(g_round).move((0, -g_y))

        signal_connect2 = gf.components.rectangle(size=(100, 100), centered=True, layer=layer)
        c.add_ref_off_grid(signal_connect2).drotate(45).move((back * 0.75 + 15, 0))

        # Connections
        signal_connect = gf.components.rectangle(
            size=(-back, signal_width), centered=True, layer=layer
        )
        c.add_ref(signal_connect).move((back / 2, 0))
    if "square" in style:
        signal = gf.components.rectangle(size=(width, width), centered=True, layer=layer)
        g_square = gf.components.rectangle(size=(width, width), centered=True, layer=layer)
        c.add_ref(signal).move((-length, 0))
        c.add_ref(g_square).move((-length, width + gap))
        c.add_ref(g_square).move((-length, -width - gap))

        x = -length + width / 2

        # Polygon for signal connection
        c.add_polygon(
            [
                (x, width / 2),
                (-10, signal_width / 2),
                (0, signal_width / 2),
                (0, -signal_width / 2),
                (-10, -signal_width / 2),
                (x, -width / 2),
            ],
            layer=layer,
        )

        # Polygons for ground connections
        for y in [-1, 1]:
            c.add_polygon(
                [
                    (x, y * (width / 2 + gap)),
                    (0, y * (signal_width / 2 + signal_gap)),
                    (ground_width / 2, y * (signal_width / 2 + signal_gap + ground_width / 2)),
                    (x, y * (3 * width / 2 + gap)),
                ],
                layer=layer,
            )

        if "back" in style:
            back = 50
            x = -length - width / 2
            y = width / 2 + gap + back / 2
            p1 = gf.Port(
                name="back",
                center=(x, y),
                width=back,
                orientation=180,
                port_type="electrical",
                layer=layer,
            )

            p2 = p1.copy(center=(x, -y))

            connect(
                p1,
                p2,
                method="ata",
                bend=gf.components.bend_circular,
                radius=gap + back / 2,
                add_to_component=c,
            )

    c.add_port(
        name="rf1",
        center=(0, 0),
        width=signal_width,
        orientation=0,
        port_type="electrical",
        layer=layer,
    )

    return c


@gf.cell
def coplanar(
    length=3e4,
    cross_section=rf_default,
    pad_spec=coplanar_pads,
    sides=(-1, 1),
    waveguide_width=2,
    segment_spec=coplanar_segmented_electrode,
):
    """Coplanar electrode: a :func:`coplanar_waveguide` with :func:`coplanar_pads` landed on it.

    Parameters
    ----------
    length, cross_section, waveguide_width, segment_spec
        As in :func:`coplanar_waveguide`; ``segment_spec=None`` draws a bare trace.
    pad_spec : callable
        Pad factory, called with ``cross_section``.
    sides : tuple of int
        Ends to land pads on: a negative entry the west end, a positive one the east;
        empty leaves both bare.

    Returns
    -------
    gf.Component
        The waveguide's ports, re-exported.
    """
    waveguide = coplanar_waveguide(
        length=length,
        cross_section=cross_section,
        segment_spec=segment_spec,
        waveguide_width=waveguide_width,
    )
    pads = gf.get_component(partial(pad_spec, cross_section=cross_section))

    c = gf.Component()
    c.add_ref(waveguide)

    if sides is not None and len(sides) > 0:
        if np.min(sides) < 0:
            c.add_ref(pads).move((-length / 2, 0))
        if np.max(sides) > 0:
            c.add_ref(pads).mirror_x(x=0).move((length / 2, 0))

    c.add_ports(waveguide.ports, prefix="")

    return c


def get_electrode_length(electrode) -> float:
    """Span of a built :func:`coplanar` electrode, read off the pathlength its ``rf1`` port carries."""
    length = electrode.ports["rf1"].pathlength

    if not length:
        raise ValueError(
            f"get_electrode_length: {electrode.name} carries no pathlength on its rf1 port; "
            "a coplanar_spec must stamp the electrode span there, as `coplanar` does."
        )

    return float(length)
