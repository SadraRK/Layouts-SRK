"""
Meandered superconducting nanowire resonators.

:func:`stub` is the feedline tap a resonator hangs off; :func:`resonator` meanders the
nanowire from there to a set length, :func:`resonator_coupled` lands the feedline on
coplanar bond pads and :func:`resonator_pair` sets two of those back to back.
"""

import inspect
import warnings
from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory.cross_section import CrossSectionSpec

from layout.acoustics.phononics import phononic_cap, phononic_shield
from layout.core.layers import Layers
from layout.core.logos import get_cal, get_harq
from layout.core.routing import connect
from layout.core.text import text
from layout.electrooptics.rf import coplanar_pads
from layout.superconducting.microwave import feed_crosssection, get_wire_crosssection


@gf.cell
def stub(
    cross_section: CrossSectionSpec = feed_crosssection,
    ground_width=1,
    ground_gap=11,
    ground_pad=150,
    stub_width=2.5,
    stub_length=520,
    coupler_gap=2,
    coupler_length=100,
):
    """Feedline stub coupling into the resonator, with the ground return wires.

    Parameters
    ----------
    cross_section : CrossSectionSpec
        Cross section of the feedline.
    ground_width : float
        Width of the two ground wires, in microns.
    ground_gap : float
        Inner-edge-to-inner-edge opening between the two ground wires, in microns,
        so a center conductor of width ``w`` sees a coplanar gap of
        ``(ground_gap - w) / 2`` on each side.
    ground_pad : float
        Side of the square feedline ground pads, in microns.
    stub_width : float
        Width of the stub and the coupler, in microns.
    stub_length : float
        The whole run from the feedline out to the resonator, in microns, so ``r1``
        -- and with it everything the resonator hangs off -- stays put across a sweep.
    coupler_gap : float
        Stub-to-coupler gap, in microns; unused when the tap is galvanic.
    coupler_length : float
        How far back down the stub the coupler reaches, in microns. A negative value
        makes the tap galvanic instead: a pair of arms runs from the base of the stub
        out to the two ground pads, their straight runs twice ``-coupler_length`` less
        the diagonals that jog them onto the pads.

    Returns
    -------
    gf.Component
        Ports ``e1``/``e2`` along the feedline, ``g1``/``g2`` on the ground wires,
        ``p1`` on the phononic slab and ``r1`` at the far end of the stub.
    """
    if coupler_length >= stub_length - stub_width / 2:
        raise ValueError(
            f"stub: coupler_length={coupler_length:g} um runs the coupler back onto the "
            f"feedline; at stub_length={stub_length:g} um it must stay under "
            f"{stub_length - stub_width / 2:g} um"
        )

    cross_section = gf.get_cross_section(cross_section)

    is_galvanic = coupler_length < 0

    c = gf.Component()

    # Phononic slab the feedline sits in
    phononic_width = 40
    phononic_offset = 10
    phononic_layer = Layers.wg_doubleetch

    # Feedline ports
    feedline_length = phononic_width + 2 * ground_pad
    e1 = c.add_port(
        name="e1",
        port_type="electrical",
        cross_section=cross_section,
        orientation=90,
        center=(0, feedline_length / 2),
    )
    c.add_port(
        name="e2",
        port_type="electrical",
        cross_section=cross_section,
        orientation=-90,
        center=(0, -feedline_length / 2),
    )

    # Feedline signal
    feedline_signal_width = cross_section.width
    e1.rotated(180).extend(feedline_length, add_to_component=c)

    # Feedline ground
    feedline_ground_width = cross_section.sections[1].width
    feedline_ground_offset = cross_section.sections[1].offset - feedline_ground_width / 2
    feedline_ground_gap = feedline_ground_offset - cross_section.sections[0].width / 2
    e1.rotated(180).copy(width=feedline_ground_width).translated(
        (-feedline_ground_offset - feedline_ground_width / 2, 0)
    ).extend(feedline_length, add_to_component=c)

    # Feedline ground pads
    for i in [-1, 1]:
        c.add_ref(
            gf.components.rectangle(
                size=(ground_pad, ground_pad), centered=True, layer=Layers.metal1
            )
        ).move(
            (feedline_ground_offset + ground_pad / 2, i * (feedline_length / 2 - ground_pad / 2))
        )

    # Stub
    if is_galvanic:
        stub_port = gf.Port(
            name="stub",
            center=(feedline_signal_width / 2, 0),
            width=stub_width,
            orientation=0,
            layer=Layers.metal1,
            port_type="electrical",
        )

        y = feedline_ground_gap / 2
        length = (-2 * coupler_length) - 2 * np.sqrt(2) * y
        if length <= 0:
            raise ValueError(
                f"stub: coupler_length={coupler_length:g} um leaves a {length:.3f} um arm; "
                "the galvanic tap needs a positive one to reach the ground pads"
            )
        if 3 * y + length + stub_width / 2 > feedline_length / 2:
            widest = (feedline_length / 2 - stub_width / 2 - 3 * y + 2 * np.sqrt(2) * y) / -2
            raise ValueError(
                f"stub: coupler_length={coupler_length:g} um runs the galvanic arms past the "
                f"ground pads; this feedline reaches {widest:.1f} um"
            )

        for s in [-1, 1]:
            try:
                path = gf.path.smooth(
                    [
                        stub_port.center,
                        (stub_port.center[0] + y, s * y),
                        (stub_port.center[0] + y, s * (y + length)),
                        (stub_port.center[0] + 3 * y, s * (3 * y + length)),
                    ]
                )
            except ValueError as e:
                raise ValueError(
                    f"stub: coupler_length={coupler_length:g} um leaves a {length:.3f} um arm, "
                    "too short to bend onto the ground pad"
                ) from e
            c.add_ref(gf.path.extrude(path, width=stub_width, layer=Layers.metal1))

        stub_port = stub_port.extend(stub_length, add_to_component=c)
        c.add_port(name="r1", port=stub_port)
    else:
        stub_port = gf.Port(
            name="stub",
            center=(feedline_signal_width / 2, (stub_width + coupler_gap) / 2),
            width=stub_width,
            orientation=0,
            layer=Layers.metal1,
            port_type="electrical",
        )
        lead_length = stub_length - coupler_length
        stub_port = stub_port.extend(lead_length, add_to_component=c)
        coupler_port0 = stub_port.copy(layer=Layers.metal1)
        coupler_port0 = coupler_port0.translated((0, -(stub_width + coupler_gap)))

        # Coupler
        stub_port = stub_port.extend(coupler_length, add_to_component=c)
        coupler_port = coupler_port0.extend(coupler_length, add_to_component=c)
        c.add_port(name="r1", port=coupler_port)

        # Circles at the ends of the stub and coupler
        c.add_ref(gf.components.circle(radius=stub_width / 2, layer=Layers.metal1)).move(
            stub_port.center
        )
        c.add_ref(gf.components.circle(radius=stub_width / 2, layer=Layers.metal1)).move(
            coupler_port0.center
        )

    # Ground wires around stub
    for i in [-1, 1]:
        num = 1 + (i + 1) // 2
        g = gf.Port(
            name=f"g{num}",
            center=(stub_port.center[0], i * (ground_gap + ground_width) / 2),
            width=ground_width,
            orientation=180,
            layer=Layers.metal1,
            port_type="electrical",
        )
        gc = gf.Port(
            name="gc",
            center=(feedline_ground_offset + ground_width / 2, i * (phononic_width + 20) / 2),
            width=ground_width,
            orientation=-90 * i,
            layer=Layers.metal1,
            port_type="electrical",
        )

        connect(
            g,
            gc,
            method="intersection",
            bend=gf.components.bend_circular,
            radius=10,
            add_to_component=c,
        )
        c.add_port(name=f"g{num}", port=g.flipped())

    # Phononic port
    phononic_port = gf.Port(
        name="p1",
        center=(feedline_ground_offset + phononic_offset, 0),
        width=phononic_width,
        orientation=0,
        layer=phononic_layer,
        port_type="phononic",
    )
    c.add_port(name="p1", port=phononic_port)

    # Not recoverable from the ports (the stub and the coupler share one run).
    c.info["coupler_length"] = coupler_length

    return c


# Alp group standard
ALP_PAD_PITCH = 2000


@gf.cell
def resonator(
    wire_width=0.2,
    transition_length=50,
    stub_spec=stub,
    phononic_shield_spec=phononic_shield,
    phononic_shield_bend_spec=phononic_shield,
    phononic_shield_coupler_spec=phononic_shield,
    phononic_cap_spec=phononic_cap,
    length=56000,
    n_segments=None,
    meander_length=6200,
    first_length=-250,
    radius=100,
    label="",
    str_tether=None,
):
    """Meandered nanowire resonator hanging off a feedline stub.

    The wire leaves the stub's ``r1`` and serpentines along one continuous centerline,
    straights joined by 180 degree turns. Signal and grounds go on ``metal1``, two
    optical waveguides on ``wg`` and the phononic shield on ``wg_doubleetch``, with
    ground pads and wires laid over the turns and cut clear of it.

    Parameters
    ----------
    wire_width : float
        Nanowire width, in microns, after the transition down from the stub.
    transition_length : float
        Length of the taper from the stub down to ``wire_width``, in microns.
    stub_spec : callable
        Feedline stub factory (:func:`stub` by default).
    phononic_shield_spec, phononic_shield_bend_spec, phononic_shield_coupler_spec : callable
        One shield called three ways -- along a straight, around a turn and along the
        coupler -- so a partial fixing ``slab_width`` has to reach all three and
        ``phononic_cap_spec``.
    phononic_cap_spec : callable
        Closes the far end of the shield.
    length : float
        Total drawn length, in microns, landing in ``info["length"]``.
    n_segments : int, optional
        Number of meander straights, counting the offset first and the leftover last;
        ``None`` sizes it from ``length``.
    meander_length : float
        Length of each meander straight, in microns; the last is cut to whatever is
        left over.
    first_length : float
        Added to the first straight, in microns; negative shortens it.
    radius : float
        Meander turn radius, in microns.
    label : str
        Text written beside the part; empty skips it.
    str_tether : str, optional
        Text describing the phononic tether type.

    Returns
    -------
    gf.Component
        Ports ``e1``/``e2`` are the stub's feedline ends; the drawn geometry is written
        out beside the part, each on the layer it describes.
    """
    c = gf.Component()

    bend_length = np.pi * radius
    segment_pitch = meander_length + bend_length
    if n_segments is None:
        n_segments = max(1, int(np.ceil((length - first_length) / segment_pitch)))
    if n_segments < 3:
        raise ValueError(
            f"resonator: n_segments={n_segments} collapses the ground-pad outline, which "
            f"needs three segments; at meander_length={meander_length:g} um and "
            f"radius={radius:g} um that takes a length above "
            f"{first_length + 2 * segment_pitch:.1f} um, got length={length:g} um"
        )
    last_length = length - first_length - (n_segments - 1) * segment_pitch
    if last_length <= 0:
        raise ValueError(
            f"resonator: length={length:g} um leaves nothing for the last of "
            f"{n_segments} segments at meander_length={meander_length:g} um; the "
            f"full-length straights and their turns already need "
            f"{first_length + (n_segments - 1) * segment_pitch:.1f} um"
        )
    if last_length > meander_length:
        warnings.warn(
            f"resonator: the last straight runs {last_length - meander_length:.1f} um past "
            f"meander_length={meander_length:g} um, which the ground-pad outline is sized to; "
            "shorten length by that much, or lengthen meander_length",
            stacklevel=2,
        )

    stub_component = stub_spec()
    s = c.add_ref(stub_component)
    c.add_port(name="e1", port=s.ports["e1"])
    c.add_port(name="e2", port=s.ports["e2"])

    # Transition from stub to wire
    coupler = s.ports["r1"]
    wire = coupler.copy(width=wire_width).translated((transition_length, -coupler.center[1]))
    connect(coupler, wire.flipped(), method="circular", taper_length=None, add_to_component=c)

    phononics = s.ports["p1"]
    phononic_length = wire.center[0] - phononics.center[0]
    c.add_ref(phononic_shield_coupler_spec(phononic_length)).move(phononics.center)

    g1 = s.ports["g1"]
    g1 = g1.extend((wire.center[0] - g1.center[0]), add_to_component=c)

    g2 = s.ports["g2"]
    g2 = g2.extend((wire.center[0] - g2.center[0]), add_to_component=c)

    # Actual resonator

    # The stub's ground wires set the opening the wire runs down.
    g1 = s.ports["g1"]
    wg_width = 1
    cs = get_wire_crosssection(wire_width, g1.width, 2 * abs(g1.center[1]) - g1.width, wg_width)

    # Collect one continuous centerline and extrude it once at the end.
    drawn_length = 0.0
    centerline = [np.asarray(wire.center, float)]

    subtract_from = gf.Component()
    subtract_from2 = gf.Component()

    for i in range(2):
        path = []
        x = wire.center[0] + first_length + i * meander_length
        side = 1 if i % 2 == 0 else -1

        M = (n_segments - 1 + i) // 2
        path.append((x - side * 3 * radius, 4 * radius - 3 * radius - 2 * radius * i))
        path.append((x, 4 * radius - 3 * radius - 2 * radius * i))

        for j in range(M):
            y = (j + 1) * 4 * radius - radius - 2 * radius * i
            path.append((x + side * 2 * radius, y))
            path.append((x, y + 2 * radius))

        path.append((x - side * 3 * radius, M * 4 * radius + radius - 2 * radius * i))
        path.append((x - side * 3 * radius, 4 * radius - 3 * radius - 2 * radius * i))

        smoothed = gf.path.smooth(
            path,
            radius=radius * 0.5,
            bend=gf.path.arc,
            angular_step=10,
        )

        subtract_from.add_polygon(smoothed.points, layer=Layers.metal1)
        subtract_from2.add_ref(
            gf.path.extrude(
                gf.Path(
                    [
                        [x, 1.5 * radius - 2 * radius * i],
                        [x, (4 * M + 0.5) * radius - 2 * radius * i],
                    ]
                ),
                width=wire_width,
                layer=Layers.metal1,
            )
        )

    for i in range(n_segments):
        straight_length = meander_length if i < n_segments - 1 else last_length
        straight_length += first_length if i == 0 else 0
        c.add_ref(phononic_shield_spec(straight_length)).rotate(wire.orientation).move(wire.center)
        wire = wire.extend(straight_length)
        centerline.append(np.asarray(wire.center, float))
        drawn_length += straight_length

        if i != n_segments - 1:
            wire2 = wire.flipped().translated(0, 2 * radius)
            path = connect(
                wire,
                wire2.flipped(),
                method="circular",
                bend=partial(gf.components.bend_circular_all_angle, angular_step=10),
                add_to_component=False,
            )
            c.add_ref(phononic_shield_bend_spec(path))
            centerline.extend(path.points[1:])
            drawn_length += float(path.length())
            wire = wire2

    # Subtract the path from the pads and wires used to ground the bends
    pads = gf.boolean(
        A=subtract_from,
        B=gf.path.extrude(gf.Path(np.asarray(centerline)), width=30, layer=Layers.metal1),
        operation="not",
        layer=Layers.metal1,
    )
    c.add_ref(pads)
    wires = gf.boolean(
        A=subtract_from2,
        B=gf.path.extrude(gf.Path(np.asarray(centerline)), width=12, layer=Layers.metal1),
        operation="not",
        layer=Layers.metal1,
    )
    c.add_ref(wires)

    # Make the actual wire, waveguide, and ground
    c.add_ref(gf.path.extrude(gf.Path(np.asarray(centerline)), cross_section=cs))

    # Cap the end of the resonator if desired.
    c.add_ref(phononic_cap_spec()).rotate(wire.orientation).move(wire.center)
    c.info["length"] = drawn_length

    # Labeling
    text_x = -450
    text_height = 50
    text_shift = text_height / 2
    text_y = 100

    if str_tether is None:
        tether_pitch = inspect.signature(phononic_shield_spec).parameters["pitch"].default
        str_tether = f"p={tether_pitch:g}um"

    str_wg = f"a={1000 * wg_width:.0f}nm"
    str_wire = f"w={1000 * wire_width:.0f}nm"
    str_length = f"l={int(np.round(drawn_length / 1000)):.0f}mm"
    str_coupler = f"c={stub_component.info['coupler_length']:.0f}um"

    if label:
        c.add_ref(text(label, size=text_height, justify="center", layer=Layers.metal1)).move(
            (text_x, 2 * text_y - text_shift)
        )
    c.add_ref(text(str_wg, size=text_height, justify="center", layer=Layers.wg)).move(
        (text_x, 1 * text_y - text_shift)
    )
    c.add_ref(
        text(str_tether, size=text_height, justify="center", layer=Layers.wg_doubleetch)
    ).move((text_x, 0 * text_y - text_shift))
    c.add_ref(text(str_wire, size=text_height, justify="center", layer=Layers.metal1)).move(
        (text_x, -1 * text_y - text_shift)
    )
    c.add_ref(text(str_length, size=text_height, justify="center", layer=Layers.metal1)).move(
        (text_x, -2 * text_y - text_shift)
    )
    c.add_ref(text(str_coupler, size=text_height, justify="center", layer=Layers.metal1)).move(
        (text_x, -3 * text_y - text_shift)
    )

    logo_width = 3 * text_y
    c.add_ref(get_harq(logo_width)).move((text_x, 3.5 * text_y))
    c.add_ref(get_cal(0.5 * logo_width)).move((text_x, -4.5 * text_y))

    logo_x = 500
    logo_y = 50
    logo_width = 75
    c.add_ref(get_harq(logo_width)).move((logo_x, logo_y))
    c.add_ref(get_cal(0.5 * logo_width)).move((logo_x, -logo_y))

    return c


@gf.cell
def resonator_coupled(
    resonator_spec=resonator,
    pad_spec=partial(coplanar_pads, width=350, length=500, gap=130, style="square"),
):
    """Resonator with its feedline routed out to coplanar pads on ``ALP_PAD_PITCH``."""
    c = gf.Component()

    s = c.add_ref(resonator_spec()).move((500, 100))

    # Hook up to coplanar pads
    pads_ = partial(pad_spec, cross_section=feed_crosssection)
    for i, j in zip([-1, 1], [2, 1]):
        ref = c.add_ref(pads_()).move((0, i * ALP_PAD_PITCH / 2))

        connect(
            ref.ports["rf1"],
            s.ports[f"e{j}"],
            method="intersection",
            radius=400,
            cross_section=feed_crosssection,
            taper_length=None,
            add_to_component=c,
        )

    return c


@gf.cell
def resonator_pair(
    resonator_coupled_spec1=resonator_coupled,
    resonator_coupled_spec2=resonator_coupled,
):
    """Two padded resonators back to back, the second turned around."""
    c = gf.Component()

    c.add_ref(resonator_coupled_spec1()).move((-4000, 0))
    c.add_ref(resonator_coupled_spec2()).rotate(180).move((4000, 0))

    return c
