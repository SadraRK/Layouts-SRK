"""
MMIs, Y-junctions, directional couplers, X-crossings, edge couplers, mode transformers, etc.

This module defines the **2x2 port contract** the rest of the package indexes couplers by.
A 2x2 device numbers its four ports and aliases each to the corner it sits in::

    o2 / ul ---- ---- ur / o3
    o1 / ll ---- ---- lr / o4

``o1`` lower-left, ``o2`` upper-left, ``o3`` upper-right, ``o4`` lower-right.  A 1x2
junction (:func:`y_junction`) is ``o1`` (stem, west) plus ``o2``/``o3`` (upper/lower
branches, east) aliased ``ur``/``lr``.  Everything usable as a ``coupler_spec`` --
:func:`directional_coupler`, :func:`coupler_element`, ``mzi`` -- honors it, so the pieces
are interchangeable; :func:`crossing` is an X on its own counter-clockwise numbering.

A coupler that draws its own guides -- :func:`crossing`, :func:`crossing_bent`,
:func:`y_junction`, :func:`directional_coupler` and the two that wrap it -- reports in
``port.info["pathlength"]`` the *whole* waveguide each port terminates, including the half
drawn at its partner across the coupler, so an arm measures the same from either end.
:func:`coupler_element` reports the same off the element's drawn guides, and the MZ composites
report their input coupler's guide alone.  Litho bias follows the package algebra
``width = width + bias_width``, ``gap = gap + bias_spacing - bias_width``;
:func:`directional_coupler` is the reference implementation.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
from kfactory import kdb

from layout.core.layers import Layers
from layout.core.ports import Port

# Port helpers (bend_*, ...) are methods on every gf.Port; see layout.core.ports.


@gf.cell
def crossing(
    layer=Layers.wg,
    width=2,
    base_width=0.8,
    length=14,
    taper_length=4,
    base_length=50,
):
    """Waveguide X-crossing: two guides widened where they cross at right angles.

    Ports run counter-clockwise from east -- ``o1``/``o3`` are the ends of one
    straight-through guide, ``o2``/``o4`` of the other -- and each reports the
    full ``base_length`` span of its own guide.

    Parameters
    ----------
    layer : LayerSpec
        Waveguide layer.
    width : float
        Guide width, in microns, through the crossing itself.
    base_width : float
        Guide (and port) width, in microns, outside the tapers.
    length : float
        Length, in microns, of the widened section.
    taper_length : float
        Length, in microns, of the taper between *base_width* and *width*.
    base_length : float
        Tip-to-tip span of each guide, in microns, so the ports sit at plus or minus
        half *base_length*.
    """
    x = np.array(
        [
            -base_length / 2,
            -length / 2 - taper_length,
            -length / 2,
            length / 2,
            length / 2 + taper_length,
            base_length / 2,
        ]
    )
    y = np.array(
        [base_width / 2, base_width / 2, width / 2, width / 2, base_width / 2, base_width / 2]
    )

    x = np.concatenate((x, -x))
    y = np.concatenate((y, -y))

    c = gf.Component()

    c.add_polygon(list(zip(x, y)), layer=layer)
    c.add_polygon(list(zip(y, x)), layer=layer)

    for i in range(4):
        port = c.add_port(
            name=f"o{i + 1}",
            center=(
                np.cos(i * np.pi / 2) * base_length / 2,
                np.sin(i * np.pi / 2) * base_length / 2,
            ),
            width=base_width,
            orientation=i * 90,
            layer=layer,
        )
        # Each port spans the whole crossing (o1-o3, o2-o4), so it reports that length.
        port.info["pathlength"] = float(base_length)

    return c


@gf.cell
def crossing_bent(
    crossing_spec=crossing,
):
    """*crossing_spec* turned 45 deg, each arm bent back onto the vertical.

    ``o1``/``o2`` leave north and ``o3``/``o4`` south; every port reports the
    crossing plus both of its guide's fan-out bends.
    """
    c = gf.Component()
    cross = c.add_ref_off_grid(crossing_spec()).drotate(45)

    # All four fan-out bends share one arc length; measure it off the first.
    p1 = cross.ports["o1"].bend_north(add_to_component=c)
    p2 = cross.ports["o2"].bend_north(add_to_component=c)
    p3 = cross.ports["o3"].bend_south(add_to_component=c)
    p4 = cross.ports["o4"].bend_south(add_to_component=c)

    base = cross.ports["o1"]
    dlength = p1.pathlength - base.pathlength

    # Each chained port carries the crossing waveguide plus two equal bends: its own and its
    # partner's across the crossing.
    for name, port in [("o1", p1), ("o2", p2), ("o3", p3), ("o4", p4)]:
        c.add_ports([port.copy(pathlength=base.pathlength + 2 * dlength, name=name)])

    return c


# Alias kept for the tapeout scripts.
crossing_tapered = crossing_bent


@gf.cell
def y_junction(
    layer=Layers.wg,
    width=0.8,
    gap=0,
    taper_length=20,
    radius=100,
    bend_angle=10,
):
    """1x2 Y-junction: a stem tapering onto two branches that fan out.

    A placeholder shape (linear taper, circular fan-out like
    :func:`directional_coupler`) carrying the 1x2 port contract ``mzi``
    reads: ``o1`` the stem (west), ``o2``/``o3`` the upper/lower branches
    (east), aliased ``ur``/``lr``.

    Parameters
    ----------
    layer : LayerSpec
        Waveguide layer.
    width : float
        Guide width, in microns.
    gap : float
        Gap between the two branches at the taper, in microns.
    taper_length : float
        Length, in microns, of the stem taper.
    radius : float
        Bend radius, in microns, of each branch's fan-out.
    bend_angle : float
        Angle, in degrees, each branch turns away from the axis.
    """
    c = gf.Component()
    bend = partial(gf.components.bend_circular_all_angle, radius=radius)

    stem = Port((-taper_length, 0), 0, width=width, layer=layer)
    stem.extend(taper_length, new_width=2 * width + gap, add_to_component=c)

    # Each branch leaves the taper's end on its own side of the axis.
    branches = {}
    for sign, name in [(+1, "o2"), (-1, "o3")]:
        branches[name] = Port((0, sign * (gap + width) / 2), 0, width=width, layer=layer).bend_by(
            sign * bend_angle, bend=bend, add_to_component=c
        )

    # Every port reports stem-to-branch; add_ports so the pathlength survives.
    total = taper_length + branches["o2"].pathlength
    c.add_ports(
        [stem.flipped().copy(pathlength=total, name="o1")]
        + [p.copy(pathlength=total, name=n) for n, p in branches.items()]
    )
    for alias, name in [("ur", "o2"), ("lr", "o3")]:
        c.add_ports([c.ports[name].copy(name=alias)])

    return c


@gf.cell
def directional_coupler(
    layer=Layers.wg,
    width=0.8,
    gap=1,
    length=58.5,
    radius=100,
    bend_angle=10,
    bias_width=0,
    bias_spacing=0,
):
    """2x2 directional coupler: two guides *gap* apart over *length*, then fanning out.

    Parameters
    ----------
    layer : LayerSpec
        Waveguide layer.
    width : float
        Guide width, in microns, before litho bias.
    gap : float
        Gap between the guides, in microns, before litho bias.
    length : float
        Length of the straight coupling region, in microns.
    radius : float
        Bend radius, in microns, of the fan-out at each end.
    bend_angle : float
        Angle, in degrees, each guide turns away from the axis at the fan-out.
    bias_width : float
        Litho bias, in microns: an under-etch fattening both guides about their own centerlines.
    bias_spacing : float
        Litho bias, in microns: moves the guides apart at fixed width.
    """
    c = gf.Component()

    width = width + bias_width
    gap = gap + bias_spacing - bias_width

    # Each waveguide is drawn from the center outward: a straight of length/2, then an arc.
    bend = partial(gf.components.bend_circular_all_angle, radius=radius)

    for sign, name_east, name_west in [(+1, "o3", "o2"), (-1, "o4", "o1")]:
        start = Port((0, sign * (gap + width) / 2), 0, width=width, layer=layer)
        east = start.extend(length / 2, add_to_component=c).bend_by(
            sign * bend_angle, bend=bend, add_to_component=c
        )
        west = (
            start.flipped()
            .extend(length / 2, add_to_component=c)
            .bend_by(-sign * bend_angle, bend=bend, add_to_component=c)
        )

        # add_ports, not add_port: the latter also stamps a cross_section key into .info.
        total = east.pathlength + west.pathlength
        c.add_ports(
            [
                east.copy(pathlength=total, name=name_east),
                west.copy(pathlength=total, name=name_west),
            ]
        )

    # Corner aliases for the o-numbered ports.
    for alias, name in [("ur", "o3"), ("ul", "o2"), ("lr", "o4"), ("ll", "o1")]:
        c.add_ports([c.ports[name].copy(name=alias)])

    return c


@gf.cell
def coupler_element(pdk_name, element_name, bias_width=0, bias_spacing=0):
    """A pp 2x2 coupler element in this library's port convention.

    A pp element numbers its east ports either way round: the stored ``mux_*`` write ``o3``
    at the *lower* right, where :func:`directional_coupler` puts ``o4``, so one handed
    straight to :func:`directional_coupler_straight` or ``mzi`` crosses its own arms and then
    fails on the corner names they index; the ``dc_*`` already agree and come through
    unmoved. This re-labels by geometry, so either is interchangeable with
    `directional_coupler` as a ``coupler_spec``; ``bias_width``/``bias_spacing`` mean what
    they mean everywhere else.
    """
    from layout import pdk

    element = pdk.load_element(
        pdk_name, element_name, bias_width=bias_width, bias_spacing=bias_spacing
    )
    c = gf.Component()
    ref = c.add_ref(element)

    optical = [p for p in ref.ports if p.port_type == "optical"]
    # The numbered ports are the canonical set; corner aliases would count each guide twice.
    numbered = [p for p in optical if p.name[:1] == "o" and p.name[1:].isdigit()]
    if len(numbered) == 4:
        optical = numbered
    if len(optical) != 4:
        raise ValueError(
            f"Element {element_name!r} has {len(optical)} optical ports; a 2x2 coupler needs 4."
        )
    middle = np.mean([p.center for p in optical], axis=0)
    corners = {}
    for port in optical:
        corner = ("u" if port.center[1] > middle[1] else "l") + (
            "r" if port.center[0] > middle[0] else "l"
        )
        if corner in corners:
            raise ValueError(
                f"Element {element_name!r} puts two ports in the {corner} corner; its ports are not a 2x2 "
                "grid."
            )
        corners[corner] = port

    # A guide's drawn length: half its ribbon's perimeter, less the caps at its two ends.
    length = {}
    for row in "lu":
        west, east = corners[row + "l"], corners[row + "r"]
        guide = kdb.Region(element.kdb_cell.begin_shapes_rec(west.layer)).interacting(
            kdb.Region(kdb.Box(2).moved(west.trans.disp))
        )
        length[row] = (guide.perimeter() * c.kcl.dbu - west.width - east.width) / 2

    # The same o-numbering directional_coupler assigns, so either can stand in for the other.
    for alias, corner in [("o1", "ll"), ("o2", "ul"), ("o3", "ur"), ("o4", "lr")]:
        c.add_ports([corners[corner].copy(name=alias, pathlength=length[corner[0]])])
    for corner, port in corners.items():
        c.add_ports([port.copy(name=corner, pathlength=length[corner[0]])])
    return c


@gf.cell
def directional_coupler_straight(
    coupler_spec=directional_coupler,
    dy=None,
    angle_out=0,
    sides=(-1, 1),
    **kwargs,
) -> gf.Component:
    """*coupler_spec* with its fan-out bent back onto the horizontal.

    Each port still reports its whole waveguide: the coupler arm plus the bends drawn at
    both of its ends.

    Parameters
    ----------
    coupler_spec : ComponentSpec
        A 2x2, or a 1x2 such as :func:`y_junction`, whose stem is already horizontal.
    dy : float, optional
        Port separation, in microns, each straightened pair is fanned out to by a straight
        along the fan-out before the bend back. ``None`` bends back where the fan-out ends.
    angle_out : float
        Further outward turn, in degrees, before straightening. A negative value bends back
        into the fan-out; the 2x2 contract holds only while ``-angle_out`` stays under the
        coupler's ``bend_angle``, past which the arms cross.
    sides : tuple of int
        Faces straightened: ``-1`` west, ``1`` east. The others keep the coupler's ports.
    **kwargs
        Forwarded to *coupler_spec*.
    """
    c = gf.Component()
    cross = c.add_ref(coupler_spec(**kwargs))

    two_by_two = "o4" in cross.ports
    # Corner -> (face, sign of its outward turn).
    corners = {"ur": (1, 1), "lr": (1, -1)}
    if two_by_two:
        corners.update(ul=(-1, -1), ll=(-1, 1))
    start = {name: cross.ports[name].pathlength for name in corners}

    bent = {}
    for name, (face, turn) in corners.items():
        p = cross.ports[name]
        if face in sides:
            p = p.bend_by(turn * angle_out, add_to_component=c)
            straighten = p.bend_east if face > 0 else p.bend_west
            if dy is not None:
                rise = (dy / 2 if name[0] == "u" else -dy / 2) - straighten().center[1]
                run = rise / np.sin(np.deg2rad(p.orientation))
                if run < 0:
                    raise ValueError(
                        f"directional_coupler_straight: dy={dy} is inside the "
                        f"fan-out's own port separation"
                    )
                p = p.extend(run, add_to_component=c)
                straighten = p.bend_east if face > 0 else p.bend_west
            p = straighten(add_to_component=c)
        bent[name] = p

    # A port's waveguide includes the bends drawn at its partner across the coupler; a 1x2's
    # branches share the stem, which reports the upper branch.
    added = {name: bent[name].pathlength - start[name] for name in corners}
    if two_by_two:
        partner = {"lr": "ll", "ll": "lr", "ur": "ul", "ul": "ur"}
        for name, port in bent.items():
            c.add_ports([port.copy(pathlength=port.pathlength + added[partner[name]], name=name)])
        numbers = [("o1", "ll"), ("o2", "ul"), ("o3", "ur"), ("o4", "lr")]
    else:
        c.add_ports([port.copy(name=name) for name, port in bent.items()])
        stem = cross.ports["o1"]
        c.add_ports([stem.copy(pathlength=stem.pathlength + added["ur"], name="o1")])
        numbers = [("o2", "ur"), ("o3", "lr")]
    for number, corner in numbers:
        c.add_ports([c.ports[corner].copy(name=number)])

    return c


@gf.cell
def directional_coupler_rotated(
    coupler_spec=directional_coupler,
    **kwargs,
) -> gf.Component:
    """*coupler_spec* rotated 180 deg, with ports renamed to the corners they land on.

    Diagonal corners swap (``ll`` <-> ``ur``, ``ul`` <-> ``lr``) and the
    o-numbers follow (``o1`` ll, ``o2`` ul, ``o3`` ur, ``o4`` lr); both are
    always emitted, read by o-number when the coupler has no corner aliases.
    """
    c = gf.Component()
    ref = c.add_ref(coupler_spec(**kwargs)).rotate(180)
    for new, o, old, old_o in [
        ("ll", "o1", "ur", "o3"),
        ("ul", "o2", "lr", "o4"),
        ("ur", "o3", "ll", "o1"),
        ("lr", "o4", "ul", "o2"),
    ]:
        port = ref.ports[old if old in ref.ports else old_o]
        c.add_ports([port.copy(name=new), port.copy(name=o)])
    return c
