"""
Meandered nanowire transducer between two impedance tapers.

The through-line counterpart to :func:`layout.superconducting.resonators.resonator`:
the same shielded wire and its two optical waveguides, but driven from both ends through a
:func:`layout.superconducting.microwave.klopfenstein_taper` rather than coupled
off a feedline stub.
"""
import inspect

import numpy as np

import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.logos import get_harq, get_cal
from layout.core.text import text

from layout.superconducting.microwave import klopfenstein_taper, klopfenstein_widths, taper_path
from layout.superconducting.phononics import phononic_shield


@gf.cell
def transducer(
    wire_width=.2,
    ground_width=1,
    ground_gap=11,
    wg_width=1,
    taper_spec=klopfenstein_taper,
    phononic_shield_spec=phononic_shield,
    phononic_shield_bend_spec=phononic_shield,
    n_segments=10,
    meander_length=6200,
    radius=100,
    end_radius=300,
    pad_gap=100,
    label="",
):
    """Meandered nanowire transducer between two impedance tapers, centred on the origin.

    The wire is the one :func:`resonator` carries — signal and grounds on ``metal1``,
    two optical waveguides on ``wg``, phononic shield on ``wg_doubleetch`` — but
    run as a through line rather than off a coupled stub.  Both ends feed a
    :func:`klopfenstein_taper` taking the high-impedance wire up to 50 ohm and ending
    in a bond pad, so the taper is the pad and terminates the shield the way the
    stub does at the other end of a resonator.

    The tapers are the top and bottom arms of the same serpentine, each forced to
    exactly ``meander_length``, so the whole part is one meander wide: only the
    two turns onto them are opened out to ``end_radius``, far enough for the pads
    to clear the meander.  ``n_segments`` sets the wire length rather than the
    footprint, and the length drawn lands in ``info["length"]``.

    The taper is built at the wire's own cross-section (``wire_width``,
    ``ground_width``, ``ground_gap``), so it butts straight onto the meander, and
    ``pad_gap`` pulls the bond pads apart from their grounds at the far end.  Its
    two waveguides thread down the middle of the coplanar gaps, extruded along
    the gap centerline rather than offset off the axis so they keep their width
    instead of shearing as the gap opens, and come out as ``o1``-``o4`` beside the
    pads.  The shield follows the outside of the ground the whole way.

    ``taper_spec`` is measured with :func:`klopfenstein_widths` to place the waveguides
    and the shield, so a spec that reshapes the taper has to be a
    :func:`klopfenstein_taper` partial for those to keep tracking it.
    """
    c = gf.Component()

    gap = (ground_gap - wire_width) / 2
    ground_offset = (ground_gap + ground_width) / 2
    wg_offset = wire_width / 2 + gap / 2         # centre of the coplanar gap
    slab_width = ground_gap + 2 * ground_width   # shield breaks out at the ground's edge

    # Force the taper, pad and all, to one meander: build it once to measure the
    # fixed overhead its transition and pad add beyond ``length``, then take that
    # back out.  The wide end and the pad stay the taper's own business — 50 and
    # 150 are its defaults, repeated only because width and ground come as pairs.
    taper_kwargs = dict(
        width=(wire_width, 50),
        ground=(ground_width, 150),
        gap=gap,
        pad_gap=pad_gap,
    )
    overhead = float(taper_spec(length=meander_length, layer=Layers.metal1, **taper_kwargs)
                     .ports["e2"].info["pathlength"]) - meander_length
    if overhead >= meander_length:
        raise ValueError(
            f"transducer: meander_length={meander_length:g} um is shorter than the "
            f"{overhead:.1f} um of transition and pad the taper carries, so the taper "
            "cannot be squeezed into one meander"
        )
    taper_length = meander_length - overhead
    taper = taper_spec(length=taper_length, layer=Layers.metal1, **taper_kwargs)
    x, w, g, gp = klopfenstein_widths(taper_length, **taper_kwargs)



    # One arm: taper metal, the two waveguides threaded down its gaps, and the
    # shield carried along outside its ground.

    arm = gf.Component(c.name + "_arm")
    t = arm.add_ref(taper)
    arm.add_port(name="e1", port=t.ports["e1"])
    arm.add_port(name="e2", port=t.ports["e2"])

    wg_cs = gf.CrossSection(
        sections=(gf.Section(width=wg_width, offset=0, layer=Layers.wg, port_names=("o1", "o2")),),
    )

    for i, s in enumerate([1, -1]):
        guide = arm.add_ref(gf.path.extrude(
            taper_path(x, w, gap=gp, edge="gap", side=s), cross_section=wg_cs))
        arm.add_port(name=f"o{i+1}", port=guide.ports["o2"])

        # phononic_shield keeps a 1 um strip on its path clear, so run the path
        # half a micron inside the ground edge to have the etch break out there.
        # Its sides are named against the direction of travel, so the +y edge of
        # a path running +x is the one to port.
        edge = taper_path(x, w, g, gp, "outer", s).points.copy()
        edge[:, 1] -= s * 0.5
        arm.add_ref(phononic_shield_spec(gf.Path(edge), slab_width=0.,
                                         side="left" if s > 0 else "right"))

    # The pads are the widest thing here and the arms are rows of the meander, so
    # the turns onto them have to clear a whole row.
    row = phononic_shield_spec(meander_length, slab_width=slab_width)
    clearance = 2 * end_radius - (arm.dbbox().top + row.dbbox().top)
    if clearance <= 0:
        raise ValueError(
            f"transducer: end_radius={end_radius:g} um drops the taper arm "
            f"{2 * end_radius:g} um onto a meander row, {-clearance:.1f} um short of "
            "clearing it; open out end_radius"
        )



    # Actual transducer

    s0 = gf.Section(width=wire_width, offset=0, layer=Layers.metal1, port_names=("o1", "o2"))

    s1 = gf.Section(width=ground_width, offset=ground_offset, layer=Layers.metal1)
    s2 = gf.Section(width=ground_width, offset=-ground_offset, layer=Layers.metal1)

    w1 = gf.Section(width=wg_width, offset=wg_offset, layer=Layers.wg)
    w2 = gf.Section(width=wg_width, offset=-wg_offset, layer=Layers.wg)

    cs = gf.CrossSection(
        sections=(s0, s1, s2, w1, w2),
    )


    # Started off centre so the finished part comes out centred: the arms are the
    # top and bottom rows, every row spans the same meander, and the serpentine
    # walks down between them.  The turns overshoot the ends of the rows, and the
    # two wide ones land on the same side whenever n_segments is even, so the rows
    # sit off centre by however much more one side overshoots than the other.
    height = 4 * end_radius + (n_segments - 1) * 2 * radius
    turns = [end_radius if i in (0, n_segments) else radius for i in range(n_segments + 1)]
    bulge = {r: float(np.max(gf.path.euler(radius=r, angle=180, use_eff=True).points[:, 0]))
             for r in set(turns)}
    left = max(bulge[r] for i, r in enumerate(turns) if not i % 2)
    right = max((bulge[r] for i, r in enumerate(turns) if i % 2), default=0.)

    wire = gf.Port(
        name="w",
        center=((left - right - meander_length)/2, height/2),
        width=wire_width,
        orientation=180,
        layer=Layers.metal1,
        port_type="electrical",
    )
    start = wire.copy()

    # Collect one continuous centerline and extrude it once at the end.  Drawing
    # each straight and turn separately seams them: the centre conductor meets
    # flush, but every offset section (the grounds, the waveguides) comes off the
    # turn displaced along the tangent by about offset * dtheta / 2 — a few nm at
    # offset 6 um, ~16 nm at offset 13 um — which opens a gap at the joint.
    drawn_length = 0.
    centerline = [np.asarray(wire.center, float)]

    for i in range(n_segments + 1):
        # Euler turn onto the next row down, opened out to end_radius for the two
        # that come off an arm.  use_eff keeps the endpoints on the row pitch.
        angle = 180 * (-1)**i
        path = gf.path.euler(radius=turns[i], angle=angle, use_eff=True)
        path.rotate(wire.orientation)
        path.move((0., 0.), tuple(float(v) for v in wire.center))

        c.add_ref(phononic_shield_bend_spec(path, slab_width=slab_width))
        centerline.extend(path.points[1:])
        drawn_length += float(path.length())
        wire = gf.Port(
            name="w",
            center=tuple(float(v) for v in path.points[-1]),
            width=wire_width,
            orientation=(wire.orientation + angle) % 360,
            layer=Layers.metal1,
            port_type="electrical",
        )

        if i == n_segments:
            break

        c.add_ref(row).rotate(wire.orientation).move(wire.center)
        wire = wire.extend(meander_length)
        centerline.append(np.asarray(wire.center, float))
        drawn_length += meander_length

    c.add_ref(gf.path.extrude(gf.Path(np.asarray(centerline)), cross_section=cs))
    c.info["length"] = drawn_length


    # Arms onto both ends, each one facing back out of the meander.  The narrow
    # end sits one Klopfenstein ripple wide of the wire, so the widths step by a
    # couple of nm at the joint rather than matching exactly.
    for i, end in enumerate([start.flipped(), wire]):
        a = c.add_ref(arm)
        a.connect("e1", end, allow_width_mismatch=True)
        c.add_port(name=f"e{i+1}", port=a.ports["e2"])
        c.add_port(name=f"o{2*i+1}", port=a.ports["o1"])
        c.add_port(name=f"o{2*i+2}", port=a.ports["o2"])




    # Labeling

    text_x = 0
    text_height = 50
    text_shift = text_height/2
    text_y = 100
    text_0 = height/2 + arm.dbbox().top + text_y

    tether_pitch = inspect.signature(phononic_shield_spec).parameters["pitch"].default

    str_tether = f"p={tether_pitch:g}um"
    str_wg = f"a={1000*wg_width:.0f}nm"
    str_wire = f"w={1000*wire_width:.0f}nm"
    str_length = f"l={drawn_length/1000:.2f}mm"

    if label:
        c.add_ref(text(label, size=text_height, justify="center", layer=Layers.metal1)).move((text_x, text_0 + 4*text_y-text_shift))
    c.add_ref(text(str_wg,    size=text_height, justify="center", layer=Layers.wg)).move((text_x, text_0 + 3*text_y-text_shift))
    c.add_ref(text(str_tether,  size=text_height, justify="center", layer=Layers.wg_doubleetch)).move((text_x, text_0 + 2*text_y-text_shift))
    c.add_ref(text(str_wire,      size=text_height, justify="center", layer=Layers.metal1)).move((text_x, text_0 + 1*text_y-text_shift))
    c.add_ref(text(str_length,   size=text_height, justify="center", layer=Layers.metal1)).move((text_x, text_0 + 0*text_y-text_shift))

    logo_width = 3*text_y
    c.add_ref(get_harq(logo_width)).move((text_x, text_0 + 5.5*text_y))
    c.add_ref(get_cal(.5*logo_width)).move((text_x, -text_0 - 0.5*text_y))


    return c
