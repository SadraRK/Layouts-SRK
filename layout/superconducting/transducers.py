"""
Meandered nanowire transducer between two impedance tapers.

The through-line counterpart to :func:`layout.superconducting.resonators.resonator`:
the same shielded wire and its two optical waveguides, but driven from both ends through a
:func:`layout.superconducting.microwave.klopfenstein_taper` rather than coupled
off a feedline stub.
"""

import inspect
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.acoustics.phononics import phononic_shield
from layout.core.layers import Layers
from layout.core.logos import get_cal, get_harq
from layout.core.text import text
from layout.superconducting.microwave import (
    get_wire_crosssection,
    klopfenstein_taper,
    klopfenstein_widths,
    taper_path,
)


@gf.cell
def _transducer_arm(taper_spec, wg_width, phononic_shield_spec, **taper_kwargs):
    """One :func:`transducer` arm: taper metal, two waveguides down its gaps, the shield outside its ground."""
    c = gf.Component()
    t = c.add_ref(taper_spec(layer=Layers.metal1, **taper_kwargs))
    c.add_port(name="e1", port=t.ports["e1"])
    c.add_port(name="e2", port=t.ports["e2"])

    # ``layer`` draws the taper but is not a profile knob, so it never reaches the solver.
    spec_kwargs = {k: v for k, v in getattr(taper_spec, "keywords", {}).items() if k != "layer"}
    x, w, g, gp = klopfenstein_widths(**{**spec_kwargs, **taper_kwargs})

    wg_cs = gf.CrossSection(
        sections=(gf.Section(width=wg_width, offset=0, layer=Layers.wg, port_names=("o1", "o2")),),
    )

    for i, s in enumerate([1, -1]):
        guide = c.add_ref(
            gf.path.extrude(taper_path(x, w, gap=gp, edge="gap", side=s), cross_section=wg_cs)
        )
        c.add_port(name=f"o{i + 1}", port=guide.ports["o2"])

        # phononic_shield clears a 1 um strip, so run half a micron inside the ground edge.
        edge = taper_path(x, w, g, gp, "outer", s).points.copy()
        edge[:, 1] -= s * 0.5
        c.add_ref(
            phononic_shield_spec(gf.Path(edge), slab_width=0.0, side="left" if s > 0 else "right")
        )
    return c


@gf.cell
def transducer(
    wire_width=0.2,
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
    """Meandered nanowire transducer between two impedance tapers, centered on the origin.

    The wire is the one :func:`resonator` carries -- signal and grounds on ``metal1``,
    two optical waveguides on ``wg``, phononic shield on ``wg_doubleetch`` -- but
    run as a through line rather than off a coupled stub.  Both ends feed a
    :func:`klopfenstein_taper` matching the high-impedance wire down onto a bond pad, so
    the taper is the pad and terminates the shield the way the stub does at the other end
    of a resonator.

    The tapers are the top and bottom arms of the same serpentine, each forced to
    exactly ``meander_length``, so the whole part is one meander wide.  The taper is
    built at the wire's own cross section, so it butts straight onto the meander; its
    two waveguides follow the centerlines of the coplanar gaps, keeping their width as
    the gap opens. The shield follows the outside of the ground the whole way.

    Parameters
    ----------
    wire_width, ground_width : float
        Signal wire and ground trace widths, in microns, of the meander and of the narrow
        end of each taper.
    ground_gap : float
        Opening between the grounds' inner edges, in microns.
    wg_width : float
        Width of each optical waveguide, in microns.
    taper_spec : callable
        Measured with :func:`klopfenstein_widths` to place the waveguides and the
        shield, so a spec that reshapes the taper has to be a
        :func:`klopfenstein_taper` partial for those to keep tracking it.
    phononic_shield_spec, phononic_shield_bend_spec : callable
        Shield along the rows and the taper arms, and around the turns.
    n_segments : int
        Number of meander rows; each one adds ``2 * radius`` of height at the same width.
    meander_length : float
        Length of each meander row, in microns, and the drawn length of each taper arm.
    radius : float
        Meander turn radius, in microns.
    end_radius : float
        Radius of the two turns onto the tapers, in microns, opened out from
        ``radius`` far enough for the pads to clear the meander.
    pad_gap : float
        Pulls the bond pads apart from their grounds at the far end, in microns.
    label : str
        Text written above the part; empty skips it.

    Returns
    -------
    gf.Component
        Electrical ports ``e1``/``e2`` and optical ports ``o1``-``o4`` beside the pads;
        the meander's straights and turns land in ``info["length"]``, the taper arms
        excluded.
    """
    # The waveguides and shield follow the profile solved from taper_spec's own keywords, so a
    # spec whose reshaping cannot be read would place them against a taper nobody is drawing.
    if not (
        taper_spec is klopfenstein_taper
        or (isinstance(taper_spec, partial) and taper_spec.func is klopfenstein_taper)
    ):
        raise TypeError(
            "transducer: taper_spec must be klopfenstein_taper or a functools.partial of it, "
            f"not {taper_spec!r}; the waveguides are placed from its solved profile."
        )

    c = gf.Component()

    gap = (ground_gap - wire_width) / 2
    slab_width = ground_gap + 2 * ground_width  # shield breaks out at the ground's edge

    # Build the taper once to measure the overhead its transition and pad add beyond ``length``,
    # then take that back out. The wide ends repeat the taper's own defaults, as these are pairs.
    taper_kwargs = dict(
        width=(wire_width, 50),
        ground=(ground_width, 150),
        gap=gap,
        pad_gap=pad_gap,
    )
    overhead = (
        float(
            taper_spec(length=meander_length, layer=Layers.metal1, **taper_kwargs)
            .ports["e2"]
            .info["pathlength"]
        )
        - meander_length
    )
    if overhead >= meander_length:
        raise ValueError(
            f"transducer: meander_length={meander_length:g} um is shorter than the "
            f"{overhead:.1f} um of transition and pad the taper carries, so the taper "
            "cannot be squeezed into one meander"
        )
    arm = _transducer_arm(
        taper_spec, wg_width, phononic_shield_spec, length=meander_length - overhead, **taper_kwargs
    )

    # The arms are rows of the meander, so the turns onto them must clear a whole row.
    row = phononic_shield_spec(meander_length, slab_width=slab_width)
    clearance = 2 * end_radius - (arm.dbbox().top + row.dbbox().top)
    if clearance <= 0:
        raise ValueError(
            f"transducer: end_radius={end_radius:g} um drops the taper arm "
            f"{2 * end_radius:g} um onto a meander row, {-clearance:.1f} um short of "
            "clearing it; open out end_radius"
        )

    # Actual transducer

    cs = get_wire_crosssection(wire_width, ground_width, ground_gap, wg_width)

    # Started off center so the finished part comes out centered: an even n_segments puts both
    # wide turns on one side, so the rows sit off by however much more that side overshoots.
    height = 4 * end_radius + (n_segments - 1) * 2 * radius
    turns = [end_radius if i in (0, n_segments) else radius for i in range(n_segments + 1)]
    bulge = {
        r: float(np.max(gf.path.euler(radius=r, angle=180, use_eff=True).points[:, 0]))
        for r in set(turns)
    }
    left = max(bulge[r] for i, r in enumerate(turns) if not i % 2)
    right = max((bulge[r] for i, r in enumerate(turns) if i % 2), default=0.0)

    wire = gf.Port(
        name="w",
        center=((left - right - meander_length) / 2, height / 2),
        width=wire_width,
        orientation=180,
        layer=Layers.metal1,
        port_type="electrical",
    )
    start = wire.copy()

    # Collect one continuous centerline and extrude it once, else the offset sections seam.
    drawn_length = 0.0
    centerline = [np.asarray(wire.center, float)]

    for i in range(n_segments + 1):
        # Euler turn onto the next row down; use_eff keeps the endpoints on the row pitch.
        angle = 180 * (-1) ** i
        path = gf.path.euler(radius=turns[i], angle=angle, use_eff=True)
        path.rotate(wire.orientation)
        path.move((0.0, 0.0), tuple(float(v) for v in wire.center))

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

    # Arms onto both ends, each facing back out; a Klopfenstein ripple leaves a width step.
    for i, end in enumerate([start.flipped(), wire]):
        a = c.add_ref(arm)
        a.connect("e1", end, allow_width_mismatch=True)
        c.add_port(name=f"e{i + 1}", port=a.ports["e2"])
        c.add_port(name=f"o{2 * i + 1}", port=a.ports["o1"])
        c.add_port(name=f"o{2 * i + 2}", port=a.ports["o2"])

    # Labeling

    text_x = 0
    text_height = 50
    text_shift = text_height / 2
    text_y = 100
    text_0 = height / 2 + arm.dbbox().top + text_y

    tether_pitch = inspect.signature(phononic_shield_spec).parameters["pitch"].default

    str_tether = f"p={tether_pitch:g}um"
    str_wg = f"a={1000 * wg_width:.0f}nm"
    str_wire = f"w={1000 * wire_width:.0f}nm"
    str_length = f"l={drawn_length / 1000:.2f}mm"

    if label:
        c.add_ref(text(label, size=text_height, justify="center", layer=Layers.metal1)).move(
            (text_x, text_0 + 4 * text_y - text_shift)
        )
    c.add_ref(text(str_wg, size=text_height, justify="center", layer=Layers.wg)).move(
        (text_x, text_0 + 3 * text_y - text_shift)
    )
    c.add_ref(
        text(str_tether, size=text_height, justify="center", layer=Layers.wg_doubleetch)
    ).move((text_x, text_0 + 2 * text_y - text_shift))
    c.add_ref(text(str_wire, size=text_height, justify="center", layer=Layers.metal1)).move(
        (text_x, text_0 + 1 * text_y - text_shift)
    )
    c.add_ref(text(str_length, size=text_height, justify="center", layer=Layers.metal1)).move(
        (text_x, text_0 + 0 * text_y - text_shift)
    )

    logo_width = 3 * text_y
    c.add_ref(get_harq(logo_width)).move((text_x, text_0 + 5.5 * text_y))
    c.add_ref(get_cal(0.5 * logo_width)).move((text_x, -text_0 - 0.5 * text_y))

    return c
