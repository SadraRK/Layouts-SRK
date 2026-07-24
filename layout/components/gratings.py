from functools import partial

import numpy as np
import gdsfactory as gf
from gdsfactory import logger

from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods
from layout.components.couplers import directional_coupler_straight, directional_coupler
from layout.core.layers import Layers, layer

@gf.cell
def grating(period=.8, bias_period=0, bias_gap=0, width=0.8, layer=Layers.wg):
    """Elliptical uniform grating coupler with a single ``o1`` waveguide port."""
    c = gf.Component()

    grating = c.add_ref(
        gf.components.grating_coupler_elliptical_uniform(
            period=period+bias_period,
            n_periods=12,
            taper_length=20,
            taper_angle=20,
            wavelength=1.55,
            bias_gap=bias_gap,
            cross_section=gf.cross_section.strip(width=width, layer=layer),
        )
    ).move((-24, 0))

    c.add_port(name="o1", port=grating.ports["o1"])

    return c

@gf.cell
def grating_loopback(
    grating_spec=grating,
    device_spec = None,
    reduce_etaloning: bool = True,
    separation = (-50, 50),
    label: "str | None" = None,
):
    """Grating-to-grating loopback test structure, optionally through *device_spec*.

    With ``reduce_etaloning`` a short tap coupler with radiating tapers is
    inserted so reflections do not etalon between the gratings.
    """
    c = gf.Component()

    gra = grating_spec()

    g1 = c.add_ref(gra).rotate(-90)
    g2 = c.add_ref(gra).rotate(180)

    g2_old = g2.center

    d = None

    bend = partial(gf.components.bend_euler, radius=100)

    separation = np.array(separation, dtype=float)

    if device_spec is None:
        length = 160 if reduce_etaloning else 30
        old = g1.center
        g1.move(g1.ports["o1"].center, (0, -length/2))
        new = g1.center
        delta = np.array(new) - np.array(old)
        g2.move(delta-separation)
        p = g1.ports["o1"].extend(length, add_to_component=c)
        # connect_intersection(c, g1.ports["o1"], g2.ports["o1"])
    else:
        d = c.add_ref(device_spec())
        old = g1.center
        g1.connect("o1", d.ports["o2"])
        new = g1.center

        delta = np.array(new) - np.array(old)
        g2.move(delta - separation)
        p = d.ports["o1"]
    p = (p
        .bend_by(-90, bend=bend, add_to_component=c)
        .bend_by(-90, bend=bend, add_to_component=c))

    if reduce_etaloning:
        dc = c.add_ref(
            directional_coupler_straight(
                partial(directional_coupler, length=10)
            )
        )
        dc.connect("ul", p)

        taper = gf.components.taper(length=20, width1=0.8, width2=0.2, layer=Layers.wg)

        c.add_ref(taper).connect("o1", dc.ports["ll"])
        c.add_ref(taper).connect("o1", dc.ports["ur"])

        p = dc.ports["lr"]
        # p = extend(p, distance=30, add_to_component=c)

    connect_intersection(c, g2.ports["o1"], p, bend=bend)

    if label is None:
        label = str(g1.name) + "\n" + (str(d.name) if d else "")

    c.add_label(
        label,
        np.array(g2.center) - np.array(g2_old),
        layer=(Layers.wg[0], 1),
    )

    return c

# Legacy name (pytest-collectable, so tests must alias it) — the tapeout
# scripts import this; remove once they migrate.
test_grating = grating_loopback
def _focusing_grating_geometry(params, res=1000):
    """``(polys, port)`` from stored grating parameters. Mirror of the pp ``grating_geometry``."""
    teeth = np.asarray(params["teeth"], dtype=float).reshape(-1, 2)
    lam = float(params["wavelength"])
    Z = float(params["focus_distance"])
    neff = float(params["neff_slab"])
    NA = float(params.get("NA", 0.12))
    adiabat = float(params.get("adiabat", 30.0))
    fill_length = float(params.get("fill_length", 0.0))
    wg_width = float(params["wg_width"])

    w = lam / (np.pi * NA)                               # Gaussian-beam optics (grating4 47-57)
    zr = np.pi * w * w / lam
    R = Z * (1 + (Z / zr) ** 2)
    a = 1 / (2 * R * neff) + 1 / (2 * adiabat)
    W = 1.25 * w * np.sqrt(1 + (Z / zr) ** 2)

    logger.debug(
        "_focusing_grating_geometry n_teeth={} w={:.4f} zr={:.4f} R={:.4f} a={:.6f} W={:.4f}",
        len(teeth), w, zr, R, a, W)

    x = np.linspace(-W, W, int(res))
    q0 = np.column_stack([x, -a * x * x + W * W * a])
    aback = W * W * a
    Y0 = -(fill_length + float(teeth.sum())) / 2 - aback / 2 + fill_length

    polys = [np.vstack([q0 + [0.0, Y0], [q0[-1, 0], Y0 - aback], [q0[0, 0], Y0 - aback]])]
    Y = Y0
    for l, g in teeth:
        polys.append(np.vstack([q0 + [0.0, Y + l], q0[::-1] + [0.0, Y + l + g]]))
        Y += l + g

    port = {"center": (0.0, Y0 - aback - adiabat), "width": wg_width, "orientation": 270.0}
    return polys, port


def render_focusing_grating(params, res=1000):
    """
    Focusing grating coupler built from a photonicspipeline element's stored parameters.

    Fill and teeth are drawn on the ``grating`` layer; one optical input port ``o1``
    sits at the taper base on the ``wg`` layer. Plain function (not ``@gf.cell``):
    the dict argument isn't a cacheable cell setting, and it is built once per file.

    Parameters
    ----------
    params : dict
        Stored ``focusing_grating`` element payload (``teeth``, ``neff_slab``,
        ``focus_distance``, ``wg_width``, ``wavelength``, ...).
    res : int
        Points sampled across each parabolic arc.

    Returns
    -------
    gf.Component
    """
    polys, port = _focusing_grating_geometry(params, res=res)
    c = gf.Component()
    grating_layer = layer(str(params.get("layer_name", "grating")))
    for poly in polys:
        c.add_polygon(poly, layer=grating_layer)
    c.add_port("o1", center=tuple(float(v) for v in port["center"]),
               width=port["width"], orientation=port["orientation"], layer=layer("wg"))
    c.ports["o1"].info["pathlength"] = 0.0              # terminal element; no through length
    return c