import warnings
from functools import partial

import numpy as np
import gdsfactory as gf
from gdsfactory import logger

from layout.core.routing import connect_intersection, connect  # extend/bend_* are gf.Port methods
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

    bend = partial(gf.components.bend_euler, radius=80)

    separation = np.array(separation, dtype=float)

    if device_spec is None:
        length = 160 if reduce_etaloning else 10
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
        p = p.bend_by(-90, bend=bend, add_to_component=c)
        p = p.bend_by(-90, bend=bend, add_to_component=c)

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

    connect_intersection(c, g2.ports["o1"], p, radius=80)
    # connect(p, g2.ports["o1"], method="intersection", bend=bend, add_to_component=c)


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
def _focusing_grating_geometry(params, res=64):
    r"""``(polys, port)`` from stored grating parameters. Mirror of the pp ``grating_geometry``.

    The waveguide base is treated as a point source, so an arc a distance :math:`d` along
    the grating carries the fiber's curvature plus the source's own :math:`1/2d` -- arcs
    flatten as they recede. With ``follow_taper`` the taper and the grating are one cone
    from that source, opened to reach the fiber-matched half-width :math:`W` at the middle
    of the teeth rather than squaring off at :math:`W` throughout.
    """
    teeth = np.asarray(params["teeth"], dtype=float).reshape(-1, 2)
    lam = float(params["wavelength"])
    Z = float(params["focus_distance"])
    neff = float(params["neff_slab"])
    NA = float(params.get("NA", 0.12))
    adiabat = float(params.get("adiabat", 30.0))
    wg_width = float(params["wg_width"])
    support_width = float(params.get("support_width", 0.3))
    support_inset = float(params.get("support_inset", 0.0))
    follow_taper = bool(params.get("follow_taper", True))

    w = lam / (np.pi * NA)                               # Gaussian-beam optics (grating4 47-57)
    zr = np.pi * w * w / lam
    R = Z * (1 + (Z / zr) ** 2)
    W = 1.25 * w * np.sqrt(1 + (Z / zr) ** 2)

    # Depth of the leading fill, and the offset that centres the grating on y = 0. Uses the
    # curvature at the taper base; the arcs themselves are curved per-arc further down.
    aback = W * W * (1 / (2 * R * neff) + 1 / (2 * adiabat))
    Y0 = -float(teeth.sum()) / 2 - aback / 2
    linebase_y = Y0 - aback
    port_y = linebase_y - adiabat                        # the point source
    fill_top = Y0 + aback
    wg_half = wg_width / 2
    # One cone from the source, opened so it is W wide where the fiber spot sits: the middle
    # of the teeth. Pinning W at the taper base instead would over-widen the whole grating.
    flare = (W - wg_half) / (fill_top + float(teeth.sum()) / 2 - port_y)

    logger.debug(
        "_focusing_grating_geometry n_teeth={} w={:.4f} zr={:.4f} R={:.4f} aback={:.4f} "
        "W={:.4f} flare={:.6f}", len(teeth), w, zr, R, aback, W, flare if follow_taper else 0.0)

    def half_width(distance):
        """Half-width ``distance`` from the source: the taper's angle continued, or straight."""
        return wg_half + flare * distance if follow_taper else W + 0 * distance

    def curvature(distance):
        """The fiber's phase front plus a point source ``distance`` away at the waveguide base."""
        return 1 / (2 * R * neff) + 1 / (2 * distance)

    def contour(apex):
        """Equiphase arc through ``(0, apex)``; flatter and wider the further along it sits."""
        d = apex - port_y
        xs = np.linspace(-half_width(d), half_width(d), int(res))
        return np.column_stack([xs, apex - curvature(d) * xs * xs])

    base_half = half_width(adiabat)                      # where the taper meets the fill
    polys = [                                            # taper out to the fill base (grating6:1997)
        np.array([[-wg_half, port_y], [wg_half, port_y],
                  [base_half, linebase_y], [-base_half, linebase_y]]),
        np.vstack([contour(fill_top), [base_half, linebase_y], [-base_half, linebase_y]]),
    ]
    Y = fill_top
    for l, g in teeth:
        polys.append(np.vstack([contour(Y + l), contour(Y + l + g)[::-1]]))
        Y += l + g

    # Anti-collapse rails: an arc-following strip at each end tying every tooth to the fill.
    if support_width > 0 and Y > fill_top:
        narrowest = half_width(fill_top - port_y)
        if support_inset + support_width >= narrowest:
            warnings.warn("support rails ({} + {} um) do not fit the grating half-width {:.3f} um; "
                          "omitted.".format(support_inset, support_width, narrowest), stacklevel=2)
        else:
            d = np.linspace(fill_top, Y, int(res)) - port_y
            edges = [half_width(d) - off for off in (support_inset, support_inset + support_width)]
            for side in (-1.0, 1.0):
                strip = [np.column_stack([side * e, port_y + d - curvature(d) * e * e])
                         for e in edges]
                polys.append(np.vstack([strip[0], strip[1][::-1]]))

    port = {"center": (0.0, port_y), "width": wg_width, "orientation": 270.0}
    return polys, port


def render_focusing_grating(params, res=64):
    """
    Focusing grating coupler built from a photonicspipeline element's stored parameters.

    Taper, fill, teeth and rails all go on ``layer_name`` (the waveguide layer), the same
    layer the input port ``o1`` is declared on, so the element is one connected body that a
    route can abut. The taper widens linearly from ``wg_width`` to the full grating width
    over ``adiabat``. Plain function (not ``@gf.cell``): the dict argument isn't a cacheable
    cell setting, and it is built once per file.

    A rail of width ``support_width`` at each end of the arcs ties the teeth to the
    fill region so the resist cannot collapse; ``support_inset`` moves it in from the
    tooth tips. Set ``support_width`` to 0 for the bare grating. ``follow_taper``
    (default on) makes the taper and grating one cone spreading from the waveguide
    base, sized to the fiber spot at the middle of the teeth, rather than a flaring
    taper butted against a straight grating.

    Parameters
    ----------
    params : dict
        Stored ``focusing_grating`` element payload (``teeth``, ``neff_slab``,
        ``focus_distance``, ``wg_width``, ``wavelength``, ``support_width``,
        ``follow_taper``, ...).
    res : int
        Points sampled across each parabolic arc.

    Returns
    -------
    gf.Component
    """
    polys, port = _focusing_grating_geometry(params, res=res)
    c = gf.Component()
    device_layer = layer(str(params.get("layer_name", "wg")))
    for poly in polys:
        c.add_polygon(poly, layer=device_layer)
    c.add_port("o1", center=tuple(float(v) for v in port["center"]),
               width=port["width"], orientation=port["orientation"], layer=device_layer)
    c.ports["o1"].info["pathlength"] = 0.0              # terminal element; no through length
    return c