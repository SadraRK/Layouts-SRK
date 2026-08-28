"""
Grating couplers and the loopback test structures built from them.

Composites take their grating as a ``grating_spec`` callable (customise with
``functools.partial``).  Gratings carry their own litho-bias pair -- *bias_tooth*, an
under-etch fattening the tooth, and *bias_gap*, an over-etch widening the space -- not the
``bias_width``/``bias_spacing`` pair the waveguide components use; either grating bias alone
lengthens the period, so gdsfactory's period-preserving ``bias_gap=b`` is
``bias_gap=b, bias_tooth=-b`` here.
"""
import warnings
from functools import partial

import numpy as np
import gdsfactory as gf
from gdsfactory import logger

from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods
from layout.devices.couplers import directional_coupler_straight, directional_coupler
from layout.core.layers import Layers
from layout.core.layers import layer as get_layer

@gf.cell
def grating(
    period=.8,
    bias_tooth=0,
    bias_gap=0,
    width=0.8,
    layer=Layers.wg,
    n_periods=12,
    taper_length=20,
    taper_angle=20,
    wavelength=1.55,
    layer_slab=None,
):
    """Elliptical uniform grating coupler with a single ``o1`` waveguide port.

    *period* is the design pitch; the drawn one is ``period + bias_tooth + bias_gap``,
    the grating bias pair described in the module docstring. ``n_periods``
    controls the tooth count, while ``taper_length`` and ``taper_angle``
    control the size of the input flare. ``layer_slab=None`` suppresses the
    generic-PDK slab rectangle; provide a layer explicitly only when the
    fabrication process requires a slab around the grating.
    """
    c = gf.Component()

    grating = c.add_ref(
        gf.components.grating_coupler_elliptical_uniform(
            period=period+bias_tooth+bias_gap,
            n_periods=n_periods,
            taper_length=taper_length,
            taper_angle=taper_angle,
            wavelength=wavelength,
            bias_gap=bias_gap-bias_tooth,
            layer_slab=layer_slab,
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

    *separation* is the ``(dx, dy)`` the output grating is pulled back by once the
    input grating has been placed, so the pair can be probed at a fiber-array pitch.
    It is *subtracted* from the output grating's offset from the input one -- the
    opposite sign to :func:`layout.coupling.testing.connect_grating_couplers`, which adds it,
    so ``separation=(0, 100)`` moves the output grating *down*.
    With *reduce_etaloning* a short tap coupler with radiating tapers is inserted so
    reflections do not etalon between the gratings.  *label* defaults to the grating
    and device cell names.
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

    connect_intersection(c, g2.ports["o1"], p, radius=80)

    if label is None:
        label = str(g1.name) + "\n" + (str(d.name) if d else "")

    c.add_label(
        label,
        np.array(g2.center) - np.array(g2_old),
        layer=(Layers.wg[0], 1),
    )

    return c


def _focusing_grating_geometry(params, bias_tooth=0, bias_gap=0, num_points=64):
    r"""``(polys, port)`` from stored grating parameters. Mirror of the pp ``grating_geometry``.

    Runs along ``+x`` from a 180-facing port at ``y = 0``, the frame :func:`grating` and the
    gdsfactory couplers use, so either can stand in for the other as a ``grating_spec``.

    The waveguide base is treated as a point source, so an arc a distance :math:`d` along
    the grating carries the fiber's curvature plus the source's own :math:`1/2d` -- arcs
    flatten as they recede. With ``follow_taper`` the taper and the grating are one cone
    from that source, opened to reach the fiber-matched half-width :math:`W` at the middle
    of the teeth rather than squaring off at :math:`W` throughout.

    Litho bias lands on the teeth before anything else reads them, so the fill depth and the
    ``y = 0`` centring below follow the biased grating rather than the drawn one. pp stores
    the pairs as ``(gap, tooth)``, so each bias goes to its own column: ``bias_gap`` is an
    over-etch widening the space, ``bias_tooth`` an under-etch fattening the metal, and
    either alone moves the period. gdsfactory's period-preserving ``bias_gap=b`` is
    ``bias_gap=b, bias_tooth=-b`` here.
    """
    teeth = np.asarray(params["teeth"], dtype=float).reshape(-1, 2)
    if bias_gap or bias_tooth:
        # A bias that would invert a gap/tooth clamps to 0 instead of raising: an
        # over-aggressive bias just fills in that tooth rather than aborting the build.
        teeth = np.clip(teeth + (bias_gap, bias_tooth), 0, np.inf)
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
    # Phase-front radius a distance Z from the waist. grating4 line 48 has Z*(1+(Z/zr)^2) --
    # the width's ratio copied into the curvature; the two agree only at Z = zr. At the waist
    # the front is flat, so R is infinite and the beam contributes no curvature at all.
    R = Z * (1 + (zr / Z) ** 2) if Z else np.inf
    W = 1.25 * w * np.sqrt(1 + (Z / zr) ** 2)

    # Depth of the leading fill, and the offset that centres the grating on x = 0. Uses the
    # curvature at the taper base; the arcs themselves are curved per-arc further down.
    aback = W * W * (1 / (2 * R * neff) + 1 / (2 * adiabat))
    X0 = -float(teeth.sum()) / 2 - aback / 2
    linebase_x = X0 - aback
    port_x = linebase_x - adiabat                        # the point source
    fill_end = X0 + aback
    wg_half = wg_width / 2
    # One cone from the source, opened so it is W wide where the fiber spot sits: the middle
    # of the teeth. Pinning W at the taper base instead would over-widen the whole grating.
    flare = (W - wg_half) / (fill_end + float(teeth.sum()) / 2 - port_x)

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
        """Equiphase arc through ``(apex, 0)``; flatter and wider the further along it sits."""
        d = apex - port_x
        ys = np.linspace(-half_width(d), half_width(d), int(num_points))
        return np.column_stack([apex - curvature(d) * ys * ys, ys])

    base_half = half_width(adiabat)                      # where the taper meets the fill
    polys = [                                            # taper out to the fill base (grating6:1997)
        np.array([[port_x, -wg_half], [port_x, wg_half],
                  [linebase_x, base_half], [linebase_x, -base_half]]),
        np.vstack([contour(fill_end), [linebase_x, base_half], [linebase_x, -base_half]]),
    ]
    X = fill_end
    for gap, tooth in teeth:             # pp stores [gap, tooth, gap, tooth, ...]: skip, then draw
        polys.append(np.vstack([contour(X + gap), contour(X + gap + tooth)[::-1]]))
        X += gap + tooth

    # Anti-collapse rails: an arc-following strip at each end tying every tooth to the fill.
    if support_width > 0 and X > fill_end:
        narrowest = half_width(fill_end - port_x)
        if support_inset + support_width >= narrowest:
            warnings.warn("support rails ({} + {} um) do not fit the grating half-width {:.3f} um; "
                          "omitted.".format(support_inset, support_width, narrowest), stacklevel=2)
        else:
            d = np.linspace(fill_end, X, int(num_points)) - port_x
            edges = [half_width(d) - off for off in (support_inset, support_inset + support_width)]
            for side in (-1.0, 1.0):
                strip = [np.column_stack([port_x + d - curvature(d) * e * e, side * e])
                         for e in edges]
                polys.append(np.vstack([strip[0], strip[1][::-1]]))

    port = {"center": (port_x, 0.0), "width": wg_width, "orientation": 180.0}
    return polys, port


def render_focusing_grating(params, bias_tooth=0, bias_gap=0, num_points=64, layer=None,
                            width=None):
    """Focusing grating coupler built from a photonicspipeline element's stored parameters.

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
    bias_tooth : float
        Added to every drawn tooth -- an under-etch. Lengthens the period.
    bias_gap : float
        Added to every gap between teeth -- an over-etch. Lengthens the period too, so
        gdsfactory's period-preserving ``bias_gap=b`` is ``bias_gap=b, bias_tooth=-b``.
    num_points : int
        Points sampled across each parabolic arc.
    layer : LayerSpec OR None
        Overrides the element's own ``layer_name``.
    width : float OR None
        Overrides the element's stored ``wg_width``, the waveguide width at the taper's
        narrow end. The cone is re-solved from it, so the taper still opens to the
        fiber-matched half-width at the middle of the teeth; the teeth themselves are set
        by the fiber spot and do not move.

    Returns
    -------
    gf.Component
        Port ``o1``, stamped with zero pathlength: the grating is a terminal element.
    """
    if width is not None:
        params = {**params, "wg_width": float(width)}

    c = gf.Component()

    polys, port = _focusing_grating_geometry(
        params,
        num_points=num_points,
        bias_tooth=bias_tooth,
        bias_gap=bias_gap
    )

    if layer is None:
        device_layer = get_layer(params.get("layer_name", Layers.wg))
    else:
        device_layer = layer

    for poly in polys:
        c.add_polygon(poly, layer=device_layer)

    c.add_port(
        "o1",
        center=tuple(float(v) for v in port["center"]),
        width=port["width"],
        orientation=port["orientation"],
        layer=device_layer
    )
    c.ports["o1"].info["pathlength"] = 0.0              # terminal element; no through length

    return c
