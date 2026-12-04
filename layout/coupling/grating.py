"""
Grating couplers and the loopback test structures built from them.

Composites take their grating as a ``grating_spec`` callable (customize with
``functools.partial``).  Gratings carry their own litho-bias pair -- ``bias_tooth``, an
under-etch fattening the tooth, and ``bias_gap``, an over-etch widening the space -- not the
``bias_width``/``bias_spacing`` pair the waveguide components use; either grating bias alone
lengthens the period, so a sweep of one bias is a period sweep and gdsfactory's
period-preserving ``bias_gap=b`` is ``bias_gap=b, bias_tooth=-b`` here.  ``bias_period=b`` is
``bias_tooth=bias_gap=b/2``.
"""

import warnings
from functools import partial

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

from layout import pdk
from layout.core.layers import Layers
from layout.core.layers import layer as get_layer
from layout.core.routing import connect_intersection  # extend/bend_* are gf.Port methods
from layout.devices.couplers import directional_coupler, directional_coupler_straight


@gf.cell
def grating(
    period=0.8,
    bias_tooth=0,
    bias_gap=0,
    bias_period=0,
    width=0.8,
    layer=Layers.wg,
    n_periods=12,
    taper_length=20,
    taper_angle=20,
    wavelength=1.55,
    layer_slab=None,
):
    """Elliptical uniform grating coupler with a single ``o1`` waveguide port.

    Parameters
    ----------
    period : float
        Design pitch, in microns; the drawn one is
        ``period + bias_period + bias_tooth + bias_gap``.
    bias_tooth, bias_gap : float
        The grating bias pair described in the module docstring, in microns.
    bias_period : float
        Pitch offset, in microns, split evenly between tooth and gap.
    width : float
        Waveguide width at ``o1``, in microns.
    n_periods : int
        Number of teeth.
    taper_length, taper_angle : float
        Flare length, in microns, and flare angle, in degrees.
    wavelength : float
        Design wavelength that sets the ellipse curvature, in microns.
    layer_slab : LayerSpec or None
        Layer of the slab under the grating; ``None`` draws none.

    Returns
    -------
    gf.Component
        Port ``o1``.
    """
    c = gf.Component()

    ref = c.add_ref(
        gf.components.grating_coupler_elliptical_uniform(
            period=period + bias_period + bias_tooth + bias_gap,
            n_periods=n_periods,
            taper_length=taper_length,
            taper_angle=taper_angle,
            wavelength=wavelength,
            bias_gap=(bias_gap - bias_tooth) / 2,
            layer_slab=layer_slab,
            cross_section=gf.cross_section.strip(width=width, layer=layer),
        )
    ).move((-24, 0))

    c.add_port(name="o1", port=ref.ports["o1"])

    return c


@gf.cell
def grating_loopback(
    grating_spec=grating,
    device_spec=None,
    reduce_etaloning: bool = True,
    separation=(-50, 50),
    label: str | None = None,
):
    """Grating-to-grating loopback test structure, optionally through ``device_spec``.

    Parameters
    ----------
    grating_spec : ComponentFactory
        Grating factory, called with no arguments; its cell publishes ``o1``.
    device_spec : ComponentFactory, optional
        Device placed between the gratings: its ``o2`` connects to the input grating and
        its ``o1`` is routed to the output one. ``None`` loops the gratings back to each other.
    reduce_etaloning : bool
        Insert a short tap coupler with radiating tapers, so reflections do not etalon
        between the gratings.
    separation : (float, float)
        The ``(dx, dy)``, in microns, the output grating is pulled back by once the input grating
        has been placed, so the pair can be probed at a fiber-array pitch. It is
        *subtracted* from the output grating's offset from the input one -- the
        opposite sign to :func:`layout.coupling.testing.connect_grating_couplers`,
        which adds it, so ``separation=(0, 100)`` moves the output grating *down*.
    label : str, optional
        Defaults to the grating and device cell names.

    Returns
    -------
    gf.Component
        Publishes no ports.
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
        g1.move(g1.ports["o1"].center, (0, -length / 2))
        new = g1.center
        delta = np.array(new) - np.array(old)
        g2.move(delta - separation)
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
        dc = c.add_ref(directional_coupler_straight(partial(directional_coupler, length=10)))
        dc.connect("ul", p)

        taper = gf.components.taper(length=20, width1=0.8, width2=0.2, layer=Layers.wg)

        c.add_ref(taper).connect("o1", dc.ports["ll"])
        c.add_ref(taper).connect("o1", dc.ports["ur"])

        p = dc.ports["lr"]

    connect_intersection(c, g2.ports["o1"], p, radius=80)

    if label is None:
        label = g1.cell.name + "\n" + (d.cell.name if d else "")

    c.add_label(
        label,
        np.array(g2.center) - np.array(g2_old),
        layer=(Layers.wg[0], 1),
    )

    return c


def _focusing_grating_geometry(params, bias_tooth=0, bias_gap=0, num_points=64):
    r"""``(polys, port)`` from stored grating parameters.

    Runs along ``+x`` from a 180-facing port at ``y = 0``, the frame :func:`grating` and the
    gdsfactory couplers use, so either can stand in for the other as a ``grating_spec``.

    The waveguide base is treated as a point source, so an arc a distance :math:`d` along
    the grating carries the fiber's curvature plus the source's own :math:`1/2d` -- arcs
    flatten as they recede. With ``follow_taper`` the taper and the grating are one cone
    from that source, opened to reach the fiber-matched half-width :math:`W` at the middle
    of the teeth rather than squaring off at :math:`W` throughout.

    Litho bias lands on the teeth before anything else reads them, so the fill depth and the
    ``y = 0`` centering below follow the biased grating rather than the drawn one. pp stores
    the pairs as ``(gap, tooth)``, so each bias goes to its own column; see the module
    docstring for the bias-pair convention.
    """
    teeth = np.asarray(params["teeth"], dtype=float).reshape(-1, 2)
    if bias_gap or bias_tooth:
        # A bias neither inverts nor opens a merged (zero) gap or tooth.
        teeth = np.clip(teeth + np.where(teeth > 0, (bias_gap, bias_tooth), 0), 0, np.inf)
    lam = float(params["wavelength"])
    Z = float(params["focus_distance"])
    neff = float(params["neff_slab"])
    NA = float(params.get("NA", 0.12))
    adiabat = float(params.get("adiabat", 30.0))
    wg_width = float(params["wg_width"])
    support_width = float(params.get("support_width", 0.3))
    support_inset = float(params.get("support_inset", 0.0))
    follow_taper = bool(params.get("follow_taper", True))

    w = lam / (np.pi * NA)  # Gaussian-beam optics
    zr = np.pi * w * w / lam
    # Phase-front radius a distance Z from the waist, infinite at the waist itself.
    R = Z * (1 + (zr / Z) ** 2) if Z else np.inf
    W = 1.25 * w * np.sqrt(1 + (Z / zr) ** 2)

    # Depth of the leading fill, and the offset that centers the grating on x = 0.
    aback = W * W * (1 / (2 * R * neff) + 1 / (2 * adiabat))
    X0 = -float(teeth.sum()) / 2 - aback / 2
    linebase_x = X0 - aback
    port_x = linebase_x - adiabat  # the point source
    fill_end = X0 + aback
    wg_half = wg_width / 2
    # One cone from the source, opened to W where the fiber spot sits: the middle of the teeth.
    flare = (W - wg_half) / (fill_end + float(teeth.sum()) / 2 - port_x)

    logger.debug(
        "_focusing_grating_geometry n_teeth={} w={:.4f} zr={:.4f} R={:.4f} aback={:.4f} "
        "W={:.4f} flare={:.6f}",
        len(teeth),
        w,
        zr,
        R,
        aback,
        W,
        flare if follow_taper else 0.0,
    )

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

    base_half = half_width(adiabat)  # where the taper meets the fill
    polys = [  # taper out to the fill base
        np.array(
            [
                [port_x, -wg_half],
                [port_x, wg_half],
                [linebase_x, base_half],
                [linebase_x, -base_half],
            ]
        ),
        np.vstack([contour(fill_end), [linebase_x, base_half], [linebase_x, -base_half]]),
    ]
    X = fill_end
    for gap, tooth in teeth:  # pp stores [gap, tooth, gap, tooth, ...]: skip, then draw
        polys.append(np.vstack([contour(X + gap), contour(X + gap + tooth)[::-1]]))
        X += gap + tooth

    # Anti-collapse rails: an arc-following strip at each end tying every tooth to the fill.
    if support_width > 0 and fill_end < X:
        narrowest = half_width(fill_end - port_x)
        if support_inset + support_width >= narrowest:
            warnings.warn(
                f"support rails ({support_inset} + {support_width} um) do not fit the grating half-width {narrowest:.3f} um; "
                "omitted.",
                stacklevel=2,
            )
        else:
            d = np.linspace(fill_end, X, int(num_points)) - port_x
            edges = [half_width(d) - off for off in (support_inset, support_inset + support_width)]
            for side in (-1.0, 1.0):
                strip = [
                    np.column_stack([port_x + d - curvature(d) * e * e, side * e]) for e in edges
                ]
                polys.append(np.vstack([strip[0], strip[1][::-1]]))

    port = {"center": (port_x, 0.0), "width": wg_width, "orientation": 180.0}
    return polys, port


def render_focusing_grating(
    params, bias_tooth=0, bias_gap=0, num_points=64, layer=None, width=None, adiabat=None
):
    """Focusing grating coupler built from a photonicspipeline element's stored parameters.

    Taper, fill, teeth and rails all go on one layer, the same layer the input port ``o1``
    is declared on, so the element is one connected body that a route can abut. Plain
    function (not ``@gf.cell``): the dict argument is not a cacheable cell setting, and it
    is built once per file.

    Parameters
    ----------
    params : dict
        Stored ``focusing_grating`` element payload (``teeth``, ``neff_slab``,
        ``focus_distance``, ``wg_width``, ``wavelength``, ...). Of its optional keys,
        ``layer`` is the waveguide layer. The taper widens linearly from ``wg_width``
        over ``adiabat``, out to the half-width the cone has reached where the fill
        begins. A rail of width ``support_width`` at each end of the arcs ties the teeth
        to the fill region so the resist cannot collapse, and ``support_inset`` moves it
        in from the tooth tips; a ``support_width`` of 0 leaves the bare grating.
        ``follow_taper`` (default on) makes the taper and grating one cone spreading from
        the waveguide base, sized to the fiber spot at the middle of the teeth; off, a
        flaring taper reaching the full grating width butts against a straight grating.
    bias_tooth : float
        Added to every drawn tooth, in microns -- an under-etch. Lengthens the period.
    bias_gap : float
        Added to every gap between teeth, in microns -- an over-etch. Lengthens the period
        too, so gdsfactory's period-preserving ``bias_gap=b`` is
        ``bias_gap=b, bias_tooth=-b``.
    num_points : int
        Points sampled across each parabolic arc.
    layer : LayerSpec, optional
        Overrides the element's own ``layer``.
    width : float, optional
        Overrides the element's stored ``wg_width``, the waveguide width at the taper's
        narrow end, in microns. The cone is re-solved from it, so the taper still opens to the
        fiber-matched half-width at the middle of the teeth; the teeth themselves are set
        by the fiber spot and do not move.
    adiabat : float, optional
        Overrides the element's stored ``adiabat``, the taper length from ``o1`` to the
        fill, in microns. The point source moves with ``o1``, so every tooth is re-curved
        and the cone opens at a new angle; the tooth widths are unchanged.

    Returns
    -------
    gf.Component
        Port ``o1``, stamped with zero pathlength: the grating is a terminal element.
    """
    pdk._ensure_active_pdk()
    if width is not None:
        params = {**params, "wg_width": float(width)}
    if adiabat is not None:
        params = {**params, "adiabat": float(adiabat)}

    c = gf.Component()

    polys, port = _focusing_grating_geometry(
        params, num_points=num_points, bias_tooth=bias_tooth, bias_gap=bias_gap
    )

    if layer is None:
        device_layer = get_layer(params.get("layer", Layers.wg))
    else:
        device_layer = layer

    for poly in polys:
        c.add_polygon(poly, layer=device_layer)

    c.add_port(
        "o1",
        center=tuple(float(v) for v in port["center"]),
        width=port["width"],
        orientation=port["orientation"],
        layer=device_layer,
    )
    c.ports["o1"].info["pathlength"] = 0.0  # terminal element; no through length

    return c
