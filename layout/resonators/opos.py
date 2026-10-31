"""
Optical parametric oscillator assemblies built around a back-to-back wavelength mux.
"""

from functools import partial

import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.routing import bend_circular, connect
from layout.devices.couplers import directional_coupler_straight
from layout.devices.interferometers import mzi


@gf.cell
def mux_rep(
    mux_spec=directional_coupler_straight,
    width=1.6,
    length=200,
    taper_length=100,
    bias_width=0,
    bias_spacing=0,
    small_join=False,
    cross=True,
    terminate_visible=False,
):
    """Two muxes facing each other, joined through a wide straight of ``length``.

    The mux follows the 2x2 port contract of :mod:`layout.devices.couplers`, so the join is
    one of the two east ports and the export one of the two west ports. A dumped east port is
    always bent away into a radiating taper.

    Parameters
    ----------
    mux_spec : callable, optional
        Factory for one 2x2 mux. The default draws the footprint with a directional coupler,
        which is no wavelength mux; a working OPO takes a PDK mux,
        ``partial(load_component, tech, "mux_...")``.
    width : float
        Waveguide width of the joining route, in microns.
    length : float
        Length of the straight run between the two muxes, in microns.
    taper_length : float
        Length of the taper into the joining route, in microns.
    bias_width, bias_spacing : float
        Forwarded to *mux_spec*.
    small_join : bool
        Picks the exported mux port -- ``o1`` when unset, ``o2`` when set. Both muxes
        are mirrored in y, so the exported guide is the upper one when unset and the
        lower one when set.
    cross : bool
        Join on the other guide from the exported one, dumping the remaining east port.
    terminate_visible : bool
        Radiate the unused west port away too, instead of exporting it as
        ``oo1``/``oo2``.

    Returns
    -------
    gf.Component
        Ports ``o1``/``o2`` at the two ends of the assembly -- ``o1`` faces west and
        ``o2`` east, the second mux being mirrored -- and ``oo1``/``oo2`` at the dumped
        ports unless *terminate_visible*.
    """
    c = gf.Component()

    mux_spec_ = partial(
        mux_spec,
        bias_width=bias_width,
        bias_spacing=bias_spacing,
    )

    mux = c.add_ref(mux_spec_()).mirror_y()

    mux_length = mux.xmax - mux.xmin
    gap = 2 * taper_length + length + mux_length

    mux.move((-gap / 2, 0))

    mux2 = c.add_ref(mux_spec_()).mirror_x().mirror_y().move((gap / 2, 0))

    port_join = "o4" if small_join == cross else "o3"
    port_dump1 = "o3" if small_join == cross else "o4"
    port_dump2 = "o1" if small_join else "o2"
    port_export = "o2" if small_join else "o1"

    connect(
        mux.ports[port_join],
        mux2.ports[port_join],
        method="ata",
        add_to_component=c,
        taper_length=taper_length,
        routing_width=width,
    )

    S = [1, -1] if small_join else [-1, 1]
    for s, dev in zip(S, [mux, mux2]):
        for s2, p in zip([1 if cross else -1, 1], [port_dump1, port_dump2]):
            if terminate_visible or p == port_dump1:
                p = dev.ports[p]
                p = p.bend_by(
                    -20 * s * s2, bend=partial(bend_circular, radius=40), add_to_component=c
                )
                p.extend(10, new_width=0.1, add_to_component=c)

    for i, dev in enumerate([mux, mux2]):
        c.add_port("o" + str(i + 1), port=dev.ports[port_export])

    if not terminate_visible:
        for i, dev in enumerate([mux, mux2]):
            c.add_port("oo" + str(i + 1), port=dev.ports[port_dump2])

    return c


@gf.cell
def opo(
    mux_wg_spec=mux_rep,
    coupler_spec=mzi,
    radius=20,
    bend_width=0.8,
):
    """Resonator closing a :func:`mux_rep` on itself through ``coupler_spec``.

    The two exported mux ports are turned back on themselves with 180 degree bends and joined
    through the coupler, whose remaining ``o2``/``o3`` come out as this cell's ``o2``/``o1``.
    The mux's own dumps pass through as ``oo1``/``oo2``, so ``mux_wg_spec`` must export them --
    that is, it must not be built with ``terminate_visible``.

    Parameters
    ----------
    mux_wg_spec : callable
        Factory for the mux waveguide assembly (:func:`mux_rep` by default).
    coupler_spec : callable
        Factory for the closing coupler (:func:`~layout.devices.interferometers.mzi` by
        default).
    radius : float
        Radius, in microns, of the 180 degree bends turning the mux ports back on
        themselves.
    bend_width : float
        Waveguide width through those bends, in microns.

    Returns
    -------
    gf.Component
        Ports ``o1``/``o2`` from the coupler and ``oo1``/``oo2`` passed through from
        the mux.
    """
    c = gf.Component()

    mux = c.add_ref(mux_wg_spec())

    ports = []

    bend = gf.components.bend_euler(
        radius=radius,
        width=bend_width,
        angle=180,
        layer=Layers.wg,
    )

    for i in range(2):
        p = mux.ports["o" + str(i + 1)]

        if p.width != bend_width:
            p = p.extend(20, new_width=bend_width, add_to_component=c)

        ref = c.add_ref(bend)

        if i == 0:
            ref.mirror_x()

        ref.connect("o1", p)

        ports.append(ref.ports["o2"])

    coupler = c.add_ref(coupler_spec())

    coupler.connect("o4", ports[1], allow_width_mismatch=True)
    coupler.move((-20, 0))
    connect(
        coupler.ports["o1"],
        ports[0],
        method="ata",
        routing_width=2,
        add_to_component=c,
    )
    connect(
        coupler.ports["o4"],
        ports[1],
        method="linear",
        taper_length=20,
        add_to_component=c,
    )

    c.add_port("oo1", port=mux.ports["oo1"])
    c.add_port("oo2", port=mux.ports["oo2"])
    c.add_port("o2", port=coupler.ports["o2"])
    c.add_port("o1", port=coupler.ports["o3"])

    return c
