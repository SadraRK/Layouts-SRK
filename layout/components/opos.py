"""Optical parametric oscillator assemblies built around a back-to-back wavelength mux."""

from functools import partial

import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.routing import connect, bend_circular

from layout.components.pdk import load_component
from layout.components.interferometers import mzi


mux_spec = partial(
    load_component,
    "ln600/etch300/cladSiO2/",
    "mux_780+1550nm_adiabatic.json",
    bias_width=0,
)

@gf.cell
def mux_rep(
    mux_spec=mux_spec,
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

    The mux is numbered the photonicspipeline way -- ``o1``/``o3`` on the lower guide, ``o1``/
    ``o2`` west -- so the join is one of the two east ports and the export one of the two west
    ports. ``small_join`` picks the exported guide (``o1`` lower, ``o2`` upper); ``cross``
    joins on the *other* guide from it, and the remaining east port is dumped.

    A dumped east port is always bent away into a radiating taper. The unused west port comes
    out as ``oo1``/``oo2`` instead, unless ``terminate_visible`` radiates it away too.
    """
    c = gf.Component()

    mux_spec_ = partial(
        mux_spec,
        bias_width=bias_width,
        bias_spacing=bias_spacing,
    )

    mux = c.add_ref(
        mux_spec_()
    ).mirror_y()

    mux_length = mux.xmax - mux.xmin
    gap = 2*taper_length + length + mux_length

    mux.move((-gap/2, 0))

    mux2 = c.add_ref(
        mux_spec_()
    ).mirror_x().mirror_y().move((gap/2, 0))

    port_join = "o3" if small_join == cross else "o4"
    port_dump1 = "o4" if small_join == cross else "o3"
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
                p = p.bend_by(-20*s*s2, bend=partial(bend_circular, radius=40), add_to_component=c)
                p.extend(10, new_width=.1, add_to_component=c)


    for i, dev in enumerate([mux, mux2]):
        c.add_port("o" + str(i+1), port=dev.ports[port_export])

    if not terminate_visible:
        for i, dev in enumerate([mux, mux2]):
            c.add_port("oo" + str(i+1), port=dev.ports[port_dump2])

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
    """
    c = gf.Component()

    # Baseline: PPLN wg + mux
    mux = c.add_ref(
        mux_wg_spec()
    )

    ports = []

    bend = gf.components.bend_euler(
        radius=radius,
        width=bend_width,
        angle=180,
        layer=Layers.wg,
    )

    for i in range(2):
        p = mux.ports["o" + str(i+1)]

        if p.width != bend_width:
            p = p.extend(20, new_width=bend_width, add_to_component=c)

        ref = c.add_ref(bend)

        if i == 0:
            ref.mirror_x()

        ref.connect("o1", p)

        ports.append(ref.ports["o2"])

    # Extra: coupler port
    coupler = c.add_ref(
        coupler_spec()
    )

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
        routing_width=2,
        taper_length=20,
        add_to_component=c,
    )

    c.add_port("oo1", port=mux.ports["oo1"])
    c.add_port("oo2", port=mux.ports["oo2"])
    c.add_port("o2", port=coupler.ports["o2"])
    c.add_port("o1", port=coupler.ports["o3"])

    return c
