"""
Interdigitated transducers for SAW/BAW piezoelectric devices.

:func:`idt_standard` is a standard interdigitated transducer (IDT); :func:`saw_reflect_standard`
reuses it with the coupling gap closed to build a SAW reflector, and :func:`spudt_idt` is a
single-phase unidirectional transducer (SPUDT) layout.
"""


import gdsfactory as gf

from layout.core.layers import Layers


@gf.cell
def idt_standard(
        length,
        pitch,
        n_cell,
        duty: float = 0.5,
        bus_w: float = 4,
        round_corner: bool = True,
        bus_gap: float = 2,
        layer = Layers.metal1
):
    """Interdigitated transducer (IDT) fingers sized from ``pitch`` and the duty factor.

    Parameters
    ----------
    length : float
        IDT aperture, in microns.
    pitch : float
        Finger center-to-center pitch, in microns -- half the acoustic wavelength.
    n_cell : int
        Number of finger cells (2 fingers per cell).
    duty : float
        Duty cycle of metal to non-metal.
    bus_w : float
        Width of the mini busline the ports connect to, in microns.
    round_corner : bool
        Accepted but unused; the finger ends are drawn square.
    bus_gap : float
        Clearance from each finger's tip to the opposite busline, in microns; a finger
        runs continuously into its own.
    layer : LayerSpec
        Layer for the fingers and busline.

    Returns
    -------
    gf.Component
        Electrical ports ``e1``, ``e2`` for routing and ``a1``, ``a2`` marking the
        aperture at each end, ``length + 2 * bus_gap`` wide, so landing one on a
        reflector's takes ``allow_width_mismatch``.
    """
    c = gf.Component()

    # one electrode finger
    r = gf.components.rectangle(size=(duty*pitch, length+bus_gap), layer=layer)

    # odd fingers
    c.add_ref(
        r, columns=n_cell, rows=1, column_pitch=2*pitch, row_pitch=0
        )
    # even fingers
    c.add_ref(
            r, columns=n_cell, rows=1, column_pitch=2*pitch, row_pitch=0
            ).move((pitch,bus_gap))

    width = 2*pitch*n_cell-(1-duty)*pitch
    ap = length+2*bus_gap

    minibus_l = c << gf.components.rectangle(size=(width, bus_w), layer=layer)
    minibus_h = c << gf.components.rectangle(size=(width, bus_w), layer=layer)
    minibus_l.move((0, -bus_w))
    minibus_h.move((0, ap))

    # Electrical ports
    c.add_port('e1', port=minibus_l["e4"])
    c.add_port('e2', port=minibus_h["e2"])

    c.add_port(
        name='a1',
        width=ap,
        center=(0, (ap)/2),
        orientation=180,
        layer=layer
    )

    c.add_port(
            name='a2',
            width=ap,
            center=(width, (ap)/2),
            orientation=0,
            layer=layer
        )
    return c


@gf.cell
def saw_reflect_standard(
        length,
        pitch,
        n_cell,
        duty: float = 0.5,
        bus_w: float = 4,
        layer = Layers.metal1
):
    """Reflectors to form SAW cavities, defaulting to a 50% duty cycle.

    Parameters
    ----------
    length : float
        Reflector aperture, in microns.
    pitch : float
        Finger center-to-center pitch, in microns -- half the acoustic wavelength.
    n_cell : int
        Number of finger cells (2 fingers per cell).
    duty : float
        Duty cycle of metal to non-metal.
    bus_w : float
        Width of the mini busline the ports connect to, in microns.
    layer : LayerSpec
        Layer for the fingers and busline.

    Returns
    -------
    gf.Component
        Electrical ports ``e1``, ``e2`` and aperture ports ``a1``, ``a2``, inherited from
        :func:`idt_standard` at ``bus_gap=0`` and so ``length`` wide.
    """
    c = gf.Component()
    # Built from idt_standard with the coupling gap closed to zero.
    a = (idt_standard(length=length, duty=duty, pitch=pitch, n_cell=n_cell, bus_w=bus_w, bus_gap=0, layer=layer))
    c.add_ref(a)
    c.add_ports(a)
    return c


@gf.cell
def spudt_idt(
        length,
        period,
        n_cell,
        bus_w: float = 2,
        round_corner: bool = True,
        bus_gap: float = 2,
        layer = Layers.metal1
):
    """Single phase unidirectional transducer (SPUDT) layout.

    Used in piezoelectric delay lines, reducing backward traveling waves through the
    introduction of reflection centers. Uses a smaller feature size than a standard IDT
    at the same frequency.

    Parameters
    ----------
    length : float
        IDT aperture, in microns.
    period : float
        Full period, in microns -- the acoustic wavelength.
    n_cell : int
        Number of finger cells.
    bus_w : float
        Width of the mini busline the ports connect to, in microns.
    round_corner : bool
        Accepted but unused; the finger ends are drawn square.
    bus_gap : float
        Clearance from each finger's tip to the opposite busline, in microns; a finger
        runs continuously into its own.
    layer : LayerSpec
        Layer for the fingers and busline.

    Returns
    -------
    gf.Component
        Electrical ports ``e1``, ``e2`` for routing and ``a1`` marking the aperture at
        the west end, ``length + 2 * bus_gap`` wide.
    """
    c = gf.Component()
    sc = gf.Component()
    r1 = gf.components.rectangle(size=(period/8, length+bus_gap), layer=layer)
    r2 = gf.components.rectangle(size=(2*period/8, length+bus_gap), layer=layer)

    sc.add_ref(r1)
    sc.add_ref(r1).move((period/4,bus_gap))
    sc.add_ref(r2).move((9*period/16, 0))

    c.add_ref(sc, columns=n_cell, column_pitch=period)

    width = n_cell*period
    ap = length+2*bus_gap
    minibus_h = c << gf.components.rectangle(size=(width, bus_w), layer=layer)
    minibus_l = c << gf.components.rectangle(size=(width, bus_w), layer=layer)
    minibus_l.move((0,-bus_w))
    minibus_h.move((0, ap))

    # Electrical ports
    c.add_port('e1', port=minibus_l["e4"])
    c.add_port('e2', port=minibus_h["e2"])

    c.add_port(
        name='a1',
        width=ap,
        center=(0, (ap)/2),
        orientation=180,
        layer=layer
    )

    return c
