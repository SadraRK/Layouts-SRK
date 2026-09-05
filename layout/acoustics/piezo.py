""" 
Building block transducers and resonators for SAW/BAW piezoelectrics
Various interdigitated transducer topologies, routing for probing/wirebonding

"""

import numpy as np
from functools import partial

import gdsfactory as gf

from layout.core.layers import Layers

from layout.electrooptics.rf import get_rf_crosssection
from layout.electrooptics.rf import coplanar_pads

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
    """Interdigitated transducer (IDT) fingers sized from *pitch* and the duty factor,
    with electrical ports on top and bottom for routing to pads.

    Parameters
    ----------
    length : float
        IDT aperture, in microns.
    pitch : float
        Finger edge-to-edge pitch, in microns -- half the acoustic wavelength.
    n_cell : int
        Number of finger cells (2 fingers per cell).
    duty : float
        Duty cycle of metal to non-metal.
    bus_w : float
        Width of the mini busline the ports connect to, in microns.
    round_corner : bool
        Round the finger ends for the E field.
    bus_gap : float
        Gap between the fingers and the busline, in microns.
    layer : LayerSpec
        Layer for the fingers and busline.

    Returns
    -------
    gf.Component
        Electrical ports ``e1``, ``e2`` for routing and extent ports ``a1``, ``a2``
        for positioning reflectors etc.
    """
    c = gf.Component()

    # ind. elec. 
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

    ## Electrical ports
    p0 = c.add_port('e1', port=minibus_l["e4"])
    p1 = c.add_port('e2', port=minibus_h["e2"])

    p2 = c.add_port(
        name='a1',
        width=ap,
        center=(0, (ap)/2),
        orientation=180,
        layer=layer
    )

    p3 = c.add_port(
            name='a2',
            width=ap,
            center=(width, (ap)/2),
            orientation=0,
            layer=layer
        )
    # c.draw_ports()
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
        Finger edge-to-edge pitch, in microns -- half the acoustic wavelength.
    n_cell : int
        Number of finger cells (2 fingers per cell).
    duty : float
        Duty cycle of metal to non-metal.
    bus_w : float
        Width of the mini busline the ports connect to, in microns.
    layer : LayerSpec
        Layer for the fingers and busline.
    """
    c = gf.Component()
    # Ian comment: another way to do this is saw_reflect_standard(idt_spec=idt_standard)
    # and then pass different arguments within the idt_spec using partial(idt_standard, duty=0.5, ...) etc.
    # That way, the functions for complicated devices don't contain the individual details of each building block.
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
        Round the finger ends for the E field.
    bus_gap : float
        Gap between the fingers and the busline, in microns.
    layer : LayerSpec
        Layer for the fingers and busline.

    Returns
    -------
    gf.Component
        Electrical ports ``e1``, ``e2`` for routing and extent port ``a1`` for
        positioning reflectors etc.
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

    ## Electrical ports
    p0 = c.add_port('e1', port=minibus_l["e4"])
    p1 = c.add_port('e2', port=minibus_h["e2"])

    p2 = c.add_port(
        name='a1',
        width=ap,
        center=(0, (ap)/2),
        orientation=180,
        layer=layer
    )

    return c
