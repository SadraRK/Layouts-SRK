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


def idt_standard(
        length, # length of the IDT, also called aperture 
        pitch, # in microns - idt edge to edge, same as acoustic wavelength/2
        n_cell, # number of cells (2 idt)
        duty: float = 0.5, # Duty cylce of the metal to non-metal
        bus_w: float = 4, # width of mini busline, which the ports are connected to
        round_corner: bool = True, # rounds IDT finger ends for E field
        bus_gap: float = 2, # Gap between IDT fingers and the busline, um
        layer = Layers.metal1 # Which layer to use
):
    """ Generates IDT fingers with a given dimension determined by 
    pitch and the duty factor. Electrical ports on top and bottom
    for further connection to pads
    
    Output ports: 
    p0, p1 - electrical ports to connect to routing
    p2, p3 - extent ports - for positioning reflectors etc.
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


def saw_reflect_standard(
        length, # length of the IDT, also called aperture 
        pitch, # in microns - idt edge to edge, same as acoustic wavelength/2
        n_cell, # number of cells (2 idt)
        duty: float = 0.5, # Duty cylce of the metal to non-metal
        bus_w: float = 4, # width of mini busline, which the ports are connected to
        layer = Layers.metal1 # Which layer to use
):
    """ Reflectors to form SAW cavities. Defaulty to 50% duty cylce"""
    c = gf.Component()
    a = (idt_standard(length=length, duty=duty, pitch=pitch, n_cell=n_cell, bus_w=bus_w, bus_gap=0, layer=layer))
    c.add_ref(a)
    c.add_ports(a)
    return c

def spudt_idt(
        length, # length of the IDT, also called aperture 
        period, # in microns - full period (acoustic wavelength)
        n_cell, # number of cells
        bus_w: float = 2, # width of mini busline, which the ports are connected to
        round_corner: bool = True, # rounds IDT finger ends for E field
        bus_gap: float = 2, # Gap between IDT fingers and the busline, um
        layer = Layers.metal1 # Which layer to use
):
    """ Single phase unidirectional transducer (SPUDT) layout
        Used in piezoelectric delay lines, reducing backward traveling
        waves through the introduction of reflection centers

        These use a smaller feature size than normal IDTs at the same
        frequency. 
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
