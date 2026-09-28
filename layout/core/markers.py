"""
Alignment, lithography-caliper and dicing markers.

Each ``*_array`` wrapper stamps one marker into all four quadrants; the
``marker_x``/``marker_y`` pair is the corner *half*-extent (so a marker lands
at every ``(+-marker_x, +-marker_y)``), while `calipermarker_array` takes the
full chip shape instead.
"""
import gdsfactory as gf
from layout.core.layers import Layers
import numpy as np


def _place_at_corners(component, cell, dx, dy):
    """Reference *cell* into *component* at the four (+-dx, +-dy) corners."""
    for x in [-1, 1]:
        for y in [-1, 1]:
            component.add_ref(cell).move((x * dx, y * dy))


@gf.cell
def marker_cross(center = (0,0), arm_length = 150, arm_width = 2, layer = Layers.globalmarker, label = None):
    """
    Creates a cross marker pattern (Looks like "+"), with an optional label

    Parameters
    ----------
    center : (float, float)
        The center position of the cross
    arm_length : float
        How long the cross arms will be
    arm_width : float
        How wide the cross arms will be
    layer : Layer
        Layer to put the cross on
    label : str, optional
        Label to put near the center of the cross (in bottom right quadrant)

    Returns
    -------
    Component
        gds factory component
    """
    C = gf.Component()
    # gf.components.shape.cross
    cross = C.add_ref(gf.components.cross(length=arm_length, width=arm_width, layer=layer))

    cross.move((center[0],center[1]))

    if label is not None:
        ref = C.add_ref(gf.components.text(label, size=10, layer=layer))
        ref.center = [center[0] + 20,center[1] -10]

    C.flatten()
    return C

@gf.cell
def marker_cross_array(marker_x = 4500, marker_y = 3300, arm_length = 150, arm_width = 0.5, layer = Layers.globalmarker, label=None):
    """Four `marker_cross` copies at the (+-marker_x, +-marker_y) corners."""
    c = gf.Component()
    _place_at_corners(
        c, marker_cross(arm_length=arm_length, arm_width=arm_width, layer=layer, label=label),
        marker_x, marker_y)
    return c

@gf.cell
def caliperarm(angle=0, num_notches=10, notch_width=1, layer1=Layers.label, layer2=Layers.globalmarker):
    """
    Creates lithography calipers

    Parameters
    ----------
    angle : float
        Degrees to rotate (in degrees, not radians)
    num_notches : int
        How many rectangle pairs on each side of the middle pair are generated
    notch_width : float
        Width of each notch rectangle
    layer1 : Layer
        Layer for the inner notches
    layer2 : Layer
        Layer for the outer notches

    Returns
    -------
    Component
        gds factory component
    """
    c = gf.Component()

    c << gf.components.litho_calipers(
        notch_size = [notch_width,notch_width*5],
        notch_spacing = 5,
        num_notches =  num_notches,
        offset_per_notch = 0.1,
        row_spacing = notch_width*.5,
        layer1 = layer1,
        layer2 = layer2
    )

    c.rotate(angle)
    return c

@gf.cell
def calipermarker(
    arm_length=100,
    arm_width=2,
    num_notches=None,
    layer1=Layers.label,
    layer2=Layers.globalmarker,
    center_square_size=3,
):
    """
    Creates a caliper marker
    It has lithography calipers and a few other markers

    Parameters
    ----------
    arm_length : float
        Length of cross arm
    arm_width : float
        Width of cross arm
    num_notches : int
        How many rectangle pairs on each side of the middle pair are generated
    layer1 : Layer
        Layer for the inner notches
    layer2 : Layer
        Layer for the outer notches

    Returns
    -------
    Component
        gds factory component
    """
    c = gf.Component()

    if num_notches is None:
        num_notches = int(arm_length / arm_width / 4)-1

    if layer2 is not None:
        for i in range(4):
            ang = -90*i
            arm = c.add_ref(caliperarm(num_notches=num_notches, notch_width=arm_width, layer1=layer1, layer2=layer2))
            arm.move((-arm.center[0], 0))
            arm.rotate(ang)
            arm.move((-arm_length*np.sin(i*np.pi/2), -arm_length*np.cos(i*np.pi/2)))

    # Add the cross thing with the squares in the middle, "marker3"
    r = c << gf.components.rectangle(size=(arm_length - 5, arm_width), centered=True, layer=layer1)
    r.move([5+(arm_length - 5)/2, 0])
    r = c << gf.components.rectangle(size=(arm_length - 5, arm_width), centered=True, layer=layer1)
    r.move([-5-(arm_length - 5)/2, 0])
    r = c << gf.components.rectangle(size=(arm_width, arm_length - 5), centered=True, layer=layer1)
    r.move([0, 5+(arm_length - 5)/2])
    r = c << gf.components.rectangle(size=(arm_width, arm_length - 5), centered=True, layer=layer1)
    r.move([0, -5-(arm_length - 5)/2])

    # Preserve the original square centers at (+/-1.5, +/-1.5). Increasing
    # center_square_size expands each square about its own fixed center rather
    # than moving the two squares farther away from the marker origin.
    square_offset = 1.5
    r = c << gf.components.rectangle(
        size=(center_square_size, center_square_size),
        centered=True,
        layer=layer1,
    )
    r.move([square_offset, square_offset])

    r = c << gf.components.rectangle(
        size=(center_square_size, center_square_size),
        centered=True,
        layer=layer1,
    )
    r.move([-square_offset, -square_offset])

    # idk the layer
    c.add_port(name = 'center_down', center = [0.0, 0.0], width = 1, orientation = -90, layer=layer1)
    c.add_port(name = 'center_up', center = [0.0, 0.0], width = 1, orientation = 90, layer=layer1)
    return c

@gf.cell
def calipermarker_array(
    chip_shape=(4500, 3300),
    arm_length=150,
    arm_width=2,
    num_notches=None,
    layer1=Layers.label,
    layer2=Layers.globalmarker,
    center_square_size=3,
):
    """Four `calipermarker` copies at the chip corners (+-chip_shape/2)."""
    c = gf.Component()

    _place_at_corners(
        c,
        calipermarker(
            arm_length=arm_length,
            arm_width=arm_width,
            num_notches=num_notches,
            layer1=layer1,
            layer2=layer2,
            center_square_size=center_square_size,
        ),
        chip_shape[0]/2, chip_shape[1]/2)

    # idk the layer
    c.add_port(name = 'center_down', center = [0.0, 0.0], width = 1, orientation = -90, layer=layer1)
    c.add_port(name = 'center_up', center = [0.0, 0.0], width = 1, orientation = 90, layer=layer1)

    return c

@gf.cell
def recframe(arm_width = 2,square_size=50, layer1=Layers.globalmarker):
    """Hollow square frame of outer size ``square_size`` and border ``arm_width``."""
    D1 = gf.Component()
    D1 << gf.components.rectangle(size = (square_size, square_size), layer=layer1)

    # Centre the cutout inside D1 so the frame border is uniform on all sides.
    D2 = gf.Component()
    (D2 << gf.components.rectangle(
        size = (square_size-2*arm_width, square_size-2*arm_width), layer=layer1
    )).move((arm_width, arm_width))

    return gf.boolean(A = D1, B = D2, operation = 'not', layer=layer1)

@gf.cell
def DLalignmarker(center = (0,0), arm_length = 150, layer1=Layers.label, layer2=Layers.globalmarker):
    """
    Creates a "DL" marker

    A box-in-box vernier: a cross plus 2x2 grids of `recframe` outlines on
    ``layer1``, and 2x2 grids of solid squares on ``layer2`` at an inner and
    an outer pitch, so the two lithography steps can be read against each
    other by eye.

    TODO: I need to fix this function, I turned it into a mess (but it works fine)

    Parameters
    ----------
    center : (float, float)
        The center position of the marker
    arm_length : float
        Length of cross arm
    layer1 : Layer
        Layer 1
    layer2 : Layer
        Layer 2

    Returns
    -------
    Component
        gds factory component
    """
    arm_width = arm_length/30
    square_size=arm_length/3

    D = gf.Component()
    D << gf.components.cross(length = arm_length*2, width = arm_width, layer = layer1)

    device_list1 = []
    for _ in [1, 2, 3, 4]:
        D2 = gf.components.rectangle(size = (square_size, square_size), layer = layer2)
        device_list1.append(D2)
    G = gf.grid(device_list1,
                spacing = (arm_length/2,arm_length/2),
                shape = (2,2),
                align_x = 'x',
                align_y = 'y')
    # G.center = (0,0)

    D << G

    device_list2 = []
    for _ in [1, 2, 3, 4]:
        D3 = recframe(arm_width = arm_width,square_size=square_size+4*arm_width, layer1= layer1)
        device_list2.append(D3)
    G2 = gf.grid(device_list2,
                spacing = ((arm_length)/2-arm_width*4,(arm_length)/2-arm_width*4),
                shape = (2,2),
                align_x = 'center',
                align_y = 'center')
    # G2.center = (0,0)
    D<<G2

    device_list1 = []
    a1=0.75
    for _ in [1, 2, 3, 4]:
        D4 = gf.components.shapes.rectangle(size = (square_size-a1*arm_width, square_size-a1*arm_width), layer = layer2)
        device_list1.append(D4)
    G3 = gf.grid(device_list1,
                spacing = ((arm_length-(square_size-a1*arm_width))*2,(arm_length-(square_size-a1*arm_width))*2),
                shape = (2,2),
                align_x = 'center',
                align_y = 'center')
    # G3.center = (0,0)
    D<<G3
    D.center = (center[0],center[1])
    # D.flatten(single_layer = layer)
    return D

@gf.cell
def DLalignmarker_array(marker_x = 4500, marker_y = 3300, arm_length = 150, layer1=Layers.label, layer2=Layers.globalmarker):
    """Four `DLalignmarker` copies at the (+-marker_x, +-marker_y) corners."""
    D = gf.Component()
    _place_at_corners(
        D, DLalignmarker(arm_length=arm_length, layer1=layer1, layer2=layer2),
        marker_x, marker_y)

    D.add_port(name = 'center_down', center = [0.0, 0.0], width = 1, orientation = -90, layer=layer1)
    D.add_port(name = 'center_up', center = [0.0, 0.0], width = 1, orientation = 90, layer=layer1)

    return D

@gf.cell
def marker_square_array(marker_x, marker_y, size, layer):
    """Four centered squares at the (+-marker_x, +-marker_y) corners."""
    c = gf.Component()
    _place_at_corners(
        c, gf.components.rectangle(size=(size, size), centered=True, layer=layer),
        marker_x, marker_y)
    return c

@gf.cell
def marker_ebl(chip_shape=(40000, 8000), facet_length1=1000):
    """
    Creates alignment markers

    The default parameters are based on YFAv7_250413_AsymAMPMPMDC_WG30cm_v2

    Parameters
    ----------
    chip_shape : (float, float)
        The shape of the chip (x-length, y-length)
    facet_length1 : float
        Length of the facet

    Returns
    -------
    Component
        gds factory component
    """
    c = gf.Component()

    marker_outline_x = chip_shape[0]/2+500
    marker_outline_y = chip_shape[1]/2+facet_length1/2

    c.add_ref(marker_cross_array(marker_x = chip_shape[0]/2 + 25, marker_y = chip_shape[1]/2, layer = Layers.wg, label="dice"))
    c.add_ref(marker_cross_array(marker_x = marker_outline_x, marker_y = marker_outline_y, layer = Layers.wg, label="out"))

    c.flatten()

    return c
