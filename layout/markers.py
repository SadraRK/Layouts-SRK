"""
All kinds of device markers

The array function can probably be generalized
"""
import gdsfactory as gf
from .base.layers import Layers

# Potentially add this because there are so many default parameters
# class MARKER_DEFAULTS():
#     marker_x: 1000

def marker_cross(center = (0,0), arm_length = 150, arm_width = 2, layer = Layers.globalmarker, label = None):
    """
    Creates a cross marker pattern (Looks like "+"), with an optional label

    Parameters
    ----------
    center : (?,?)
        The center position of the cross
    arm_length : ?
        How long the cross arms will be
    arm_width : ?
        How wide the cross arms will be
    layer : Layer
        Layer to put the cross on
    label : str
        Label to put near the center of the cross (in bottom right quadrant)

    Returns
    -------
    Component
        gds factory component
    """
    C = gf.Component()
    C << gf.components.shapes.cross(length=arm_length, width=arm_width, layer=layer)
    
    C.center = (center[0],center[1])
        
    if (label != None):
        label = C.add_ref(gf.components.text(label, size=10, layer=layer))
        label.center = [center[0] + 20,center[1] -10]

    C.flatten()
    return C

def marker_cross_array(marker_x = 4500, marker_y = 3300, arm_length = 150, arm_width = 0.5, layer = Layers.globalmarker, label=None):
    c = gf.Component()

    # This center marker isn't really needed(?)
    # c.add_ref(marker_cross())
    
    c.add_ref(marker_cross(center = (marker_x,marker_y), arm_length=arm_length, arm_width=arm_width, layer = layer, label=label))
    c.add_ref(marker_cross(center = (-marker_x,marker_y), arm_length=arm_length, arm_width=arm_width, layer = layer, label=label))
    c.add_ref(marker_cross(center = (-marker_x,-marker_y), arm_length=arm_length, arm_width=arm_width, layer = layer, label=label))
    c.add_ref(marker_cross(center = (marker_x,-marker_y), arm_length=arm_length, arm_width=arm_width, layer = layer, label=label))
    
    return c

def caliperarm(center = (0,0),angle=0, num_notches = 10, layer1= 1, layer2=2):
    """
    Creates lithography calipers

    Parameters
    ----------
    center : (?,?)
        The center position of the calipers
    angle : ?
        Degrees to rotate (in degrees, not radians)
    num_notches : ?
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
    center = center

    calipers = c << gf.components.litho_calipers(
        notch_size = [1,5],
        notch_spacing = 5,
        num_notches =  num_notches,
        offset_per_notch = 0.1,
        row_spacing = 0,
        layer1 = layer1,
        layer2 = layer2)
    
    c.rotate(angle) 
    c.center = (center[0],center[1])
    return c

def calipermarker(center = (0,0),arm_length=100, arm_width=2, num_notches=15, layer1=1, layer2=2):
    """
    Creates a caliper marker
    It has lithography calipers and a few other markers

    Parameters
    ----------
    center : (?,?)
        The center position of the marker
    arm_length : ?
        Length of cross arm
    arm_width : ?
        Length of cross width
    num_notches : ?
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
    c.add_ref(caliperarm(center = (-arm_length,0),angle=-90, num_notches = num_notches, layer1= layer1, layer2=layer2))
    c.add_ref(caliperarm(center = (0,arm_length),angle=180, num_notches = num_notches, layer1= layer1, layer2=layer2))
    c.add_ref(caliperarm(center = (arm_length,0),angle=90, num_notches = num_notches, layer1= layer1, layer2=layer2))
    c.add_ref(caliperarm(center = (0,-arm_length),angle=0, num_notches = num_notches, layer1= layer1, layer2=layer2))

    # Add the cross thing with the squares in the middle, "marker3"
    m3 = gf.Component()
    r = c << gf.components.shapes.rectangle(size=(arm_length - 5, arm_width), centered=True, layer=layer1)
    r.move([5+(arm_length - 5)/2, 0])
    r = c << gf.components.shapes.rectangle(size=(arm_length - 5, arm_width), centered=True, layer=layer1)
    r.move([-5-(arm_length - 5)/2, 0])
    r = c << gf.components.shapes.rectangle(size=(arm_width, arm_length - 5), centered=True, layer=layer1)
    r.move([0, 5+(arm_length - 5)/2])
    r = c << gf.components.shapes.rectangle(size=(arm_width, arm_length - 5), centered=True, layer=layer1)
    r.move([0, -5-(arm_length - 5)/2])

    r = c << gf.components.shapes.rectangle(size=(3,3), centered=True, layer=layer1)
    r.move([1.5, 1.5])

    r = c << gf.components.shapes.rectangle(size=(3,3), centered=True, layer=layer1)
    r.move([-1.5, -1.5])

    c.center = (center[0],center[1])
    # idk the layer
    c.add_port(name = 'center_down', center = [0.0, 0.0], width = 1, orientation = -90, layer=layer1)
    c.add_port(name = 'center_up', center = [0.0, 0.0], width = 1, orientation = 90, layer=layer1)
    return c

def calipermarker_array(marker_x = 4500, marker_y = 3300, arm_length = 150, arm_width=2, num_notches=15, layer1= 1, layer2=2):
    c = gf.Component()
    
    c.add_ref(calipermarker(center = (marker_x,marker_y), arm_length = arm_length, arm_width=arm_width, num_notches=num_notches, layer1= layer1, layer2=layer2))
    c.add_ref(calipermarker(center = (marker_x,-marker_y), arm_length = arm_length, arm_width=arm_width, num_notches=num_notches, layer1= layer1, layer2=layer2))
    c.add_ref(calipermarker(center = (-marker_x,marker_y), arm_length = arm_length, arm_width=arm_width, num_notches=num_notches, layer1= layer1, layer2=layer2))
    c.add_ref(calipermarker(center = (-marker_x,-marker_y), arm_length = arm_length, arm_width=arm_width, num_notches=num_notches, layer1= layer1, layer2=layer2))
 
    # idk the layer
    c.add_port(name = 'center_down', center = [0.0, 0.0], width = 1, orientation = -90, layer=layer1)
    c.add_port(name = 'center_up', center = [0.0, 0.0], width = 1, orientation = 90, layer=layer1)
 
    return c

def recframe(arm_width = 2,square_size=50, layer1= 2):
    NOT1 = gf.Component()

    D1 = gf.Component()
    D1 << gf.components.shapes.rectangle(size = (square_size, square_size), layer=Layers.label)
    D1.center = (0,0)
    D2 = gf.Component()
    D2 << gf.components.shapes.rectangle(size = (square_size-2*arm_width, square_size-2*arm_width), layer=Layers.label)
    D2.center = (0,0)
    NOT1 = gf.boolean(A = D1, B = D2, operation = 'not', layer=Layers.label)
    NOT1.center = (0,0)
    return NOT1

def DLalignmarker(center = (0,0), arm_length = 150, layer1=Layers.label, layer2=Layers.globalmarker):
    """
    Creates a "DL" marker

    TODO: I need to fix this function, I turned it into a mess (but it works fine)

    Parameters
    ----------
    center : (?,?)
        The center position of the marker
    arm_length : ?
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
    # TODO: What is this ???
    center = center
    arm_length = arm_length
    arm_width = arm_length/30
    square_size=arm_length/3

    D = gf.Component()
    D << gf.components.shapes.cross(length = arm_length*2, width = arm_width, layer = layer1)

    D2 = gf.Component()
    device_list1 = []
    for num_i in [1, 2, 3, 4]:
        D2 = gf.components.shapes.rectangle(size = (square_size, square_size), layer = layer2)
        device_list1.append(D2)
    G = gf.grid(device_list1,
                spacing = (arm_length/2,arm_length/2),
                shape = (2,2),
                align_x = 'center',
                align_y = 'center')
    G.center = (0,0)
    
    D << G

    D3 = gf.Component()
    device_list2 = []
    for num_i in [1, 2, 3, 4]:
        D3 = recframe(arm_width = arm_width,square_size=square_size+4*arm_width, layer1= layer1)
        device_list2.append(D3)
    G2 = gf.grid(device_list2,
                spacing = ((arm_length)/2-arm_width*4,(arm_length)/2-arm_width*4),
                shape = (2,2),
                align_x = 'center',
                align_y = 'center')
    G2.center = (0,0)
    D<<G2

    D4 = gf.Component()
    device_list1 = []
    a1=0.75
    for num_i in [1, 2, 3, 4]:
        D4 = gf.components.shapes.rectangle(size = (square_size-a1*arm_width, square_size-a1*arm_width), layer = layer2)
        device_list1.append(D4)
    G3 = gf.grid(device_list1,
                spacing = ((arm_length-(square_size-a1*arm_width))*2,(arm_length-(square_size-a1*arm_width))*2),
                shape = (2,2),
                align_x = 'center',
                align_y = 'center')
    G3.center = (0,0)
    D<<G3
    # qp(D)
    D.center = (center[0],center[1])
    # D.flatten(single_layer = layer)
    return D

def DLalignmarker_array(marker_x = 4500, marker_y = 3300, arm_length = 150, layer1=Layers.label, layer2=Layers.globalmarker):
    D = gf.Component()
    
    D.add_ref(DLalignmarker(center = (marker_x,marker_y), arm_length = arm_length, layer1= layer1, layer2=layer2))
    D.add_ref(DLalignmarker(center = (marker_x,-marker_y), arm_length = arm_length, layer1= layer1, layer2=layer2))
    D.add_ref(DLalignmarker(center = (-marker_x,marker_y), arm_length = arm_length, layer1= layer1, layer2=layer2))
    D.add_ref(DLalignmarker(center = (-marker_x,-marker_y), arm_length = arm_length, layer1= layer1, layer2=layer2))
    
    D.add_port(name = 'center_down', center = [0.0, 0.0], width = 1, orientation = -90, layer=layer1)
    D.add_port(name = 'center_up', center = [0.0, 0.0], width = 1, orientation = 90, layer=layer1)
    
    return D

def marker_square_array(marker_x, marker_y, size, layer):
    c = gf.Component()
    
    r1 = gf.Component()
    r1 << gf.components.rectangle(size=(size, size), centered=True, layer=layer)
    r1.center=(marker_x, marker_y)

    r2 = gf.Component()
    r2 << gf.components.rectangle(size=(size, size), centered=True, layer=layer)
    r2.center=(marker_x, -marker_y)

    r3 = gf.Component()
    r3 << gf.components.rectangle(size=(size, size), centered=True, layer=layer)
    r3.center=(-marker_x, marker_y)

    r4 = gf.Component()
    r4 << gf.components.rectangle(size=(size, size), centered=True, layer=layer)
    r4.center=(-marker_x, -marker_y)

    c << r1
    c << r2
    c << r3
    c << r4

    return c

def marker_ebl(chip_sizex=40000, chip_sizey=8000, face_length1=1000):
    """
    Creates alignment markers

    The default parameters are based of YFAv7_250413_AsymAMPMPMDC_WG30cm_v2

    Parameters
    ----------
    chip_sizex : ?
        x-length of the chip
    chip_sizey : ?
        y-length of the chip
    face_length1 : ?
        Length of the facet

    Returns
    -------
    Component
        gds factory component
    """
    layer_PM = Layers.wg

    c = gf.Component()

    marker_dice_x = chip_sizex/2-1000
    marker_dice_y = chip_sizey/2-facet_length1/2

    marker1_x = 17100
    marker1_y = 1800


    marker2_x = marker1_x - 200
    marker2_y = marker1_y - 150

    marker3_y = marker2_y - 150
    marker4_y = marker3_y - 150
    marker5_y = marker1_y + 150

    marker3_x = marker2_x - 200
    marker4_x = marker3_x - 150

    c.add_ref(marker_cross_array(marker_x = chip_sizex/2, marker_y = chip_sizey/2, layer = Layers.label, label="dice"))
    c.add_ref(marker_cross_array(marker_x = marker_dice_x, marker_y = marker_dice_y, layer = Layers.label, label="dice"))

    c.add_ref(marker_square_array(marker_x=marker1_x, marker_y=marker1_y, size=20, layer=layer_PM))
    c.add_ref(marker_square_array(marker_x=marker2_x, marker_y=marker1_y, size=10, layer=layer_PM))
    c.add_ref(marker_cross_array(marker_x = marker1_x, marker_y = marker3_y,arm_length = 100, arm_width = 5, layer = layer_PM))
    c.add_ref(marker_cross_array(marker_x = marker2_x, marker_y = marker3_y,arm_length = 100, arm_width = 2, layer = layer_PM))

    c.add_ref(marker_square_array(marker_x=marker3_x, marker_y=marker1_y, size=20, layer=Layers.wg))
    c.add_ref(marker_square_array(marker_x=marker4_x, marker_y=marker1_y, size=10, layer=Layers.wg))
    c.add_ref(marker_cross_array(marker_x = marker3_x, marker_y = marker2_y,arm_length = 100, arm_width = 5, layer = Layers.wg))
    c.add_ref(marker_cross_array(marker_x = marker4_x, marker_y = marker2_y,arm_length = 100, arm_width = 2, layer = Layers.wg))
    c.add_ref(marker_square_array(marker_x = (marker1_x+marker2_x)/2, marker_y = (marker1_y+marker3_y)/2, size=450, layer=Layers.shield))

    c.add_ref(calipermarker_array(marker_x = marker1_x, marker_y = marker2_y, arm_length = 50, arm_width=2, num_notches=7, layer1= layer_PM, layer2=Layers.aligncheck))
    c.add_ref(DLalignmarker_array(marker_x = marker2_x, marker_y = marker2_y, arm_length = 40, layer1= layer_PM, layer2=Layers.aligncheck))
    c.move([0,800])
    c.flatten()

    return c