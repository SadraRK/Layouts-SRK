# -*- coding: utf-8 -*-
"""
Created on Wed Apr 27 2023

@author: Chunho Lee
"""
#%%
from __future__ import division, print_function, absolute_import
import numpy as np
from numpy import sqrt, pi, cos, sin, log, exp, sinh
from phidl import Device, Layer, LayerSet, device_layout, Path, CrossSection, Device
from phidl import quickplot as qp
import phidl.geometry as pg
import phidl.routing as pr
import phidl.utilities as pu
import phidl.path as pp
from phidl import quickplot as qp
import bezier
import math

from Chunho_lib_111723_airsuspended import *
from Chunho_lib_111723_electrodes import *
from Chunho_lib_111723_heaters import *
from Chunho_lib_111723_markers import *
from Chunho_lib_111723_crosssections import *

# from Chunho_lib_072023_waveguides import *

#%%
### Structures
#def path(path_w = 1, path_len = 10, layer= 3, orientation = 0):
#def tmp_port(center = [0,0], width = 1, orientation = 0):
#def taper_wg(width1 = 0.8, width2 = 2, length = 300, layer = 3, taper_marker = True, layer_label = 2):
#def coupler_straight(width = 0.8, length = 200, radius = 166, layer = 2):
#def coupler_straight_U(width = 0.8, length = 200, radius = 166, layer = 2):
#def bezier_turn(width = 1.2, x_shift = 200, y_shift = 200, r0_ctl = 150, layer = 3, ratio = [0.0, 1.0]):
#def ring_sq(width = 1.2, ring_x_len = 500, ring_y_len = 50, x_shift = 80, y_shift = 80, r0_ctl = 60, layer = 4):
#def coupler_ring_sq(width = 1.2, coup_len = 50, feed_len = 50, x_shift = 80, y_shift = 80, r0_ctl = 60, layer = 4):
#def ring_euler(width = 1.2, ring_x_len = 500, radius = 88, layer = 3, use_eff = True, p = 0.5):
#def coupler_ring_euler(width = 0.8, radius = 88, layer = 2, use_eff = True, p = 0.5):
#def ring_circle(radius = 80, width = 1.2, angle_resolution = 0.5, layer = 0):
#def coupler_ring_circle(width = 0.8, radius = 80, layer = 2, use_eff = False, p = 0.5):
#def AsymMZI(splitter_length=300, modulator_length=2500, modulator_pitch=54, radius_wg=100, turn_angle=45, wg_width1=2, wg_width2=4,layer=2):
#def AsymMZIOpen(splitter_length=300, modulator_length=2500, modulator_pitch=54, radius_wg=100, wg_width1=2, wg_width2=4,layer=2):
#def Ysplitter_left(wg_width1=4, splitter_length=100, modulator_pitch=54, layer=2):
#def Ysplitter_right(wg_width1=4, splitter_length=100, modulator_pitch=54, layer=2):
#def sym_ring_euler(width = 1.2, ring_x_len = 500, ring_y_len = 500, radius = 88, layer = 3, use_eff = True, p = 0.5):
#def coupler_pulley(width = 1.2, radius = 50,angle =30, gap=1, layer = 3, use_eff = False, p = 0):
#def ring_racetrack(width = 1.2, ring_x_len = 500, radius = 88, layer = 3, use_eff = False, p = 0.5):
#def FourByFourMMI(wg_single = 0.8, wg_taper = 3.5, wg_offset_a=0.5, wg_offset_b=4, tlength=30, clength=176, cwidth=8, layer=layer_wg):
#def ThreeByThreeMMI(wg_single = 0.8, wg_taper = 3.5, wg_offset_a=4, wg_offset_b=4, tlength=30, clength=176, cwidth=8, layer=layer_wg):
#def TwoByTwoMMI(wg_single = 0.8, wg_taper = 3.5, wg_offset=4, tlength=30, clength=176, cwidth=8, layer=2):
#def segmented_airhole_part(gap = 15, period=50, num_i=2, hole_width1=1, hole_length1=2, layer = 6):
#def PPLN_WG(width=2, clength=20, num=5, arm_length=10, arm_period=5, 
# arm_width=2.5, pad_x=10, pad_y=10, offset=20, electrode_gap=1, layer=2, layer2=3):
#def TaperedMod_WG(wg_width= 4,pad_w=150,signal_end_w=20,signal_body_w=10,gap_end=13,gap_body=6,
# pad_l = 10,taper_l = 10,mod_l = 20,layer=4,layer2=6,offset= 4,hole_w=1.5,hole_l=4,spacing=2,delta=0):
#def Mod_WG(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20,layer=4):
#def Cascade_Mod_WG(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20,layer=4):
#def WGCross(wg_single = 0.8, wg_taper = 3.5,tlength=4,  clength=176, layer=2):
#def BraggedMMI(MMI_wg_single,MMI_wg_taper,MMI_wg_offset,MMI_tlength,MMI_clength,MMI_cwidth,
            #    Bragg_grating_length,Bragg_perturb,Bragg_width,Bragg_botleft_radius,Bragg_fin_gap_ratio,
            #    Bragg_tlength,Bragg_fin_tlength,Bragg_wl_start,Bragg_wl_end,BraggMMI_layer):

#%%
def Cross_ArbTaper(wg_input=0.8,wg_output=1.5,offset=0,layer=2):
        
        #Crosssection for Arbitrary tapering
        cross_section_input = CrossSection().add(width = wg_input, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
        cross_section_output= CrossSection().add(width = wg_output, offset = offset, name = 'wg', layer = layer, ports = ['1','2'])
        
        PositiveTaper1 = pp.transition(cross_section1 = cross_section_input, cross_section2 = cross_section_output, width_type = 'linear')
        return PositiveTaper1

def path(path_w = 1, path_len = 10, layer= 3, orientation = 0):
    D = Device('path')
    D.add_polygon([(0, 0), (path_len, 0), (path_len, path_w), (0, path_w)],layer = layer) 
    if orientation == 90:
        D.add_port(name = 'd', midpoint = [0,path_w/2], width = path_w, orientation = 180)
        D.add_port(name = 'u', midpoint = [path_len,path_w/2], width = path_w, orientation = 0)
        D.add_port(name = 'l', midpoint = [path_len/2,path_w], width = path_len, orientation = 90)
        D.add_port(name = 'r', midpoint = [path_len/2,0], width = path_len, orientation = -90)
        D.rotate(angle = 90, center = [0,0])
    else:
        D.add_port(name = 'l', midpoint = [0,path_w/2], width = path_w, orientation = 180)
        D.add_port(name = 'r', midpoint = [path_len,path_w/2], width = path_w, orientation = 0)
        D.add_port(name = 'u', midpoint = [path_len/2,path_w], width = path_len, orientation = 90)
        D.add_port(name = 'd', midpoint = [path_len/2,0], width = path_len, orientation = -90)
    D.center = (0,0)
    D.flatten(single_layer = layer)
    return D

def myrect(path_w = 1, path_len = 10, layer= 3):
    D = Device('path')

    rect = pg.rectangle(size=(path_len, path_w),layer=layer)
    # rect.fillet(radius=10)
    # Manually add ports to the rectangle
    D.add(rect)

    D.add_port(name="l", midpoint=(0, path_w/2), width=path_w, orientation=180)
    D.add_port(name="r", midpoint=(path_len, path_w/2), width=path_w, orientation=0)
    

    # D.center = (0,0)
    # D.flatten(single_layer = layer)
    return D
def myrect_fillet(path_w = 1, path_len = 10, radius=1, layer= 3):
    D = Device('path')

    rect = pg.rectangle(size=(path_len, path_w),layer=layer)
    # Extract the polygon points from the rectangle
    polygon_points = rect.get_polygons()[0]  # Extracts the first polygon's points

    # Add a new polygon based on extracted points
    polygon = D.add_polygon(polygon_points, layer=layer)

    # Apply fillet (rounded corners)
    polygon.fillet(radius=radius)
    # Add the modified polygon to the main Device
    D.add(polygon)

    # Manually add ports to the rectangle
    # D.add(rect)

    D.add_port(name="l", midpoint=(0, path_w/2), width=path_w, orientation=180)
    D.add_port(name="r", midpoint=(path_len, path_w/2), width=path_w, orientation=0)
    

    # D.center = (0,0)
    # D.flatten(single_layer = layer)
    return D

def tmp_port(center = [0,0], width = 1, orientation = 0):
    """ Creates a Device which has back-to-back ports """
    "left is port 1, right is port 2"
    "if orientation = 90, up is port 2, down is port 1"
    D = Device(name = 'tmp_port')
    D.add_port(name = '2', midpoint = [center[0], center[1]],  width = width, orientation = orientation)
    D.add_port(name = '1', midpoint = [center[0], center[1]],  width = width, orientation = orientation-180)
    return D

def taper_wg(width1 = 0.8, width2 = 2, length = 300, layer = 3, taper_marker = True, layer_label = 2):
    D = Device('taper_wg')
    tmp1 = D.add_ref(tmp_port(center = [0,0], width = width1, orientation = 0))
    tmp2 = D.add_ref(tmp_port(center = [length,0], width = width2, orientation = 0))
    
    D.add_ref(pr.route_basic(tmp1.ports['2'], tmp2.ports['1'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    D.add_port(name = '1', midpoint = [0, 0],  width = width1, orientation = 180)
    D.add_port(name = '2', midpoint = [length, 0],  width = width2, orientation = 0)
    
    D.center = (0,0)
    if taper_marker == True:
        text = '<<>>' # taper marker
        label_taper_1 = D.add_ref(pg.text(text, size = 6, justify = 'center', layer = layer_label))
        label_taper_1.center = [- length/2, 20]
        label_taper_1.rotate(angle = 90, center = label_taper_1.center)
        label_taper_2 = D.add_ref(pg.text(text, size = 6, justify = 'center', layer = layer_label))
        label_taper_2.center = [+ length/2, 20]
        label_taper_2.rotate(angle = 90, center = label_taper_2.center)
        label_taper_3 = D.add_ref(pg.text(text, size = 6, justify = 'center', layer = layer_label))
        label_taper_3.center = [- length/2, -20]
        label_taper_3.rotate(angle = 90, center = label_taper_3.center)
        label_taper_4 = D.add_ref(pg.text(text, size = 6, justify = 'center', layer = layer_label))
        label_taper_4.center = [+ length/2, -20]
        label_taper_4.rotate(angle = 90, center = label_taper_4.center)
    return D


def coupler_straight(width = 0.8, length = 200, layer = 2):
    # port: up is 2, down is 1
    D = Device()
    coupler = D.add_ref(path(path_w = width, path_len = length, layer = layer, orientation = 90))
    D.center = (0,0)
    D.add_port(name = 'coup', midpoint = [width/2,0], width = length, orientation = 0)
    D.add_port(name = 'coupd', midpoint = [width/2,0], width = length, orientation = 180)
    
    D.add_port(name = '2', midpoint = coupler.ports['u'].midpoint, width = width, orientation = 90)
    D.add_port(name = '1', midpoint = coupler.ports['d'].midpoint, width = width, orientation = -90)
    return D

def coupler_straight_U(width = 0.8, length = 200, radius = 166, p=1,layer = 2):
    # port: up is 2, down is 1
    D = Device()
    coupler = D.add_ref(path(path_w = width, path_len = length, layer = layer, orientation = 90))
    D.center = (0,0)
    D.add_port(name = 'r', midpoint = [width/2,0], width = length, orientation = 0)
    D.add_port(name = 'l', midpoint = [-width/2,0], width = length, orientation = 0)
    
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer, ports = ['1','2'])
    left_turn = pp.euler(radius = radius, angle = 90, p = p, use_eff = True)
    right_turn = pp.euler(radius = radius, angle = -90, p = p, use_eff = True)
        
    wg_in = D.add_ref(Path().append([left_turn]).extrude(cross_section)).connect('1', coupler.ports['u'])
    wg_out = D.add_ref(Path().append([right_turn]).extrude(cross_section)).connect('1', coupler.ports['d'])
    
    D.add_port(name = '1', midpoint = wg_in.ports['2'].midpoint, width = width, orientation = 180)
    D.add_port(name = '2', midpoint = wg_out.ports['2'].midpoint, width = width, orientation = 180)
    return D

def coupler_straight_S(width = 0.8, length = 200, radius = 166, p=1,layer = 2):
    # port: up is 2, down is 1
    D = Device()
    coupler = D.add_ref(path(path_w = width, path_len = length, layer = layer, orientation = 90))
    D.center = (0,0)
    D.add_port(name = 'r', midpoint = [width/2,0], width = length, orientation = 0)
    D.add_port(name = 'l', midpoint = [-width/2,0], width = length, orientation = 0)
    
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer, ports = ['1','2'])
    left_turn = pp.euler(radius = radius, angle = 45, p = p, use_eff = True)
    right_turn = pp.euler(radius = radius, angle = -45, p = p, use_eff = True)
        
    wg_in = D.add_ref(Path().append([left_turn,right_turn]).extrude(cross_section)).connect('1', coupler.ports['u'])
    wg_out = D.add_ref(Path().append([right_turn,left_turn]).extrude(cross_section)).connect('1', coupler.ports['d'])
    
    D.add_port(name = '1', port = wg_in.ports['2'])
    D.add_port(name = '2', port = wg_out.ports['2'])
    return D

def bezier_turn(width = 1.2, x_shift = 200, y_shift = 200, r0_ctl = 150, layer = 3, ratio = [0.0, 1.0]):
    "create a bezier turn, bottom right turn of a ring, down is port 1, up is 2"
    D = Device()
    p1 = D.add_ref(tmp_port(center = [0,0], width = width, orientation = 0))
    p2 = D.add_ref(tmp_port(center = [x_shift, y_shift], width = width, orientation = 90))
    p_curve = D.add_ref(route_bezier(port1 = p1.ports['2'], port2 = p2.ports['1'], r0_ctl = r0_ctl, layer = layer, ratio = ratio))
    D.add_port(name = '1', midpoint = p_curve.ports['1'].midpoint, width = p_curve.ports['1'].width, orientation = p_curve.ports['1'].orientation)
    D.add_port(name = '2', midpoint = p_curve.ports['2'].midpoint, width = p_curve.ports['2'].width, orientation = p_curve.ports['2'].orientation)
#    D.add_port(name = '1', midpoint = p1.ports['1'].midpoint, width = p1.ports['1'].width, orientation = 180)
#    D.add_port(name = '2', midpoint = p2.ports['2'].midpoint, width = p2.ports['2'].width, orientation = 90)
    D.center = (0,0)
    D.flatten(single_layer = layer)
    return D

def ring_circle(radius = 80, width = 1.2, angle_resolution = 0.5, layer = 0):

    D = Device(name = 'ring')
    inner_radius = radius - width/2
    outer_radius = radius + width/2
    n = int(np.round(360/angle_resolution))
    t = np.linspace(0, 360, n+1)*pi/180
    inner_points_x = (inner_radius*cos(t)).tolist()
    inner_points_y = (inner_radius*sin(t)).tolist()
    outer_points_x = (outer_radius*cos(t)).tolist()
    outer_points_y = (outer_radius*sin(t)).tolist()
    xpts = inner_points_x + outer_points_x[::-1]
    ypts = inner_points_y + outer_points_y[::-1]
    D.add_polygon(points = (xpts,ypts), layer = layer)
    
    D.add_port(name = 'u', midpoint = [0, +radius + width/2], width = 1, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, -radius - width/2], width = 1, orientation = 270)
    D.add_port(name = 'l', midpoint = [-radius - width/2, 0], width = 1, orientation = 180)
    D.add_port(name = 'r', midpoint = [+radius + width/2, 0], width = 1, orientation = 0)
    D.add_port(name = 'center_up', midpoint = [0, +radius + width/2], width = 1, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0, -radius - width/2], width = 1, orientation = 270)
    
    return D

def coupler_ring_circle(width = 0.8, radius = 80, layer = 2, use_eff = True, p = 1):
    # ports 1 is down, 2 is up
    D = Device()
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer, ports = ('1', '2'))

    P = D << Path().append([
        pp.euler(radius = radius, angle = 180, p = p, use_eff = use_eff),
    ]).extrude(cross_section)
    
    D.center = (0,0)
    D.add_port(name = 'coup', midpoint = [D.xmax,0], width = width, orientation = 0)
    D.add_port(name = '2', midpoint = P.ports['2'].midpoint, width = width, orientation = 180)
    D.add_port(name = '1', midpoint = P.ports['1'].midpoint, width = width, orientation = 180)
    D.xmax = 0
    
    return D

def ring_sq(width = 1.2, ring_x_len = 500, ring_y_len = 50, x_shift = 80, y_shift = 80, r0_ctl = 60, layer = 4):
    # generate a square ring resonator
    D = Device('ring_sq')
    
    ring_up = D.add_ref(path(path_w = width, path_len = ring_x_len, orientation = 0, layer = layer))
    
    turn1 = D.add_ref(bezier_turn(width = width, x_shift = x_shift, y_shift = y_shift, r0_ctl = r0_ctl, layer = layer)).connect(port = '1', destination = ring_up.ports['l'])
    
    coup_left = D.add_ref(path(path_w = width, path_len = ring_y_len, orientation = 90, layer = layer))
    coup_left.connect(port = 'u', destination = turn1.ports['2'])
    
    turn2 = D.add_ref(bezier_turn(width = width, x_shift = x_shift, y_shift = y_shift, r0_ctl = r0_ctl, layer = layer)).connect(port = '1', destination = coup_left.ports['d'])
    
    ring_down = D.add_ref(path(path_w = width, path_len = ring_x_len, orientation = 0, layer = layer))
    ring_down.connect(port = 'l', destination = turn2.ports['2'])
    
    turn3 = D.add_ref(bezier_turn(width = width, x_shift = x_shift, y_shift = y_shift, r0_ctl = r0_ctl, layer = layer)).connect(port = '1', destination = ring_down.ports['r'])
    
    coup_right = D.add_ref(path(path_w = width, path_len = ring_y_len, orientation = 90, layer = layer))
    coup_right.connect(port = 'd', destination = turn3.ports['2'])
    
    turn4 = D.add_ref(bezier_turn(width = width, x_shift = x_shift, y_shift = y_shift, r0_ctl = r0_ctl, layer = layer)).connect(port = '1', destination = coup_right.ports['u'])
    
    D.add_port(name = 'l', midpoint = coup_left.ports['l'].midpoint, width = coup_left.ports['l'].width, orientation = 180)
    D.add_port(name = 'r', midpoint = coup_right.ports['r'].midpoint, width = coup_right.ports['r'].width, orientation = 0)
    D.add_port(name = 'u', midpoint = ring_up.ports['u'].midpoint, width = ring_up.ports['u'].width, orientation = 90)
    D.add_port(name = 'd', midpoint = ring_down.ports['d'].midpoint, width = ring_down.ports['d'].width, orientation = 270)
        
    # center the ring device
    D.center = (0,0)
    
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width, orientation = 90)
    D.flatten(single_layer = layer)
    return D

def coupler_ring_sq(width = 1.2, coup_len = 50, feed_len = 50, x_shift = 80, y_shift = 80, r0_ctl = 60, layer = 4):
    # generate a coupling waveguide for ring_sq
    # ports 1 is down, 2 is up
    D = Device('coupler')
    
    coup = D.add_ref(path(path_w = width, path_len = coup_len, orientation = 90, layer = layer))
    turn1 = D.add_ref(bezier_turn(width = width, x_shift = x_shift, y_shift = y_shift, r0_ctl = r0_ctl, layer = layer)).connect(port = '1', destination = coup.ports['u'])
    turn2 = D.add_ref(bezier_turn(width = width, x_shift = x_shift, y_shift = y_shift, r0_ctl = r0_ctl, layer = layer)).connect(port = '2', destination = coup.ports['d'])
    wg_up = D.add_ref(path(path_w = width, path_len = feed_len, orientation = 0, layer = layer)).connect(port = 'r', destination = turn1.ports['2'])
    wg_down = D.add_ref(path(path_w = width, path_len = feed_len, orientation = 0, layer = layer)).connect(port = 'r', destination = turn2.ports['1'])
    
    D.add_port(name = 'coup', midpoint = coup.ports['r'].midpoint, width = coup.ports['r'].width, orientation = 0)
    
    D.add_port(name = '1', midpoint = wg_down.ports['l'].midpoint, width = wg_down.ports['l'].width, orientation = 180)
    D.add_port(name = '2', midpoint = wg_up.ports['l'].midpoint, width = wg_up.ports['l'].width, orientation = 180)
    
    # center the racetrack device
    D.center = (0,0)
    D.flatten(single_layer = layer)
    return D


def ring_euler(width = 1.2, ring_x_len = 500, radius = 88, layer = 3, use_eff = True, p = 1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer)
    
    turn_ring = pp.euler(radius = radius, angle = 180, p = p, use_eff = use_eff)
    P = D <<Path().append([
        turn_ring,
        pp.straight(length = ring_x_len),
        turn_ring,
        pp.straight(length = ring_x_len),
       # ]).extrude(Path, simplify=None)
        ]).extrude(cross_section)
        #(Path, simplify=None)
    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width, orientation = 90)
    return D


def sym_ring_euler(width = 1.2, ring_x_len = 500, ring_y_len = 500, radius = 88, layer = 3, use_eff = True, p = 1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer)
    
    if ring_y_len==0 and ring_x_len!=0:
        turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
        P = Path()
        P.append([
            turn_ring,
            turn_ring,
            pp.straight(length = ring_x_len),
            turn_ring,
            turn_ring,
            pp.straight(length = ring_x_len),
        ])
        P.rotate(0)

    elif ring_x_len==0 and ring_y_len!=0:
        turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
        P = Path()
        P.append([
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
        ])
        P.rotate(0)

    elif ring_x_len==0 and ring_y_len==0:
        turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
        P = Path()
        P.append([
            turn_ring,
            turn_ring,
            turn_ring,
            turn_ring,
        ])
        P.rotate(90)

    else:
        turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
        P = Path()
        P.append([
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
            pp.straight(length = ring_x_len),
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
            pp.straight(length = ring_x_len),
        ])
            #(Path, simplify=None)
    # Plength1 = P.length()
    ring1 = P.extrude(cross_section)
    D<<ring1
    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width, orientation = 90)
    return D

def sym_ring_euler_path(width = 1.2, ring_x_len = 500, ring_y_len = 500, radius = 88, layer = 3, use_eff = True, p = 1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer)
    
    if ring_y_len==0:
        turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
        P = Path()
        P.append([
            turn_ring,
            turn_ring,
            pp.straight(length = ring_x_len),
            turn_ring,
            turn_ring,
            pp.straight(length = ring_x_len),
        ])
        P.rotate(0)

    elif ring_x_len==0:
        turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
        P = Path()
        P.append([
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
        ])
        P.rotate(0)

    else:
        turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
        P = Path()
        P.append([
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
            pp.straight(length = ring_x_len),
            turn_ring,
            pp.straight(length = ring_y_len),
            turn_ring,
            pp.straight(length = ring_x_len),
        ])
            #(Path, simplify=None)
    # Plength1 = P.length()
    ring1 = P.extrude(cross_section)
    D<<ring1
    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width, orientation = 90)

    Plength1 = P.length()
    
    return Plength1 

def coupler_ring_euler(width = 0.8, radius = 88, layer = 2, use_eff = True, p = 0.5):
    # ports 1 is down, 2 is up
    D = Device()
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer, ports = ('1', '2'))

    P = D << Path().append([
        pp.euler(radius = radius, angle = 180, p = p, use_eff = use_eff),
    ]).extrude(cross_section)
    
    D.center = (0,0)
    D.add_port(name = 'coup', midpoint = [D.xmax,0], width = width, orientation = 0)
    D.add_port(name = '2', midpoint = P.ports['2'].midpoint, width = width, orientation = 180)
    D.add_port(name = '1', midpoint = P.ports['1'].midpoint, width = width, orientation = 180)
    D.xmax = 0
    
    return D


def TwoByTwoMMI(wg_single = 0.8, wg_taper = 3.5, wg_offset=4, tlength=30, clength=176, cwidth=8, layer=2):
    # wg_offset=4
    # tlength=30
    # clength=176
    # cwidth=8
    # wg_single = 0.8
    # wg_taper = 3.5
    D = Device()  

    cross_section_single = CrossSection()
    cross_section_single.add(width = wg_single, offset = wg_offset/2,  name = 'top', layer = layer, ports = ['tin1','tout1'])
    cross_section_single.add(width = wg_single, offset = -wg_offset/2,  name = 'bot', layer = layer, ports = ['bin1','bout1'])

    cross_section_multi = CrossSection()
    cross_section_multi.add(width = wg_taper, offset = wg_offset/2,  name = 'top', layer = layer, ports = ['tin2','tout2'])
    cross_section_multi.add(width = wg_taper, offset = -wg_offset/2,  name = 'bot', layer = layer, ports = ['bin2','bout2'])

    PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')

    cross_section_MMI = CrossSection()
    cross_section_MMI.add(width = cwidth, offset = 0,  name = 'top', layer = layer, ports = ['in','out'])

    coupler1= pp.straight(clength)
    center1= D.add_ref(Path().append([coupler1]).extrude(cross_section_MMI))

    taper1= pp.straight(tlength)
    input1= D.add_ref(Path().append([taper1]).extrude(PositiveTaper1)).move([-tlength,0])
    output1= D.add_ref(Path().append([taper1]).extrude(NegativeTaper1)).move([clength,0])

    D.add_port(name = 'centerdown', midpoint = [clength/2,0], width = cwidth, orientation = -90)
    D.add_port(name = 'centerup', midpoint = [clength/2,0], width = cwidth, orientation = 90)
    D.add_port(name = 'inputtop', midpoint = [-tlength,wg_offset/2], width = wg_single, orientation = 180)
    D.add_port(name = 'inputbot', midpoint = [-tlength,-wg_offset/2], width = wg_single, orientation = 180)
    D.add_port(name = 'outputtop', midpoint = [tlength+clength,wg_offset/2], width = wg_single, orientation = 0)
    D.add_port(name = 'outputbot', midpoint = [tlength+clength,-wg_offset/2], width = wg_single, orientation = 0)
    D.center=(0,0)
    return D



def ThreeByThreeMMI(wg_single = 0.8, wg_taper = 3.5, wg_offset_a=4, wg_offset_b=4, tlength=30, clength=176, cwidth=8, layer=2):

    # wg_offset=4
    # tlength=30
    # clength=176
    # cwidth=8
    # wg_single = 0.8
    # wg_taper = 3.5
    D = Device()  

    cross_section_single_left = CrossSection()
    cross_section_single_left.add(width = wg_single, offset = cwidth-wg_offset_a-wg_taper/2,  name = 'top', layer = layer, ports = ['tin1','tout1'])
    cross_section_single_left.add(width = wg_single, offset = cwidth-wg_offset_a-wg_offset_b*2-wg_taper/2*3,  name = 'mid', layer = layer, ports = ['min1','mout1'])
    cross_section_single_left.add(width = wg_single, offset = cwidth-wg_offset_a*3-wg_offset_b*2-wg_taper/2*5,  name = 'bot', layer = layer, ports = ['bin1','bout1'])

    cross_section_multi_left = CrossSection()
    cross_section_multi_left.add(width = wg_taper, offset = cwidth-wg_offset_a-wg_taper/2,  name = 'top', layer = layer, ports = ['tin2','tout2'])
    cross_section_multi_left.add(width = wg_taper, offset = cwidth-wg_offset_a-wg_offset_b*2-wg_taper/2*3,  name = 'mid', layer = layer, ports = ['min2','bmout2'])
    cross_section_multi_left.add(width = wg_taper, offset = cwidth-wg_offset_a*3-wg_offset_b*2-wg_taper/2*5,  name = 'bot', layer = layer, ports = ['bin2','bout2'])

    cross_section_single_right = CrossSection()
    cross_section_single_right.add(width = wg_single, offset = wg_offset_a+wg_taper/2,  name = 'bot', layer = layer, ports = ['bin1','bout1'])
    cross_section_single_right.add(width = wg_single, offset = wg_offset_a+wg_offset_b*2+wg_taper/2*3,  name = 'mid', layer = layer, ports = ['min1','mout1'])
    cross_section_single_right.add(width = wg_single, offset = wg_offset_a*3+wg_offset_b*2+wg_taper/2*5,  name = 'top', layer = layer, ports = ['tin1','tout1'])

    cross_section_multi_right = CrossSection()
    cross_section_multi_right.add(width = wg_taper, offset = wg_offset_a+wg_taper/2,  name = 'bot', layer = layer, ports = ['bin2','bout2'])
    cross_section_multi_right.add(width = wg_taper, offset = wg_offset_a+wg_offset_b*2+wg_taper/2*3,  name = 'mid', layer = layer, ports = ['min2','bmout2'])
    cross_section_multi_right.add(width = wg_taper, offset = wg_offset_a*3+wg_offset_b*2+wg_taper/2*5,  name = 'top', layer = layer, ports = ['tin2','tout2'])


    PositiveTaper1 = pp.transition(cross_section1 = cross_section_single_left, cross_section2 = cross_section_multi_left, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi_right, cross_section2 = cross_section_single_right, width_type = 'sine')

    cross_section_MMI = CrossSection()
    cross_section_MMI.add(width = cwidth, offset = cwidth/2,  name = 'center', layer = layer, ports = ['in','out'])

    center1_path= pp.straight(clength)
    center1_device= D.add_ref(Path().append([center1_path]).extrude(cross_section_MMI))

    taper1_path= pp.straight(tlength)
    input1= D.add_ref(Path().append([taper1_path]).extrude(NegativeTaper1)).move([clength,0])
    output1= D.add_ref(Path().append([taper1_path]).extrude(PositiveTaper1)).move([-tlength,0])

    D.mirror((1,0))

    D.add_port(name = 'centerdown', midpoint = [clength/2,cwidth/2], width = cwidth, orientation = -90)
    D.add_port(name = 'centerup', midpoint = [clength/2,cwidth/2], width = cwidth, orientation = 90)
    D.add_port(name = 'inputtop', midpoint = [-tlength,cwidth-wg_offset_a-wg_taper/2], width = wg_single, orientation = 180)
    D.add_port(name = 'inputmid', midpoint = [-tlength,cwidth-wg_offset_a-wg_offset_b*2-wg_taper/2*3], width = wg_single, orientation = 180)
    D.add_port(name = 'inputbot', midpoint = [-tlength,cwidth-wg_offset_a*3-wg_offset_b*2-wg_taper/2*5], width = wg_single, orientation = 180)
    D.add_port(name = 'outputbot', midpoint = [tlength+clength, wg_offset_a+wg_taper/2], width = wg_single, orientation = 0)
    D.add_port(name = 'outputmid', midpoint = [tlength+clength, wg_offset_a+wg_offset_b*2+wg_taper/2*3], width = wg_single, orientation = 0)
    D.add_port(name = 'outputtop', midpoint = [tlength+clength, wg_offset_a*3+wg_offset_b*2+wg_taper/2*5], width = wg_single, orientation = 0)
    
    D.center=(0,0)
    
    return D

def FourByFourMMI(wg_single = 0.8, wg_taper = 3.5, wg_offset_a=0.5, wg_offset_b=4, tlength=30, clength=176, cwidth=8, layer=2):

    # wg_offset=4
    # tlength=30
    # clength=176
    # cwidth=8
    # wg_single = 0.8
    # wg_taper = 3.5
    D = Device()  

    cross_section_single = CrossSection()
    cross_section_single.add(width = wg_single, offset = wg_offset_a+wg_taper/2,  name = 'top1', layer = layer, ports = ['t1in1','t1out1'])
    cross_section_single.add(width = wg_single, offset = wg_offset_a+wg_offset_b+wg_taper/2*3,  name = 'top2', layer = layer, ports = ['t2in1','t2out1'])
    cross_section_single.add(width = wg_single, offset = -wg_offset_a-wg_taper/2,  name = 'top3', layer = layer, ports = ['t3in1','t3out1'])
    cross_section_single.add(width = wg_single, offset = -wg_offset_a-wg_offset_b-wg_taper/2*3,  name = 'top4', layer = layer, ports = ['t4in1','t4out1'])
    

    cross_section_multi = CrossSection()
    cross_section_multi.add(width = wg_taper, offset = wg_offset_a+wg_taper/2,  name = 'top1', layer = layer, ports = ['t1in1','t1out1'])
    cross_section_multi.add(width = wg_taper, offset = wg_offset_a+wg_offset_b+wg_taper/2*3,  name = 'top2', layer = layer, ports = ['t2in1','t2out1'])
    cross_section_multi.add(width = wg_taper, offset = -wg_offset_a-wg_taper/2,  name = 'top3', layer = layer, ports = ['t3in1','t3out1'])
    cross_section_multi.add(width = wg_taper, offset = -wg_offset_a-wg_offset_b-wg_taper/2*3,  name = 'top4', layer = layer, ports = ['t4in1','t4out1'])
    


    PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')

    cross_section_MMI = CrossSection()
    cross_section_MMI.add(width = cwidth, offset = 0,  name = 'center', layer = layer, ports = ['in','out'])

    center1_path= pp.straight(clength)
    center1_device= D.add_ref(Path().append([center1_path]).extrude(cross_section_MMI))

    taper1_path= pp.straight(tlength)
    input1= D.add_ref(Path().append([taper1_path]).extrude(NegativeTaper1)).move([clength,0])
    output1= D.add_ref(Path().append([taper1_path]).extrude(PositiveTaper1)).move([-tlength,0])

    D.mirror((1,0))

    D.add_port(name = 'centerdown', midpoint = [clength/2,0], width = cwidth, orientation = -90)
    D.add_port(name = 'centerup', midpoint = [clength/2,0], width = cwidth, orientation = 90)
    D.add_port(name = 'input1', midpoint = [-tlength,wg_offset_a+wg_offset_b+wg_taper/2*3], width = wg_single, orientation = 180)
    D.add_port(name = 'input2', midpoint = [-tlength,wg_offset_a+wg_taper/2], width = wg_single, orientation = 180)
    D.add_port(name = 'input3', midpoint = [-tlength,-wg_offset_a-wg_taper/2], width = wg_single, orientation = 180)
    D.add_port(name = 'input4', midpoint = [-tlength,-wg_offset_a-wg_offset_b-wg_taper/2*3], width = wg_single, orientation = 180)
    
    D.add_port(name = 'output1', midpoint = [tlength+clength, wg_offset_a+wg_offset_b+wg_taper/2*3], width = wg_single, orientation = 0)
    D.add_port(name = 'output2', midpoint = [tlength+clength, wg_offset_a+wg_taper/2], width = wg_single, orientation = 0)
    D.add_port(name = 'output3', midpoint = [tlength+clength, -wg_offset_a-wg_taper/2], width = wg_single, orientation = 0)
    D.add_port(name = 'output4', midpoint = [tlength+clength, -wg_offset_a-wg_offset_b-wg_taper/2*3], width = wg_single, orientation = 0)
    
    D.center=(0,0)
    
    return D

def nonuniform_ring_racetrack(width1 = 1.2, width2 = 1.2, ring_x_len = 500, radius = 88, layer = 3, use_eff = True, p = 1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')
    turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff, num_pts = 10000)

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()

    P1.append([
        turn_ring
    ])
    P1.rotate(0)

    P2.append([
        turn_ring
    ])
    P2.rotate(0)

    P3.append([
        pp.straight(length = ring_x_len)
    ])
    P3.rotate(0)

    P4.append([
        turn_ring
    ])
    P4.rotate(0)

    P5.append([
        turn_ring
    ])
    P5.rotate(0)

    P6.append([
        pp.straight(length = ring_x_len)
    ])
    P6.rotate(0)

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(NegativeTaper1))
    part2 = D.add_ref(P2.extrude(PositiveTaper1)).connect('1', part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width2)).connect( '1', destination = part2.ports['2'])
    part4 = D.add_ref(P4.extrude(NegativeTaper1)).connect('1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(PositiveTaper1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(cross_section_width2)).connect('1', destination = part5.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D

def nonuniform_ring_racetrack_path(width1 = 1.2, width2 = 1.2, ring_x_len = 500, radius = 88, layer = 3, use_eff = True, p = 1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')
    turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff, num_pts = 10000)

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    Ptot = Path()

    P1.append([
        turn_ring
    ])
    P1.rotate(0)

    P2.append([
        turn_ring
    ])
    P2.rotate(0)

    P3.append([
        pp.straight(length = ring_x_len)
    ])
    P3.rotate(0)

    P4.append([
        turn_ring
    ])
    P4.rotate(0)

    P5.append([
        turn_ring
    ])
    P5.rotate(0)

    P6.append([
        pp.straight(length = ring_x_len)
    ])
    P6.rotate(0)

    Ptot.append([
        P1,P2,P3,P4,P5,P6
    ])
    Plength1 = Ptot.length()
    part1 = D.add_ref(P1.extrude(NegativeTaper1))
    part2 = D.add_ref(P2.extrude(PositiveTaper1)).connect('1', part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width2)).connect( '1', destination = part2.ports['2'])
    part4 = D.add_ref(P4.extrude(NegativeTaper1)).connect('1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(PositiveTaper1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(cross_section_width2)).connect('1', destination = part5.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    return Plength1 

def nonuniform_ring_racetrack_v2(width1 = 1.2, width2 = 1.2, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True,p=1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')

    turn_ring1 = pp.euler(radius = radius, angle = 45, p = 1, use_eff = use_eff, num_pts = 10000)
    turn_ring2 = pp.euler(radius = radius, angle = 90, p = 0, use_eff = use_eff, num_pts = 10000)
    turn_ring3 = pp.euler(radius = radius, angle = 45, p = 1, use_eff = use_eff, num_pts = 10000)

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    P7 = Path()
    P8 = Path()
    Ptot = Path()

    P1.append([
        turn_ring1,
        turn_ring2,
        turn_ring3,
    ])
    P1.rotate(0)

    
    P2.append([
        Taperpath1,
    ])
    P2.rotate(0)

    P3.append([
        pp.straight(length = ring_x_len)
    ])
    P3.rotate(0)

    
    P4.append([
        Taperpath1,
    ])
    P4.rotate(0)


    P5.append([
        turn_ring1,
        turn_ring2,
        turn_ring3,
    ])
    P5.rotate(0)


    P6.append([
        Taperpath1
    ])
    P6.rotate(0)

    P7.append([
        pp.straight(length = ring_x_len)
    ])
    P7.rotate(0)

    P8.append([
        Taperpath1
    ])
    P8.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6,P7,P8
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(cross_section_width1))
    part2 = D.add_ref(P2.extrude(PositiveTaper1)).connect( '1', destination = part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width2)).connect('1', part2.ports['2'])
    part4 = D.add_ref(P4.extrude(NegativeTaper1)).connect( '1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(cross_section_width1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(PositiveTaper1)).connect('1', destination = part5.ports['2'])
    part7 = D.add_ref(P7.extrude(cross_section_width2)).connect('1', destination = part6.ports['2'])
    part8 = D.add_ref(P8.extrude(NegativeTaper1)).connect('1', destination = part7.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1

def nonuniform_ring_racetrack_v3(width1 = 1.2, width2 = 1.2, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True,p=1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')

    turn_ring1 = pp.euler(radius = radius, angle = 45, p = 1, use_eff = use_eff, num_pts = 10000)
    turn_ring2 = pp.euler(radius = radius, angle = 45, p = 0, use_eff = use_eff, num_pts = 10000)
    turn_ring3 = pp.euler(radius = radius, angle = 45, p = 0, use_eff = use_eff, num_pts = 10000)
    turn_ring4 = pp.euler(radius = radius, angle = 45, p = 1, use_eff = use_eff, num_pts = 10000)

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    Ptot = Path()

    P1.append([
        turn_ring1,
        turn_ring2
    ])
    P1.rotate(0)

    P2.append([
        turn_ring3,
        turn_ring4
    ])
    P2.rotate(0)

    P3.append([
        pp.straight(length = ring_x_len)
    ])
    P3.rotate(0)

    
    P4.append([
        turn_ring1,
        turn_ring2
    ])
    P4.rotate(0)

    P5.append([
        turn_ring3,
        turn_ring4
    ])
    P5.rotate(0)

    P6.append([
        pp.straight(length = ring_x_len)
    ])
    P6.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(NegativeTaper1))
    part2 = D.add_ref(P2.extrude(PositiveTaper1)).connect('1', part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width2)).connect('1', destination = part2.ports['2'])
    part4 = D.add_ref(P4.extrude(NegativeTaper1)).connect('1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(PositiveTaper1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(cross_section_width2)).connect('1', destination = part5.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1

def nonuniform_ring_racetrack_v4(width1 = 1.2, width2 = 1.2, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True,p=1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
   # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')

    turn_ring1 = pp.euler(radius = radius, angle = 45, p = 1, use_eff = use_eff, num_pts = 10000)
    turn_ring2 = pp.euler(radius = radius, angle = 90, p = 0, use_eff = use_eff, num_pts = 10000)
    turn_ring3 = pp.euler(radius = radius, angle = 45, p = 1, use_eff = use_eff, num_pts = 10000)

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    P7 = Path()
    P8 = Path()
    Ptot = Path()

    P1.append([
        turn_ring1,
        turn_ring2,
        turn_ring3,
    ])
    P1.rotate(0)

    
    P2.append([
        Taperpath1,
    ])
    P2.rotate(0)

    P3.append([
        pp.straight(length = ring_x_len)
    ])
    P3.rotate(0)

    
    P4.append([
        Taperpath1,
    ])
    P4.rotate(0)


    P5.append([
        turn_ring1,
        turn_ring2,
        turn_ring3,
    ])
    P5.rotate(0)


    P6.append([
        Taperpath1
    ])
    P6.rotate(0)

    P7.append([
        pp.straight(length = ring_x_len)
    ])
    P7.rotate(0)

    P8.append([
        Taperpath1
    ])
    P8.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6,P7,P8
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(cross_section_width2))
    part2 = D.add_ref(P2.extrude(cross_section_width2)).connect( '1', destination = part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width2)).connect('1', part2.ports['2'])
    part4 = D.add_ref(P4.extrude(NegativeTaper1)).connect( '1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(cross_section_width1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(PositiveTaper1)).connect('1', destination = part5.ports['2'])
    part7 = D.add_ref(P7.extrude(cross_section_width2)).connect('1', destination = part6.ports['2'])
    part8 = D.add_ref(P8.extrude(cross_section_width2)).connect('1', destination = part7.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1

def nonuniform_ring_racetrack_v5(width1 = 1.2, width2 = 1.2, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True,p=0.5):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
   # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')

    turn_ring1 = pp.euler(radius = radius, angle = 180, p = p, use_eff = use_eff, num_pts = 10000)

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    P7 = Path()
    P8 = Path()
    Ptot = Path()

    P1.append([
        turn_ring1
    ])
    P1.rotate(0)

    
    P2.append([
        Taperpath1,
    ])
    P2.rotate(0)

    P3.append([
        pp.straight(length = ring_x_len)
    ])
    P3.rotate(0)

    
    P4.append([
        Taperpath1,
    ])
    P4.rotate(0)


    P5.append([
        turn_ring1
    ])
    P5.rotate(0)


    P6.append([
        Taperpath1
    ])
    P6.rotate(0)

    P7.append([
        pp.straight(length = ring_x_len)
    ])
    P7.rotate(0)

    P8.append([
        Taperpath1
    ])
    P8.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6,P7,P8
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(cross_section_width2))
    part2 = D.add_ref(P2.extrude(cross_section_width2)).connect( '1', destination = part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width2)).connect('1', part2.ports['2'])
    part4 = D.add_ref(P4.extrude(NegativeTaper1)).connect( '1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(cross_section_width1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(PositiveTaper1)).connect('1', destination = part5.ports['2'])
    part7 = D.add_ref(P7.extrude(cross_section_width2)).connect('1', destination = part6.ports['2'])
    part8 = D.add_ref(P8.extrude(cross_section_width2)).connect('1', destination = part7.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1

def nonuniform_ring_racetrack_v6(width1 = 1.2, width2 = 1.2, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True,p=1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    #Euler on both sides, symmetric structure
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')

    turn_ring1 = pp.euler(radius = radius, angle = 180, p = p, use_eff = use_eff, num_pts = 10000)

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    P7 = Path()
    P8 = Path()
    Ptot = Path()

    P1.append([
        turn_ring1
    ])
    P1.rotate(0)

    
    P2.append([
        Taperpath1,
    ])
    P2.rotate(0)

    P3.append([
        pp.straight(length = ring_x_len)
    ])
    P3.rotate(0)

    
    P4.append([
        Taperpath1,
    ])
    P4.rotate(0)


    P5.append([
        turn_ring1
    ])
    P5.rotate(0)


    P6.append([
        Taperpath1
    ])
    P6.rotate(0)

    P7.append([
        pp.straight(length = ring_x_len)
    ])
    P7.rotate(0)

    P8.append([
        Taperpath1
    ])
    P8.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6,P7,P8
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(cross_section_width1))
    part2 = D.add_ref(P2.extrude(PositiveTaper1)).connect( '1', destination = part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width2)).connect('1', part2.ports['2'])
    part4 = D.add_ref(P4.extrude(NegativeTaper1)).connect( '1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(cross_section_width1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(PositiveTaper1)).connect('1', destination = part5.ports['2'])
    part7 = D.add_ref(P7.extrude(cross_section_width2)).connect('1', destination = part6.ports['2'])
    part8 = D.add_ref(P8.extrude(NegativeTaper1)).connect('1', destination = part7.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1



def nonuniform_ring_racetrack_with_stcoupler(width1 = 1.2, width2 = 1.2, ring_y_len=50, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True,p=1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')

    turn_ring1 = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
    turn_ring2 = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
    Couplingpath1= pp.straight(length = (ring_y_len))
    

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    P7 = Path()
    P8 = Path()
    Ptot = Path()

    P1.append([
        turn_ring1
    ])
    P1.rotate(0)

    P2.append([
        Couplingpath1
    ])
    P2.rotate(0)

    P3.append([
        turn_ring2
    ])
    P3.rotate(0)

    P4.append([
        pp.straight(length = ring_x_len)
    ])
    P4.rotate(0)

    P5.append([
        turn_ring1
    ])
    P5.rotate(0)

    P6.append([
        Couplingpath1
    ])
    P6.rotate(0)

    P7.append([
        turn_ring2
    ])
    P7.rotate(0)

    P8.append([
        pp.straight(length = ring_x_len)
    ])
    P8.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6,P7,P8
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(NegativeTaper1))
    part2 = D.add_ref(P2.extrude(cross_section_width1)).connect('1', part1.ports['2'])
    part3 = D.add_ref(P3.extrude(PositiveTaper1)).connect('1', part2.ports['2'])
    part4 = D.add_ref(P4.extrude(cross_section_width2)).connect('1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(NegativeTaper1)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(cross_section_width1)).connect('1', destination = part5.ports['2'])
    part7 = D.add_ref(P7.extrude(PositiveTaper1)).connect('1', destination = part6.ports['2'])
    part8 = D.add_ref(P8.extrude(cross_section_width2)).connect('1', destination = part7.ports['2'])

    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1

def nonuniform_ring_racetrack_with_stcoupler_v2(width1 = 1.2, width2 = 1.2, ring_y_len=50, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True,p=1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')

    turn_ring1 = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
    turn_ring2 = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
    Couplingpath1= pp.straight(length = (ring_y_len))
    

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    P7 = Path()
    P8 = Path()
    P9 = Path()
    P10 = Path()
    Ptot = Path()

    P1.append([
        turn_ring1
    ])
    P1.rotate(0)

    P2.append([
        Couplingpath1
    ])
    P2.rotate(0)

    P3.append([
        turn_ring2
    ])
    P3.rotate(0)

    P4.append([
        pp.straight(length = taperlength)
    ])
    P4.rotate(0)

    P5.append([
        pp.straight(length = ring_x_len)
    ])
    P5.rotate(0)

    P6.append([
        turn_ring1
    ])
    P6.rotate(0)

    P7.append([
        Couplingpath1
    ])
    P7.rotate(0)

    P8.append([
        turn_ring2
    ])
    P8.rotate(0)

    P9.append([
        pp.straight(length = ring_x_len)
    ])
    P9.rotate(0)

    P10.append([
        pp.straight(length =  taperlength)
                    ])
    P10.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6,P7,P8,P9,P10
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(cross_section_width1))
    part2 = D.add_ref(P2.extrude(cross_section_width1)).connect('1', part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width1)).connect('1', part2.ports['2'])
    part4 = D.add_ref(P4.extrude(PositiveTaper1)).connect('1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(cross_section_width2)).connect('1', destination = part4.ports['2'])
    
    part6 = D.add_ref(P6.extrude(NegativeTaper1)).connect('1', destination = part5.ports['2'])
    part7 = D.add_ref(P7.extrude(cross_section_width1)).connect('1', destination = part6.ports['2'])
    part8= D.add_ref(P8.extrude(PositiveTaper1)).connect('1', destination = part7.ports['2'])
    part9 = D.add_ref(P9.extrude(cross_section_width2)).connect('1', destination = part8.ports['2'])
    part10 = D.add_ref(P10.extrude(NegativeTaper1)).connect('1', destination = part9.ports['2'])


    D.center = (0,0)
    D.rotate(180)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1

def nonuniform_ring_racetrack_with_stcoupler_v3(width1 = 1.2, width2 = 1.2, ring_y_len=50, ring_x_len = 500, taperlength=200, radius = 88, layer = 3, use_eff = True):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    Taperpath1= pp.straight(length = (taperlength))
    cross_section_width1 = CrossSection().add(width = width1,  name = 'wg',offset = 0, ports = ['1','2'], layer = layer)
    cross_section_width2 = CrossSection().add(width = width2,  name = 'wg', offset = 0, ports = ['1','2'], layer = layer)
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_width1, cross_section2 = cross_section_width2, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_width2, cross_section2 = cross_section_width1, width_type = 'sine')


    turn_ring1 = Path().append([
                    pp.euler(radius = radius, angle = 90, p = 0.5, use_eff = True, num_pts = 2000)
                ])
    
    turn_ring2 = Path().append([
                    pp.euler(radius = radius, angle = 90, p = 0.5, use_eff = True, num_pts = 2000)
                ])
    # turn_ring1 = Path().append([
    #                 pp.euler(radius = radius, angle = 30, p = 1, use_eff = True, num_pts = 2000),
    #                 pp.euler(radius = radius, angle = 30, p = 0, use_eff = True, num_pts = 2000),
    #                 pp.euler(radius = radius, angle = 30, p = 1, use_eff = True, num_pts = 2000)
    #             ])
    
    # turn_ring2 = Path().append([
    #                 pp.euler(radius = radius, angle = 30, p = 1, use_eff = True, num_pts = 2000),
    #                 pp.euler(radius = radius, angle = 30, p = 0, use_eff = True, num_pts = 2000),
    #                 pp.euler(radius = radius, angle = 30, p = 1, use_eff = True, num_pts = 2000)
    #             ])
    Couplingpath1= pp.straight(length = (ring_y_len))
    

    P1 = Path()
    P2 = Path()
    P3 = Path()
    P4 = Path()
    P5 = Path()
    P6 = Path()
    P7 = Path()
    P8 = Path()
    P9 = Path()
    P10 = Path()
    P11 = Path()
    P12 = Path()
    Ptot = Path()
    P_onearm = Path()

    P1.append([
        turn_ring1
    ])
    P1.rotate(0)

    P2.append([
        Couplingpath1
    ])
    P2.rotate(0)

    P3.append([
        turn_ring2
    ])
    P3.rotate(0)

    P4.append([
        pp.straight(length = taperlength)
    ])
    P4.rotate(0)

    P5.append([
        pp.straight(length = ring_x_len)
    ])
    P5.rotate(0)

    P6.append([
        pp.straight(length = taperlength)
    ])
    P6.rotate(0)

    P7.append([
        turn_ring1
    ])
    P7.rotate(0)

    P8.append([
        Couplingpath1
    ])
    P8.rotate(0)

    P9.append([
        turn_ring2
    ])
    P9.rotate(0)

    P10.append([
        pp.straight(length = taperlength)
    ])
    P10.rotate(0)

    P11.append([
        pp.straight(length = ring_x_len)
    ])
    P11.rotate(0)

    P12.append([
        pp.straight(length =  taperlength)
                    ])
    P12.rotate(0)


    Ptot.append([
        P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,P10,P11,P12
    ])
    Plength1 = Ptot.length()

    #(Path, simplify=None)
    # Plength1 = P.length()
    part1 = D.add_ref(P1.extrude(cross_section_width1))
    part2 = D.add_ref(P2.extrude(cross_section_width1)).connect('1', part1.ports['2'])
    part3 = D.add_ref(P3.extrude(cross_section_width1)).connect('1', part2.ports['2'])
    part4 = D.add_ref(P4.extrude(PositiveTaper1)).connect('1', destination = part3.ports['2'])
    part5 = D.add_ref(P5.extrude(cross_section_width2)).connect('1', destination = part4.ports['2'])
    part6 = D.add_ref(P6.extrude(NegativeTaper1)).connect('1', destination = part5.ports['2'])

    part7 = D.add_ref(P7.extrude(cross_section_width1)).connect('1', destination = part6.ports['2'])
    part8 = D.add_ref(P8.extrude(cross_section_width1)).connect('1', part7.ports['2'])
    part9 = D.add_ref(P9.extrude(cross_section_width1)).connect('1', part8.ports['2'])
    part10= D.add_ref(P10.extrude(PositiveTaper1)).connect('1', destination = part9.ports['2'])
    part11 = D.add_ref(P11.extrude(cross_section_width2)).connect('1', destination = part10.ports['2'])
    part12 = D.add_ref(P12.extrude(NegativeTaper1)).connect('1', destination = part11.ports['2'])

    P_onearm.append([
        P3,P4,P5,P6,P7
    ])

    Ponearm=P_onearm.length()
    D.center = (0,0)
    D.rotate(180)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width1, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width1, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width2, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width2, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width1, orientation = 90)
    
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = width1, orientation = 270)
    return D, Plength1,Ponearm

def ring_racetrack(width = 1.2, ring_x_len = 500, radius = 88, layer = 3, use_eff = True, p = 1):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer)
    
    turn_ring = pp.euler(radius = radius, angle = 90, p = p, use_eff = use_eff)
    P = Path()
    P.append([
        turn_ring,
        turn_ring,
        pp.straight(length = ring_x_len),
        turn_ring,
        turn_ring,
        pp.straight(length = ring_x_len),
    ])
    P.rotate(0)

    #(Path, simplify=None)
    # Plength1 = P.length()
    ring1 = P.extrude(cross_section)
    D<<ring1
    D.center = (0,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, 0], width = width, orientation = 0)
    D.add_port(name = 'u', midpoint = [0, D.ymax], width = width, orientation = 90)
    D.add_port(name = 'd', midpoint = [0, D.ymin], width = width, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width, orientation = 90)
    return D

def coupler_pulley(width = 1.2, radius = 50,angle =30, gap=1, layer = 3, use_eff = False, p = 0):
    # radius is the effective radius of euler curve. Radius = 88 gives ~80um minimum bending radius
    D = Device()
    cross_section = CrossSection().add(width = width, offset = 0, layer = layer)
    
   
    turn_ring = pp.euler(radius = radius, angle = angle/2,  p = p, use_eff = use_eff, num_pts=720*8)
    # P = Path()
    # P.append([
    #     turn_ring,
    #     turn_ring
    # ])
    # P.rotate(-90-angle)
    turn_ring2 = pp.euler(radius = radius, angle = -angle/2,  p = p, use_eff = use_eff, num_pts=720*8)
    P2 = Path()
    P2.append([
        turn_ring2,
        turn_ring,
        turn_ring,
        turn_ring2,
    ])
    P2.rotate(-90)


    #(Path, simplify=None)
    # Plength1 = P.length()
    # ring1 = P.extrude(cross_section)
    # D<<ring1

    coupler1=P2.extrude(cross_section).movex(0)
    D<<coupler1

    D.align(elements = 'all', alignment = 'y')
    D.align(elements = 'all', alignment = 'xmin')
    coupler1.movex(-gap-width)
    # P.rotate(-90-angle)


    D.center = (-coupler1.xmin/2,0)
    
    D.add_port(name = 'l', midpoint = [D.xmin, 0], width = width, orientation = 180)
    D.add_port(name = 'r', midpoint = [D.xmax, +width], width = width, orientation = 0)
    D.add_port(name = 'u', midpoint = [D.xmax-width/2, D.ymax], width = width, orientation = 90)
    D.add_port(name = 'd', midpoint = [D.xmax-width/2, D.ymin], width = width, orientation = 270)
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = width, orientation = 90)
    D.add_port(name = 'gap_center', midpoint = [D.xmin+width, 0.0], width = width, orientation = 0)
    
    return D

def segmented_airhole_part(gap = 15, period=50, num_i=2, hole_width1=1, hole_length1=2, layer = 6):
    D1 = Device('top_hole')
    for ii in range(0,num_i):
        D1.add_ref(path(path_w = hole_width1, path_len=hole_length1, layer = layer)).move([ii*period,0])

    D2 = Device('bot_hole')
    for ii in range(0,num_i):
        D2.add_ref(path(path_w = hole_width1, path_len=hole_length1, layer = layer)).move([ii*period,0])
    
    D = Device('hole_total')

    ref_1 = D.add_ref(D1)
    ref_2 = D.add_ref(D2)
 
    ref_1.move([0,gap/2-hole_width1/2])
    ref_2.move([0,-(gap/2-hole_width1/2)])

    D.center=(0,0)

    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = hole_width1, orientation = -90)
    
    return(D)


def PPLN_electrode_singlearm(num=5, arm_length=10, arm_period=5, end_thickness=5, arm_width=2.5, pad_x=10, pad_y=10, offset=20, layer=2):

    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    

    edge_top = D1<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(arm_width/2)
    body_top = D1<<pg.rectangle(size = (arm_width, arm_length), layer = layer)
    body_top.xmin=edge_top.xmin
    body_top.ymin=edge_top.ymax-arm_width/2
    end_top = D1<<pg.rectangle(size = (arm_period, end_thickness), layer = layer).move([-arm_period*0.5,0])
    end_top.ymin=body_top.ymax
    
    electrode_pin = D2.add_array(D1, columns = num, rows = 1, spacing = [arm_period,0])
            # D_joined = pg.union(D6, by_layer = False, layer = layer_via)
    D2.center=(0,end_thickness/2)

    electrode_offset_top = D2<<pg.taper(length = offset, width1 = (electrode_pin.xmax-electrode_pin.xmin), width2 = pad_x, port = None, layer = layer).rotate(90).move([0,0])
    electrode_offset_top.ymin= electrode_pin.ymax
    electrode_pad_top = D2<<pg.rectangle(size = (pad_x, pad_y), layer = layer).move([-pad_x/2,0])
    electrode_pad_top.ymin= electrode_offset_top.ymax
   
    D_joined = D3<<pg.union(D2, by_layer = False, layer = layer)

    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = pad_x, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = pad_x, orientation = -90)
    
    # qp(D1)
    # qp(D2)
    # qp(D3) 

    D<<D3
    return D
    # qp(D1)
    # qp(D2)
    # qp(D3) 

    D<<D3
    return D

def PPLN_electrode_doublearm(num=5, arm_length=10, arm_period=5, end_thickness=5, arm_width=2.5, pad_x=10, pad_y=10, offset=20, electrode_gap=1, layer=2):

    D = Device("PPLN_electrode_doublearm")
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    

    edge_top = D1<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(arm_width/2+electrode_gap/2)
    edge_bot = D1<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(-arm_width/2-electrode_gap/2)
    body_top = D1<<pg.rectangle(size = (arm_width, arm_length), layer = layer)
    body_top.xmin=edge_top.xmin
    body_top.ymin=edge_top.ymax-arm_width/2
    body_bot = D1<<pg.rectangle(size = (arm_width, arm_length), layer = layer).move([-arm_width/2,-arm_length-electrode_gap/2-arm_width/2])
    body_bot.xmin=edge_bot.xmin
    body_bot.ymax=edge_bot.ymin+arm_width/2
    end_top = D1<<pg.rectangle(size = (arm_period, end_thickness), layer = layer).move([-arm_period*0.5,0])
    end_bot = D1<<pg.rectangle(size = (arm_period, end_thickness), layer = layer).move([-arm_period*0.5,0])
    end_top.ymin=body_top.ymax
    end_bot.ymax=body_bot.ymin

    electrode_pin = D2.add_array(D1, columns = num, rows = 1, spacing = [arm_period,0])
            # D_joined = pg.union(D6, by_layer = False, layer = layer_via)
    D2.center=(0,0)

    electrode_offset_top = D2<<pg.taper(length = offset, width1 = (electrode_pin.xmax-electrode_pin.xmin), width2 = pad_x, port = None, layer = layer).rotate(90).move([0,0])
    electrode_offset_top.ymin= electrode_pin.ymax
    electrode_pad_top = D2<<pg.rectangle(size = (pad_x, pad_y), layer = layer).move([-pad_x/2,0])
    electrode_pad_top.ymin= electrode_offset_top.ymax
    electrode_offset_bot = D2<<pg.taper(length = offset, width1 = (electrode_pin.xmax-electrode_pin.xmin), width2 = pad_x, port = None, layer = layer).rotate(270).move([0,-electrode_gap/2-arm_width/2-arm_length*1.5])
    electrode_offset_bot.ymax= electrode_pin.ymin
    electrode_pad_bot = D2<<pg.rectangle(size = (pad_x, pad_y), layer = layer).move([-pad_x/2,-arm_length-electrode_gap/2-arm_width/2-end_thickness-offset-pad_y])
    electrode_pad_bot.ymax= electrode_offset_bot.ymin
    
    D_joined = D3<<pg.union(D2, by_layer = False, layer = layer)

    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = pad_x, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = pad_x, orientation = -90)
    
    # qp(D1)
    # qp(D2)
    # qp(D3) 

    D<<D3
    return D
    # qp(D1)
    # qp(D2)
    # qp(D3) 

    D<<D3
    return D

def PPLN_electrode_doublearm_extra_fast(
    num=5,
    arm_length=10,
    arm_period=5,
    end_thickness=5,
    arm_width=2.5,
    pad_x=10,
    pad_y=10,
    offset=20,
    electrode_gap=1,
    layer=2,
):
    D = Device("PPLN_electrode_doublearm")

    # # --- Unit cell for one finger pair ---
    # unit = Device("unit")
    
    # # Top finger
    # edge_top = unit << pg.circle(radius=arm_width/2, angle_resolution=1, layer=layer)
    # edge_top.movey(arm_width/2 + electrode_gap/2)
    # body_top = unit << pg.rectangle(size=(arm_width, arm_length), layer=layer)
    # body_top.xmin = edge_top.xmin
    # body_top.ymin = edge_top.ymax - arm_width/2
    
    # # Bottom finger
    # edge_bot = unit << pg.circle(radius=arm_width/2, angle_resolution=1, layer=layer)
    # edge_bot.movey(-arm_width/2 - electrode_gap/2)
    # body_bot = unit << pg.rectangle(size=(arm_width, arm_length), layer=layer)
    # body_bot.xmin = edge_bot.xmin
    # body_bot.ymax = edge_bot.ymin + arm_width/2
    
    # # # End rectangles
    # # end_top = unit << pg.rectangle(size=(arm_period, end_thickness), layer=layer)
    # # end_top.move([-arm_period/2, body_top.ymax])
    # # end_bot = unit << pg.rectangle(size=(arm_period, end_thickness), layer=layer)
    # # end_bot.move([-arm_period/2, body_bot.ymin - end_thickness])
    
    # # --- Create array of electrode units ---
    # electrode_array = D.add_array(unit, columns=num, rows=1, spacing=(arm_period, 0))
    # electrode_array.center = (0,0)  # exactly match original D2.center

    # # # End rectangle in one strucuture
    # end_top = D << pg.rectangle(size=(arm_period*num, end_thickness), layer=layer)
    # end_top.ymin=(arm_width/2 + electrode_gap/2+arm_length)
    # end_top.xmin=-arm_period*num/2
    
    # end_bot = D << pg.rectangle(size=(arm_period*num, end_thickness), layer=layer)
    # end_bot.ymax=(-arm_width/2 - electrode_gap/2-arm_length)
    # end_bot.xmin=-arm_period*num/2


    # # --- Compute top and bottom Y coordinates ---
    # top_y = electrode_array.ymax
    # bottom_y = electrode_array.ymin
    # center_x = 0

    # # --- Top taper and pad ---
    # top_taper = D << pg.taper(length=offset,
    #                           width1=electrode_array.xsize,
    #                           width2=pad_x,
    #                           layer=layer)
    # top_taper.rotate(90)
    # top_taper.ymin = top_y  # connect to electrode array

    # top_pad = D << pg.rectangle(size=(pad_x, pad_y), layer=layer)
    # top_pad.move([center_x - pad_x/2, top_taper.ymax])  # same as electrode_pad_top.ymin=electrode_offset_top.ymax

    # # --- Bottom taper and pad ---
    # bot_taper = D << pg.taper(length=offset,
    #                           width1=electrode_array.xsize,
    #                           width2=pad_x,
    #                           layer=layer)
    # bot_taper.rotate(270)
    # bot_taper.ymax = bottom_y  # connect to electrode array

    # # Bottom pad offset matches original code:
    # bot_pad_y = bot_taper.ymin - pad_y
    # bot_pad = D << pg.rectangle(size=(pad_x, pad_y), layer=layer)
    # bot_pad.move([center_x - pad_x/2, bot_pad_y])  # same as original electrode_pad_bot.ymax

    # # --- Add ports at pad ends ---
    # D.add_port(name='center_up', midpoint=[center_x, top_pad.ymax], width=pad_x, orientation=90)
    # D.add_port(name='center_down', midpoint=[center_x, bot_pad.ymin], width=pad_x, orientation=-90)

    return D



def PPLN_electrode_doublearm_fast(
    num=5,
    arm_length=10,
    arm_period=5,
    end_thickness=5,
    arm_width=2.5,
    pad_x=10,
    pad_y=10,
    offset=20,
    electrode_gap=1,
    layer=2,
):
    D = Device("PPLN_electrode_doublearm")
    D1=Device()

    # --- Unit cell for one finger pair ---
    unit = Device("unit")
    
    # Top finger
    # edge_top = unit << pg.circle(radius=arm_width/2, angle_resolution=10, layer=layer)
    edge_top = unit << pg.arc(radius=arm_width/4, width=arm_width/2, theta=180,start_angle=180,angle_resolution=10, layer=layer)
    edge_top.movey(arm_width/2 + electrode_gap/2)
    body_top = unit << pg.rectangle(size=(arm_width, arm_length), layer=layer)
    body_top.xmin = edge_top.xmin
    body_top.ymin = edge_top.ymax
    
    
    # Bottom finger
    # edge_bot = unit << pg.circle(radius=arm_width/2, angle_resolution=10, layer=layer)
    edge_bot = unit << pg.arc(radius=arm_width/4, width=arm_width/2, theta=180,start_angle=0,angle_resolution=10, layer=layer)
    edge_bot.movey(-arm_width/2 - electrode_gap/2)
    body_bot = unit << pg.rectangle(size=(arm_width, arm_length), layer=layer)
    body_bot.xmin = edge_bot.xmin
    body_bot.ymax = edge_bot.ymin
    unit_joined = pg.union(unit, by_layer = False, layer = layer)
    # # End rectangles
    # end_top = unit << pg.rectangle(size=(arm_period, end_thickness), layer=layer)
    # end_top.move([-arm_period/2, body_top.ymax])
    # end_bot = unit << pg.rectangle(size=(arm_period, end_thickness), layer=layer)
    # end_bot.move([-arm_period/2, body_bot.ymin - end_thickness])
    
    # --- Create array of electrode units ---
    electrode_array = D.add_array(unit_joined, columns=num, rows=1, spacing=(arm_period, 0))
    electrode_array.center = (0,0)  # exactly match original D2.center

    # # End rectangle in one strucuture
    end_top = D << pg.rectangle(size=(arm_period*num, end_thickness), layer=layer)
    end_top.ymin=(arm_width/2 + electrode_gap/2+arm_length)
    end_top.xmin=-arm_period*num/2
    
    end_bot = D << pg.rectangle(size=(arm_period*num, end_thickness), layer=layer)
    end_bot.ymax=(-arm_width/2 - electrode_gap/2-arm_length)
    end_bot.xmin=-arm_period*num/2


    # --- Compute top and bottom Y coordinates ---
    top_y = electrode_array.ymax
    bottom_y = electrode_array.ymin
    center_x = 0

    # --- Top taper and pad ---
    top_taper = D << pg.taper(length=offset,
                              width1=electrode_array.xsize,
                              width2=pad_x,
                              layer=layer)
    top_taper.rotate(90)
    top_taper.ymin = top_y  # connect to electrode array

    top_pad = D << pg.rectangle(size=(pad_x, pad_y), layer=layer)
    top_pad.move([center_x - pad_x/2, top_y+end_thickness])  # same as electrode_pad_top.ymin=electrode_offset_top.ymax

    # --- Bottom taper and pad ---
    bot_taper = D << pg.taper(length=offset,
                              width1=electrode_array.xsize,
                              width2=pad_x,
                              layer=layer)
    bot_taper.rotate(270)
    bot_taper.ymax = bottom_y  # connect to electrode array

    # Bottom pad offset matches original code:
    bot_pad_y = bot_taper.ymin - pad_y
    bot_pad = D << pg.rectangle(size=(pad_x, pad_y), layer=layer)
    bot_pad.move([center_x - pad_x/2, bot_pad_y-end_thickness])  # same as original electrode_pad_bot.ymax

    
    # --- Add ports at pad ends ---
    D.add_port(name='center_up', midpoint=[center_x, top_pad.ymax], width=pad_x, orientation=90)
    D.add_port(name='center_down', midpoint=[center_x, bot_pad.ymin], width=pad_x, orientation=-90)

    return D

def PPLN_WG_doublearm(width=2, clength=20,  arm_length=10, arm_period=5, arm_width=2.5, pad_x=10, pad_y=10, end_thickness=5,offset=20, electrode_gap=1, layer=2, layer2=3):

    D = Device()
    D1 = Device()
   
    # width=2
    # clength=20
    # arm_length=10
    # arm_period=5
    # arm_width=arm_period/2
    # layer=2
    # pad_x=10
    # pad_y=10
    # offset=20
    # electrode_gap=1
    # radius_wg2=100

    PPLN_wg1=D1.add_ref(path(path_w = width, path_len = clength, layer= layer, orientation = 0))
    D1.center=(0,0)
    PPLN_electrode1= D1.add_ref(PPLN_electrode_doublearm(num=clength//arm_period,arm_length=arm_length, arm_period=arm_period, arm_width=arm_width, pad_x=pad_x, pad_y=pad_y,end_thickness=end_thickness, offset=offset, electrode_gap=electrode_gap, layer=layer2))

    D<<D1
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = pad_x, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = pad_x, orientation = -90)
    D.add_port(name = 'l', midpoint = [-clength/2,0], width = width, orientation = 180)
    D.add_port(name = 'r', midpoint = [clength/2,0], width = width, orientation = 0)    
    
    return D


def PPLN_WG_singlearm(width=2, clength=20,  arm_length=10, arm_period=5, arm_width=2.5, pad_x=10, pad_y=10, end_thickness=5,offset=20,  layer=2, layer2=3):

    D = Device()
    D1 = Device()
   
    # width=2
    # clength=20
    # arm_length=10
    # arm_period=5
    # arm_width=arm_period/2
    # layer=2
    # pad_x=10
    # pad_y=10
    # offset=20
    # electrode_gap=1
    # radius_wg2=100

    PPLN_wg1=D1.add_ref(path(path_w = width, path_len = clength, layer= layer, orientation = 0))
    D1.center=(0,0)
    num1=clength//arm_period
    PPLN_electrode1= D1.add_ref(PPLN_electrode_singlearm(num=num1,arm_length=arm_length, arm_period=arm_period, arm_width=arm_width, pad_x=pad_x, pad_y=pad_y,end_thickness=end_thickness, offset=offset,  layer=layer2))

    D<<D1
    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = pad_x, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = pad_x, orientation = -90)
    D.add_port(name = 'l', midpoint = [-clength/2,0], width = width, orientation = 180)
    D.add_port(name = 'r', midpoint = [clength/2,0], width = width, orientation = 0)    
    
    return D


def PPLN_electrode_doublearm_v2(num=5, arm_length=10, arm_period=5, end_thickness=5, arm_width=2.5, pad_x=10, pad_y=10, offset=20, electrode_gap=1, layer=2):

    D = Device("PPLN_electrode_doublearm")
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device() # first pin
    D5 = Device() # last pin

    
    # regular electrode pin shape
    edge_top = D1<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(arm_width/2+electrode_gap/2)
    edge_bot = D1<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(-arm_width/2-electrode_gap/2)
    body_top = D1<<pg.rectangle(size = (arm_width, arm_length), layer = layer)
    body_top.xmin=edge_top.xmin
    body_top.ymin=edge_top.ymax-arm_width/2
    body_bot = D1<<pg.rectangle(size = (arm_width, arm_length), layer = layer).move([-arm_width/2,-arm_length-electrode_gap/2-arm_width/2])
    body_bot.xmin=edge_bot.xmin
    body_bot.ymax=edge_bot.ymin+arm_width/2
    end_top = D1<<pg.rectangle(size = (arm_period, end_thickness), layer = layer).move([-arm_period*0.5,0])
    end_bot = D1<<pg.rectangle(size = (arm_period, end_thickness), layer = layer).move([-arm_period*0.5,0])
    end_top.ymin=body_top.ymax
    end_bot.ymax=body_bot.ymin

    # first pin shape
    edge_top = D4<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(arm_width/2+electrode_gap/2)
    edge_bot = D4<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(-arm_width/2-electrode_gap/2)
    body_top = D4<<pg.rectangle(size = (arm_width, arm_length), layer = layer)
    body_top.xmin=edge_top.xmin
    body_top.ymin=edge_top.ymax-arm_width/2
    body_bot = D4<<pg.rectangle(size = (arm_width, arm_length), layer = layer).move([-arm_width/2,-arm_length-electrode_gap/2-arm_width/2])
    body_bot.xmin=edge_bot.xmin
    body_bot.ymax=edge_bot.ymin+arm_width/2
    end_top = D4<<pg.rectangle(size = (arm_period-(arm_period-arm_width)/2, end_thickness), layer = layer)#.move([-arm_period*0.5,0])
    end_bot = D4<<pg.rectangle(size = (arm_period-(arm_period-arm_width)/2, end_thickness), layer = layer)#.move([-arm_period*0.5,0])
    end_top.xmin = body_top.xmin
    end_bot.xmin = body_bot.xmin
    end_top.ymin=body_top.ymax
    end_bot.ymax=body_bot.ymin

    # last pin shape
    edge_top = D5<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(arm_width/2+electrode_gap/2)
    edge_bot = D5<<pg.circle(radius = arm_width/2, angle_resolution = 1, layer = layer).movey(-arm_width/2-electrode_gap/2)
    body_top = D5<<pg.rectangle(size = (arm_width, arm_length), layer = layer)
    body_top.xmin=edge_top.xmin
    body_top.ymin=edge_top.ymax-arm_width/2
    body_bot = D5<<pg.rectangle(size = (arm_width, arm_length), layer = layer).move([-arm_width/2,-arm_length-electrode_gap/2-arm_width/2])
    body_bot.xmin=edge_bot.xmin
    body_bot.ymax=edge_bot.ymin+arm_width/2
    end_top = D5<<pg.rectangle(size = (arm_period-(arm_period-arm_width)/2, end_thickness), layer = layer)#.move([-arm_period*0.5,0])
    end_bot = D5<<pg.rectangle(size = (arm_period-(arm_period-arm_width)/2, end_thickness), layer = layer)#.move([-arm_period*0.5,0])
    end_top.xmax = body_top.xmax
    end_bot.xmax = body_bot.xmax
    end_top.ymin=body_top.ymax
    end_bot.ymax=body_bot.ymin

    electrode_pin_middle = D2.add_array(D1, columns = num-2, rows = 1, spacing = [arm_period,0])
            # D_joined = pg.union(D6, by_layer = False, layer = layer_via)
    D2.center=(0,0)
    electrode_pin_first = D2.add_ref(D4)
    electrode_pin_first.move([electrode_pin_middle.xmin-arm_period/2,electrode_pin_middle.y])
    electrode_pin_last = D2.add_ref(D5)
    electrode_pin_last.move([electrode_pin_middle.xmax+arm_period/2,electrode_pin_middle.y])
    electrode_pin = D2<<pg.union(D2, by_layer = False, layer = layer)

    electrode_offset_top = D2<<pg.taper(length = offset, width1 = (electrode_pin.xmax-electrode_pin.xmin), width2 = pad_x, port = None, layer = layer).rotate(90).move([0,0])
    electrode_offset_top.ymin= electrode_pin.ymax
    electrode_pad_top = D2<<pg.rectangle(size = (pad_x, pad_y), layer = layer).move([-pad_x/2,0])
    electrode_pad_top.ymin= electrode_offset_top.ymax
    electrode_offset_bot = D2<<pg.taper(length = offset, width1 = (electrode_pin.xmax-electrode_pin.xmin), width2 = pad_x, port = None, layer = layer).rotate(270).move([0,-electrode_gap/2-arm_width/2-arm_length*1.5])
    electrode_offset_bot.ymax= electrode_pin.ymin
    electrode_pad_bot = D2<<pg.rectangle(size = (pad_x, pad_y), layer = layer).move([-pad_x/2,-arm_length-electrode_gap/2-arm_width/2-end_thickness-offset-pad_y])
    electrode_pad_bot.ymax= electrode_offset_bot.ymin

    
    D_joined = D3<<pg.union(D2, by_layer = False, layer = layer)

    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = pad_x, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = pad_x, orientation = -90)
    
    # qp(D1)
    # qp(D2)
    # qp(D3) 

    D<<D3
    return D

def PPLN_electrode_adaptive(discretized_periods, duty_cycle=0.5, arm_length=10, end_thickness=5,
                            pad_x=10, pad_y=10, offset=20,
                            electrode_gap=1, layer=2,n=1,m=1):
    """
    Generates an adaptive PPLN electrode by adding components directly,
    avoiding the problematic pg.union on the main devices.
    """
    D = Device("Adaptive_poled_electrode")
    D1 = Device()
    D2 = Device()

    current_position_um = 0
    total_length = np.sum(discretized_periods)

    width_dictionary = {}

    electrode_pins = Device("electrode_pins")

    for period in discretized_periods:
        arm_width = np.round(duty_cycle * period, 3)    # Round to the nearest .001 um = 1 nm

        # If we have not made a pin of this width before, then make one and add it to the dicitonary.
        if arm_width not in width_dictionary:
            new_width = Device()

            body_top = pg.rectangle(size=(arm_width, arm_length), layer=layer)
            body_top.xmin = 0
            body_top.ymax = electrode_gap / 2 + arm_length + arm_width/2
            edge_top = pg.circle(radius=arm_width / 2, angle_resolution=10, layer=layer)
            edge_top.x = body_top.x
            edge_top.y = body_top.ymin

            body_bot = pg.rectangle(size=(arm_width, arm_length), layer=layer)
            body_bot.xmin = 0
            body_bot.ymin = - electrode_gap / 2 - arm_length - arm_width/2
            edge_bot = pg.circle(radius=arm_width / 2, angle_resolution=10, layer=layer)
            edge_bot.x = body_bot.x
            edge_bot.y = body_bot.ymax

            new_width.add_ref(body_top)
            new_width.add_ref(edge_top)
            new_width.add_ref(body_bot)
            new_width.add_ref(edge_bot)

            width_dictionary[arm_width] = pg.union(new_width, layer=layer)

        # Add the pin to the device.
        electrode_pins.add_ref(width_dictionary[arm_width]).move([current_position_um, 0])

        current_position_um += period

    # Union the fingers into a single device for easier handling
    # D1.add_ref(pg.union(electrode_pins, layer=layer))

    # Add the pins to the final device.
    D1.add_ref(electrode_pins)
    
    # Calculate final dimensions
    electrode_pin_xmax = total_length
    electrode_pin_xmin = 0
    electrode_pin_ymax = D1.ymax
    electrode_pin_ymin = D1.ymin

    # Create the tapers and pads
    electrode_offset_top = D2.add_ref(pg.taper(length=end_thickness, width1=(electrode_pin_xmax - electrode_pin_xmin+10), width2=(electrode_pin_xmax - electrode_pin_xmin+10), port=None, layer=layer).rotate(90))
    electrode_offset_top.xmin = -5
    electrode_offset_top.ymin = electrode_pin_ymax-0.01 #adjusting the height to overlap with the pins
    electrode_pad_top = D2.add_ref(pg.rectangle(size=(pad_x, pad_y), layer=layer))
    electrode_pad_top.x = electrode_offset_top.x
    electrode_pad_top.ymin = electrode_offset_top.ymax

    electrode_offset_bot = D2.add_ref(pg.taper(length=end_thickness, width1=(electrode_pin_xmax - electrode_pin_xmin+10), width2=(electrode_pin_xmax - electrode_pin_xmin+10), port=None, layer=layer).rotate(270))
    electrode_offset_bot.xmin = -5
    electrode_offset_bot.ymax = electrode_pin_ymin+0.01 #adjusting the height to overlap with the pins
    electrode_pad_bot = D2.add_ref(pg.rectangle(size=(pad_x, pad_y), layer=layer))
    electrode_pad_bot.x = electrode_offset_bot.x
    electrode_pad_bot.ymax = electrode_offset_bot.ymin
    # Add D1 (the fingers) and D2 (the pads/tapers) to the main device D
    D.add_ref(D1)
    D.add_ref(D2)

    text00 = 'Dev ' + str(round(n, 4)) + ', ' + str(m)
    label00 = D.add_ref(pg.text(text00, size = 15, justify = 'center', layer = layer))
    label00.center = [electrode_pad_top.x-110, electrode_pad_top.y]
    
    
    layer2 = Layer(layer.gds_layer, 1)
    
    D1.add_label(text00, (electrode_pad_top.x, electrode_pad_top.y), layer=layer2)



    # The ports must be added relative to the final combined device D
    D.add_port(name='center_up', midpoint=[D.x, D.ymax], width=pad_x, orientation=90)
    D.add_port(name='center_down', midpoint=[D.x, D.ymin], width=pad_x, orientation=-90)



    return D

def PPLN_electrode_adaptive0(discretized_periods, duty_cycle=0.5, arm_length=10, end_thickness=5,
                            pad_x=10, pad_y=10, offset=20,
                            electrode_gap=1, layer=2,n=1,m=1):
    """
    Generates an adaptive PPLN electrode by adding components directly,
    avoiding the problematic pg.union on the main devices.
    """
    D = Device()
    D1 = Device()
    D2 = Device()

    current_position_um = 0
    total_length = np.sum(discretized_periods)

    electrode_pin_top = Device()
    electrode_pin_bot = Device()

    for period in discretized_periods:
        arm_width =duty_cycle * period
        
        body_top = pg.rectangle(size=(arm_width, arm_length), layer=layer)
        body_top.xmin = current_position_um
        body_top.ymax = electrode_gap / 2 + arm_length + arm_width/2
        edge_top = pg.circle(radius=arm_width / 2, angle_resolution=10, layer=layer)
        edge_top.x = body_top.x
        edge_top.y = body_top.ymin 

        body_bot = pg.rectangle(size=(arm_width, arm_length), layer=layer)
        body_bot.xmin = current_position_um
        body_bot.ymin = - electrode_gap / 2 - arm_length - arm_width/2
        edge_bot = pg.circle(radius=arm_width / 2, angle_resolution=10, layer=layer)
        edge_bot.x = body_bot.x
        edge_bot.y = body_bot.ymax
        
        electrode_pin_top.add_ref(body_top)
        electrode_pin_top.add_ref(edge_top)
        electrode_pin_bot.add_ref(body_bot)
        electrode_pin_bot.add_ref(edge_bot)

        current_position_um += period
    
    # Union the fingers into a single device for easier handling
    D1.add_ref(pg.union(electrode_pin_top, layer=layer))
    D1.add_ref(pg.union(electrode_pin_bot, layer=layer))

    # Calculate final dimensions
    electrode_pin_xmax = total_length
    electrode_pin_xmin = 0
    electrode_pin_ymax = D1.ymax
    electrode_pin_ymin = D1.ymin

    # Create the tapers and pads
    electrode_offset_top = D2.add_ref(pg.taper(length=end_thickness, width1=(electrode_pin_xmax - electrode_pin_xmin+10), width2=(electrode_pin_xmax - electrode_pin_xmin+10), port=None, layer=layer).rotate(90))
    electrode_offset_top.xmin = -5
    electrode_offset_top.ymin = electrode_pin_ymax-0.01 #adjusting the height to overlap with the pins
    electrode_pad_top = D2.add_ref(pg.rectangle(size=(pad_x, pad_y), layer=layer))
    electrode_pad_top.x = electrode_offset_top.x
    electrode_pad_top.ymin = electrode_offset_top.ymax

    electrode_offset_bot = D2.add_ref(pg.taper(length=end_thickness, width1=(electrode_pin_xmax - electrode_pin_xmin+10), width2=(electrode_pin_xmax - electrode_pin_xmin+10), port=None, layer=layer).rotate(270))
    electrode_offset_bot.xmin = -5
    electrode_offset_bot.ymax = electrode_pin_ymin+0.01 #adjusting the height to overlap with the pins
    electrode_pad_bot = D2.add_ref(pg.rectangle(size=(pad_x, pad_y), layer=layer))
    electrode_pad_bot.x = electrode_offset_bot.x
    electrode_pad_bot.ymax = electrode_offset_bot.ymin
    
    # Add D1 (the fingers) and D2 (the pads/tapers) to the main device D
    D.add_ref(D1)
    D.add_ref(D2)
    
    text00 = 'Dev ' + str(round(n, 4)) + ', ' + str(m)
    label00 = D.add_ref(pg.text(text00, size = 15, justify = 'center', layer = layer))
    label00.center = [electrode_pad_top.x+110, electrode_pad_top.y]
    
    # The ports must be added relative to the final combined device D
    D.add_port(name='center_up', midpoint=[D.x, D.ymax], width=pad_x, orientation=90)
    D.add_port(name='center_down', midpoint=[D.x, D.ymin], width=pad_x, orientation=-90)
    
   

    return D



   

def AsymMZI(splitter_length=300, modulator_length=2500, modulator_pitch=54, radius_wg=100, turn_angle=45, wg_width1=2, wg_width2=4,layer=2):
    D = Device()
    D1 = Device()
    # input_length=100
    # splitter_length=300
    # modulator_length=2000
    # modulator_pitch=54
    # radius_wg=100
    # wg_width1=8
    # wg_width2=4


    cross_section_single = CrossSection().add(width = wg_width1, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
    cross_section_multi= CrossSection().add(width = wg_width2, offset = 0, name = 'wg', layer = layer, ports = ['1','2'])

    PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')

    Taperpath1= pp.straight(length = (400))

        
    AM_arm2 = D1.add_ref(path(path_w = wg_width2, path_len = modulator_length, orientation = 0, layer = layer))
    AM_arm2.move([0,-modulator_pitch/2])  
    AM_arm2_input1= D1.add_ref(Path().append([Taperpath1]).extrude( PositiveTaper1)).connect('2', AM_arm2.ports['l'])
    AM_arm2_output1= D1.add_ref(Path().append([Taperpath1]).extrude( NegativeTaper1)).connect('1', AM_arm2.ports['r'])



    Ysplit_l=D1.add_ref(Ysplitter_left(wg_width1=wg_width1,
                                        splitter_length=splitter_length,
                                        modulator_pitch=modulator_pitch,
                                        layer=layer
                                        )).connect(port = 'out2', destination = AM_arm2_input1.ports['1']).move([0, 0])

    Ysplit_r=D1.add_ref(Ysplitter_right(wg_width1=wg_width1,
                                        splitter_length=splitter_length,
                                        modulator_pitch=modulator_pitch,
                                        layer=layer
                                        )).connect(port = 'in2', destination = AM_arm2_output1.ports['2']).move([0, 0])
    

    AM_arm1_input1= D1.add_ref(Path().append([Taperpath1]).extrude( PositiveTaper1)).connect('1', Ysplit_l.ports['out1'])
    AM_arm1_output1= D1.add_ref(Path().append([Taperpath1]).extrude( NegativeTaper1)).connect('2', Ysplit_r.ports['in1'])



    cross_section = CrossSection().add(width = wg_width2, offset = 0, layer = layer, ports = ['1','2'])
    left_turn = pp.euler(radius = radius_wg, angle = turn_angle, p = 1.0, use_eff = True)
    right_turn = pp.euler(radius = radius_wg, angle = -turn_angle, p = 1.0, use_eff = True)
    AM_arm1 = D1.add_ref(Path().append([
        left_turn,
        right_turn,
        right_turn, 
        left_turn,
        ]).extrude(cross_section)).connect('1', AM_arm1_input1.ports['2'])
            
    

    AM_arm1_output2 = pr.route_quad(AM_arm1.ports['2'], AM_arm1_output1.ports['1'], layer = layer)
    D1<<AM_arm1_output2


    # qp(D1)
    D<<D1

    D.add_port(name = 'l', midpoint = Ysplit_l.ports['in1'].midpoint, width = Ysplit_l.ports['in1'].width, orientation = 180)
    D.add_port(name = 'r', midpoint = Ysplit_r.ports['out1'].midpoint, width = Ysplit_r.ports['out1'].width, orientation = 0)
    D.add_port(name = 'center_down', midpoint = [0, 0], width = Ysplit_l.ports['out1'].width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = Ysplit_l.ports['out1'].width, orientation = 90)
    D.add_port(name = 'electrode_center_up', midpoint = [ AM_arm1_output2.center[0],0], width = Ysplit_l.ports['out1'].width, orientation = 90)

    return(D)


def AsymMZIOpen(splitter_length=300, modulator_length=2500, modulator_pitch=54, radius_wg=100, wg_width1=2, wg_width2=4,layer=2):
    D = Device()
    D1 = Device()
    # input_length=100
    # splitter_length=300
    # modulator_length=2000
    # modulator_pitch=54
    # radius_wg=100
    # wg_width1=8
    # wg_width2=4


    cross_section_single = CrossSection().add(width = wg_width1, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
    cross_section_multi= CrossSection().add(width = wg_width2, offset = 0, name = 'wg', layer = layer, ports = ['1','2'])

    PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')

    Taperpath1= pp.straight(length = (400))

        
    AM_arm2 = D1.add_ref(path(path_w = wg_width2, path_len = modulator_length, orientation = 0, layer = layer))
    AM_arm2.move([0,-modulator_pitch/2])  
    AM_arm2_input1= D1.add_ref(Path().append([Taperpath1]).extrude( PositiveTaper1)).connect('2', AM_arm2.ports['l'])


    AM_arm1 = D1.add_ref(path(path_w = wg_width2, path_len = modulator_length, orientation = 0, layer = layer))
    AM_arm1.move([0,+modulator_pitch/2])  
    AM_arm1_input1= D1.add_ref(Path().append([Taperpath1]).extrude( PositiveTaper1)).connect('2', AM_arm1.ports['l'])

    cross_section = CrossSection().add(width = wg_width2, offset = 0, layer = layer, ports = ['1','2'])
    left_turn = pp.euler(radius = radius_wg, angle = 90, p = 1.0, use_eff = True)
    right_turn = pp.euler(radius = radius_wg, angle = -90, p = 1.0, use_eff = True)
    AM_arm1_output1 = D1.add_ref(Path().append([
        pp.straight(length = (50)),
        Taperpath1,
        right_turn,
        ]).extrude(cross_section)).connect('1', AM_arm1.ports['r'])
    
    AM_arm2_output1 = D1.add_ref(Path().append([
        Taperpath1,
        right_turn,
        ]).extrude(cross_section)).connect('1', AM_arm2.ports['r'])



    Ysplit_l=D1.add_ref(Ysplitter_left(wg_width1=wg_width1,
                                        splitter_length=splitter_length,
                                        modulator_pitch=modulator_pitch,
                                        layer=layer
                                        )).connect(port = 'out2', destination = AM_arm2_input1.ports['1']).move([0, 0])



    # qp(D1)
    D<<D1

    D.add_port(name = 'l', midpoint = Ysplit_l.ports['in1'].midpoint, width = Ysplit_l.ports['in1'].width, orientation = 180)
    D.add_port(name = 'r1', midpoint = AM_arm1_output1.ports['2'].midpoint, width = AM_arm1_output1.ports['2'].width, orientation = -90)
    D.add_port(name = 'r2', midpoint = AM_arm2_output1.ports['2'].midpoint, width = AM_arm1_output1.ports['2'].width, orientation = -90)
    D.add_port(name = 'center_down', midpoint = [0, 0], width = Ysplit_l.ports['out1'].width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = Ysplit_l.ports['out1'].width, orientation = 90)
    D.add_port(name = 'electrode_center_up', midpoint = [ AM_arm1.center[0],0], width = Ysplit_l.ports['out1'].width, orientation = 90)

    return(D)



def Ysplitter_left(wg_width1=4, splitter_length=100, modulator_pitch=54, layer=2):
    #left port: in1, right top port: out3, right bot port: out2
    wg_width2=wg_width1*2
    gap1=0

    port_length=splitter_length/2
    splitter_length2=splitter_length*0.5
    X1 = CrossSection()
    X1.add(width = wg_width1, offset = 0, layer = layer, name = 'input', ports = ('in1', 'out1'))
    X11 = CrossSection()
    X11.add(width = wg_width2+gap1, offset = 0, layer = layer, name = 'input', ports = ('in2', 'out2'))
    X11.add(width = wg_width1, offset = wg_width1/2+gap1/2, layer = layer, name = 'couple1', ports = ('in3', 'out3'))
    X11.add(width = wg_width1, offset = -wg_width1/2-gap1/2, layer = layer, name = 'couple2', ports = ('in4', 'out4'))
    Xtrans11 = pp.transition(cross_section1 = X1,
                            cross_section2 = X11,
                        width_type = 'linear')
    
    P1 = pp.straight(length = port_length, num_pts = 5000)
    WG1 = P1.extrude(Xtrans11)


    X2 = CrossSection()
    X2.add(width = wg_width1, offset = modulator_pitch/2, layer = 2, name = 'couple1', ports = ('in5', 'out5'))

    X3 = CrossSection()
    X3.add(width = wg_width1, offset = -modulator_pitch/2, layer = 2, name = 'couple2', ports = ('in6', 'out6'))

    P2 = pp.straight(length = splitter_length2, num_pts = 5000)
    Xtrans1 = pp.transition(cross_section1 = X11,
                            cross_section2 = X2,
                        width_type = 'sine')
    Xtrans2 = pp.transition(cross_section1 = X11,
                        cross_section2 = X3,
                        width_type = 'sine')

    WG_trans1 = P2.extrude(Xtrans1)
    WG_trans2 = P2.extrude(Xtrans2)

    D = Device()
    wg1 = D << WG1
    wg1.movex(-port_length)
    wgt1 = D << WG_trans1
    wgt2 = D << WG_trans2
    
    D.center=(0,0)
    D.add_port(name = 'in1', midpoint = [-splitter_length/2,0], width = wg_width1, orientation = 180)
    D.add_port(name = 'out1', midpoint = [splitter_length/2,modulator_pitch/2], width = wg_width1, orientation = 0)
    D.add_port(name = 'out2', midpoint = [splitter_length/2,-modulator_pitch/2], width = wg_width1, orientation = 0)


    return(D)

def Ysplitter_left_v2(wg_width1=4, splitter_length=100, modulator_pitch=54,gap1=0.2, layer=2):
    #left port: in1, right top port: out3, right bot port: out2
    wg_width2=wg_width1*2
    gap1=gap1

    port_length=splitter_length/2
    splitter_length2=splitter_length*0.5
    X1 = CrossSection()
    X1.add(width = wg_width1, offset = 0, layer = layer, name = 'input', ports = ('in1', 'out1'))
    X11 = CrossSection()
    X11.add(width = wg_width2, offset = 0, layer = layer, name = 'input', ports = ('in2', 'out2'))
    X11.add(width = wg_width1-gap1/2, offset = wg_width1/2+gap1/4, layer = layer, name = 'couple1', ports = ('in3', 'out3'))
    X11.add(width = wg_width1-gap1/2, offset = -wg_width1/2-gap1/4, layer = layer, name = 'couple2', ports = ('in4', 'out4'))
    Xtrans11 = pp.transition(cross_section1 = X1,
                            cross_section2 = X11,
                        width_type = 'linear')
    
    P1 = pp.straight(length = port_length, num_pts = 5000)
    WG1 = P1.extrude(Xtrans11)


    X2 = CrossSection()
    X2.add(width = wg_width1, offset = modulator_pitch/2, layer = 2, name = 'couple1', ports = ('in5', 'out5'))

    X3 = CrossSection()
    X3.add(width = wg_width1, offset = -modulator_pitch/2, layer = 2, name = 'couple2', ports = ('in6', 'out6'))

    P2 = pp.straight(length = splitter_length2, num_pts = 5000)
    Xtrans1 = pp.transition(cross_section1 = X11,
                            cross_section2 = X2,
                        width_type = 'sine')
    Xtrans2 = pp.transition(cross_section1 = X11,
                        cross_section2 = X3,
                        width_type = 'sine')

    WG_trans1 = P2.extrude(Xtrans1)
    WG_trans2 = P2.extrude(Xtrans2)

    D = Device()
    wg1 = D << WG1
    wg1.movex(-port_length)
    wgt1 = D << WG_trans1
    wgt2 = D << WG_trans2
    
    D.center=(0,0)
    D.add_port(name = 'in1', midpoint = [-splitter_length/2,0], width = wg_width1, orientation = 180)
    D.add_port(name = 'out1', midpoint = [splitter_length/2,modulator_pitch/2], width = wg_width1, orientation = 0)
    D.add_port(name = 'out2', midpoint = [splitter_length/2,-modulator_pitch/2], width = wg_width1, orientation = 0)


    return(D)


def Ysplitter_right_v2(wg_width1=4, splitter_lengthin=100, splitter_lengthout=100, modulator_pitch=54, layer=2):
    #left port: in1, right top port: out3, right bot port: out2

    D = Device()
    wg_width2=wg_width1*2
    port_length=splitter_lengthin
    splitter_length2=splitter_lengthout
    gap=0
    X1 = CrossSection()
    X1.add(width = wg_width1, offset = modulator_pitch/2, layer = layer, name = 'couple1', ports = ('in1', 'out1'))
    X2 = CrossSection()
    X2.add(width = wg_width1, offset = -modulator_pitch/2, layer = layer, name = 'couple2', ports = ('in2', 'out2'))
    X3 = CrossSection()
    X3.add(width = wg_width1, offset = 0, layer = layer, name = 'output', ports = ('in3', 'out3'))
    
    X11 = CrossSection()
    X11.add(width = wg_width2+gap, offset = 0, layer = layer, name = 'output', ports = ('in4', 'out4'))
    X11.add(width = wg_width1, offset = (wg_width1+gap)/2, layer = layer, name = 'couple1', ports = ('in5', 'out5'))
    X11.add(width = wg_width1, offset = -(wg_width1+gap)/2, layer = layer, name = 'couple2', ports = ('in6', 'out6'))
    Xtrans11 = pp.transition(cross_section1 = X11,
                            cross_section2 = X3,
                        width_type = 'linear')
    
    P1 = pp.straight(length = port_length, num_pts = 5000)
    WG1 =D.add_ref(P1.extrude(Xtrans11))


    Xtrans1 = pp.transition(cross_section1 = X1,
                        cross_section2 = X11,
                        width_type = 'sine')
    Xtrans2 = pp.transition(cross_section1 = X2,
                        cross_section2 = X11,
                        width_type = 'sine')

    P4 = pp.straight(length = splitter_length2, num_pts = 5000)
    WG_trans1 = D.add_ref(P4.extrude(Xtrans1))
    WG_trans2 = D.add_ref(P4.extrude(Xtrans2))

    WG1.connect('in3', WG_trans1.ports['out1'])
    WG1.movey(wg_width1/2)
    
    # wg1 = D << WG1
    # # wg1.movex(port_length)
    # wgt1 = D << WG_trans1
    # wgt2 = D << WG_trans2

    D.center=(0,0)
    D.add_port(name = 'in2',port = WG_trans1.ports['in5'])
    D.add_port(name = 'in1', port = WG_trans2.ports['in6'])
    D.add_port(name = 'out1', port = WG1.ports['out4'])
    qp(D)
    return(D)

def Ysplitter_right(wg_width1=4, splitter_length=100, modulator_pitch=54, layer=2):
    #left port: in1, right top port: out3, right bot port: out2
    wg_width2=wg_width1*2
    port_length=splitter_length/2
    splitter_length2=splitter_length*0.5
    gap=0
    X1 = CrossSection()
    X1.add(width = wg_width1, offset = modulator_pitch/2, layer = layer, name = 'couple1', ports = ('in1', 'out1'))
    X2 = CrossSection()
    X2.add(width = wg_width1, offset = -modulator_pitch/2, layer = layer, name = 'couple2', ports = ('in2', 'out2'))
    X3 = CrossSection()
    X3.add(width = wg_width1, offset = 0, layer = layer, name = 'output', ports = ('in3', 'out3'))
    
    X11 = CrossSection()
    X11.add(width = wg_width2+gap, offset = 0, layer = layer, name = 'output', ports = ('in4', 'out4'))
    X11.add(width = wg_width1, offset = (wg_width1+gap)/2, layer = layer, name = 'couple1', ports = ('in5', 'out5'))
    X11.add(width = wg_width1, offset = -(wg_width1+gap)/2, layer = layer, name = 'couple2', ports = ('in6', 'out6'))
    Xtrans11 = pp.transition(cross_section1 = X11,
                            cross_section2 = X3,
                        width_type = 'linear')
    
    P1 = pp.straight(length = port_length)
    WG1 = P1.extrude(Xtrans11)


    Xtrans1 = pp.transition(cross_section1 = X1,
                        cross_section2 = X11,
                        width_type = 'sine')
    Xtrans2 = pp.transition(cross_section1 = X2,
                        cross_section2 = X11,
                        width_type = 'sine')

    P4 = pp.straight(length = splitter_length2)
    WG_trans1 = P4.extrude(Xtrans1)
    WG_trans2 = P4.extrude(Xtrans2)

    D = Device()
    wg1 = D << WG1
    wg1.movex(port_length)
    wgt1 = D << WG_trans1
    wgt2 = D << WG_trans2

    D.center=(0,0)
    D.add_port(name = 'in1', midpoint = [-splitter_length/2,modulator_pitch/2], width = wg_width1, orientation = 180)
    D.add_port(name = 'in2', midpoint = [-splitter_length/2,-modulator_pitch/2], width = wg_width1, orientation = 180)
    D.add_port(name = 'out1', midpoint = [splitter_length/2,0], width = wg_width1, orientation = 0)
    qp(D)
    return(D)



def TaperedMod_WG(wg_width= 4,pad_w=150,signal_end_w=20,signal_body_w=10,gap_end=13,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20,layer=4,layer2=6,offset= 4,hole_w=1.5,hole_l=4,spacing=2,delta=0):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_end_w=signal_end_w
    signal_body_w=signal_body_w
    gap_end=gap_end
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l = mod_l
    layer=layer
    layer2=layer2
    offset= offset
    hole_w=hole_w
    hole_l=hole_l
    spacing=spacing
    delta=delta

    X1 = CrossSection()
    X1.add(width = wg_width, offset = (signal_body_w+gap_body)/2, layer = layer, name = 'wgtop', ports = ('intop', 'outtop'))
    X1.add(width = wg_width, offset = -(signal_body_w+gap_body)/2, layer = layer, name = 'wgbot', ports = ('inbot', 'outbot'))

    X2 = CrossSection()
    X2.add(width = wg_width, offset = (signal_end_w+gap_end)/2, layer = layer, name = 'wgtop', ports = ('intop', 'outtop'))
    X2.add(width = wg_width, offset = -(signal_end_w+gap_end)/2, layer = layer, name = 'wgbot', ports = ('inbot', 'outbot'))

    Xtrans21 = pp.transition(cross_section1 = X2,
                            cross_section2 = X1,
                            width_type = 'sine')

    Xtrans12 = pp.transition(cross_section1 = X1,
                            cross_section2 = X2,
                            width_type = 'sine')

    P1 = pp.straight(length = mod_l)
    P2 = pp.straight(length = pad_l)
    P3 = pp.straight(length = taper_l)

    WG1 = P2.extrude(X2)
    WG1.movex(-pad_l-taper_l)
    WG2 = P3.extrude(Xtrans21)
    WG2.movex(-taper_l)
    WG3 = P1.extrude(X1)
    WG4 = P3.extrude(Xtrans12)
    WG4.movex(mod_l)
    WG5 = P2.extrude(X2)
    WG5.movex(mod_l+taper_l)

    D1<<WG1
    D1<<WG2
    D1<<WG3
    D1<<WG4
    D1<<WG5

    D1.center=(0,0)



    #airhole
    X3 = CrossSection()
    X3.add(width = hole_w, offset =  (signal_body_w+gap_body+wg_width)/2+offset+hole_w/2, layer = layer2, name = 'output1', ports = ('susin1', 'susout1'))
    X3.add(width = hole_w, offset = - (signal_body_w+gap_body+wg_width)/2-offset-hole_w/2, layer = layer2, name = 'output2', ports = ('susin2', 'susout2'))

    X4 = CrossSection()
    X4.add(width = hole_w, offset = (signal_end_w+gap_end+wg_width)/2+offset+hole_w/2, layer = layer2, name = 'output1', ports = ('susin1', 'susout1'))
    X4.add(width = hole_w, offset = -(signal_end_w+gap_end+wg_width)/2-offset-hole_w/2, layer = layer2, name = 'output2', ports = ('susin2', 'susout2'))

    Xtrans34 = pp.transition(cross_section1 = X3,
                    cross_section2 = X4,
                    width_type = 'sine')

    Xtrans43 = pp.transition(cross_section1 = X4,
                    cross_section2 = X3,
                    width_type = 'sine')

    SusWG1 = P2.extrude(X4)
    SusWG1.movex(-pad_l-taper_l)
    SusWG2 = P3.extrude(Xtrans43)
    SusWG2.movex(-taper_l)
    SusWG3 = P1.extrude(X3)
    SusWG4 = P3.extrude(Xtrans34)
    SusWG4.movex(mod_l)
    SusWG5 = P2.extrude(X4)
    SusWG5.movex(mod_l+taper_l)

    D2<<SusWG1
    D2<<SusWG2
    D2<<SusWG3
    D2<<SusWG4
    D2<<SusWG5

    X5 = CrossSection()
    X5.add(width = hole_w, offset =  (signal_body_w+gap_body-wg_width)/2-offset-hole_w/2, layer = layer2, name = 'output1', ports = ('susin1', 'susout1'))
    X5.add(width = hole_w, offset = - (signal_body_w+gap_body-wg_width)/2+offset+hole_w/2, layer = layer2, name = 'output2', ports = ('susin2', 'susout2'))

    X6 = CrossSection()
    X6.add(width = hole_w, offset = (signal_end_w+gap_end-wg_width)/2-offset-hole_w/2, layer = layer2, name = 'output1', ports = ('susin1', 'susout1'))
    X6.add(width = hole_w, offset = -(signal_end_w+gap_end-wg_width)/2+offset+hole_w/2, layer = layer2, name = 'output2', ports = ('susin2', 'susout2'))

    Xtrans56 = pp.transition(cross_section1 = X5,
                    cross_section2 = X6,
                    width_type = 'sine')

    Xtrans65 = pp.transition(cross_section1 = X6,
                    cross_section2 = X5,
                    width_type = 'sine')

    SusWG6 = P2.extrude(X6)
    SusWG6.movex(-pad_l-taper_l)
    SusWG7 = P3.extrude(Xtrans65)
    SusWG7.movex(-taper_l)
    SusWG8 = P1.extrude(X5)
    SusWG9 = P3.extrude(Xtrans56)
    SusWG9.movex(mod_l)
    SusWG10 = P2.extrude(X6)
    SusWG10.movex(mod_l+taper_l)

    D2<<SusWG6
    D2<<SusWG7
    D2<<SusWG8
    D2<<SusWG9
    D2<<SusWG10
    D2.center=(0,0)

    mask1 = D3 << pg.rectangle(size = (hole_l, (signal_body_w+gap_body)*4), layer = layer2)
    mask1.movey(-(signal_body_w+gap_body)*2)

    total_length=(taper_l+pad_l)*2+mod_l
    maskarray1 = D4.add_array(D3, columns = ((total_length)/(hole_l+spacing)+delta), rows = 1, spacing = [spacing+hole_l,0])  # Reference the Device "D" that 3 references in it
    maskarray1.center=(0,0)

    AND = pg.boolean(A = D2, B = D4, operation = 'and', precision = 1e-6, num_divisions = [1,1], layer = layer2)
    # D3.center = (0,0)

    maskarray2 = D <<AND
    D<<D1

    D.add_port(name = 'lt', midpoint = [-(total_length)/2, (signal_end_w+gap_end)/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lb', midpoint = [-(total_length)/2, -(signal_end_w+gap_end)/2], width = wg_width, orientation = 180)
    D.add_port(name = 'rt', midpoint = [(total_length)/2, (signal_end_w+gap_end)/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rb', midpoint = [(total_length)/2, -(signal_end_w+gap_end)/2], width = wg_width, orientation = 0)
    D.add_port(name = 'center_down', midpoint = [0, 0], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = wg_width, orientation = 90)

    return(D)



def Mod_WG(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20,layer=4):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_body_w=signal_body_w
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l = mod_l
    layer=layer

    X1 = CrossSection()
    X1.add(width = wg_width, offset = (signal_body_w+gap_body)/2, layer = layer, name = 'wgtop', ports = ('intop', 'outtop'))
    X1.add(width = wg_width, offset = -(signal_body_w+gap_body)/2, layer = layer, name = 'wgbot', ports = ('inbot', 'outbot'))

    P1 = pp.straight(length = mod_l)
    WG3 = P1.extrude(X1)

    D1<<WG3
    D1.center=(0,0)

    D<<D1

    pathlength=P1.length()

    D.add_port(name = 'lt', midpoint = [-(mod_l)/2, (signal_body_w+gap_body)/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lb', midpoint = [-(mod_l)/2, -(signal_body_w+gap_body)/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lm', midpoint = [-(mod_l)/2, 0], width = wg_width, orientation = 180)
    D.add_port(name = 'rm', midpoint = [(mod_l)/2, 0], width = wg_width, orientation = 0)
    D.add_port(name = 'rt', midpoint = [(mod_l)/2, (signal_body_w+gap_body)/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rb', midpoint = [(mod_l)/2, -(signal_body_w+gap_body)/2], width = wg_width, orientation = 0)
    D.add_port(name = 'center_down', midpoint = [0, 0], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = wg_width, orientation = 90)

    return(D)

def Mod_WG_v2(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20,layer=4):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_body_w=signal_body_w
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l = mod_l
    layer=layer

    X1 = CrossSection()
    X1.add(width = wg_width, offset = (signal_body_w+gap_body)/2, layer = layer, name = 'wgtop', ports = ('intop', 'outtop'))
    X1.add(width = wg_width, offset = -(signal_body_w+gap_body)/2, layer = layer, name = 'wgbot', ports = ('inbot', 'outbot'))

    P1 = pp.straight(length = mod_l)
    WG3 = P1.extrude(X1)

    D1<<WG3
    D1.center=(0,0)

    D<<D1

    pathlength=P1.length()

    D.add_port(name = 'lt', midpoint = [-(mod_l)/2, (signal_body_w+gap_body)/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lb', midpoint = [-(mod_l)/2, -(signal_body_w+gap_body)/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lm', midpoint = [-(mod_l)/2, 0], width = wg_width, orientation = 180)
    D.add_port(name = 'rm', midpoint = [(mod_l)/2, 0], width = wg_width, orientation = 0)
    D.add_port(name = 'rt', midpoint = [(mod_l)/2, (signal_body_w+gap_body)/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rb', midpoint = [(mod_l)/2, -(signal_body_w+gap_body)/2], width = wg_width, orientation = 0)
    D.add_port(name = 'center_down', midpoint = [0, 0], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = wg_width, orientation = 90)

    return D, pathlength

def Cascade_Mod_WG(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20,layer=4):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_body_w=signal_body_w
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l = mod_l
    layer=layer
    
    #Crosssections
    cross_section = CrossSection().add(width = wg_width, offset = 0, layer = layer, ports = ['1','2'])

    # main electrodes

    period_y=gap_body*2+signal_body_w+pad_w
    num_y=3
    for ll in range(0, num_y):
        if ll==0:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG1= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG1.center=dev_center1
        if ll==1:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG2= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG2.center=dev_center1
        if ll==2:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG3= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG3.center=dev_center1

#Curved WG
    radius_wg2=(pad_w+gap_body*2+signal_body_w)/(2+sqrt(2))
    curve_turn1 = pp.euler(radius = radius_wg2, angle = -135, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn2 = pp.euler(radius = radius_wg2, angle = -45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn3 = pp.euler(radius = radius_wg2, angle = 45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn4 = pp.euler(radius = radius_wg2, angle = 135, p = 0.25, use_eff = True, num_pts = 720)
    
    topWG_bend1= D1.add_ref(Path().append([
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1
        ]).extrude(cross_section)).connect('1', ModWG1.ports['rb'])
    topWG_bend2= D1.add_ref(Path().append([
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4
        ]).extrude(cross_section)).connect('1', ModWG2.ports['rt'])
    D1.add_ref(pr.route_smooth(topWG_bend1.ports['2'],  ModWG2.ports['rb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    D1.add_ref(pr.route_smooth(topWG_bend2.ports['2'],  ModWG1.ports['rt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    

    topWG_bend3= D1.add_ref(Path().append([
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4
        ]).extrude(cross_section)).connect('1', ModWG2.ports['lb'])
    topWG_bend4= D1.add_ref(Path().append([
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1
        ]).extrude(cross_section)).connect('1', ModWG3.ports['lt'])
    D1.add_ref(pr.route_smooth(topWG_bend3.ports['2'],  ModWG3.ports['lb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    D1.add_ref(pr.route_smooth(topWG_bend4.ports['2'],  ModWG2.ports['lt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    
    D1.center=(0,0)

    D<<D1

    D.add_port(name = 'lb', midpoint = [ModWG1.xmin, ModWG1.ymin+wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lt', midpoint = [ModWG1.xmin, ModWG1.ymax-wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'rb', midpoint = [ModWG3.xmax, ModWG3.ymin+wg_width/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rt', midpoint = [ModWG3.xmax, ModWG3.ymax-wg_width/2], width = wg_width, orientation = 0)


    D.add_port(name = 'center_down', midpoint = [0, 0], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = wg_width, orientation = 90)

    return(D)

def Cascade_Mod_WG_v2(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20, pitch=500, layer=4):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_body_w=signal_body_w
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l = mod_l
    layer=layer
    
    #Crosssections
    cross_section = CrossSection().add(width = wg_width, offset = 0, layer = layer, ports = ['1','2'])

    # wgs
    period_y=pitch
    num_y=3
    for ll in range(0, num_y):
        if ll==0:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG1= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG1.center=dev_center1
        if ll==1:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG2= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG2.center=dev_center1
        if ll==2:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG3= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG3.center=dev_center1

#Curved WG
    radius_wg2=(pitch)/(2+sqrt(2))
    curve_turn1 = pp.euler(radius = radius_wg2, angle = -135, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn2 = pp.euler(radius = radius_wg2, angle = -45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn3 = pp.euler(radius = radius_wg2, angle = 45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn4 = pp.euler(radius = radius_wg2, angle = 135, p = 0.25, use_eff = True, num_pts = 720)
    
    topWG_bend1= D1.add_ref(Path().append([
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1
        ]).extrude(cross_section)).connect('1', ModWG1.ports['rb'])
    topWG_bend2= D1.add_ref(Path().append([
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4,
        ]).extrude(cross_section)).connect('1', ModWG2.ports['rt'])
    path1=D1.add_ref(pr.route_smooth(topWG_bend1.ports['2'],  ModWG2.ports['rb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path2=D1.add_ref(pr.route_smooth(topWG_bend2.ports['2'],  ModWG1.ports['rt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    

    topWG_bend3= D1.add_ref(Path().append([
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4
        ]).extrude(cross_section)).connect('1', ModWG2.ports['lb'])
    topWG_bend4= D1.add_ref(Path().append([
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1
        ]).extrude(cross_section)).connect('1', ModWG3.ports['lt'])
    path3=D1.add_ref(pr.route_smooth(topWG_bend3.ports['2'],  ModWG3.ports['lb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path4=D1.add_ref(pr.route_smooth(topWG_bend4.ports['2'],  ModWG2.ports['lt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    
    pathlength= mod_l*3+(curve_turn1.length()+curve_turn2.length()+2*radius_wg2+path1.xsize)+(curve_turn3.length()+curve_turn4.length()+2*radius_wg2+path3.xsize)
    D1.center=(0,0)

    D<<D1

    D.add_port(name = 'lb', midpoint = [ModWG1.xmin, ModWG1.ymin+wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lt', midpoint = [ModWG1.xmin, ModWG1.ymax-wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'rb', midpoint = [ModWG3.xmax, ModWG3.ymin+wg_width/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rt', midpoint = [ModWG3.xmax, ModWG3.ymax-wg_width/2], width = wg_width, orientation = 0)

    D.add_port(name = 'bottom_down', midpoint = [0, ModWG3.y], width = wg_width, orientation = -90)
    D.add_port(name = 'bottom_up', midpoint = [0, ModWG3.y], width = wg_width, orientation = 90)

    D.add_port(name = 'center_down', midpoint = [0, 0], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = wg_width, orientation = 90)

    D.add_port(name = 'top_down', midpoint = [0, ModWG1.y], width = wg_width, orientation = -90)
    D.add_port(name = 'top_up', midpoint = [0, ModWG1.y], width = wg_width, orientation = 90)
    return(D, pathlength)

def Cascade_Mod_WG_forOptDAQ(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10, mod_l1 = 20, mod_l2 = 20, mod_l3 = 20, pitch=500, layer=4):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_body_w=signal_body_w
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l1 = mod_l1
    mod_l2 = mod_l2
    mod_l3 = mod_l3
    layer=layer
    
    #Crosssections
    cross_section = CrossSection().add(width = wg_width, offset = 0, layer = layer, ports = ['1','2'])

    # wgs
    period_y=pitch
    num_y=3
    for ll in range(0, num_y):
        if ll==0:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG1= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l1,layer=layer))
            ModWG1.center=dev_center1
        if ll==1:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG2= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l2,layer=layer))
            ModWG2.center=dev_center1
            ModWG2.xmax=ModWG1.xmax
        if ll==2:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG3= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l3,layer=layer))
            ModWG3.center=dev_center1
            ModWG3.xmin=ModWG2.xmin



#Curved WG
    radius_wg2=(pitch)/(2+sqrt(2))
    curve_turn1 = pp.euler(radius = radius_wg2, angle = -135, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn2 = pp.euler(radius = radius_wg2, angle = -45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn3 = pp.euler(radius = radius_wg2, angle = 45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn4 = pp.euler(radius = radius_wg2, angle = 135, p = 0.25, use_eff = True, num_pts = 720)
    
    topWG_bend1= D1.add_ref(Path().append([
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1
        ]).extrude(cross_section)).connect('1', ModWG1.ports['rb'])
    topWG_bend2= D1.add_ref(Path().append([
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4,
        ]).extrude(cross_section)).connect('1', ModWG2.ports['rt'])
    path1=D1.add_ref(pr.route_smooth(topWG_bend1.ports['2'],  ModWG2.ports['rb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path2=D1.add_ref(pr.route_smooth(topWG_bend2.ports['2'],  ModWG1.ports['rt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    

    topWG_bend3= D1.add_ref(Path().append([
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4
        ]).extrude(cross_section)).connect('1', ModWG2.ports['lb'])
    topWG_bend4= D1.add_ref(Path().append([
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1
        ]).extrude(cross_section)).connect('1', ModWG3.ports['lt'])
    path3=D1.add_ref(pr.route_smooth(topWG_bend3.ports['2'],  ModWG3.ports['lb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path4=D1.add_ref(pr.route_smooth(topWG_bend4.ports['2'],  ModWG2.ports['lt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    
    pathlength= mod_l1+mod_l2+mod_l3+(curve_turn1.length()+curve_turn2.length()+2*radius_wg2+path1.xsize)+(curve_turn3.length()+curve_turn4.length()+2*radius_wg2+path3.xsize)
    D1.center=(0,0)

    D<<D1

    D.add_port(name = 'lb', midpoint = [ModWG1.xmin, ModWG1.ymin+wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lt', midpoint = [ModWG1.xmin, ModWG1.ymax-wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'rb', midpoint = [ModWG3.xmax, ModWG3.ymin+wg_width/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rt', midpoint = [ModWG3.xmax, ModWG3.ymax-wg_width/2], width = wg_width, orientation = 0)

    D.add_port(name = 'bottom_down', midpoint = [ModWG3.x, ModWG3.y], width = wg_width, orientation = -90)
    D.add_port(name = 'bottom_up', midpoint = [ModWG3.x, ModWG3.y], width = wg_width, orientation = 90)

    D.add_port(name = 'center_down', midpoint = [ModWG2.x, ModWG2.y], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [ModWG2.x, ModWG2.y], width = wg_width, orientation = 90)

    D.add_port(name = 'top_down', midpoint = [ModWG1.x, ModWG1.y], width = wg_width, orientation = -90)
    D.add_port(name = 'top_up', midpoint = [ModWG1.x, ModWG1.y], width = wg_width, orientation = 90)
    return(D, pathlength)

def Cascade_Mod_WG_v2_temp(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20, pitch=500, layer=4):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_body_w=signal_body_w
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l = mod_l
    layer=layer
    
    #Crosssections
    cross_section = CrossSection().add(width = wg_width, offset = 0, layer = layer, ports = ['1','2'])

    # wgs
    offset=50
    period_y=pitch
    num_y=3
    for ll in range(0, num_y):
        if ll==0:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG1= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG1.center=dev_center1
        if ll==1:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG2= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG2.center=dev_center1
        if ll==2:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG3= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG3.center=dev_center1

#Curved WG
    radius_wg2=(pitch)/(2+sqrt(2))
    curve_turn1 = pp.euler(radius = radius_wg2, angle = -135, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn2 = pp.euler(radius = radius_wg2, angle = -45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn3 = pp.euler(radius = radius_wg2, angle = 45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn4 = pp.euler(radius = radius_wg2, angle = 135, p = 0.25, use_eff = True, num_pts = 720)
    
    topWG_bend1= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG1.ports['rb'])
    topWG_bend2= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG2.ports['rt'])
    path1=D1.add_ref(pr.route_smooth(topWG_bend1.ports['2'],  ModWG2.ports['rb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path2=D1.add_ref(pr.route_smooth(topWG_bend2.ports['2'],  ModWG1.ports['rt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    

    topWG_bend3= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG2.ports['lb'])
    topWG_bend4= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG3.ports['lt'])
    path3=D1.add_ref(pr.route_smooth(topWG_bend3.ports['2'],  ModWG3.ports['lb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path4=D1.add_ref(pr.route_smooth(topWG_bend4.ports['2'],  ModWG2.ports['lt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    
    pathlength= mod_l*3+4*offset+(curve_turn1.length()+curve_turn2.length()+2*radius_wg2+path1.xsize)+(curve_turn3.length()+curve_turn4.length()+2*radius_wg2+path3.xsize)
    D1.center=(0,0)

    D<<D1

    D.add_port(name = 'lb', midpoint = [ModWG1.xmin, ModWG1.ymin+wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lt', midpoint = [ModWG1.xmin, ModWG1.ymax-wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'rb', midpoint = [ModWG3.xmax, ModWG3.ymin+wg_width/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rt', midpoint = [ModWG3.xmax, ModWG3.ymax-wg_width/2], width = wg_width, orientation = 0)


    D.add_port(name = 'center_down', midpoint = [0, 0], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = wg_width, orientation = 90)

    return(D, pathlength)

def Cascade_Mod_WG_v3(wg_width= 4,pad_w=150,signal_body_w=10,gap_body=6,pad_l = 10,taper_l = 10,mod_l = 20, pitch=500, layer=4):

    # generate device
    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()

    #Parameters
    wg_width= wg_width
    pad_w=pad_w
    signal_body_w=signal_body_w
    gap_body=gap_body
    pad_l = pad_l
    taper_l = taper_l
    mod_l = mod_l
    layer=layer
    
    #Crosssections
    cross_section = CrossSection().add(width = wg_width, offset = 0, layer = layer, ports = ['1','2'])

    # wgs
    offset=400
    period_y=pitch
    num_y=3
    for ll in range(0, num_y):
        if ll==0:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG1= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG1.center=dev_center1
        if ll==1:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG2= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG2.center=dev_center1
        if ll==2:
            dev_center1 = [ 0 , ((num_y - 1)/2-ll)*period_y]
            ModWG3= D1.add_ref(Mod_WG(wg_width= wg_width,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body,mod_l = mod_l,layer=layer))
            ModWG3.center=dev_center1

    #Curved WG
    radius_wg2=(period_y)/(2+sqrt(2))
    curve_turn1 = pp.euler(radius = radius_wg2, angle = -135, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn2 = pp.euler(radius = radius_wg2, angle = -45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn3 = pp.euler(radius = radius_wg2, angle = 45, p = 0.25, use_eff = True, num_pts = 720)
    curve_turn4 = pp.euler(radius = radius_wg2, angle = 135, p = 0.25, use_eff = True, num_pts = 720)
    
    topWG_bend1= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG3.ports['rt'])
    topWG_bend2= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG2.ports['rb'])
    path1=D1.add_ref(pr.route_smooth(topWG_bend1.ports['2'],  ModWG2.ports['rt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path2=D1.add_ref(pr.route_smooth(topWG_bend2.ports['2'],  ModWG3.ports['rb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    

    topWG_bend3= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn3,
        pp.straight(length=2*radius_wg2),
        curve_turn4,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG1.ports['lb'])
    topWG_bend4= D1.add_ref(Path().append([
        pp.straight(length=offset),
        curve_turn2,
        pp.straight(length=2*radius_wg2),
        curve_turn1,
        pp.straight(length=offset)
        ]).extrude(cross_section)).connect('1', ModWG2.ports['lt'])
    
    path3=D1.add_ref(pr.route_smooth(topWG_bend3.ports['2'],  ModWG2.ports['lb'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    path4=D1.add_ref(pr.route_smooth(topWG_bend4.ports['2'],  ModWG1.ports['lt'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer))
    
    pathlength= mod_l*3+4*offset+(curve_turn1.length()+curve_turn2.length()+2*radius_wg2+path1.xsize)+(curve_turn3.length()+curve_turn4.length()+2*radius_wg2+path3.xsize)
    D1.center=(0,0)

    D<<D1

    D.add_port(name = 'lb', midpoint = [ModWG3.xmin, ModWG3.ymin+wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'lt', midpoint = [ModWG3.xmin, ModWG3.ymax-wg_width/2], width = wg_width, orientation = 180)
    D.add_port(name = 'rb', midpoint = [ModWG1.xmax, ModWG1.ymin+wg_width/2], width = wg_width, orientation = 0)
    D.add_port(name = 'rt', midpoint = [ModWG1.xmax, ModWG1.ymax-wg_width/2], width = wg_width, orientation = 0)


    D.add_port(name = 'center_down', midpoint = [0, 0], width = wg_width, orientation = -90)
    D.add_port(name = 'center_up', midpoint = [0, 0], width = wg_width, orientation = 90)

    return(D, pathlength)

def WGCross(wg_single = 0.8, wg_taper = 3.5,tlength=4,  clength=176, layer=2):
    # wg_offset=4
    # tlength=30
    # clength=176
    # cwidth=8
    # wg_single = 0.8
    # wg_taper = 3.5
    D = Device()  

    cross_section_single = CrossSection()
    cross_section_single.add(width = wg_single, offset = 0,  name = 'mid', layer = layer, ports = ['in','out'])

    cross_section_multi = CrossSection()
    cross_section_multi.add(width = wg_taper, offset = 0,  name = 'mid', layer = layer, ports = ['in','out'])

    PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'linear')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'linear')

    cross_section_body = CrossSection()
    cross_section_body.add(width = wg_taper, offset = 0,  name = 'mid', layer = layer, ports = ['in','out'])

    center1= pp.straight(clength)
    center2= D.add_ref(Path().append([center1]).extrude(cross_section_body)).rotate(90)
    center3= D.add_ref(Path().append([center1]).extrude(cross_section_body))
    center2.center=(0,0)
    center3.center=(0,0)

    taper1= pp.straight(tlength)
    input1= D.add_ref(Path().append([taper1]).extrude(PositiveTaper1)).connect('out', center2.ports['in'])
    output1= D.add_ref(Path().append([taper1]).extrude(NegativeTaper1)).connect('in', center2.ports['out'])
    input2= D.add_ref(Path().append([taper1]).extrude(PositiveTaper1)).connect('out', center3.ports['in'])
    output2= D.add_ref(Path().append([taper1]).extrude(NegativeTaper1)).connect('in', center3.ports['out'])

    D.center=(0,0)
    D.add_port(name = 'centerdown', midpoint = [0,0], width = wg_single, orientation = -90)
    D.add_port(name = 'centerup', midpoint = [0,0], width = wg_single, orientation = 90)
    D.add_port(name = 'l', midpoint = [(-tlength*2-clength)/2,0], width = wg_single, orientation = 180)
    D.add_port(name = 'r', midpoint = [(tlength*2+clength)/2,0], width = wg_single, orientation = 0)
    D.add_port(name = 't', midpoint = [0,(tlength*2+clength)/2], width = wg_single, orientation = -90)
    D.add_port(name = 'b', midpoint = [0,-(tlength*2+clength)/2], width = wg_single, orientation = 90)
    return D

def RingAndSTWG(radius=80, ring_width=4, bus_width=4, length=200, wgcp=1, layer=4, layer2=10):

    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()
    D6 = Device()

    # radius=80, width=4, length=200, wgcp=1, layer=4, layer2=10, offset=4, hole_w=3, hole_l=5, spacing=10, delta=0, angle_delta=0
    
    ring1 = D4.add_ref(ring_circle(radius = radius, width = ring_width, angle_resolution = 0.5, layer = layer2))
    coupler1 = D4.add_ref(coupler_straight(width = bus_width, length = length, layer = layer)).connect(port = 'coup', destination = ring1.ports['l']).move([-wgcp,0])
   
    D<<D4

    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = ring_width, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = ring_width, orientation = -90)
    D.add_port(name = '1', midpoint = [coupler1.center[0],coupler1.ymax], width = bus_width, orientation = 90)
    D.add_port(name = '2', midpoint = [coupler1.center[0],coupler1.ymin], width = bus_width, orientation = 270)  
    return D

def RingAndPulleyWG(radius=80, ring_width=4, bus_width=4,length=200, wgcp=1, clength=5, layer=4, layer2=10):

    D = Device()
    D1 = Device()
    D2 = Device()
    D3 = Device()
    D4 = Device()
    D5 = Device()
    D6 = Device()

    cross_section_single = CrossSection().add(width = bus_width, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
    
    # ring & coupler 

    coupler_angle=clength/radius/pi*180

    ring1= D4.add_ref(ring_circle(radius = radius, width =ring_width, angle_resolution = 0.5, layer = layer))
    coupler1=D4.add_ref(coupler_pulley(width = bus_width, radius = radius,angle =coupler_angle, gap=0, layer = layer, use_eff = False, p = 0)).connect('gap_center', ring1.ports['l']).move([-wgcp,0])
       
    coupler_out1= D4.add_ref(Path().append([pp.straight(length = (length-(coupler1.ymax-coupler1.ymin))/2)]).extrude(cross_section_single)).connect('1', coupler1.ports['d'])
    coupler_in1= D4.add_ref(Path().append([pp.straight(length = (length-(coupler1.ymax-coupler1.ymin))/2)]).extrude(cross_section_single)).connect('2', coupler1.ports['u'])

    D<<D4
    D<<D3

    D.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = ring_width, orientation = 90)
    D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = ring_width, orientation = -90)
    D.add_port(name = '1', midpoint = [coupler_in1.xmax-bus_width/2,coupler_in1.ymax], width = bus_width, orientation = 90)
    D.add_port(name = '2', midpoint = [coupler_out1.xmax-bus_width/2,coupler_out1.ymin], width = bus_width, orientation = 270)  
    return D

def BraggedDC(wg_single=0.8,cp_len=63.5,gap=0.8,DC_offset=50,Bragg_grating_length=1194,Bragg_perturb=0.2,Bragg_width=1.1
              ,Bragg_fin_gap_ratio=0.25, Bragg_tlength=100,Bragg_fin_tlength=50,Bragg_wl_start=403.88,Bragg_wl_end=409.09,BraggMMI_layer=4):
    D = Device()
#MMI Variables
    #wg_single-waveguide for the tip of the MMI taper,typically the main wg width of the whole device
    #cp_len-DC coupling length
    #gap-DC coupling gap
    #Bragg_grating_length-length of chirped Bragg grating
    #Bragg_perturb-pertubation amount of chirped Bragg grating as fine size(one sided)
    #Bragg_width-width of chirped Bragg grating
    #Bragg_fin_gap_ratio-ratio between fin size and gap of fin, typically set to 0.25
    #Bragg_tlength-taper length between wg_single and Bragg_width
    #Bragg_fin_tlength-taper length for growing the fin size for the start of the grating to avoid harsh reflections
    #Bragg_wl_start-start wavelength for chirped Bragg grating
    #Bragg_wl_end-end wavelength for chirped Bragg grating
    #BraggMMI_layer-layer for the entire device, typically layer_wg
    #Define the MMI function

    
    #Define the chirped Bragg grating

    def chirpBragg(chirped_Bragg_length,chirped_Bragg_width,chirped_Bragg_perturb,chirped_Bragg_wl_start,chirped_Bragg_wl_end,chirped_Bragg_fin_gap_ratio):
        D=Device()
        chirped_Bragg_wl_start=chirped_Bragg_wl_start/1000
        chirped_Bragg_wl_end=chirped_Bragg_wl_end/1000
        wl_avg=(chirped_Bragg_wl_start+chirped_Bragg_wl_end)/2
        wl_fin=chirped_Bragg_fin_gap_ratio*wl_avg
        p=chirped_Bragg_width+(2*chirped_Bragg_perturb)
        #Number of periods is just gonna be an approximation
        num_periods=round(chirped_Bragg_length/wl_avg)
        #Step size should be linear
        step_size=(chirped_Bragg_wl_end-chirped_Bragg_wl_start)/num_periods
        sequence=0
        for i in range(num_periods):
            sequence = i+sequence
            fins = D.add_ref(pg.rectangle(size = (wl_fin, p), layer = BraggMMI_layer)).movex(chirped_Bragg_wl_start*i).movex((step_size*sequence)).movey(-p/2)
        P = pp.straight(length=chirped_Bragg_length)
        X = CrossSection()
        X.add(width = chirped_Bragg_width, offset = 0, layer = BraggMMI_layer)
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg
        D.add_port(name = 'BraggLeft', midpoint = [0,0], width = chirped_Bragg_width, orientation = 180)
        D.add_port(name = 'BraggRight', midpoint = [chirped_Bragg_length,0], width = chirped_Bragg_width, orientation = 0)
        return D
    #Define the taper that adiabatically increases fin width
    #Define the taper that adiabatically increases fin width
    #The issue right now is that the number of periods is an approximation from averaging, so basically I have no control over where the grating stops
    #So I want 404nm everywhere for example but I get 323nm at the last fin, but I can control the start, so lemme flip this right now
    #Basically let me ramp DOWN instead of up from the right to the left and space in one wavelength period
    def Bragg_Ramp(Bragg_ramp_length,Bragg_ramp_width,Bragg_ramp_perturb,Bragg_ramp_wl,Bragg_ramp_fin_gap_ratio):
        D=Device()
        Bragg_ramp_wl=Bragg_ramp_wl/1000
        wl_fin=Bragg_ramp_fin_gap_ratio*Bragg_ramp_wl
        p=2*Bragg_ramp_perturb
        #Number of periods is just gonna be an approximation
        num_periods=round(Bragg_ramp_length/Bragg_ramp_wl)
        #Step size should be linear
        ramp=0
        j=0
        #This for loop counts downwards from num_periods to 0
        #range(num_periods) is actually 0 to num_periods-1 with +1 increments
        #So I want num_periods-1 to 0 with -1 increments so start at num_periods-1 and end at -1(This tends to overflow so end at 0)
        for i in range(num_periods-1,0,-1):
            #I insert dummy variable j for the movex command to count up and i will count down
            j=j+1
            #Add a linear ramp up so 90% is linear ramp up and last 10% is good
            #This if statement is true regardless of whether I count up or down
            if i<(num_periods*0.9):
                ramp=Bragg_ramp_width+(i*p/(num_periods*0.9))
            else:
                ramp=Bragg_ramp_width+1*p
            #Now I wanna place the fins from right to left
            #So as i progresses, I am decrementing so let's start all the way to the right
            fins = D.add_ref(pg.rectangle(size = (wl_fin, ramp), layer = BraggMMI_layer)).movex(Bragg_ramp_length-(Bragg_ramp_wl*j)).movey(-ramp/2)
        P = pp.straight(length=Bragg_ramp_length)
        X = CrossSection()
        X.add(width = Bragg_ramp_width, offset = 0, layer = BraggMMI_layer)
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg
        D.add_port(name = 'in', midpoint = [0,0], width = Bragg_ramp_width, orientation = 180)
        D.add_port(name = 'out', midpoint = [Bragg_ramp_length,0], width = Bragg_ramp_width, orientation = 0)
        return D
    #Create the MMI
    DC=D.add_ref(Directional_coupler_v2(width = wg_single, cp_len=cp_len, gap=gap, offset=DC_offset, taperlength=100, layer = BraggMMI_layer))
    #Create the chirped Bragg grating
    BraggTop = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    BraggBot = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    #Right sides need to have an adiabatic ramp in fin size
    #Create the Bragg fin ramps
    buffer_TopRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    buffer_BotRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    #Create normal tapers
    taper_TR = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_BR = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_TL = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    taper_BL = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    taper_TR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    taper_BR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    b_TopRight = D << buffer_TopRight
    b_BotRight = D << buffer_BotRight
    #Connect everything together
    taper_TR.connect(port = 2, destination = b_TopRight.ports['in'])
    DC.connect(port = 'out1', destination = taper_TR.ports[1])
    taper_BR.connect(port = 1, destination = DC.ports['out2'])
    taper_TL.connect(port = 2, destination = DC.ports['in1'])
    taper_BL.connect(port = 2, destination = DC.ports['in2'])
    b_BotRight.connect(port = 'in', destination =  taper_BR.ports[2])
    BraggTop.connect(port = 'BraggLeft', destination = b_TopRight.ports['out'])
    BraggBot.connect(port = 'BraggLeft', destination = b_BotRight.ports['out'])
    taper_TR2.connect(port = 1, destination = BraggTop.ports['BraggRight'])
    taper_BR2.connect(port = 1, destination = BraggBot.ports['BraggRight'])
    #Define ports
    
    D_joined = pg.union(D, by_layer = False, layer = BraggMMI_layer)

    D_joined.add_port(name = 'centerdown', midpoint = DC.center, width = wg_single, orientation = -90)
    D_joined.add_port(name = 'centerup', midpoint = DC.center, width = wg_single, orientation = 90)
    D_joined.add_port(name = 'lt', midpoint = [taper_TL.xmin, taper_TL.y], width = wg_single, orientation = 180)
    D_joined.add_port(name = 'lb', midpoint = [taper_BL.xmin,taper_BL.y], width = wg_single, orientation = 180)
    D_joined.add_port(name = 'rt', midpoint = [taper_TR2.xmax, taper_TR2.y], width = wg_single, orientation = 0)
    D_joined.add_port(name = 'rb', midpoint = [taper_BR2.xmax,taper_BR2.y], width = wg_single, orientation = 0)


    return D_joined

def DCBraggedDC(wg_single=0.8,cp_len=63.5,gap=0.8,DC_offset=50,Bragg_grating_length=1194,Bragg_perturb=0.2,Bragg_width=1.1
              ,Bragg_fin_gap_ratio=0.25, Bragg_tlength=100,Bragg_fin_tlength=50,Bragg_wl_start=403.88,Bragg_wl_end=409.09,BraggMMI_layer=4):
    D = Device()
#MMI Variables
    #wg_single-waveguide for the tip of the MMI taper,typically the main wg width of the whole device
    #cp_len-DC coupling length
    #gap-DC coupling gap
    #Bragg_grating_length-length of chirped Bragg grating
    #Bragg_perturb-pertubation amount of chirped Bragg grating as fine size(one sided)
    #Bragg_width-width of chirped Bragg grating
    #Bragg_fin_gap_ratio-ratio between fin size and gap of fin, typically set to 0.25
    #Bragg_tlength-taper length between wg_single and Bragg_width
    #Bragg_fin_tlength-taper length for growing the fin size for the start of the grating to avoid harsh reflections
    #Bragg_wl_start-start wavelength for chirped Bragg grating
    #Bragg_wl_end-end wavelength for chirped Bragg grating
    #BraggMMI_layer-layer for the entire device, typically layer_wg
    #Define the MMI function

    
    #Define the chirped Bragg grating

    def chirpBragg(chirped_Bragg_length,chirped_Bragg_width,chirped_Bragg_perturb,chirped_Bragg_wl_start,chirped_Bragg_wl_end,chirped_Bragg_fin_gap_ratio):
        D=Device()
        chirped_Bragg_wl_start=chirped_Bragg_wl_start/1000
        chirped_Bragg_wl_end=chirped_Bragg_wl_end/1000
        wl_avg=(chirped_Bragg_wl_start+chirped_Bragg_wl_end)/2
        wl_fin=chirped_Bragg_fin_gap_ratio*wl_avg
        p=chirped_Bragg_width+(2*chirped_Bragg_perturb)
        #Number of periods is just gonna be an approximation
        num_periods=round(chirped_Bragg_length/wl_avg)
        #Step size should be linear
        step_size=(chirped_Bragg_wl_end-chirped_Bragg_wl_start)/num_periods
        sequence=0
        for i in range(num_periods):
            sequence = i+sequence
            fins = D.add_ref(pg.rectangle(size = (wl_fin, p), layer = BraggMMI_layer)).movex(chirped_Bragg_wl_start*i).movex((step_size*sequence)).movey(-p/2)
        P = pp.straight(length=chirped_Bragg_length)
        X = CrossSection()
        X.add(width = chirped_Bragg_width, offset = 0, layer = BraggMMI_layer)
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg
        D.add_port(name = 'BraggLeft', midpoint = [0,0], width = chirped_Bragg_width, orientation = 180)
        D.add_port(name = 'BraggRight', midpoint = [chirped_Bragg_length,0], width = chirped_Bragg_width, orientation = 0)
        return D
    #Define the taper that adiabatically increases fin width
    #Define the taper that adiabatically increases fin width
    #The issue right now is that the number of periods is an approximation from averaging, so basically I have no control over where the grating stops
    #So I want 404nm everywhere for example but I get 323nm at the last fin, but I can control the start, so lemme flip this right now
    #Basically let me ramp DOWN instead of up from the right to the left and space in one wavelength period
    def Bragg_Ramp(Bragg_ramp_length,Bragg_ramp_width,Bragg_ramp_perturb,Bragg_ramp_wl,Bragg_ramp_fin_gap_ratio):
        D=Device()
        Bragg_ramp_wl=Bragg_ramp_wl/1000
        wl_fin=Bragg_ramp_fin_gap_ratio*Bragg_ramp_wl
        p=2*Bragg_ramp_perturb
        #Number of periods is just gonna be an approximation
        num_periods=round(Bragg_ramp_length/Bragg_ramp_wl)
        #Step size should be linear
        ramp=0
        j=0
        #This for loop counts downwards from num_periods to 0
        #range(num_periods) is actually 0 to num_periods-1 with +1 increments
        #So I want num_periods-1 to 0 with -1 increments so start at num_periods-1 and end at -1(This tends to overflow so end at 0)
        for i in range(num_periods-1,0,-1):
            #I insert dummy variable j for the movex command to count up and i will count down
            j=j+1
            #Add a linear ramp up so 90% is linear ramp up and last 10% is good
            #This if statement is true regardless of whether I count up or down
            if i<(num_periods*0.9):
                ramp=Bragg_ramp_width+(i*p/(num_periods*0.9))
            else:
                ramp=Bragg_ramp_width+1*p
            #Now I wanna place the fins from right to left
            #So as i progresses, I am decrementing so let's start all the way to the right
            fins = D.add_ref(pg.rectangle(size = (wl_fin, ramp), layer = BraggMMI_layer)).movex(Bragg_ramp_length-(Bragg_ramp_wl*j)).movey(-ramp/2)
        P = pp.straight(length=Bragg_ramp_length)
        X = CrossSection()
        X.add(width = Bragg_ramp_width, offset = 0, layer = BraggMMI_layer)
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg
        D.add_port(name = 'in', midpoint = [0,0], width = Bragg_ramp_width, orientation = 180)
        D.add_port(name = 'out', midpoint = [Bragg_ramp_length,0], width = Bragg_ramp_width, orientation = 0)
        return D
    #Create the MMI
    DC=D.add_ref(Directional_coupler_v2(width = wg_single, cp_len=cp_len, gap=gap, offset=DC_offset, taperlength=100, layer = BraggMMI_layer))
    DC2=D.add_ref(Directional_coupler_v2(width = wg_single, cp_len=cp_len, gap=gap, offset=DC_offset, taperlength=100, layer = BraggMMI_layer))
    
    #Create the chirped Bragg grating
    BraggTop = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    BraggBot = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    #Right sides need to have an adiabatic ramp in fin size
    #Create the Bragg fin ramps
    buffer_TopRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    buffer_BotRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    #Create normal tapers
    taper_TR = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_BR = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_TL = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    taper_BL = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    taper_TR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    taper_BR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = wg_single, port = 0, layer = BraggMMI_layer)
    b_TopRight = D << buffer_TopRight
    b_BotRight = D << buffer_BotRight
    taper_TR3 = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_BR3 = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)

    e_TopRight = D << buffer_TopRight
    e_BotRight = D << buffer_BotRight
    
    #Connect everything together
    taper_TR.connect(port = 2, destination = b_TopRight.ports['in'])
    DC.connect(port = 'out1', destination = taper_TR.ports[1])
    taper_BR.connect(port = 1, destination = DC.ports['out2'])
    taper_TL.connect(port = 2, destination = DC.ports['in1'])
    taper_BL.connect(port = 2, destination = DC.ports['in2'])

    b_BotRight.connect(port = 'in', destination =  taper_BR.ports[2])

    BraggTop.connect(port = 'BraggLeft', destination = b_TopRight.ports['out'])
    BraggBot.connect(port = 'BraggLeft', destination = b_BotRight.ports['out'])

    e_TopRight.connect(port = 'out', destination = BraggTop.ports['BraggRight'])
    e_BotRight.connect(port = 'out', destination = BraggBot.ports['BraggRight'])

    taper_TR2.connect(port = 1, destination = e_TopRight.ports['in'])
    taper_BR2.connect(port = 1, destination = e_BotRight.ports['in'])


    DC2.connect(port = 'in1', destination = taper_TR2.ports[2])
    
    
    #Define ports
    
    D_joined = pg.union(D, by_layer = False, layer = BraggMMI_layer)
    D_joined.add_port(name = 'centerdown', midpoint = DC.center, width = wg_single, orientation = -90)
    D_joined.add_port(name = 'centerup', midpoint = DC.center, width = wg_single, orientation = 90)
    D_joined.add_port(name = 'lt', midpoint = [taper_TL.xmin, taper_TL.y], width = wg_single, orientation = 180)
    D_joined.add_port(name = 'lb', midpoint = [taper_BL.xmin,taper_BL.y], width = wg_single, orientation = 180)
    D_joined.add_port(name = 'rt', port =  DC2.ports['out1'])
    D_joined.add_port(name = 'rb', port =  DC2.ports['out2'])


    return D_joined
#Define ramped Bragg
def ramped_chirped_Bragg(chirped_Bragg_ramp_length,Bragg_tlength,chirped_Bragg_length_guess,single_width,chirped_Bragg_width,chirped_Bragg_perturb,
                        chirped_Bragg_wl_start_nm,chirped_Bragg_wl_end_nm,chirped_Bragg_fin_gap_ratio,layer,symmetry):
        Z=Device()
        chirped_Bragg_wl_start=chirped_Bragg_wl_start_nm/1000
        chirped_Bragg_wl_end=chirped_Bragg_wl_end_nm/1000

        wl_avg=(chirped_Bragg_wl_start+chirped_Bragg_wl_end)/2
        wl_fin=chirped_Bragg_fin_gap_ratio*wl_avg

        p=chirped_Bragg_width+(2*chirped_Bragg_perturb)

        #Number of periods is just gonna be an approximation
        num_periods=round(chirped_Bragg_length_guess/wl_avg)

        #Step size should be linear
        step_size=(chirped_Bragg_wl_end-chirped_Bragg_wl_start)/num_periods
        sequence=0
        for i in range(num_periods):
                sequence = i+sequence
                fins = Z.add_ref(pg.rectangle(size = (wl_fin, p), layer = layer)).movex(chirped_Bragg_wl_start*i).movex((step_size*sequence)).movey(-p/2)

        #After the guess and the rounding of fins number, then use the fin number to refine the final length
        chirped_Bragg_length_real = fins.xmax
        P = pp.straight(length=(chirped_Bragg_length_real))
        X = CrossSection()
        X.add(width = chirped_Bragg_width, offset = 0, layer = layer)
        straight_Bragg = P.extrude(X)
        straight = Z<<straight_Bragg

        #CLAYTON: Add tapers and ramp
        taper_L = Z<<pg.taper(length = Bragg_tlength, width1 = single_width, width2 = chirped_Bragg_width, port = 0, layer = layer)
        taper_R = Z<<pg.taper(length = Bragg_tlength, width1 = single_width, width2 = chirped_Bragg_width, port = 0, layer = layer)

        #FIX BRAGG RAMP WHY DOES IT TAKE SO LONG TO RUN??
        def Bragg_Ramp_Left(Bragg_ramp_length,Bragg_ramp_width,Bragg_ramp_perturb,Bragg_ramp_wl,wl_fin_avg):
                M=Device()
                #I should keep the fin size from the rest of the grating
                wl_fin=wl_fin_avg
                p=2*Bragg_ramp_perturb
                #Number of periods is just gonna be an approximation
                num_periods_ramp=round(Bragg_ramp_length/Bragg_ramp_wl)
                #Step size should be linear
                ramp=0
                j=0
                #This for loop counts downwards from num_periods to 0
                #range(num_periods) is actually 0 to num_periods-1 with +1 increments
                #So I want num_periods-1 to 0 with -1 increments so start at num_periods-1 and end at -1(This tends to overflow so end at 0)
                for i in range(num_periods_ramp-1,0,-1):
                #for i in range(num_periods-1,0,-1):
                        #I insert dummy variable j for the movex command to count up and i will count down
                        j=j+1
                        #Add a linear ramp up so 90% is linear ramp up and last 10% is good
                        #This if statement is true regardless of whether I count up or down
                        if i<(num_periods_ramp*0.9):
                                ramp=Bragg_ramp_width+(i*p/(num_periods_ramp*0.9))
                        else:
                                ramp=Bragg_ramp_width+1*p
                        #Now I wanna place the fins from right to left
                        #So as i progresses, I am decrementing so let's start all the way to the right
                        fins = M.add_ref(pg.rectangle(size = (wl_fin, ramp), layer = layer)).movex(Bragg_ramp_length-(Bragg_ramp_wl*j)).movey(-ramp/2)
                P = pp.straight(length=Bragg_ramp_length)
                X = CrossSection()
                X.add(width = Bragg_ramp_width, offset = 0, layer = layer)
                straight_Bragg = P.extrude(X)
                straight = M<<straight_Bragg
                
                #M_joined = pg.union(M, by_layer = False, layer = layer_wg)
                M.add_port(name = 'in', midpoint = [0,0], width = Bragg_ramp_width, orientation = 180)
                M.add_port(name = 'out', midpoint = [Bragg_ramp_length,0], width = Bragg_ramp_width, orientation = 0)
                return M


        #Bragg Ramp Right must enumerate loop upwards
        def Bragg_Ramp_Right(Bragg_ramp_length,Bragg_ramp_width,Bragg_ramp_perturb,Bragg_ramp_wl,wl_fin_avg):
                M=Device()
                #I should keep the fin size from the rest of the grating
                wl_fin=wl_fin_avg
                p=2*Bragg_ramp_perturb
                #Number of periods is just gonna be an approximation
                num_periods_ramp=round(Bragg_ramp_length/Bragg_ramp_wl)
                #Step size should be linear
                ramp=0
                j=0
                #This for loop counts up like normal
                for i in range(0,num_periods_ramp,1):
                #for i in range(num_periods-1,0,-1):
                        #I insert dummy variable j for the movex command to count up and i will count down
                        j=j+1
                        #Add a linear ramp up so 90% is linear ramp up and last 10% is good
                        #This if statement is true regardless of whether I count up or down
                        if i<(num_periods_ramp*0.1):
                                ramp=Bragg_ramp_width+1*p
                        else:
                                ramp=Bragg_ramp_width+((num_periods_ramp-i)*p/(num_periods_ramp*0.9))
                        #Now I wanna place the fins from right to left
                        #So as i progresses, I am decrementing so let's start all the way to the right
                        fins = M.add_ref(pg.rectangle(size = (wl_fin, ramp), layer = layer)).movex((Bragg_ramp_wl*j)).movey(-ramp/2)
                P = pp.straight(length=Bragg_ramp_length)
                X = CrossSection()
                X.add(width = Bragg_ramp_width, offset = 0, layer = layer)
                straight_Bragg = P.extrude(X)
                straight = M<<straight_Bragg
                
                #M_joined = pg.union(M, by_layer = False, layer = layer_wg)
                M.add_port(name = 'in', midpoint = [0,0], width = Bragg_ramp_width, orientation = 180)
                M.add_port(name = 'out', midpoint = [Bragg_ramp_length,0], width = Bragg_ramp_width, orientation = 0)
                return M



        #CLAYTON: Connect ramp and tapers to chirped Bragg
        Z.add_port(name = 'l', midpoint = [0,0], width = chirped_Bragg_width, orientation = 180)
        Z.add_port(name = 'r', midpoint = [chirped_Bragg_length_real,0], width = chirped_Bragg_width, orientation = 0)

        ramp_left = Z<<Bragg_Ramp_Left(Bragg_ramp_length=chirped_Bragg_ramp_length,Bragg_ramp_width=chirped_Bragg_width,
                        Bragg_ramp_perturb=chirped_Bragg_perturb,Bragg_ramp_wl=chirped_Bragg_wl_start,
                        wl_fin_avg=wl_fin)



        if symmetry == 0:
                taper_R.connect(port = 2, destination = Z.ports['r'])
                ramp_left.connect(port = 'out', destination = Z.ports['l'])
                taper_L.connect(port = 2, destination = ramp_left.ports['in'])
                #CLAYTON: Left is lt and right is rt now for convenience
                #CLAYTON: This superstructure is now longer so I push back a ramp and taper and push forward a taper
                Z.add_port(name = 'lt', midpoint = [-(chirped_Bragg_ramp_length+Bragg_tlength),0], width = chirped_Bragg_width, orientation = 180)
                Z.add_port(name = 'rt', midpoint = [chirped_Bragg_length_real+Bragg_tlength,0], width = chirped_Bragg_width, orientation = 0)
        else:
                #Use the wl end for this one
                ramp_right = Z<<Bragg_Ramp_Right(Bragg_ramp_length=chirped_Bragg_ramp_length,Bragg_ramp_width=chirped_Bragg_width,
                        Bragg_ramp_perturb=chirped_Bragg_perturb,Bragg_ramp_wl=chirped_Bragg_wl_end,
                        wl_fin_avg=wl_fin)

                ramp_right.connect(port = 'in', destination = Z.ports['r'])
                ramp_right.movex(-wl_fin)
                
                taper_R.connect(port = 2, destination = ramp_right.ports['out'])
                ramp_left.connect(port = 'out', destination = Z.ports['l'])
                taper_L.connect(port = 2, destination = ramp_left.ports['in'])
                #CLAYTON: Left is lt and right is rt now for convenience
                #CLAYTON: This superstructure is now longer so I push back a ramp and taper and push forward a ramp and a taper
                #Push back a fin too SO RT MUST ALSO MOVE LEFT
                Z.add_port(name = 'lt', midpoint = [-(chirped_Bragg_ramp_length+Bragg_tlength),0], width = chirped_Bragg_width, orientation = 180)
                Z.add_port(name = 'rt', midpoint = [chirped_Bragg_length_real+chirped_Bragg_ramp_length+Bragg_tlength-wl_fin,0], width = chirped_Bragg_width, orientation = 0)


        #CLAYTON: Left is lt and right is rt now for convenience
        #CLAYTON: This superstructure is now longer so I push back a ramp and taper and push forward a ramp and a taper
        #Z_joined = pg.union(Z, by_layer = False, layer = layer_wg)
        #Z_joined.add_port(name = 'lt', midpoint = [-(chirped_Bragg_ramp_length+Bragg_tlength),0], width = chirped_Bragg_width, orientation = 180)
        #Z_joined.add_port(name = 'rt', midpoint = [chirped_Bragg_length_real+chirped_Bragg_ramp_length+Bragg_tlength,0], width = chirped_Bragg_width, orientation = 0)
        return Z

def BraggedDC_v2(wg_single,cp_len,gap,DC_offset,Bragg_grating_length,Bragg_perturb,Bragg_width,
              Bragg_fin_gap_ratio, Bragg_tlength,Bragg_fin_tlength,Bragg_wl_start,Bragg_wl_end,
              layer,symmetry):
    D = Device()
    #MMI Variables
    #wg_single-waveguide for the tip of the MMI taper,typically the main wg width of the whole device
    #cp_len-DC coupling length
    #gap-DC coupling gap
    #Bragg_grating_length-length of chirped Bragg grating
    #Bragg_perturb-pertubation amount of chirped Bragg grating as fine size(one sided)
    #Bragg_width-width of chirped Bragg grating
    #Bragg_fin_gap_ratio-ratio between fin size and gap of fin, typically set to 0.25
    #Bragg_tlength-taper length between wg_single and Bragg_width
    #Bragg_fin_tlength-taper length for growing the fin size for the start of the grating to avoid harsh reflections
    #Bragg_wl_start-start wavelength for chirped Bragg grating
    #Bragg_wl_end-end wavelength for chirped Bragg grating
    #layer-layer for the entire device, typically layer_wg
    #Define the MMI function

    

    #Create the MMI
    DC=D.add_ref(Directional_coupler_v2(width = wg_single, cp_len=cp_len, gap=gap, offset=DC_offset, taperlength=100, layer = layer))
    #Create the chirped Bragg grating
    BraggTop = D.add_ref(ramped_chirped_Bragg(chirped_Bragg_ramp_length=Bragg_fin_tlength,Bragg_tlength=Bragg_tlength,
                                              chirped_Bragg_length_guess=Bragg_grating_length,single_width=wg_single,
                                              chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,
                                              chirped_Bragg_wl_start_nm=Bragg_wl_start,chirped_Bragg_wl_end_nm=Bragg_wl_end,
                                              chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio,layer=layer,symmetry=symmetry))
    
    BraggBot = D.add_ref(ramped_chirped_Bragg(chirped_Bragg_ramp_length=Bragg_fin_tlength,Bragg_tlength=Bragg_tlength,
                                              chirped_Bragg_length_guess=Bragg_grating_length,single_width=wg_single,
                                              chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,
                                              chirped_Bragg_wl_start_nm=Bragg_wl_start,chirped_Bragg_wl_end_nm=Bragg_wl_end,
                                              chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio,layer=layer,symmetry=symmetry))
    
    #Right sides need to have an adiabatic ramp in fin size
    #Create normal tapers
    taper_TL = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = wg_single, port = 0, layer = layer)
    taper_BL = D<<pg.taper(length = Bragg_tlength, width1 = wg_single, width2 = wg_single, port = 0, layer = layer)
    DC.connect(port = 'out1', destination = BraggTop.ports['lt'])
    #taper_BR.connect(port = 1, destination = DC.ports['out2'])
    BraggBot.connect(port = 'lt', destination = DC.ports['out2'])
    taper_TL.connect(port = 2, destination = DC.ports['in1'])
    taper_BL.connect(port = 2, destination = DC.ports['in2'])
    #Define ports
    

    D.add_port(name = 'centerdown', midpoint = DC.center, width = wg_single, orientation = -90)
    D.add_port(name = 'centerup', midpoint = DC.center, width = wg_single, orientation = 90)
    D.add_port(name = 'lt', midpoint = [taper_TL.xmin, taper_TL.y], width = wg_single, orientation = 180)
    D.add_port(name = 'lb', midpoint = [taper_BL.xmin,taper_BL.y], width = wg_single, orientation = 180)
    D.add_port(name = 'rt', midpoint = [BraggTop.xmax, BraggTop.y], width = wg_single, orientation = 0)
    D.add_port(name = 'rb', midpoint = [BraggBot.xmax,BraggBot.y], width = wg_single, orientation = 0)


    D_joined = pg.union(D, by_layer = False, layer = layer)

    D_joined.add_port(name = 'centerdown', midpoint = DC.center, width = wg_single, orientation = -90)
    D_joined.add_port(name = 'centerup', midpoint = DC.center, width = wg_single, orientation = 90)
    D_joined.add_port(name = 'lt', midpoint = [taper_TL.xmin, taper_TL.y], width = wg_single, orientation = 180)
    D_joined.add_port(name = 'lb', midpoint = [taper_BL.xmin,taper_BL.y], width = wg_single, orientation = 180)
    D_joined.add_port(name = 'rt', midpoint = [BraggTop.xmax, BraggTop.y], width = wg_single, orientation = 0)
    D_joined.add_port(name = 'rb', midpoint = [BraggBot.xmax,BraggBot.y], width = wg_single, orientation = 0)
    return D






def TwoTwoMMI(TwoMMI_wg_single, TwoMMI_wg_taper, TwoMMI_wg_offset, TwoMMI_tlength, TwoMMI_clength, TwoMMI_cwidth, TwoMMI_layer):
        D = Device()  

        cross_section_single = CrossSection()
        cross_section_single.add(width = TwoMMI_wg_single, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin1','tout1'])
        cross_section_single.add(width = TwoMMI_wg_single, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin1','bout1'])

        cross_section_multi = CrossSection()
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin2','tout2'])
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin2','bout2'])

        PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
        NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')

        cross_section_MMI = CrossSection()
        cross_section_MMI.add(width = TwoMMI_cwidth, offset = 0,  name = 'top', layer = TwoMMI_layer, ports = ['in','out'])

        coupler1= pp.straight(TwoMMI_clength)
        center1= D.add_ref(Path().append([coupler1]).extrude(cross_section_MMI))

        taper1= pp.straight(TwoMMI_tlength)
        input1= D.add_ref(Path().append([taper1]).extrude(PositiveTaper1)).move([-TwoMMI_tlength,0])
        output1= D.add_ref(Path().append([taper1]).extrude(NegativeTaper1)).move([TwoMMI_clength,0])

        D.add_port(name = 'centerdown', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = -90)
        D.add_port(name = 'centerup', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = 90)
        D.add_port(name = 'inputtop', midpoint = [-TwoMMI_tlength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'inputbot', midpoint = [-TwoMMI_tlength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'outputtop', midpoint = [TwoMMI_tlength+TwoMMI_clength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.add_port(name = 'outputbot', midpoint = [TwoMMI_tlength+TwoMMI_clength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.center=(0,0)
        return D
def BraggedMMI(MMI_wg_single=0.8,MMI_wg_taper=3.5,MMI_wg_offset=4,MMI_tlength=30,MMI_clength=150,MMI_cwidth=8,
                                        Bragg_grating_length=1194,Bragg_perturb=0.2,Bragg_width=1.1,Bragg_botleft_radius=100,Bragg_fin_gap_ratio=0.25,
                                        Bragg_tlength=100,Bragg_fin_tlength=50,Bragg_wl_start=403.88,Bragg_wl_end=409.09,BraggMMI_layer=4):
    D = Device()
#MMI Variables
    #MMI_wg_single-waveguide for the tip of the MMI taper,typically the main wg width of the whole device
    #MMI_wg_taper-taper amount for the MMI taper
    #MMI_wg_offset-waveguide offset for MMI
    #MMI_tlength-taper length for MMI
    #MMI_clength-coupler/box length for MMI
    #MMI_cwidth-coupler/box width for MMI
    #Bragg_grating_length-length of chirped Bragg grating
    #Bragg_perturb-pertubation amount of chirped Bragg grating as fine size(one sided)
    #Bragg_width-width of chirped Bragg grating
    #Bragg_botleft_radius-radius of bend of bottom left MMI port
    #Bragg_fin_gap_ratio-ratio between fin size and gap of fin, typically set to 0.25
    #Bragg_tlength-taper length between wg_single and Bragg_width
    #Bragg_fin_tlength-taper length for growing the fin size for the start of the grating to avoid harsh reflections
    #Bragg_wl_start-start wavelength for chirped Bragg grating
    #Bragg_wl_end-end wavelength for chirped Bragg grating
    #BraggMMI_layer-layer for the entire device, typically layer_wg
    #Define the MMI function
    def TwoTwoMMI(TwoMMI_wg_single, TwoMMI_wg_taper, TwoMMI_wg_offset, TwoMMI_tlength, TwoMMI_clength, TwoMMI_cwidth, TwoMMI_layer):
        D = Device()
        cross_section_single = CrossSection()
        cross_section_single.add(width = TwoMMI_wg_single, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin1','tout1'])
        cross_section_single.add(width = TwoMMI_wg_single, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin1','bout1'])
        cross_section_multi = CrossSection()
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin2','tout2'])
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin2','bout2'])
        PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
        NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')
        cross_section_MMI = CrossSection()
        cross_section_MMI.add(width = TwoMMI_cwidth, offset = 0,  name = 'top', layer = TwoMMI_layer, ports = ['in','out'])
        coupler1= pp.straight(TwoMMI_clength)
        center1= D.add_ref(Path().append([coupler1]).extrude(cross_section_MMI))
        taper1= pp.straight(TwoMMI_tlength)
        input1= D.add_ref(Path().append([taper1]).extrude(PositiveTaper1)).move([-TwoMMI_tlength,0])
        output1= D.add_ref(Path().append([taper1]).extrude(NegativeTaper1)).move([TwoMMI_clength,0])
        D.add_port(name = 'centerdown', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = -90)
        D.add_port(name = 'centerup', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = 90)
        D.add_port(name = 'inputtop', midpoint = [-TwoMMI_tlength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'inputbot', midpoint = [-TwoMMI_tlength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'outputtop', midpoint = [TwoMMI_tlength+TwoMMI_clength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.add_port(name = 'outputbot', midpoint = [TwoMMI_tlength+TwoMMI_clength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.center=(0,0)
        return D
    #Define the chirped Bragg grating
    def chirpBragg(chirped_Bragg_length,chirped_Bragg_width,chirped_Bragg_perturb,chirped_Bragg_wl_start,chirped_Bragg_wl_end,chirped_Bragg_fin_gap_ratio):
        D=Device()
        chirped_Bragg_wl_start=chirped_Bragg_wl_start/1000
        chirped_Bragg_wl_end=chirped_Bragg_wl_end/1000
        wl_avg=(chirped_Bragg_wl_start+chirped_Bragg_wl_end)/2
        wl_fin=chirped_Bragg_fin_gap_ratio*wl_avg
        p=chirped_Bragg_width+(2*chirped_Bragg_perturb)
        #Number of periods is just gonna be an approximation
        num_periods=round(chirped_Bragg_length/wl_avg)
        #Step size should be linear
        step_size=(chirped_Bragg_wl_end-chirped_Bragg_wl_start)/num_periods
        sequence=0
        for i in range(num_periods):
            sequence = i+sequence
            fins = D.add_ref(pg.rectangle(size = (wl_fin, p), layer = BraggMMI_layer)).movex(chirped_Bragg_wl_start*i).movex((step_size*sequence)).movey(-p/2)
        P = pp.straight(length=chirped_Bragg_length)
        X = CrossSection()
        X.add(width = chirped_Bragg_width, offset = 0, layer = BraggMMI_layer)
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg
        D.add_port(name = 'BraggLeft', midpoint = [0,0], width = chirped_Bragg_width, orientation = 180)
        D.add_port(name = 'BraggRight', midpoint = [chirped_Bragg_length,0], width = chirped_Bragg_width, orientation = 0)
        return D
    #Define the taper that adiabatically increases fin width
    #Define the taper that adiabatically increases fin width
    #The issue right now is that the number of periods is an approximation from averaging, so basically I have no control over where the grating stops
    #So I want 404nm everywhere for example but I get 323nm at the last fin, but I can control the start, so lemme flip this right now
    #Basically let me ramp DOWN instead of up from the right to the left and space in one wavelength period
    def Bragg_Ramp(Bragg_ramp_length,Bragg_ramp_width,Bragg_ramp_perturb,Bragg_ramp_wl,Bragg_ramp_fin_gap_ratio):
        D=Device()
        Bragg_ramp_wl=Bragg_ramp_wl/1000
        wl_fin=Bragg_ramp_fin_gap_ratio*Bragg_ramp_wl
        p=2*Bragg_ramp_perturb
        #Number of periods is just gonna be an approximation
        num_periods=round(Bragg_ramp_length/Bragg_ramp_wl)
        #Step size should be linear
        ramp=0
        j=0
        #This for loop counts downwards from num_periods to 0
        #range(num_periods) is actually 0 to num_periods-1 with +1 increments
        #So I want num_periods-1 to 0 with -1 increments so start at num_periods-1 and end at -1(This tends to overflow so end at 0)
        for i in range(num_periods-1,0,-1):
            #I insert dummy variable j for the movex command to count up and i will count down
            j=j+1
            #Add a linear ramp up so 90% is linear ramp up and last 10% is good
            #This if statement is true regardless of whether I count up or down
            if i<(num_periods*0.9):
                ramp=Bragg_ramp_width+(i*p/(num_periods*0.9))
            else:
                ramp=Bragg_ramp_width+1*p
            #Now I wanna place the fins from right to left
            #So as i progresses, I am decrementing so let's start all the way to the right
            fins = D.add_ref(pg.rectangle(size = (wl_fin, ramp), layer = BraggMMI_layer)).movex(Bragg_ramp_length-(Bragg_ramp_wl*j)).movey(-ramp/2)
        P = pp.straight(length=Bragg_ramp_length)
        X = CrossSection()
        X.add(width = Bragg_ramp_width, offset = 0, layer = BraggMMI_layer)
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg
        D.add_port(name = 'in', midpoint = [0,0], width = Bragg_ramp_width, orientation = 180)
        D.add_port(name = 'out', midpoint = [Bragg_ramp_length,0], width = Bragg_ramp_width, orientation = 0)
        return D
    #Create the MMI
    MMI=D.add_ref(TwoTwoMMI(TwoMMI_wg_single = MMI_wg_single, TwoMMI_wg_taper = MMI_wg_taper, TwoMMI_wg_offset=MMI_wg_offset, TwoMMI_tlength=MMI_tlength, TwoMMI_clength=MMI_clength, TwoMMI_cwidth=MMI_cwidth, TwoMMI_layer=BraggMMI_layer))
    #Create the chirped Bragg grating
    BraggTop = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    BraggBot = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    #Right sides need to have an adiabatic ramp in fin size
    #Create the Bragg fin ramps
    buffer_TopRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    buffer_BotRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    #Create normal tapers
    taper_TR = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_BR = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_TL = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_BL = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_TR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_BR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    b_TopRight = D << buffer_TopRight
    b_BotRight = D << buffer_BotRight
    #Connect everything together
    taper_TR.connect(port = 2, destination = b_TopRight.ports['in'])
    MMI.connect(port = 'outputtop', destination = taper_TR.ports[1])
    taper_BR.connect(port = 1, destination = MMI.ports['outputbot'])
    taper_TL.connect(port = 2, destination = MMI.ports['inputtop'])
    taper_BL.connect(port = 2, destination = MMI.ports['inputbot'])
    b_BotRight.connect(port = 'in', destination =  taper_BR.ports[2])
    BraggTop.connect(port = 'BraggLeft', destination = b_TopRight.ports['out'])
    BraggBot.connect(port = 'BraggLeft', destination = b_BotRight.ports['out'])
    taper_TR2.connect(port = 1, destination = BraggTop.ports['BraggRight'])
    taper_BR2.connect(port = 1, destination = BraggBot.ports['BraggRight'])

    #Define ports
    D.add_port(name = 'centerdown', midpoint = MMI.center, width = MMI_wg_single, orientation = -90)
    D.add_port(name = 'centerup', midpoint = MMI.center, width = MMI_wg_single, orientation = 90)
    D.add_port(name = 'lt', midpoint = [taper_TL.xmin, taper_TL.y], width = MMI_wg_single, orientation = 180)
    D.add_port(name = 'lb', midpoint = [taper_BL.xmin,taper_BL.y], width = MMI_wg_single, orientation = 180)
    D.add_port(name = 'rt', midpoint = [taper_TR2.xmax, taper_TR2.y], width = MMI_wg_single, orientation = 0)
    D.add_port(name = 'rb', midpoint = [taper_BR2.xmax,taper_BR2.y], width = MMI_wg_single, orientation = 0)
    return D

def BraggedMMI_saveref(MMI_wg_single=0.8,MMI_wg_taper=3.5,MMI_wg_offset=4,MMI_tlength=30,MMI_clength=150,MMI_cwidth=8,
                                        Bragg_grating_length=1194,Bragg_perturb=0.2,Bragg_width=1.1,Bragg_botleft_radius=100,Bragg_fin_gap_ratio=0.25,
                                        Bragg_tlength=100,Bragg_fin_tlength=50,Bragg_wl_start=403.88,Bragg_wl_end=409.09,BraggMMI_layer=4):
    D = Device()

#MMI Variables
    #MMI_wg_single-waveguide for the tip of the MMI taper,typically the main wg width of the whole device
    #MMI_wg_taper-taper amount for the MMI taper
    #MMI_wg_offset-waveguide offset for MMI
    #MMI_tlength-taper length for MMI
    #MMI_clength-coupler/box length for MMI
    #MMI_cwidth-coupler/box width for MMI
    #Bragg_grating_length-length of chirped Bragg grating
    #Bragg_perturb-pertubation amount of chirped Bragg grating as a decimal of Bragg waveguide width(0.2=20%)
    #Bragg_width-width of chirped Bragg grating
    #Bragg_botleft_radius-radius of bend of bottom left MMI port
    #Bragg_fin_gap_ratio-ratio between fin size and gap of fin, typically set to 0.25
    #Bragg_tlength-taper length between wg_single and Bragg_width
    #Bragg_fin_tlength-taper length for growing the fin size for the start of the grating to avoid harsh reflections
    #Bragg_wl_start-start wavelength for chirped Bragg grating
    #Bragg_wl_end-end wavelength for chirped Bragg grating
    #BraggMMI_layer-layer for the entire device, typically layer_wg

    #Define the MMI function
    def TwoTwoMMI(TwoMMI_wg_single, TwoMMI_wg_taper, TwoMMI_wg_offset, TwoMMI_tlength, TwoMMI_clength, TwoMMI_cwidth, TwoMMI_layer):
        D = Device()  

        cross_section_single = CrossSection()
        cross_section_single.add(width = TwoMMI_wg_single, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin1','tout1'])
        cross_section_single.add(width = TwoMMI_wg_single, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin1','bout1'])

        cross_section_multi = CrossSection()
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin2','tout2'])
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin2','bout2'])

        PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
        NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')

        cross_section_MMI = CrossSection()
        cross_section_MMI.add(width = TwoMMI_cwidth, offset = 0,  name = 'top', layer = TwoMMI_layer, ports = ['in','out'])

        coupler1= pp.straight(TwoMMI_clength)
        center1= D.add_ref(Path().append([coupler1]).extrude(cross_section_MMI))

        taper1= pp.straight(TwoMMI_tlength)
        input1= D.add_ref(Path().append([taper1]).extrude(PositiveTaper1)).move([-TwoMMI_tlength,0])
        output1= D.add_ref(Path().append([taper1]).extrude(NegativeTaper1)).move([TwoMMI_clength,0])

        D.add_port(name = 'centerdown', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = -90)
        D.add_port(name = 'centerup', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = 90)
        D.add_port(name = 'inputtop', midpoint = [-TwoMMI_tlength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'inputbot', midpoint = [-TwoMMI_tlength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'outputtop', midpoint = [TwoMMI_tlength+TwoMMI_clength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.add_port(name = 'outputbot', midpoint = [TwoMMI_tlength+TwoMMI_clength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.center=(0,0)
        return D

    #Define the chirped Bragg grating
    def chirpBragg(chirped_Bragg_length,chirped_Bragg_width,chirped_Bragg_perturb,chirped_Bragg_wl_start,chirped_Bragg_wl_end,chirped_Bragg_fin_gap_ratio):
        D=Device()
        chirped_Bragg_wl_start=chirped_Bragg_wl_start/1000
        chirped_Bragg_wl_end=chirped_Bragg_wl_end/1000

        wl_avg=(chirped_Bragg_wl_start+chirped_Bragg_wl_end)/2
        wl_fin=chirped_Bragg_fin_gap_ratio*wl_avg
        p=chirped_Bragg_width*(1+chirped_Bragg_perturb)

        #Number of periods is just gonna be an approximation
        num_periods=round(chirped_Bragg_length/wl_avg)
        #Step size should be linear
        step_size=(chirped_Bragg_wl_end-chirped_Bragg_wl_start)/num_periods
        sequence=0
        for i in range(num_periods):
            sequence = i+sequence
            fins = D.add_ref(pg.rectangle(size = (wl_fin, p), layer = BraggMMI_layer)).movex(chirped_Bragg_wl_start*i).movex((step_size*sequence)).movey(-p/2)
    
        P = pp.straight(length=chirped_Bragg_length)
        X = CrossSection()
        X.add(width = chirped_Bragg_width, offset = 0, layer = BraggMMI_layer)
    
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg

        D.add_port(name = 'BraggLeft', midpoint = [0,0], width = chirped_Bragg_width, orientation = 180)
        D.add_port(name = 'BraggRight', midpoint = [chirped_Bragg_length,0], width = chirped_Bragg_width, orientation = 0)
        return D

    #Define the taper that adiabatically increases fin width
    def Bragg_Ramp(Bragg_ramp_length,Bragg_ramp_width,Bragg_ramp_perturb,Bragg_ramp_wl,Bragg_ramp_fin_gap_ratio):
        D=Device()
        Bragg_ramp_wl=Bragg_ramp_wl/1000

        wl_fin=Bragg_ramp_fin_gap_ratio*Bragg_ramp_wl
        p=Bragg_ramp_width*(Bragg_ramp_perturb)
        
        #Number of periods is just gonna be an approximation
        num_periods=round(Bragg_ramp_length/Bragg_ramp_wl)
        #Step size should be linear
        sequence=0
        ramp=0
        for i in range(num_periods):
            sequence = i+sequence
            #Add a linear ramp up so 90% is linear ramp up and last 20% is good
            if i<(num_periods*0.9):
                ramp=Bragg_ramp_width+(i*p/(num_periods*0.9))
            else:
                ramp=Bragg_ramp_width+1*p
            fins = D.add_ref(pg.rectangle(size = (wl_fin, ramp), layer = BraggMMI_layer)).movex(Bragg_ramp_wl*i).movey(-ramp/2)
    
        P = pp.straight(length=Bragg_ramp_length)
        X = CrossSection()
        X.add(width = Bragg_ramp_width, offset = 0, layer = BraggMMI_layer)
    
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg

        D.add_port(name = 'in', midpoint = [0,0], width = Bragg_ramp_width, orientation = 180)
        D.add_port(name = 'out', midpoint = [Bragg_ramp_length,0], width = Bragg_ramp_width, orientation = 0)   
        return D
    
    #Create the MMI
    MMI=D.add_ref(TwoTwoMMI(TwoMMI_wg_single = MMI_wg_single, TwoMMI_wg_taper = MMI_wg_taper, TwoMMI_wg_offset=MMI_wg_offset, TwoMMI_tlength=MMI_tlength, TwoMMI_clength=MMI_clength, TwoMMI_cwidth=MMI_cwidth, TwoMMI_layer=BraggMMI_layer))

    #Create the chirped Bragg grating
    BraggTop = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    BraggBot = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))

    #Right sides need to have an adiabatic ramp in fin size
    #Create the Bragg fin ramps
    buffer_TopRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    buffer_BotRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)

    #Create normal tapers
    taper_TR = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_BR = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_TL = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_BL = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_TR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_BR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)

    b_TopRight = D << buffer_TopRight
    b_BotRight = D << buffer_BotRight

    
    #Connect everything together
    taper_TR.connect(port = 2, destination = b_TopRight.ports['in'])
    MMI.connect(port = 'outputtop', destination = taper_TR.ports[1])

    taper_BR.connect(port = 1, destination = MMI.ports['outputbot'])
    taper_TL.connect(port = 2, destination = MMI.ports['inputtop'])
    taper_BL.connect(port = 2, destination = MMI.ports['inputbot'])
        
    b_BotRight.connect(port = 'in', destination =  taper_BR.ports[2])
    
    BraggTop.connect(port = 'BraggLeft', destination = b_TopRight.ports['out'])
    BraggBot.connect(port = 'BraggLeft', destination = b_BotRight.ports['out'])

    taper_TR2.connect(port = 1, destination = BraggTop.ports['BraggRight'])
    taper_BR2.connect(port = 1, destination = BraggBot.ports['BraggRight'])

    #Define ports
    D.add_port(name = 'centerdown', midpoint = MMI.center, width = MMI_wg_single, orientation = -90)
    D.add_port(name = 'centerup', midpoint = MMI.center, width = MMI_wg_single, orientation = 90)
    D.add_port(name = 'lt', midpoint = [taper_TL.xmin, taper_TL.y], width = MMI_wg_single, orientation = 180)
    D.add_port(name = 'lb', midpoint = [taper_BL.xmin,taper_BL.y], width = MMI_wg_single, orientation = 180)
    D.add_port(name = 'rt', midpoint = [taper_TR2.xmax, taper_TR2.y], width = MMI_wg_single, orientation = 0)
    D.add_port(name = 'rb', midpoint = [taper_BR2.xmax,taper_BR2.y], width = MMI_wg_single, orientation = 0)


    return D


def BraggedMMIraw(MMI_wg_single=0.8,MMI_wg_taper=3.5,MMI_wg_offset=4,MMI_tlength=30,MMI_clength=150,MMI_cwidth=8,
                                        Bragg_grating_length=1194,Bragg_perturb=0.2,Bragg_width=1.1,Bragg_botleft_radius=100,Bragg_fin_gap_ratio=0.25,
                                        Bragg_tlength=100,Bragg_fin_tlength=50,Bragg_wl_start=403.88,Bragg_wl_end=409.09,BraggMMI_layer=4):
    D = Device()

#MMI Variables
    #MMI_wg_single-waveguide for the tip of the MMI taper,typically the main wg width of the whole device
    #MMI_wg_taper-taper amount for the MMI taper
    #MMI_wg_offset-waveguide offset for MMI
    #MMI_tlength-taper length for MMI
    #MMI_clength-coupler/box length for MMI
    #MMI_cwidth-coupler/box width for MMI
    #Bragg_grating_length-length of chirped Bragg grating
    #Bragg_perturb-pertubation amount of chirped Bragg grating as a decimal of Bragg waveguide width(0.2=20%)
    #Bragg_width-width of chirped Bragg grating
    #Bragg_botleft_radius-radius of bend of bottom left MMI port
    #Bragg_fin_gap_ratio-ratio between fin size and gap of fin, typically set to 0.25
    #Bragg_tlength-taper length between wg_single and Bragg_width
    #Bragg_fin_tlength-taper length for growing the fin size for the start of the grating to avoid harsh reflections
    #Bragg_wl_start-start wavelength for chirped Bragg grating
    #Bragg_wl_end-end wavelength for chirped Bragg grating
    #BraggMMI_layer-layer for the entire device, typically layer_wg
    #def Modeconvertor(slab_width1= 0.25 , slab_width2= 2,  wg_width1=0.03, wg_width2=0.8, clength1=450, clength2=300, tlength=1000 ,layer=4,layer2=6):

    #Define the MMI function
    def TwoTwoMMI(TwoMMI_wg_single, TwoMMI_wg_taper, TwoMMI_wg_offset, TwoMMI_tlength, TwoMMI_clength, TwoMMI_cwidth, TwoMMI_layer):
        D = Device()  

        cross_section_single = CrossSection()
        cross_section_single.add(width = TwoMMI_wg_single, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin1','tout1'])
        cross_section_single.add(width = TwoMMI_wg_single, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin1','bout1'])

        cross_section_multi = CrossSection()
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = TwoMMI_wg_offset/2,  name = 'top', layer = TwoMMI_layer, ports = ['tin2','tout2'])
        cross_section_multi.add(width = TwoMMI_wg_taper, offset = -TwoMMI_wg_offset/2,  name = 'bot', layer = TwoMMI_layer, ports = ['bin2','bout2'])

        PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'sine')
        NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'sine')

        cross_section_MMI = CrossSection()
        cross_section_MMI.add(width = TwoMMI_cwidth, offset = 0,  name = 'top', layer = TwoMMI_layer, ports = ['in','out'])

        coupler1= pp.straight(TwoMMI_clength)
        center1= D.add_ref(Path().append([coupler1]).extrude(cross_section_MMI))

        taper1= pp.straight(TwoMMI_tlength)
        input1= D.add_ref(Path().append([taper1]).extrude(PositiveTaper1)).move([-TwoMMI_tlength,0])
        output1= D.add_ref(Path().append([taper1]).extrude(NegativeTaper1)).move([TwoMMI_clength,0])

        D.add_port(name = 'centerdown', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = -90)
        D.add_port(name = 'centerup', midpoint = [TwoMMI_clength/2,0], width = TwoMMI_cwidth, orientation = 90)
        D.add_port(name = 'inputtop', midpoint = [-TwoMMI_tlength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'inputbot', midpoint = [-TwoMMI_tlength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 180)
        D.add_port(name = 'outputtop', midpoint = [TwoMMI_tlength+TwoMMI_clength,TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.add_port(name = 'outputbot', midpoint = [TwoMMI_tlength+TwoMMI_clength,-TwoMMI_wg_offset/2], width = TwoMMI_wg_single, orientation = 0)
        D.center=(0,0)
        return D

    #Define the chirped Bragg grating
    def chirpBragg(chirped_Bragg_length,chirped_Bragg_width,chirped_Bragg_perturb,chirped_Bragg_wl_start,chirped_Bragg_wl_end,chirped_Bragg_fin_gap_ratio):
        D=Device()
        chirped_Bragg_wl_start=chirped_Bragg_wl_start/1000
        chirped_Bragg_wl_end=chirped_Bragg_wl_end/1000

        wl_avg=(chirped_Bragg_wl_start+chirped_Bragg_wl_end)/2
        wl_fin=chirped_Bragg_fin_gap_ratio*wl_avg
        p=chirped_Bragg_width*(1+chirped_Bragg_perturb)

        #Number of periods is just gonna be an approximation
        num_periods=round(chirped_Bragg_length/wl_avg)
        #Step size should be linear
        step_size=(chirped_Bragg_wl_end-chirped_Bragg_wl_start)/num_periods
        sequence=0
        for i in range(num_periods):
            sequence = i+sequence
            fins = D.add_ref(pg.rectangle(size = (wl_fin, p), layer = BraggMMI_layer)).movex(chirped_Bragg_wl_start*i).movex((step_size*sequence)).movey(-p/2)
    
        P = pp.straight(length=chirped_Bragg_length)
        X = CrossSection()
        X.add(width = chirped_Bragg_width, offset = 0, layer = BraggMMI_layer)
    
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg

        D.add_port(name = 'BraggLeft', midpoint = [0,0], width = chirped_Bragg_width, orientation = 180)
        D.add_port(name = 'BraggRight', midpoint = [chirped_Bragg_length,0], width = chirped_Bragg_width, orientation = 0)
        return D

    #Define the taper that adiabatically increases fin width
    def Bragg_Ramp(Bragg_ramp_length,Bragg_ramp_width,Bragg_ramp_perturb,Bragg_ramp_wl,Bragg_ramp_fin_gap_ratio):
        D=Device()
        Bragg_ramp_wl=Bragg_ramp_wl/1000

        wl_fin=Bragg_ramp_fin_gap_ratio*Bragg_ramp_wl
        p=Bragg_ramp_width*(Bragg_ramp_perturb)
        
        #Number of periods is just gonna be an approximation
        num_periods=round(Bragg_ramp_length/Bragg_ramp_wl)
        #Step size should be linear
        sequence=0
        ramp=0
        for i in range(num_periods):
            sequence = i+sequence
            #Add a linear ramp up so 90% is linear ramp up and last 20% is good
            if i<(num_periods*0.9):
                ramp=Bragg_ramp_width+(i*p/(num_periods*0.9))
            else:
                ramp=Bragg_ramp_width+1*p
            fins = D.add_ref(pg.rectangle(size = (wl_fin, ramp), layer = BraggMMI_layer)).movex(Bragg_ramp_wl*i).movey(-ramp/2)
    
        P = pp.straight(length=Bragg_ramp_length)
        X = CrossSection()
        X.add(width = Bragg_ramp_width, offset = 0, layer = BraggMMI_layer)
    
        straight_Bragg = P.extrude(X)
        straight = D<<straight_Bragg

        D.add_port(name = 'in', midpoint = [0,0], width = Bragg_ramp_width, orientation = 180)
        D.add_port(name = 'out', midpoint = [Bragg_ramp_length,0], width = Bragg_ramp_width, orientation = 0)   
        return D
    
    #Create the MMI
    MMI=D.add_ref(TwoTwoMMI(TwoMMI_wg_single = MMI_wg_single, TwoMMI_wg_taper = MMI_wg_taper, TwoMMI_wg_offset=MMI_wg_offset, TwoMMI_tlength=MMI_tlength, TwoMMI_clength=MMI_clength, TwoMMI_cwidth=MMI_cwidth, TwoMMI_layer=BraggMMI_layer))

    #Create the chirped Bragg grating
    BraggTop = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))
    BraggBot = D.add_ref(chirpBragg(chirped_Bragg_length=Bragg_grating_length,chirped_Bragg_width=Bragg_width,chirped_Bragg_perturb=Bragg_perturb,chirped_Bragg_wl_start=Bragg_wl_start,chirped_Bragg_wl_end=Bragg_wl_end,chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio))

    #Right sides need to have an adiabatic ramp in fin size
    #Create the Bragg fin ramps
    buffer_TopRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)
    buffer_BotRight = Bragg_Ramp(Bragg_ramp_length=Bragg_fin_tlength,Bragg_ramp_width=Bragg_width,Bragg_ramp_perturb=Bragg_perturb,Bragg_ramp_wl=Bragg_wl_start,Bragg_ramp_fin_gap_ratio=Bragg_fin_gap_ratio)

    #Create normal tapers
    taper_TR = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_BR = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = Bragg_width, port = 0, layer = BraggMMI_layer)
    taper_TL = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_BL = D<<pg.taper(length = Bragg_tlength, width1 = MMI_wg_single, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_TR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)
    taper_BR2 = D<<pg.taper(length = Bragg_tlength, width1 = Bragg_width, width2 = MMI_wg_single, port = 0, layer = BraggMMI_layer)


    #MMI waveguide inputs and outputs
    X = CrossSection()
    X.add(width = MMI_wg_single, offset = 0, layer = BraggMMI_layer, name = 'wg', ports = ('in', 'out'))
    
    PTopLeft = Path()
    PTopLeft.append(pp.straight(length = Bragg_botleft_radius))
    #More complicated twisty curve if you want to uncomment out
    #PTopLeft.append([pp.straight(length = output_buffer_left_start+Left_Curve_Offset),right_turn,left_turn,pp.straight(length = output_buffer_left_end-Left_Curve_Offset)]) 
    waveguide_TopLeft = PTopLeft.extrude(X)

    PBotLeft = Path()
    PBotLeft.append( pp.straight(length = 3*Bragg_tlength+2*MMI_tlength+MMI_clength+Bragg_grating_length+Bragg_fin_tlength)) 
    PBotLeft.append( pp.euler(radius = Bragg_botleft_radius, angle = -180, use_eff= True) )
    waveguide_BotLeft = PBotLeft.extrude(X)


    wg_TopLeft = D << waveguide_TopLeft
    wg_BotLeft = D << waveguide_BotLeft
    b_TopRight = D << buffer_TopRight
    b_BotRight = D << buffer_BotRight

    
    #Connect everything together
    taper_TR.connect(port = 2, destination = b_TopRight.ports['in'])
    MMI.connect(port = 'outputtop', destination = taper_TR.ports[1])

    taper_BR.connect(port = 1, destination = MMI.ports['outputbot'])
    taper_TL.connect(port = 2, destination = MMI.ports['inputtop'])
    taper_BL.connect(port = 2, destination = MMI.ports['inputbot'])
        
    b_BotRight.connect(port = 'in', destination =  taper_BR.ports[2])
    
    BraggTop.connect(port = 'BraggLeft', destination = b_TopRight.ports['out'])
    BraggBot.connect(port = 'BraggLeft', destination = b_BotRight.ports['out'])

    taper_TR2.connect(port = 1, destination = BraggTop.ports['BraggRight'])
    taper_BR2.connect(port = 1, destination = BraggBot.ports['BraggRight'])

    wg_TopLeft.connect(port = 'in', destination = taper_TL.ports[1])
    wg_BotLeft.connect(port = 'out', destination = taper_BL.ports[1])
    
    return D


def BraggedMMIwith_taper(wg_single=0.8,wg_taper=3.5,turn_radius=200,turn_angle=30, flip=0, MMI_wg_single=0.8,MMI_wg_taper=3.5,MMI_wg_offset=4,MMI_tlength=30,MMI_clength=150,MMI_cwidth=8,
                                        Bragg_grating_length=1194,Bragg_perturb=0.2,Bragg_width=1.1,Bragg_botleft_radius=100,Bragg_fin_gap_ratio=0.25,
                                        Bragg_tlength=100,Bragg_fin_tlength=50,Bragg_wl_start=403.88,Bragg_wl_end=409.09,BraggMMI_layer=4):
    if flip==0:

        #Defines passes
        Taperpath1= pp.straight(length = (MMI_tlength))
        left_turn1 = pp.euler(radius = turn_radius, angle = 90, p = 1.0, use_eff = True)
        right_turn1 = pp.euler(radius = turn_radius, angle = -90, p = 1.0, use_eff = True)
        cross_section_single = CrossSection().add(width = wg_single, offset = 0,  name = 'wg', layer = BraggMMI_layer, ports = ['1','2'])
        cross_section_multi= CrossSection().add(width = wg_taper, offset = 0, name = 'wg', layer = BraggMMI_layer, ports = ['1','2'])
        
        left_turn2 = pp.euler(radius = turn_radius, angle = turn_angle, p = 1.0, use_eff = True)
        right_turn2 = pp.euler(radius = turn_radius, angle = -turn_angle, p = 1.0, use_eff = True)

        PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'linear')
        NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'linear')
        
        
        
        D = Device()

        Braggy=D.add_ref(BraggedMMI(MMI_wg_single=MMI_wg_single,MMI_wg_taper=MMI_wg_taper,MMI_wg_offset=MMI_wg_offset,MMI_tlength=MMI_tlength,MMI_clength=+MMI_clength,MMI_cwidth=MMI_cwidth,
                                    Bragg_grating_length=Bragg_grating_length,Bragg_perturb=Bragg_perturb,Bragg_width=Bragg_width,Bragg_botleft_radius=Bragg_botleft_radius,Bragg_fin_gap_ratio=Bragg_fin_gap_ratio,
                                    Bragg_tlength=Bragg_tlength,Bragg_fin_tlength=Bragg_fin_tlength,Bragg_wl_start=Bragg_wl_start,Bragg_wl_end=Bragg_wl_end,BraggMMI_layer=BraggMMI_layer))

        P13 = Path()
        P14 = Path()
        P15 = Path()
        P16 = Path()

        P13.append([
        right_turn2,
        left_turn2
        ])

        P14.append([
        left_turn2,
        right_turn2
        ])

        P15.append([Taperpath1])

        PM_armbot_output8= D.add_ref(P14.extrude(cross_section_single)).connect('1',Braggy.ports['lb'])
        PM_armbot_output9= D.add_ref(P15.extrude(PositiveTaper1)).connect('1',PM_armbot_output8.ports['2'] )

        Bragg_armtop_output1= D.add_ref(P14.extrude(cross_section_single)).connect('1',Braggy.ports['rt'] )
        Bragg_armtop_output2= D.add_ref(P15.extrude(PositiveTaper1)).connect('1',Bragg_armtop_output1.ports['2'] )

        Bragg_armbot_output1= D.add_ref(P13.extrude(cross_section_single)).connect('1',Braggy.ports['rb'] )
        Bragg_armbot_output2= D.add_ref(P15.extrude(PositiveTaper1)).connect('1',Bragg_armbot_output1.ports['2'] )

        Bragg_armbot_input1= D.add_ref(P13.extrude(cross_section_single)).connect('2',Braggy.ports['lt'])
        Bragg_armbot_input2= D.add_ref(P15.extrude(NegativeTaper1)).connect('2',Bragg_armbot_input1.ports['1'] )

        #Define ports
        D.add_port(name = 'lt', midpoint = [Bragg_armbot_input2.xmin, Bragg_armbot_input2.y], width = wg_taper, orientation = 180)
        D.add_port(name = 'lb', midpoint = [PM_armbot_output9.xmin,PM_armbot_output9.y], width = wg_taper, orientation = 180)
        D.add_port(name = 'rt', midpoint = [Bragg_armtop_output2.xmax, Bragg_armtop_output2.y], width = wg_taper, orientation = 0)
        D.add_port(name = 'rb', midpoint = [Bragg_armbot_output2.xmax,Bragg_armbot_output2.y], width = wg_taper, orientation = 0)
    
    if flip==1:

        #Defines passes
        Taperpath1= pp.straight(length = (MMI_tlength))
        left_turn1 = pp.euler(radius = turn_radius, angle = 90, p = 1.0, use_eff = True)
        right_turn1 = pp.euler(radius = turn_radius, angle = -90, p = 1.0, use_eff = True)
        cross_section_single = CrossSection().add(width = wg_single, offset = 0,  name = 'wg', layer = BraggMMI_layer, ports = ['1','2'])
        cross_section_multi= CrossSection().add(width = wg_taper, offset = 0, name = 'wg', layer = BraggMMI_layer, ports = ['1','2'])
        
        left_turn2 = pp.euler(radius = turn_radius, angle = turn_angle, p = 1.0, use_eff = True)
        right_turn2 = pp.euler(radius = turn_radius, angle = -turn_angle, p = 1.0, use_eff = True)

        PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'linear')
        NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'linear')
        
        
        
        D = Device()

        Braggy=D.add_ref(BraggedMMI(MMI_wg_single=MMI_wg_single,MMI_wg_taper=MMI_wg_taper,MMI_wg_offset=MMI_wg_offset,MMI_tlength=MMI_tlength,MMI_clength=+MMI_clength,MMI_cwidth=MMI_cwidth,
                                    Bragg_grating_length=Bragg_grating_length,Bragg_perturb=Bragg_perturb,Bragg_width=Bragg_width,Bragg_botleft_radius=Bragg_botleft_radius,Bragg_fin_gap_ratio=Bragg_fin_gap_ratio,
                                    Bragg_tlength=Bragg_tlength,Bragg_fin_tlength=Bragg_fin_tlength,Bragg_wl_start=Bragg_wl_start,Bragg_wl_end=Bragg_wl_end,BraggMMI_layer=BraggMMI_layer))

        P13 = Path()
        P14 = Path()
        P15 = Path()
        P16 = Path()

        P13.append([
        right_turn2,
        left_turn2
        ])

        P14.append([
        left_turn2,
        right_turn2
        ])

        P15.append([Taperpath1])

        PM_armbot_output8= D.add_ref(P14.extrude(cross_section_single)).connect('1',Braggy.ports['lb'])
        PM_armbot_output9= D.add_ref(P15.extrude(PositiveTaper1)).connect('1',PM_armbot_output8.ports['2'] )

        Bragg_armtop_output1= D.add_ref(P14.extrude(cross_section_single)).connect('1',Braggy.ports['rt'] )
        Bragg_armtop_output2= D.add_ref(P15.extrude(PositiveTaper1)).connect('1',Bragg_armtop_output1.ports['2'] )

        Bragg_armbot_output1= D.add_ref(P13.extrude(cross_section_single)).connect('1',Braggy.ports['rb'] )
        Bragg_armbot_output2= D.add_ref(P15.extrude(PositiveTaper1)).connect('1',Bragg_armbot_output1.ports['2'] )

        Bragg_armbot_input1= D.add_ref(P13.extrude(cross_section_single)).connect('2',Braggy.ports['lt'])
        Bragg_armbot_input2= D.add_ref(P15.extrude(NegativeTaper1)).connect('2',Bragg_armbot_input1.ports['1'] )

        
        D.mirror((0,1)) # Mirror across line made by (0,0) and (0,1)

        #Define ports
        D.add_port(name = 'lt', midpoint = [Bragg_armtop_output2.xmin, Bragg_armtop_output2.y], width = wg_taper, orientation = 180)
        D.add_port(name = 'lb', midpoint = [Bragg_armbot_output2.xmin,Bragg_armbot_output2.y], width = wg_taper, orientation = 180)
        D.add_port(name = 'rt', midpoint = [Bragg_armbot_input2.xmax, Bragg_armbot_input2.y], width = wg_taper, orientation = 0)
        D.add_port(name = 'rb', midpoint = [PM_armbot_output9.xmax,PM_armbot_output9.y], width = wg_taper, orientation = 0)

    return D


def sin_curve(width1 = 0.8, width2 = 1.6, offset = 3, length = 100, layer = 2):
    D = Device()
    X1 = CrossSection()
    X1.add(width = width1, offset = 0, layer = layer, name = 'wg1')
    X2 = CrossSection()
    X2.add(width = width2, offset = -offset, layer = layer, name = 'wg1')
    Xtrans = pp.transition(cross_section1 = X1,cross_section2 = X2, width_type = 'linear')
    P3 = Path().append(pp.straight(length = length))
    D = P3.extrude(Xtrans)
    D.add_port(name = 'o1', midpoint = [0,0], width = width1, orientation = 180)
    D.add_port(name = 'o2', midpoint = [length,offset], width = width2, orientation = 0)
    return D

def waveguide(width = 0.8, length = 10, layer = 2):
    D = Device()
    D << Path().append( pp.straight(length = length) ).extrude(width=width, layer = layer)
    D.add_port(name = 'o1', midpoint = [0,0], width = width, orientation = 180)
    D.add_port(name = 'o2', midpoint = [length,0], width = width, orientation = 0)
    return D

def Directional_coupler(width = 0.8, cp_len=10, gap=0.2, layer = 2):
    D = Device()
    
    offset1=4
    Sinepath1=pp.straight(length = (50))
    cross_section_input = CrossSection().add(width = width, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
    
    Poscruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=offset1,layer=layer)
    Negcruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=-offset1,layer=layer)
       

    wgt = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgt.movey(gap/2+width/2)

    tarm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '2', destination = wgt.ports['l'])
    tarm2= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '2', destination = tarm1.ports['1'])
    tarm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '1', destination = wgt.ports['r'])
    tarm4= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '1', destination = tarm3.ports['2'])

    wgb = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgb.movey(-gap/2-width/2)

    barm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '2', destination = wgb.ports['l'])
    barm2= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '2', destination = barm1.ports['1'])
    barm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '1', destination = wgb.ports['r'])
    barm4= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '1', destination = barm3.ports['2'])

    D.add_port(name = 'in1', port = tarm2.ports['1'])
    D.add_port(name = 'in2', port = barm2.ports['1'])
    D.add_port(name = 'out1', port = tarm4.ports['2'])
    D.add_port(name = 'out2', port = barm4.ports['2'])

    D.add_port(name='center_up',  midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 90)
    D.add_port(name='center_down', midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 270)
           
    return D

def Directional_coupler_v2(width = 0.8, cp_len=10, gap=0.2, offset=0.2, taperlength=100, layer = 2):
    D = Device()
    
    offset1=offset/2-gap/2-width/2
    Sinepath1=pp.straight(length = (taperlength))
    cross_section_input = CrossSection().add(width = width, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
    
    Poscruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=offset1,layer=layer)
    Negcruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=-offset1,layer=layer)
       

    wgt = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgt.movey(gap/2+width/2)

    tarm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '2', destination = wgt.ports['l'])
    
    tarm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '1', destination = wgt.ports['r'])
    

    wgb = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgb.movey(-gap/2-width/2)

    barm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '2', destination = wgb.ports['l'])
    
    barm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '1', destination = wgb.ports['r'])
    
    pathlength=Sinepath1.length()*2+wgb.xsize

    D.add_port(name = 'in1', port = tarm1.ports['1'])
    D.add_port(name = 'in2', port = barm1.ports['1'])
    D.add_port(name = 'out1', port = tarm3.ports['2'])
    D.add_port(name = 'out2', port = barm3.ports['2'])

    D.add_port(name='center_up',  midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 90)
    D.add_port(name='center_down', midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 270)
           
    return D

def Directional_coupler_v3(width = 0.8, cp_len=10, gap=0.2, offset=0.2, taperlength=100, layer = 2):
    D = Device()
    
    offset1=offset/2-(gap+width)/2
    Sinepath1=pp.straight(length = (taperlength))
    cross_section_input = CrossSection().add(width = width, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
    
    Poscruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=offset1,layer=layer)
    Negcruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=-offset1,layer=layer)
       

    wgt = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgt.movey(gap/2+width/2)

    tarm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '2', destination = wgt.ports['l'])
    
    tarm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '1', destination = wgt.ports['r'])
    

    wgb = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgb.movey(-gap/2-width/2)

    barm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '2', destination = wgb.ports['l'])
    
    barm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '1', destination = wgb.ports['r'])
    
    pathlength=Sinepath1.length()*2+wgb.xsize

    D.add_port(name = 'in1', port = tarm1.ports['1'])
    D.add_port(name = 'in2', port = barm1.ports['1'])
    D.add_port(name = 'out1', port = tarm3.ports['2'])
    D.add_port(name = 'out2', port = barm3.ports['2'])

    D.add_port(name='center_up',  midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 90)
    D.add_port(name='center_down', midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 270)
           
    return D, pathlength

def Directional_coupler_v4(width = 0.8, cp_len=10, gap=0.2, offset=0.2, taperlength=100, layer = 2):
    D = Device()
    
    offset1=offset/2-gap/2-width/2
    Sinepath1=pp.straight(length = (taperlength))
    cross_section_input = CrossSection().add(width = width, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
    
    Poscruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=offset1,layer=layer)
    Negcruve = Cross_ArbTaper(wg_input=width,wg_output=width,offset=-offset1,layer=layer)
       

    wgt = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgt.movey(gap/2+width/2)

    tarm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Poscruve)).connect(port = '2', destination = wgt.ports['l'])
    
    tarm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(Negcruve)).connect(port = '1', destination = wgt.ports['r'])
    

    wgb = (D << path(path_w = width, path_len =  cp_len, layer= layer, orientation = 0))
    wgb.movey(-gap/2-width/2)

    barm1= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(cross_section_input)).connect(port = '2', destination = wgb.ports['l'])
    
    barm3= D.add_ref(Path().append([
        Sinepath1
        ]).extrude(cross_section_input)).connect(port = '1', destination = wgb.ports['r'])
    
    pathlength=Sinepath1.length()*2+wgb.xsize

    D.add_port(name = 'in1', port = tarm1.ports['1'])
    D.add_port(name = 'in2', port = barm1.ports['1'])
    D.add_port(name = 'out1', port = tarm3.ports['2'])
    D.add_port(name = 'out2', port = barm3.ports['2'])

    D.add_port(name='center_up',  midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 90)
    D.add_port(name='center_down', midpoint = [wgt.x,wgt.y-width/2-gap/2], width = width, orientation = 270)
           
    return D
# %%
def Modeconvertor(slab_width1= 0.25 , slab_width2= 2,  wg_width1=0.03, wg_width2=0.8, etch_width=50, clength1=450, clength2=300, tlength=1000 ,layer=4,layer2=6):

    D=Device()
    D1=Device()
    D2=Device()
    D3=Device()
    D4=Device()
    D5=Device()

    slab_width1=slab_width1
    slab_width2=slab_width2
    wg_width1=wg_width1
    wg_width2=wg_width2
    clength1=clength1
    clength2=clength2
    tlength=tlength

    layer = layer
    layer2=layer2

    X1 = CrossSection()
    X1.add(width = wg_width1, offset = 0, layer = layer, name = 'wg', ports = ('1', '2'))
    X2 = CrossSection()
    X2.add(width = wg_width2, offset = 0, layer = layer, name = 'wg', ports = ('1', '2'))
    Xtrans1 = pp.transition(cross_section1 = X2, cross_section2 = X1, width_type = 'sine')

    XP1 = pp.straight(length = 50)
    XP2 = pp.straight(length = clength2)
    WG_taper1 = D1.add_ref(Path().append([XP1]).extrude(X2))
    WG_taper2 = D1.add_ref(Path().append([XP2]).extrude(Xtrans1)).connect(port = '1', destination = WG_taper1.ports['2'])

    Y1 = CrossSection()
    Y1.add(width = slab_width1, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Y2 = CrossSection()
    Y2.add(width = slab_width2, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Ytrans1 = pp.transition(cross_section1 = Y2, cross_section2 = Y1, width_type = 'sine')

    YP1 = pp.straight(length = 50)
    YP2 = pp.straight(length = clength1)
    YP3 = pp.straight(length = tlength-clength1-50)
    Slab_taper1 = D2.add_ref(Path().append([YP1]).extrude(Y2))
    Slab_taper1.center=WG_taper1.center
    Slab_taper2 = D2.add_ref(Path().append([YP2]).extrude(Ytrans1)).connect(port = '1', destination = Slab_taper1.ports['2'])
    Slab_taper3 = D2.add_ref(Path().append([YP3]).extrude(Y1)).connect(port = '1', destination = Slab_taper2.ports['2'])

    Z1 = CrossSection()
    ZP1 = pp.straight(length = tlength)
    Z1.add(width = etch_width, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Mask1 = D3.add_ref(Path().append([ZP1]).extrude(Z1))

    NOTMask1 = D4.add_ref(pg.boolean(A = D3, B = D2, operation = 'not', precision = 1e-6, num_divisions = [1,1], layer = layer2))

    D.add_port(name='1', port =  WG_taper1.ports['1'])
    D.add_port(name='2', port = Slab_taper3.ports['2'])
    
    D.add_ref(D1)
    # D.add_ref(D2)
    # D.add_ref(D3)
    D.add_ref(D4) 

    return(D)

def Modeconvertor_v2(slab_width1= 0.25 , slab_width2= 2,  wg_width1=0.03, wg_width2=0.8, etch_width=50, clength1=450, clength2=300, tlength=1000 ,layer=4,layer2=6,layer3=6):

    D=Device()
    D1=Device()
    D2=Device()
    D3=Device()
    D4=Device()
    D5=Device()

    slab_width1=slab_width1
    slab_width2=slab_width2
    wg_width1=wg_width1
    wg_width2=wg_width2
    clength1=clength1
    clength2=clength2
    tlength=tlength
    

    layer = layer
    layer2=layer2
    
    layer3=layer3

    X1 = CrossSection()
    X1.add(width = wg_width1, offset = 0, layer = layer, name = 'wg', ports = ('1', '2'))
    X2 = CrossSection()
    X2.add(width = wg_width2, offset = 0, layer = layer, name = 'wg', ports = ('1', '2'))
    Xtrans1 = pp.transition(cross_section1 = X2, cross_section2 = X1, width_type = 'sine')

    XP1 = pp.straight(length = 50)
    XP2 = pp.straight(length = clength2)
    WG_taper1 = D1.add_ref(Path().append([XP1]).extrude(X2))
    WG_taper2 = D1.add_ref(Path().append([XP2]).extrude(Xtrans1)).connect(port = '1', destination = WG_taper1.ports['2'])

    Y1 = CrossSection()
    Y1.add(width = slab_width1, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Y2 = CrossSection()
    Y2.add(width = slab_width2, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Ytrans1 = pp.transition(cross_section1 = Y2, cross_section2 = Y1, width_type = 'sine')

    YP1 = pp.straight(length = 50)
    YP2 = pp.straight(length = clength1)
    YP3 = pp.straight(length = tlength-clength1-50)
    Slab_taper1 = D2.add_ref(Path().append([YP1]).extrude(Y2))
    Slab_taper1.center=WG_taper1.center
    Slab_taper2 = D2.add_ref(Path().append([YP2]).extrude(Ytrans1)).connect(port = '1', destination = Slab_taper1.ports['2'])
    Slab_taper3 = D2.add_ref(Path().append([YP3]).extrude(Y1)).connect(port = '1', destination = Slab_taper2.ports['2'])

    Z1 = CrossSection()
    ZP1 = pp.straight(length = tlength)
    Z1.add(width = etch_width, offset = 0, layer = layer3, name = 'mask', ports = ('1', '2'))
    Mask1 = D3.add_ref(Path().append([ZP1]).extrude(Z1))

    NOTMask1 = D4.add_ref(pg.boolean(A = D3, B = D2, operation = 'not', precision = 1e-6, num_divisions = [1,1], layer = layer2))

    D.add_port(name='1', port =  WG_taper1.ports['1'])
    D.add_port(name='2', port = Slab_taper3.ports['2'])
    
    D.add_ref(D1)
    D.add_ref(D2)
    D.add_ref(D3)
    # D.add_ref(D4) 

    return(D)

def Modeconvertor_v3(slab_width1= 0.25 , slab_width2= 2,  wg_width1=0.03, wg_width2=0.8, etch_width=50, clength1=450, clength2=300, tlength=1000,masklength=1500 ,layer=4,layer2=6,layer3=6):

    D=Device()
    D1=Device()
    D2=Device()
    D3=Device()
    D4=Device()
    D5=Device()

    slab_width1=slab_width1
    slab_width2=slab_width2
    wg_width1=wg_width1
    wg_width2=wg_width2
    clength1=clength1
    clength2=clength2
    tlength=tlength
    

    layer = layer
    layer2=layer2
    layer3=layer3

    X1 = CrossSection()
    X1.add(width = wg_width1, offset = 0, layer = layer, name = 'wg', ports = ('1', '2'))
    X2 = CrossSection()
    X2.add(width = wg_width2, offset = 0, layer = layer, name = 'wg', ports = ('1', '2'))
    Xtrans1 = pp.transition(cross_section1 = X2, cross_section2 = X1, width_type = 'linear')

    XP1 = pp.straight(length = 50)
    XP2 = pp.straight(length = clength2)
    WG_taper1 = D1.add_ref(Path().append([XP1]).extrude(X2))
    WG_taper2 = D1.add_ref(Path().append([XP2]).extrude(Xtrans1)).connect(port = '1', destination = WG_taper1.ports['2'])

    Y1 = CrossSection()
    Y1.add(width = slab_width1, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Y2 = CrossSection()
    Y2.add(width = slab_width2, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    
    Y3 = CrossSection()
    Y3.add(width = 1.2, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Y4 = CrossSection()
    Y4.add(width = 2, offset = 0, layer = layer2, name = 'wg', ports = ('1', '2'))
    Ytrans3 = pp.transition(cross_section1 = Y3, cross_section2 = Y1, width_type = 'linear')
    Ytrans2 = pp.transition(cross_section1 = Y4, cross_section2 = Y3, width_type = 'linear')
    Ytrans1 = pp.transition(cross_section1 = Y2, cross_section2 = Y4, width_type = 'sine')



    YP1 = pp.straight(length = 50)
    YP2 = pp.straight(length = clength1/2)
    YP3 = pp.straight(length = clength1/2)
    YP4 = pp.straight(length = tlength-clength1-50)
    Slab_taper1 = D2.add_ref(Path().append([YP1]).extrude(Y2))
    Slab_taper1.center=WG_taper1.center
    Slab_taper2 = D2.add_ref(Path().append([YP4]).extrude(Ytrans1)).connect(port = '1', destination = Slab_taper1.ports['2'])
    Slab_taper3 = D2.add_ref(Path().append([YP3]).extrude(Ytrans2)).connect(port = '1', destination = Slab_taper2.ports['2'])
    Slab_taper4 = D2.add_ref(Path().append([YP2]).extrude(Ytrans3)).connect(port = '1', destination = Slab_taper3.ports['2'])


    Z1 = CrossSection()
    ZP1 = pp.straight(length = masklength)
    Z1.add(width = etch_width, offset = 0, layer = layer3, name = 'mask', ports = ('1', '2'))
    Mask1 = D3.add_ref(Path().append([ZP1]).extrude(Z1))

    NOTMask1 = D4.add_ref(pg.boolean(A = D3, B = D2, operation = 'not', precision = 1e-6, num_divisions = [1,1], layer = layer2))

    D.add_port(name='1', port =  WG_taper1.ports['1'])
    D.add_port(name='2', port = Slab_taper4.ports['2'])
    
    D.add_ref(D1)
    D.add_ref(D2)
    D.add_ref(D3)
    # D.add_ref(D4) 

    return(D)

def GratingCoupler(wg_width=0.8, groove_width=0.194, radius= 40, period=0.775, angle=20, layer = 10):

    D=Device()
    D1=Device()
    D2=Device()
    D3=Device()
    D4=Device()
    D5=Device()
    D6=Device()
    D7=Device()


    wg_width=wg_width
    radius=radius
    period=period
    angle=angle
    groove_width=groove_width

    layer = layer

    Grating_unit=D1.add_ref(pg.arc(radius = radius, width = groove_width, theta = angle, start_angle = -angle/2,
           angle_resolution = 0.5, layer = layer))
    
    Taper=D2.add_ref(pg.taper(length = wg_width/2/math.tan(angle/2/180*pi), width1 = 0, width2 = wg_width*2,  layer = layer))
    
    Vicinity= D3.add_ref(pg.arc(radius = radius/2, width = radius, theta = angle, start_angle = -angle/2,
           angle_resolution = 0.5, layer = layer))
    
    NOT =  D4.add_ref(pg.boolean(A = D3, B = D2, operation = 'not', precision = 1e-6,
               num_divisions = [1,1], layer = layer))
    
    d_ref1 = D5.add_array(D1, columns = 20, rows = 1, spacing = [period,0]) 
    
    Sum =  D6.add_ref(pg.boolean(A = D5, B = D4, operation = 'or', precision = 1e-6,
               num_divisions = [1,1], layer = layer))
    
    D.add_ref(D6)  
    
    D.center=[0,0]

    
    D.add_port(name = '1', midpoint = [D.xmin, 0], width = wg_width, orientation = 180)
  
    return(D)
