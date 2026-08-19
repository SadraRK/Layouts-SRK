# -*- coding: utf-8 -*-
"""
Created on Wed Apr 19 2023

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
import sys
import os
import math
# sys.path.append(os.path.abspath(r"C:/Users/ChunhoUSC/anaconda3/envs/phidl/data2/Chunho"))
sys.path.append(os.path.abspath(r"G:\My Drive\MJ Yu Research\Mask\Chunho_lib_new"))

from Chunho_lib_111723_airsuspended import *
from Chunho_lib_111723_electrodes import *
from Chunho_lib_111723_heaters import *
from Chunho_lib_111723_markers import *
from Chunho_lib_111723_waveguides import *
from Chunho_lib_111723_greyscale import *

#%%


ls = LayerSet() # Create a blank LayerSet
ls.add_layer(name = 'label', gds_layer = 1, gds_datatype = 0,
             description = 'General label', color = 'Pink')
ls.add_layer(name = 'globalmarker', gds_layer = 2, gds_datatype = 0,
             description = 'Global marker', color = 'LightPink')
ls.add_layer(name = 'patternmarker', gds_layer = 3, gds_datatype = 0,
             description = 'EBL marker', color = 'HotPink')
ls.add_layer(name = 'Aligncheck', gds_layer = 4, gds_datatype = 0,
             description = 'alignment', color = 'DeepPink')
ls.add_layer(name = 'dieetch', gds_layer = 5, gds_datatype = 0,
             description = 'deep etch', color = 'PaleVioletRed')
ls.add_layer(name = 'title', gds_layer = 6, gds_datatype = 0,
             description = 'General label', color = 'MediumVioletRed')

ls.add_layer(name = 'wg', gds_layer = 10, gds_datatype = 0,
             description = 'LN wg', color = 'CadetBlue')
ls.add_layer(name = 'wg_doubleetch', gds_layer = 11, gds_datatype = 0,
             description = 'LN wg deepetched', color = 'SteelBlue')
ls.add_layer(name = 'grating', gds_layer = 12, gds_datatype = 0,
             description = 'bragg_grating', color = 'LightSteelBlue')
ls.add_layer(name = 'ring', gds_layer = 13, gds_datatype = 0,
             description = 'LN ring', color = 'LightBlue')
ls.add_layer(name = 'via', gds_layer = 14, gds_datatype = 0,
             description = 'hole', color = 'PowderBlue')
ls.add_layer(name = 'mc', gds_layer = 15, gds_datatype = 0,
             description = 'mode converter', color = 'LightSkyBlue')
ls.add_layer(name = 'mc2', gds_layer = 16, gds_datatype = 0,
             description = 'mode converter', color = 'SkyBlue')
ls.add_layer(name = 'shield', gds_layer = 17, gds_datatype = 0,
             description = 'mode converter', color = 'CornflowerBlue')



ls.add_layer(name = 'gold1', gds_layer = 20, gds_datatype = 0,
             description = 'Gold electrode', color = 'gold')
ls.add_layer(name = 'gold2', gds_layer = 21, gds_datatype = 0,
             description = '2nd Gold electrode', color = 'goldenrod')
ls.add_layer(name = 'nicr', gds_layer = 22, gds_datatype = 0,
             description = 'heater', color = (0.4,0.5,0.7))


ls.add_layer(name = 'Polemarker', gds_layer = 31, gds_datatype = 0,
             description = 'Poling marker', color = 'Cornsilk')
ls.add_layer(name = 'Poleelectrode', gds_layer = 32, gds_datatype = 0,
             description = 'Poling electrode', color = 'BlanchedAlmond')
ls.add_layer(name = 'Polewindow', gds_layer = 33, gds_datatype = 0,
             description = 'Windows for Poling electrode', color = 'Bisque')
ls.add_layer(name = 'Poleetchwindow', gds_layer = 34, gds_datatype = 0,
             description = 'Etching windows for Poling electrode', color = 'NavajoWhite')
ls.add_layer(name = 'bbox', gds_layer = 42, gds_datatype = 0,
             description = 'defining bounding box for poling electrodes', color = 'pink')
ls.add_layer(name = 'fimetric_ref', gds_layer = 43, gds_datatype = 0,
             description = 'for checking the fimetrics alignment while mapping', color = 'blue')

pu.write_lyp('my_layer_properties_file.lyp', layerset = ls)

layer_label =  ls['label']
layer_PM = ls['patternmarker']
layer_GM = ls['globalmarker']
layer_Aligncheck = ls['Aligncheck']
layer_Detch = ls['dieetch']
layer_title = ls['title']


layer_wg = ls['wg']
layer_wg_deep = ls['wg_doubleetch']
layer_grating = ls['grating']
layer_ring = ls['ring']
layer_via = ls['via']
layer_MC = ls['mc']
layer_MC2 = ls['mc2']
layer_shield = ls['shield']

layer_metal = ls['gold1']
layer_metal2 = ls['gold2']
layer_heater = ls['nicr']

layer_Polemarker = ls['Polemarker']
layer_Pmetal = ls['Poleelectrode']
layer_Pvia = ls['Polewindow']
layer_Pvia2 = ls['Poleetchwindow']
layer_bbox=ls['bbox']
layer_filmref=ls['fimetric_ref']
#%%
c0=299792458

# parameters
radius_wg = 50
radius_wg2 = 100
wg_single = 0.8
wg_pulley_bus=0.4
wg_mod = 2.0
taperlength1 = 100 #General tapering

#1st Euler racetrack
ngrp=2.247

RFFSR0=42 #optical FSR in RF frequency
Matchpath=c0/ngrp/((RFFSR0)*1e9)*1e6

#Bus 0.75, Ring 0.95

RT_radius=150
# RT_clength=100  This is swept
RT_wg_ring=1
RT_wg_ring2=2
Euler_ratio=0.5



#Onchip squeezer
DC_wg_single1=0.8
DC_cp_len1= 338
DC_gap1=1.2
# RT_clength2=120
Squeezer_gap=np.array([0.7,0.8,0.9])

#Mode converter
slab_width1=0.25
slab_width2=12
wg_width1=0.2
etch_width=21
clength1=200
clength2=225
tlength1=350
masklength1=1500

# electrode parameters
poling_length = 900
poling_length_SHG2=9000
arm_length1 = 25
#arm_period1 = 4.726
pad_dim = 50
duty_cycle = 0.30
#arm_width1=arm_period1*duty_cycle
end_thickness1=20
offset1=200
electrode_gap1=12.5
window_border = 100
window_extra_height = 45

period_1525nm = 4.722
period_1540nm = 4.742
period_1555nm = 4.763
period_1570nm = 4.784

poling_period1=period_1555nm

#heater
heaterlength1 = 1000 #heaterlength
heaterwidth1= 7
heater_gap1= 3

RT_wgcp1 = np.array([0.7,0.7,0.8,0.9,1.0,1.1,1.2,1.2])
RT_clength1 = np.array([200,200,200,163,106,79,63,63])

#Facet length
facet_length1=1000
facet_width1=3
facet_width1_vis=1.5
facet_slab_width1=slab_width1
facet_edge_width2=0.25
facet_offset=128/2


###################Die size
D = Device()


chip_sizex=18000
chip_sizey=20800

dev_pitch_j = 500
dev_pitch_i = 500

marker_dice_x = chip_sizex/2+500
marker_dice_y = chip_sizey/2

marker1_x = chip_sizex/2+1000
marker1_y = chip_sizey/2+1000

global_marker1_x=chip_sizex/2+1500
global_marker1_y=chip_sizey/2+1500

num_i = 1
num_j = 5
step_SHG_WDM_OPA= 500#Ideally in 500 nm steps
device_x_offset=500 #Ideally in 500 nm steps


pattern1_center = [0,0]
#%%
D = Device(name='main')
D1 = Device(name='Col1')
D2 = Device(name='Col2')
D3 = Device(name='Col3')
D4 = Device(name='Col4')
D5 = Device(name='Col5')
D6 = Device(name='Col6')
D7 = Device(name='Col7')
D8 = Device(name='Col8')
D9 = Device(name='Col9')
D10 = Device(name='Col10')
D11 = Device(name='Col11')
D12 = Device()
D13 = Device()
D14 = Device()
D15 = Device()
D20 = Device(name='Col20')

for ii in range(0,num_i):
    #Basic Crosssections and paths
    cross_section_single = CrossSection().add(width = wg_single, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
    cross_section_facet = CrossSection().add(width = facet_width1, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
    cross_section_visfacet = CrossSection().add(width = facet_width1_vis, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
    cross_section_MCslabfacet = CrossSection().add(width = facet_slab_width1, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
    cross_section_MCedgefacet = CrossSection().add(width = facet_edge_width2, offset = 0,  name = 'wg', layer = layer_MC, ports = ['1','2'])
    cross_section_coupler = CrossSection().add(width = wg_pulley_bus, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
    
    cross_section_multi= CrossSection().add(width = wg_mod, offset = 0, name = 'wg', layer = layer_wg, ports = ['1','2'])
    
    PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'linear')
    NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'linear')
    Taperpath1= pp.straight(length = (taperlength1), num_pts = 10000)

    PositiveTaper_facet = Cross_ArbTaper(wg_input=wg_single,wg_output=facet_width1,offset=0,layer=layer_wg)
    NegativeTaper_facet = Cross_ArbTaper(wg_input=facet_width1,wg_output=wg_single,offset=0,layer=layer_wg)

    PositiveTaper_dump = Cross_ArbTaper(wg_input=wg_single,wg_output=facet_edge_width2,offset=0,layer=layer_wg)
    NegativeTaper_dump = Cross_ArbTaper(wg_input=facet_edge_width2,wg_output=wg_single,offset=0,layer=layer_wg)

    PositiveTaper_coupler = Cross_ArbTaper(wg_input=wg_pulley_bus,wg_output=wg_single,offset=0,layer=layer_wg)
    NegativeTaper_coupler = Cross_ArbTaper(wg_input=wg_single,wg_output=wg_pulley_bus,offset=0,layer=layer_wg)



    Taperpath1= pp.straight(length = (taperlength1), num_pts = 10000)
    left_turn1 = pp.euler(radius = radius_wg, angle = 90, p = 0.5, use_eff = True, num_pts = 10000)
    right_turn1 = pp.euler(radius = radius_wg, angle = -90, p = 0.5, use_eff = True, num_pts = 10000)
    
    left_pturn1 = pp.euler(radius = radius_wg, angle = 230, p = 0.5, use_eff = True, num_pts = 10000)
    right_pturn1 = pp.euler(radius = radius_wg+100, angle = -50, p = 0.5, use_eff = True, num_pts = 10000)
    
    left_pturn2 = pp.euler(radius = radius_wg+100, angle = 50, p = 0.5, use_eff = True, num_pts = 10000)
    right_pturn2 = pp.euler(radius = radius_wg, angle = -230, p = 0.5, use_eff = True, num_pts = 10000)

    right_bend1 = pp.euler(radius = radius_wg, angle = -180, p = 0.5, use_eff = True, num_pts = 20000)
    left_bend1 = pp.euler(radius = radius_wg, angle = 180, p = 0.5, use_eff = True, num_pts = 20000)

    right_bend2 = pp.euler(radius = radius_wg2, angle = -180, p = 0.5, use_eff = True, num_pts = 20000)
    left_bend2 = pp.euler(radius = radius_wg2, angle = 180, p = 0.5, use_eff = True, num_pts = 20000)
    
    for jj in range(0, num_j):
       
        

        def input_facet():
            D=Device()
            wg_couple_end1 = D.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
            # wg_couple_end1.rotate(180) # changed this to make the facet face the other way

            Taper_out= D.add_ref(Path().append([
            Taperpath1
            ]).extrude(NegativeTaper_facet)).connect('1', wg_couple_end1.ports['2'])
            
            D.add_port(name='in1', port =  wg_couple_end1.ports['1'])#to DC2
            D.add_port(name='out1', port = Taper_out.ports['2'])#from OPA
            

            return D
        
        def output_facet():
            D=Device()
            wg_couple_end1 = D.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
            # wg_couple_end1.rotate(-90) # deleted this to make the facet face the other way

            Taper_in= D.add_ref(Path().append([
            Taperpath1
            ]).extrude(PositiveTaper_facet)).connect('2', wg_couple_end1.ports['1'])
            
            D.add_port(name='in1', port =  Taper_in.ports['1'])#to DC2
            D.add_port(name='out1', port = wg_couple_end1.ports['2'])#from OPA
            

            return D
                   
        
        
        if ii==0:
                #Basic Crosssections and paths
            
                #Eulercurve Racetrack Resonator
                fibermount_offset=127
                step=step_SHG_WDM_OPA
                dev_center = [ step*jj+(-(num_i - 1)/2+(ii))*dev_pitch_i+device_x_offset, (-(num_j - 1)/2+jj)*dev_pitch_j]
    
                RT_clength=RT_clength1[jj]
                coupler_angle=RT_clength/RT_radius/pi*180 #Coupling angle is defined by half
                
                ring_y_len1=0
                init_ring_x_len1=(Matchpath-ring_y_len1*2-RT_radius*2*pi)/2
                wgcp=RT_wgcp1[jj]

                
                def Bare_DC_front():
                    D = Device()
                    # AM 
                    DC_cp_len11=DC_cp_len1
                    DC_left=D.add_ref(Directional_coupler_v2(width = DC_wg_single1, cp_len=DC_cp_len11, gap=DC_gap1, offset=50,taperlength=250,layer = layer_wg))
                    TaperpathDC= pp.straight(length = (100))
                    
                    temp1=200
                    text0 = 'SymDCMZI-Dev ' + str(round(ii+1, 4)) + ', ' + str(round(jj+1, 4))
                    text1 = ' gap' + str(round(DC_gap1, 4))+'Clength' + str(round(DC_cp_len11, 4))
                    text2 = '& WGwidth ' + str(round(wg_single, 4))

                    label0 = D.add_ref(pg.text(text0, size = 10, justify = 'center', layer = layer_label))
                    label0.center = [DC_left.x, DC_left.ymax +60]
                    label1 = D.add_ref(pg.text(text1, size = 10, justify = 'center', layer = layer_label))
                    label1.center = [label0.center[0], label0.center[1] -20]
                    label2 = D.add_ref(pg.text(text2, size = 10, justify = 'center', layer = layer_label))
                    label2.center = [label0.center[0], label1.center[1] -20]
                

                    D.add_port(name='in1', port =  DC_left.ports['in1'])
                    D.add_port(name='out1', port = DC_left.ports['out1'])
                    D.add_port(name='in2', port =  DC_left.ports['in2'])
                    D.add_port(name='out2', port = DC_left.ports['out2'])
                    return D
                
            
                
                def Bare_DC_back():
                    D = Device()
                    # AM 
                    DC_cp_len11=DC_cp_len1
                    DC_left=D.add_ref(Directional_coupler_v2(width = DC_wg_single1, cp_len=DC_cp_len11, gap=DC_gap1, offset=50,taperlength=250,layer = layer_wg))
                    TaperpathDC= pp.straight(length = (100))
                    
                    temp1=200
                    text0 = 'SymDCMZI-Dev ' + str(round(ii+1, 4)) + ', ' + str(round(jj+1, 4))
                    text1 = ' gap' + str(round(DC_gap1, 4))+'Clength' + str(round(DC_cp_len11, 4))
                    text2 = '& WGwidth ' + str(round(wg_single, 4))

                    label0 = D.add_ref(pg.text(text0, size = 10, justify = 'center', layer = layer_label))
                    label0.center = [DC_left.x, DC_left.ymax +60]
                    label1 = D.add_ref(pg.text(text1, size = 10, justify = 'center', layer = layer_label))
                    label1.center = [label0.center[0], label0.center[1] -20]
                    label2 = D.add_ref(pg.text(text2, size = 10, justify = 'center', layer = layer_label))
                    label2.center = [label0.center[0], label1.center[1] -20]
                

                    D.add_port(name='in1', port =  DC_left.ports['in1'])
                    D.add_port(name='out1', port = DC_left.ports['out1'])
                    D.add_port(name='in2', port =  DC_left.ports['in2'])
                    D.add_port(name='out2', port = DC_left.ports['out2'])
                    return D
            
                def create_unit_cell(poling_length_SHG):
                    """
                    Creates the repeating unit cell for the PPLN structure.
                    All geometries inside this function are generated once.
                    """
                    UC = Device("PPLN_Unit_Cell")
                    
                    # =========================
                    # STWG 1
                    # =========================
                    STWG_pole = UC.add_ref(Path().append([pp.straight(length=poling_length_SHG)]).extrude(cross_section_multi))
                    STWG_pole.name = "STWG_pole"                    
                
                    # =========================
                    # Input taper 1
                    # =========================
                    coupler_in_PPLN1 = UC.add_ref(Path().append([Taperpath1]).extrude(PositiveTaper1))
                    coupler_in_PPLN1.name = "coupler_in_PPLN1"
                    coupler_in_PPLN1.connect('2', STWG_pole.ports['1'])
                
                    # =========================
                    # Output taper 1
                    # =========================
                    coupler_out_PPLN1 = UC.add_ref(Path().append([Taperpath1]).extrude(NegativeTaper1))
                    coupler_out_PPLN1.name = "coupler_out_PPLN1"
                    coupler_out_PPLN1.connect('1', STWG_pole.ports['2'])
                
                    # =========================
                    # DC1
                    # =========================
                    DC1 = UC.add_ref(Directional_coupler_v4(
                        width=DC_wg_single1, cp_len=DC_cp_len1, gap=DC_gap1,
                        offset=50, taperlength=100, layer=layer_wg
                    ))
                    DC1.name = "DC1"
                    DC1.connect('in2', coupler_out_PPLN1.ports['2'])
                    
                    # Bend_terminate1
                    Bend_terminate1 = UC.add_ref(Path().append([right_bend1]).extrude(cross_section_single))
                    Bend_terminate1.name = "Bend_terminate1"
                    Bend_terminate1.connect('1', DC1.ports['in1'])
                    
                    # Bend1
                    Bend1 = UC.add_ref(Path().append([right_bend2]).extrude(cross_section_single))
                    Bend1.name = "Bend1"
                    Bend1.connect('1', DC1.ports['out2'])
                
                    # =========================
                    # DC2t
                    # =========================
                    DC2t = UC.add_ref(Directional_coupler_v4(
                        width=DC_wg_single1, cp_len=DC_cp_len1, gap=DC_gap1,
                        offset=50, taperlength=100, layer=layer_wg
                    ))
                    DC2t.name = "DC2t"
                    DC2t.connect('in2', Bend1.ports['2'])
                    
                    # Bend_terminate2
                    Bend_terminate2 = UC.add_ref(Path().append([pp.straight(length=200), left_pturn1, right_pturn1]).extrude(cross_section_single))
                    Bend_terminate2.name = "Bend_terminate2"
                    Bend_terminate2.connect('1', DC2t.ports['out1'])
                
                    # =========================
                    # Input taper 2
                    # =========================
                    coupler_in_PPLN2 = UC.add_ref(Path().append([Taperpath1]).extrude(PositiveTaper1))
                    coupler_in_PPLN2.name = "coupler_in_PPLN2"
                    coupler_in_PPLN2.connect('1', DC2t.ports['out2'])
                
                    # =========================
                    # STWG 2
                    # =========================
                    STWG_pole2 = UC.add_ref(Path().append([pp.straight(length=poling_length_SHG)]).extrude(cross_section_multi))
                    STWG_pole2.name = "STWG_pole2"
                    STWG_pole2.connect('1', coupler_in_PPLN2.ports['2'])
                    
                
                    # =========================
                    # Output taper 2
                    # =========================
                    coupler_out_PPLN2 = UC.add_ref(Path().append([Taperpath1]).extrude(NegativeTaper1))
                    coupler_out_PPLN2.name = "coupler_out_PPLN2"
                    coupler_out_PPLN2.connect('1', STWG_pole2.ports['2'])
                
                    # =========================
                    # DC2
                    # =========================
                    DC2 = UC.add_ref(Directional_coupler_v4(
                        width=DC_wg_single1, cp_len=DC_cp_len1, gap=DC_gap1,
                        offset=50, taperlength=100, layer=layer_wg
                    ))
                    DC2.name = "DC2"
                    DC2.connect('out2', coupler_out_PPLN2.ports['2'])
                
                    # Bend_terminate3
                    Bend_terminate3 = UC.add_ref(Path().append([pp.straight(length=200), left_pturn1, right_pturn1]).extrude(cross_section_single))
                    Bend_terminate3.name = "Bend_terminate3"
                    Bend_terminate3.connect('1', DC2.ports['out1'])
                
                    # Bend3
                    Bend3 = UC.add_ref(Path().append([left_bend2]).extrude(cross_section_single))
                    Bend3.name = "Bend3"
                    Bend3.connect('1', DC2.ports['in2'])
                
                    # =========================
                    # DC3
                    # =========================
                    DC3 = UC.add_ref(Directional_coupler_v4(
                        width=DC_wg_single1, cp_len=DC_cp_len1, gap=DC_gap1,
                        offset=50, taperlength=100, layer=layer_wg
                    ))
                    DC3.name = "DC3"
                    DC3.connect('out2', Bend3.ports['2'])
                
                    # Bend_terminate4
                    Bend_terminate4 = UC.add_ref(Path().append([right_bend1]).extrude(cross_section_single))
                    Bend_terminate4.name = "Bend_terminate4"
                    Bend_terminate4.connect('1', DC3.ports['in1'])
                
                    # =========================
                    # Input taper 3 (CHAINING POINT)
                    # =========================
                    coupler_in_PPLN3 = UC.add_ref(Path().append([Taperpath1]).extrude(PositiveTaper1))
                    coupler_in_PPLN3.name = "coupler_in_PPLN3"
                    coupler_in_PPLN3.connect('1', DC3.ports['in2'])
                
                    # =========================
                    # EXPOSE PORTS FOR THE MASTER DEVICE
                    # =========================
                    UC.add_port(name='in', port=STWG_pole.ports['1'])
                    UC.add_port(name='out', port=coupler_in_PPLN3.ports['2'])
                    UC.add_port(name='taper1_in', port=coupler_in_PPLN1.ports['1']) # Needed for i=0 logic
                    
                    # Expose reference ports so we know where to place the electrodes later
                    UC.add_port(name='pole1_center', midpoint=STWG_pole.center, width=wg_mod, orientation=0)
                    UC.add_port(name='pole2_center', midpoint=STWG_pole2.center, width=wg_mod, orientation=0)
                    
                    UC.add_port(name='outt1', port=DC1.ports['out1'])
                    UC.add_port(name='outt2', port=DC2t.ports['in1'])
                    UC.add_port(name='intt2', port=DC2.ports['in1'])
                    UC.add_port(name='intt3', port=DC3.ports['out1'])
                    UC.add_port(name='intt5', port=Bend_terminate3.ports['2'])
                    UC.add_port(name='intt6', port=Bend_terminate4.ports['2'])
                    UC.add_port(name='outt3', port=Bend_terminate1.ports['2'])
                    UC.add_port(name='outt4', port=Bend_terminate2.ports['2'])
                
                    return UC
                
                def sqz_array(poling_length_SHG=200,N=1):
                    D = Device()
                    D10 =Device()
                    D20 = Device()

                    current_port = None

                    # Create the Master Geometry ONLY ONCE
                    unit_cell_master = create_unit_cell(poling_length_SHG)
                    
                    current_port = None
                    Bend_input = None # Keep reference for the final export
                    DC0 = None        # Keep reference for the final export
                    
                    for i in range(N): # Replace N with your loop variable
                        # 1. Instance the unit cell
                        inst = D.add_ref(unit_cell_master)
                        inst.name = f"Unit_Cell_Instance_{i}"
                        
                        # 2. Connect to previous
                        if i == 0:
                            inst.center = (0, 0)
                            
                            # --- i == 0 SPECIFIC GEOMETRY ---
                            # DC0
                            DC0 = D.add_ref(Directional_coupler_v4(
                                width=DC_wg_single1, cp_len=DC_cp_len1, gap=DC_gap1,
                                offset=50, taperlength=100, layer=layer_wg
                            ))
                            DC0.name = "DC0"
                            DC0.connect('in2', inst.ports['taper1_in'])
                            
                            # Bend_terminate0
                            Bend_terminate0 = D.add_ref(Path().append([right_bend1]).extrude(cross_section_single))
                            Bend_terminate0.name = "Bend_terminate0"
                            Bend_terminate0.connect('1', DC0.ports['in1'])
                            D.add_port(name=f'intt4_0', port=Bend_terminate0.ports['2'])
                    
                            # Bend_input
                            Bend_input = D.add_ref(Path().append([right_turn1]).extrude(cross_section_single))
                            Bend_input.name = "Bend_input"
                            Bend_input.connect('1', DC0.ports['out2'])
                            # ---------------------------------
                            
                        else:
                            inst.connect('in', current_port)
                    
                        # --- GENERATE ELECTRODES DYNAMICALLY PER ITERATION ---
                        # Electrode 1 (m=1, n=i)
                        elect1 = D.add_ref(PPLN_electrode_bbox(
                            length=poling_length_SHG, duty_cycle=0.3, arm_length=arm_length1,
                            end_thickness=end_thickness1, pad_x=pad_dim, pad_y=pad_dim, 
                            offset=offset1, electrode_gap=electrode_gap1, layer=layer_bbox,
                            layer_ref=layer_filmref, n=i, m=1, lambda1=1580, lambda2=1580
                        ))
                        # Snap to the reference port we added in the unit cell
                        elect1.center = inst.ports['pole1_center'].midpoint
                        elect1.name = f"elect_pole_1_iter_{i}"
                        
                        # Electrode 2 (m=2, n=i)
                        elect2 = D.add_ref(PPLN_electrode_bbox(
                            length=poling_length_SHG, duty_cycle=0.3, arm_length=arm_length1,
                            end_thickness=end_thickness1, pad_x=pad_dim, pad_y=pad_dim, 
                            offset=-offset1, electrode_gap=electrode_gap1, layer=layer_bbox,
                            layer_ref=layer_filmref, n=i, m=2, lambda1=1580, lambda2=1580
                        ))
                        # Snap to the reference port we added in the unit cell
                        elect2.center = inst.ports['pole2_center'].midpoint
                        elect2.name = f"elect_pole_2_iter_{i}"
                        # -----------------------------------------------------
                        
                        # 3. Export Ports for this specific iteration
                        D.add_port(name=f'outt1_{i}', port=inst.ports['outt1'])
                        D.add_port(name=f'outt2_{i}', port=inst.ports['outt2'])
                        D.add_port(name=f'intt2_{i}', port=inst.ports['intt2'])
                        D.add_port(name=f'intt3_{i}', port=inst.ports['intt3'])
                        D.add_port(name=f'intt5_{i}', port=inst.ports['intt5'])
                        D.add_port(name=f'intt6_{i}', port=inst.ports['intt6'])
                        D.add_port(name=f'outt3_{i}', port=inst.ports['outt3'])
                        D.add_port(name=f'outt4_{i}', port=inst.ports['outt4'])
                        
                        print(i)
                        
                        # 4. Update current_port for next iteration
                        current_port = inst.ports['out']
                    
                    # =========================
                    # POST-LOOP GEOMETRY
                    # =========================
                    # Input taper last 
                    Input_taper_last = D.add_ref(Path().append([Taperpath1]).extrude(NegativeTaper1))
                    Input_taper_last.name = "Input_taper_last"
                    Input_taper_last.connect('1', current_port)
                    
                    Last_link = D.add_ref(Path().append([right_turn1]).extrude(cross_section_single))
                    Last_link.name = "Last_Link"
                    Last_link.connect('1', Input_taper_last.ports['2']) 
                    
                    # Final global port exports
                    D.add_port(name='vis_output', port=Last_link.ports['2'])
                    D.add_port(name='vis_input', port=Bend_input.ports['2'])
                    D.add_port(name='intt0', port=DC0.ports['out1'])
                    
                    D.add_port(name='center_up', midpoint=[0,0], width=wg_single, orientation=90)

                    
                    
                                  
                    return D
                
                
                
               
         
                
                
                
               
                
                
                if jj==0:
                    
                    for n in range(1):
                        N=50
                        opa_device = sqz_array(16000,N)
                        On_chip_OPA0 = D10.add_ref(opa_device)
                            
                           
                           
                        x = dev_center[0]
                        y = dev_center[1]
                        port_name = f'OPA0{n}_center_down_{jj}'
                        midpoint = (x, y)
                        D10.add_port(name=port_name, midpoint=midpoint, width=wg_single, orientation=270)
                            
                        On_chip_OPA0.connect('center_up', D10.ports[port_name])
                        
                        On_chip_OPA0.center=[0,0]  
                        
                        # Route to a input facet
                        wg_couple_in_endv = D10.add_ref(input_facet())
                        wg_couple_in_endv.rotate(-90)
                        wg_couple_in_endv.center = [ On_chip_OPA0.ports['vis_input'].x,chip_sizey/2+facet_length1/2]
                        D10.add_ref(pr.route_smooth(On_chip_OPA0.ports['vis_input'],wg_couple_in_endv.ports['out1'], path_type = 'straight', width_type = 'straight', num_path_pts = 1000, layer = layer_wg))
                        
                        # Route to a output facet
                        wg_couple_out_endv = D10.add_ref(output_facet())
                        wg_couple_out_endv.rotate(270)
                        wg_couple_out_endv.center = [ On_chip_OPA0.ports['vis_output'].x,-chip_sizey/2-facet_length1/2]
                        D10.add_ref(pr.route_smooth(On_chip_OPA0.ports['vis_output'],wg_couple_out_endv.ports['out1'], path_type = 'straight', width_type = 'straight', num_path_pts = 1000, layer = layer_wg))
                    
               
                        # =========================================================
                        # Create the Master Facet Cells ONLY ONCE before the loop
                        # =========================================================
                        input_facet_master = input_facet()
                        output_facet_master = output_facet()
                        
                        for i in range(N):
                            # --- 1. Route Input (Left Facet) ---
                            # Connects 'inv1_{i}' to the left side of the chip
                            
                            # --- 2. Route Internal/Output Ports (Right Facet) ---
                            # List of ports that are specific to this iteration 'i'
                            left_ports = [f'intt2_{i}', f'intt3_{i}', f'intt5_{i}', f'intt6_{i}']
                            right_ports = [f'outt1_{i}', f'outt2_{i}', f'outt3_{i}', f'outt4_{i}']
                            
                            # Global ports (like 'intt0' and 'intt4_0') only need to be routed ONCE.
                            # We append them to the left_ports list only on the first iteration (i=0).
                            if i == 0:
                                left_ports.extend(['intt0', 'intt4_0'])
                        
                            for p_name in left_ports:
                                # Create an instance (reference) of the master input facet
                                facet = D10.add_ref(input_facet_master)
                                facet.center = [-chip_sizex/2 - facet_length1/2, On_chip_OPA0.ports[p_name].y]
                                
                                # Route from the OPA port to the facet
                                # Note: Check if your facet port is 'in1' or 'out1' based on your component definition
                                D10.add_ref(pr.route_smooth(
                                    On_chip_OPA0.ports[p_name],
                                    facet.ports['out1'], 
                                    path_type='straight', width_type='straight', num_path_pts=1000, layer=layer_wg
                                ))    
                                
                            for p_name in right_ports:
                                # Create an instance (reference) of the master output facet
                                facet = D10.add_ref(output_facet_master)
                                facet.center = [chip_sizex/2 + facet_length1/2, On_chip_OPA0.ports[p_name].y]
                                
                                # Route from the OPA port to the facet
                                # Note: Check if your facet port is 'in1' or 'out1' based on your component definition
                                D10.add_ref(pr.route_smooth(
                                    On_chip_OPA0.ports[p_name],
                                    facet.ports['in1'], 
                                    path_type='straight', width_type='straight', num_path_pts=1000, layer=layer_wg
                                ))
    
           

D.add_ref(D1)
D.add_ref(D2)
D.add_ref(D3)
D.add_ref(D4)
D.add_ref(D5)
D.add_ref(D6)
D.add_ref(D7)
D.add_ref(D8)
D.add_ref(D9)
D.add_ref(D10)
D.add_ref(D11)


D.center=(0,0)


        
#%%

dev_name = '260321_Inspired_v9_SQZ_array_die1_v4'

#EBL markers

marker2_x = marker1_x - 250
marker2_y = marker1_y - 200

marker3_y = marker2_y - 200
marker4_y = marker3_y - 200
marker5_y = marker1_y + 200

dicemarkerlength=200
D13.add_ref(marker1_array(marker_x = marker_dice_x, marker_y = marker_dice_y,arm_length = dicemarkerlength, arm_width = 3, layer = layer_PM))
# D13.add_ref(marker1_array(marker_x = chip_sizex/2, marker_y = chip_sizey/2, arm_length = 400, arm_width = 800,layer = layer_shield))
# D13.add_ref(marker1_array(marker_x = marker_dice_x, marker_y = marker_dice_y,arm_length = 400, arm_width = 800, layer = layer_shield))
D.add_ref(D13)


# D12.add_ref(marker1_array(marker_x = global_marker1_x, marker_y = global_marker1_y,arm_length = 150, arm_width = 20, layer = layer_GM))
# D12.add_ref(marker1_array(marker_x = global_marker1_x, marker_y = global_marker1_y,arm_length = 400, arm_width = 600, layer = layer_shield))


D12.add_ref(marker1_array(marker_x = marker1_x, marker_y = marker1_y,arm_length = 10, arm_width = 20, layer = layer_PM))
D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker1_y,arm_length = 5, arm_width = 10, layer = layer_PM))
D12.add_ref(marker1_array(marker_x = marker1_x, marker_y = marker3_y,arm_length = 50, arm_width = 5, layer = layer_PM))
D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker3_y,arm_length = 50, arm_width = 2, layer = layer_PM))

D12.add_ref(marker1_array(marker_x = (marker1_x+marker2_x)/2, marker_y = (marker1_y+marker3_y)/2,arm_length = 300, arm_width = 600, layer = layer_shield))
# # D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker4_y,arm_length = 20, arm_width = 3, layer = layer_PM))

# D12.add_ref(calipermarker_array(marker_x = marker1_x, marker_y = marker2_y, arm_length = 50, arm_width=2, num_notches=7, layer1= layer_PM, layer2=layer_Aligncheck))
# D12.add_ref(DLalignmarker_array(marker_x = marker2_x, marker_y = marker2_y, arm_length = 30, layer1= layer_PM, layer2=layer_Aligncheck))
# # D12.move([1000,0])
D.add_ref(D12)


#Deep etching mask
Etchwidth=10
# Detchmask1= D14.add_ref(pg.rectangle(size = (chip_sizex+1000-Etchwidth, marker_dice_y*2-Etchwidth), layer = layer_Detch))
# Detchmask2 = D15.add_ref(pg.outline(D14, distance = Etchwidth, precision = 1e-6, layer = layer_Detch))
# Detchmask2.center=[0,0]
# D.add_ref(D15)


# device name
path = r'G:\My Drive\MJ Yu Research\Mask/'
# path = r'G:\My Drive\MJ Yu Research\Mask/'
file_name = dev_name +'.gds'
label_dev = D.add_ref(pg.text(file_name, size = 100, justify = 'center', layer = layer_title))
label_dev.rotate(0)
label_dev.center = [0,chip_sizey/2]

# D.flatten()
# D_joined_by_layer = pg.union(D, by_layer = True)


pattern_area = D.area()*10**-6 # unit mm^2
#%%
D.write_gds(path+file_name,
             unit = 1e-6, precision = 1e-10)
# D_joined_by_layer.write_gds(file_name,
#              unit = 1e-6, precision = 1e-10)
print('GDS saved')
print('pattern area = %.3f mm^2' % pattern_area)
print('Racetrack path = %.3f um' % (Matchpath))
# print('Ring1 path = %.3f um' % (ring_path1))
# print('Ring1 path = %.3f um' % (ring_path2))
# print('Sym_MZI_arm path = %.3f um' % (Sym_armlength))
# print('Sym_MZI_ring path = %.3f um' % (Sym_ringlength))
print('GDS saved')
