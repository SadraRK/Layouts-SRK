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
sys.path.append(os.path.abspath("C:/Users/ChunhoUSC/anaconda3/envs/phidl/data2/Chunho"))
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

c0=299792458
#%%

# parameters
radius_wg = 200
radius_wg_doublepass = 200
wg_single = 0.8
wg_taper = 2
taperlength1 = 200 #General tapering
taperlength2 = 100 #Tapering for partial AM
taperlength3 = 400 #Tapering for AMPM output
height_offset1=450 #Too adjust area near electrodes

mod_turnangle = 90

#ModSegElec
Probepoint=100
mod_l = 30000+Probepoint*2
period=50
num_i2=mod_l//period
gap_body1=3.7
edge_width1=6.5
edge_width2=0.5
center_width1=edge_width1
center_width2=0.5
edge_length1=0.5
center_length1=0.5
edge_length2=45
center_length2=45

#ModWG
#There is a lower limit of Matchpath for every doblepassPM.
#Always sweep some values to check you set the correct path
pad_w=210
signal_body_w=50
gap_body2=gap_body1+(edge_width1+edge_width2)*2
turn_length1=212
Matchpath=66000
Matchpath2=Matchpath
ngrp=2.252
RFFSR1=c0/ngrp/((Matchpath)*1e-6)/1e9

step=100
GSG_offset=1350
AM_l=500
PM1_l=mod_l-AM_l-taperlength2*5

padoffset=225

#Cascadepitch
pitch1=500

#Braggrating

MMIMid=196.35
sweep_gap=350
exp_gap=2000

DC_wg_single1=0.8
DC_cp_len1=58.5
DC_gap1=1.0

Bragg_grating_length1=1244
Bragg_perturb1=0.15 #in um
Bragg_width1=0.8
Bragg_fin_gap_ratio1=0.25
Bragg_tlength1=100
Bragg_fin_tlength1=50
Bragg_wl_start1=394
Bragg_wl_end1=410

#Offset between deep etch

Offset_deepetch=1500


# #termination
# taper_l1=50
# signal_end_w1=240
# bar_l1=160
# bar_w1=10

#testrings
#testrings
RT_radius=150
RT_clength2=14
RT_wg_ring3=1.2
RT_wg_ring4=2.0
Euler_ratio=0.5
wg_pulley_bus=0.8

NL_ngrp=2.275
NL_RFFSR0=30.7*1.01 #optical FSR in RF frequency
NL_Matchpath=c0/NL_ngrp/((NL_RFFSR0)*1e9)*1e6

NLRT_clength2=25
NLRT_wg_ring3=0.96
NLRT_wg_ring4=1.6
NLRT_gap=1.05
RT_radius=150
wg_pulley_bus=0.8
Euler_ratio=0.5



Tring_radius=150
Tring_bend_radius=180
Tring_wg_single=0.8
Tring_wg_ring=1.5
Tring_step1=35
Tring_step2=65
Tring_dev_pitch_j2=500
Tring_xoffset1=-18000+200-530-150+250
Hpath1=2000-50

Tring_wgcp2 = np.array([
    [0.7 for x in range(1)],
    [0.8 for x in range(1)],
    [0.9 for x in range(1)],
    [0.9 for x in range(1)]]
)

RT_wgcp1 = np.array([
    [1.2 for x in range(1)],
    [1.1 for x in range(1)],
    [1.1 for x in range(1)],
    [1.3 for x in range(1)]]
)

#ring with electrodes
Tring_wg_ring2=2

#Facet length
facet_length1=1000
facet_width1=3


D = Device()
chip_sizex=40000
chip_sizey=8000

dev_pitch_j = 500
dev_pitch_i = 2600
# step=350

num_i = 1
num_j = 1
        
#%%
for ii in range(0,num_i):
    for jj in range(0, num_j):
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
        D20 = Device(name='Col20') # Greyscale
        # generate device
        
        #Global Crosssections
        cross_section = CrossSection().add(width = wg_single, offset = 0, layer = layer_wg, ports = ['1','2'])
        left_turn = pp.euler(radius = radius_wg, angle = 90, p = 0.5, use_eff = True, num_pts = 5000)
        right_turn = pp.euler(radius = radius_wg, angle = -90, p = 0.5, use_eff = True, num_pts = 5000)

        cross_section_single = CrossSection().add(width = wg_single, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
        cross_section_multi= CrossSection().add(width = wg_taper, offset = 0, name = 'wg', layer = layer_wg, ports = ['1','2'])
        cross_section_facet = CrossSection().add(width = facet_width1, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
        
        PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'linear')
        NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'linear')

        #Define global  passes
        Taperpath1= pp.straight(length = (taperlength1))
        Taperpath2= pp.straight(length = (taperlength2))
        Taperpath3= pp.straight(length = (taperlength3))
        connect2= pp.straight(length = (radius_wg*1.5))
        left_turn1 = pp.euler(radius = radius_wg, angle = 90, p = 0.5, use_eff = True, num_pts = 2000)
        right_turn1 = pp.euler(radius = radius_wg, angle = -90, p = 0.5, use_eff = True, num_pts = 2000)
        connect3= pp.straight(length = (signal_body_w+gap_body2))
        connect4= pp.straight(length = ((mod_l)))

        #Short turn for DCBragg
        left_turn4 = pp.euler(radius = radius_wg, angle = 30, p = 0.5, use_eff = True, num_pts = 2000)
        right_turn4 = pp.euler(radius = radius_wg, angle = -30, p = 0.5, use_eff = True, num_pts = 2000)


        def HybridAMPMPM_v1_250415():
            D = Device()
            D1 = Device()
            D2 = Device()
            D12 = Device()
            Crossinglength=50
            #Crosssection for double pass
            left_turn2 = pp.euler(radius = radius_wg_doublepass, angle = 90, p = 0.5, use_eff = True, num_pts = 5000) #For bragg
            right_turn2 = pp.euler(radius = radius_wg_doublepass, angle = -90, p = 0.5, use_eff = True, num_pts = 5000)
            
            
            AMWG1= D1.add_ref(Mod_WG(wg_width= wg_taper,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body2,pad_l = 0,taper_l = 0,mod_l = AM_l,layer=layer_wg))
            AM_armtop_output1= D1.add_ref(Path().append([Taperpath2]).extrude( NegativeTaper1)).connect('1', AMWG1.ports['rt'])
            AM_armbot_output1= D1.add_ref(Path().append([Taperpath2]).extrude( NegativeTaper1)).connect('1', AMWG1.ports['rb'])   

            Ysplit_r=D1.add_ref(Ysplitter_right(wg_width1=wg_single,
                                                splitter_length=taperlength2*2,
                                                modulator_pitch=gap_body2+signal_body_w,
                                                layer=layer_wg
                                            )).connect(port = 'in1', destination = AM_armtop_output1.ports['2']).move([0, 0])
            
            AM_arm_output2= D1.add_ref(Path().append([
            Taperpath2
            ]).extrude(PositiveTaper1)).connect('1', Ysplit_r.ports['out1'])
                        
            cross_section_AMout1 = CrossSection().add(width = wg_taper, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
            cross_section_PMin1= CrossSection().add(width = wg_taper, offset = -(gap_body2/2+signal_body_w/2), name = 'wg', layer = layer_wg, ports = ['1','2'])
            Connection_AMPM1 = pp.transition(cross_section1 = cross_section_PMin1, cross_section2 = cross_section_AMout1, width_type = 'linear')

            AM_arm_output3= D1.add_ref(Path().append([
            Taperpath2
            ]).extrude(Connection_AMPM1)).connect('1', AM_arm_output2.ports['2'])

            # hybrid PM part
            PMWG1= D1.add_ref(Mod_WG(wg_width= wg_taper,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body2,pad_l = 0,taper_l = 0,mod_l = PM1_l,layer=layer_wg))
            PMWG1.connect(PMWG1.ports['lb'], AM_arm_output3.ports['2'])
            D1.center=([0,0])
            # wgs
            offset2=500

            
            D1.center=(0,0)
            D<<D1

            #AM asymmetric path           
            AM_armtop_turn1 = D.add_ref(Path().append([
            left_turn,
            pp.straight(length = turn_length1/2),
            right_turn,
            right_turn,
            pp.straight(length = turn_length1/2), 
            left_turn,
            pp.straight(length=offset2)
            ]).extrude(cross_section_multi)).connect('2', AMWG1.ports['lt'])

            AM_armbot_turn1 = D.add_ref(Path().append([
            right_turn,
            left_turn,
            left_turn,
            right_turn,
            pp.straight(length=offset2)
            ]).extrude(cross_section_multi)).connect('2', AMWG1.ports['lb'])

            AM_armtop_input1= D.add_ref(Path().append([Taperpath1]).extrude( PositiveTaper1)).connect('2', AM_armtop_turn1.ports['1'])
            AM_armbot_input1= D.add_ref(Path().append([Taperpath1]).extrude( PositiveTaper1)).connect('2', AM_armbot_turn1.ports['1'])
            
            Ysplit_l=D.add_ref(Ysplitter_left(wg_width1=wg_single,
                                                splitter_length=taperlength1*2,
                                                modulator_pitch=gap_body2+signal_body_w,
                                                layer=layer_wg
                                            )).connect(port = 'out1', destination = AM_armtop_input1.ports['1']).move([0, 0])
            
            AM_arm_input2= D.add_ref(Path().append([
            Taperpath1,Taperpath1,Taperpath1,Taperpath1
            ]).extrude(NegativeTaper1)).connect('2', Ysplit_l.ports['in1'])

            AM_arm_input3= D.add_ref(Path().append([
            left_turn
            ]).extrude(cross_section_multi)).connect('2', AM_arm_input2.ports['1'])

            AM_arm_input4= D.add_ref(Path().append([
            Taperpath1
            ]).extrude(PositiveTaper1)).connect('2', AM_arm_input3.ports['1'])

            #Passes for hybrid PM
            Taperoffset_1=radius_wg+taperlength1+Crossinglength/2-(gap_body2+signal_body_w)
            
            PM1right_top1= pp.straight(length = (taperlength3*2+Crossinglength+taperlength1*2))
            PM1top_main= pp.straight(length = (PM1_l))
            PM1right_side1= pp.straight(length = (+height_offset1+Taperoffset_1/2+(gap_body2+signal_body_w)))

            #Tapered WGs at the PM outputs
            cross_section_PMout_inital= CrossSection().add(width = wg_taper, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
            # Taperoffset_1=radius_wg+taperlength1+Crossinglength/2-(gap_body2+signal_body_w)
            cross_section_PMout_top= CrossSection().add(width = wg_taper, offset = (Taperoffset_1)/2, name = 'wg', layer = layer_wg, ports = ['1','2'])
            cross_section_PMout_bot= CrossSection().add(width = wg_taper, offset = -(Taperoffset_1)/2, name = 'wg', layer = layer_wg, ports = ['1','2'])
            
            Connection_PMout_1 = pp.transition(cross_section1 = cross_section_PMout_top, cross_section2 = cross_section_PMout_inital, width_type = 'linear')
            Connection_PMout_2 = pp.transition(cross_section1 = cross_section_PMout_bot, cross_section2 = cross_section_PMout_inital, width_type = 'linear')

            PM1outP1 = Path()
            PM1outP1.append([
                Taperpath3
            ])
            PM1outP2 = Path()
            PM1outP2.append([
                Taperpath3
            ])
            PM1outP3 = Path()
            PM1outP3.append([
                Taperpath3
            ])

            PM1outP11= D.add_ref(PM1outP1.extrude(Connection_PMout_1)).connect('1', PMWG1.ports['rt'])
            PM1outP12= D.add_ref(PM1outP2.extrude(Connection_PMout_2)).connect('1', PMWG1.ports['rb'])
            PM1outP13= D.add_ref(PM1outP3.extrude(cross_section_PMout_inital)).connect('1', PM1outP12.ports['2'])
    
            PM1P1 = Path()
            PM1P2 = Path()
            PM1P3 = Path()
            PM1P4 = Path()
            PM1P5 = Path()
            PM1P6 = Path()

            PM1P6.append([
                Taperpath1
            ])

            PM1P5.append([
                pp.straight(length = (Crossinglength))
            ])

            PM1P4.append([
                Taperpath1
            ])

            PM1P3.append([
                left_turn2, PM1right_side1, left_turn2,PM1right_top1
            ])

            PM1P2.append([
            PM1top_main
            ])

            PM1P1.append([
                left_turn2, 
                pp.straight(length = (height_offset1)),
                left_turn2
            ])

            PM1Ptemp1 = Path()
            PM1Ptemp1.append([
                PM1P1, PM1P2, PM1P3, PM1P4, PM1P5, PM1P6, PM1outP3, PM1outP2
            ])
            onearm_pathlength1=PM1_l
            # PM1Adj_length=Matchpath-PM1Ptemp1.length()
            PM1Adj_length=Matchpath-PM1Ptemp1.length()-onearm_pathlength1
            PM1left_pass= pp.straight(length = PM1Adj_length/2)
            
            PM1Ptot = Path()
            PM1Ptot.append([
                PM1P1, PM1P2, PM1P3, PM1P4, PM1P5, PM1left_pass, PM1P6, PM1left_pass, PM1outP3, PM1outP2
            ])

            RoundinglengthPM1=PM1Ptot.length()

            PM1PM_armtop_output1= D.add_ref(PM1P1.extrude(cross_section_multi)).connect('2', PMWG1.ports['lt'])
            PM1PM_armtop_output2= D.add_ref(PM1P2.extrude(cross_section_multi)).connect('2', PM1PM_armtop_output1.ports['1'])
            PM1PM_armtop_output3= D.add_ref(Path().append([
              PM1left_pass, PM1P3,PM1left_pass
            ]).extrude(cross_section_multi)).connect('2', PM1PM_armtop_output2.ports['1'])
            PM1PM_armtop_output4= D.add_ref(PM1P4.extrude(PositiveTaper1)).connect('2', PM1PM_armtop_output3.ports['1'])
            PM1PM_armtop_output5= D.add_ref(PM1P5.extrude(cross_section_single)).connect('2', PM1PM_armtop_output4.ports['1'])
            PM1PM_armtop_output6= D.add_ref(PM1P6.extrude(NegativeTaper1)).connect('2', PM1PM_armtop_output5.ports['1'])

            
            PM1P7 = Path()
            PM1P8 = Path()
            PM1P9 = Path()
            PM1P10 = Path() 

            PM1P7.append([
            Taperpath3,pp.straight(length = (Crossinglength/2)), right_turn2
            ])
            
            PM1P8.append([
            pp.straight(length = (taperlength1))
            ])

            PM1P9.append([ pp.straight(length = (Crossinglength))])

            PM1P10.append([
            pp.straight(length = (taperlength1))
            ])
            
            PM1PM_armbot_output1= D.add_ref(PM1P7.extrude(cross_section_multi)).connect('1', PM1outP11.ports['2'])
            PM1PM_armbot_output2= D.add_ref(PM1P8.extrude(NegativeTaper1)).connect('1', PM1PM_armbot_output1.ports['2'])
            PM1PM_armbot_output3= D.add_ref(PM1P9.extrude(cross_section_single)).connect('1', PM1PM_armbot_output2.ports['2'])
            PM1PM_armbot_output4= D.add_ref(PM1P10.extrude(PositiveTaper1)).connect('1', PM1PM_armbot_output3.ports['2'])
            
            # # Put crossing
            PM1Crossing1= D.add_ref(WGCross(wg_single = wg_single, wg_taper = wg_taper,tlength=4,  clength=14, layer=layer_wg))
            PM1Crossing1.center=PM1PM_armbot_output3.center

            ##Put electrode
            PMSegElec1= D2.add_ref(Mod_SegElec(pad_w=pad_w, signal_body_w=signal_body_w, gap_body=gap_body1,  period=period, num_i=num_i2, layer = layer_metal, edge_width1=edge_width1, edge_width2=edge_width2, center_width1=center_width1, center_width2=center_width2, edge_length1=edge_length1, center_length1=center_length1, edge_length2=edge_length2, center_length2=center_length2))
               
            #Tapered electrode.
            Mod1_facet_input= D.add_ref(GSGfacet(taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal))
            Mod1_facet_input.connect('lm', PMSegElec1.ports['lm'])

            Mod1_facet_output= D.add_ref(GSGfacet(taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal))
            Mod1_facet_output.connect('lm', PMSegElec1.ports['rm'])
            
            # Second PM
            PM2WG1= D.add_ref(Mod_WG(wg_width= wg_taper,pad_w=pad_w,signal_body_w=signal_body_w,gap_body=gap_body2,pad_l = 0,taper_l = 0,mod_l = mod_l,layer=layer_wg))
            PM2WG1.center=PMSegElec1.center
            PM2WG1.movey(-GSG_offset)
            PM2SegElec1= D2.add_ref(Mod_SegElec(pad_w=pad_w, signal_body_w=signal_body_w, gap_body=gap_body1,  period=period, num_i=num_i2, layer = layer_metal, edge_width1=edge_width1, edge_width2=edge_width2, center_width1=center_width1, center_width2=center_width2, edge_length1=edge_length1, center_length1=center_length1, edge_length2=edge_length2, center_length2=center_length2))
            PM2SegElec1.connect('center_up', PM2WG1.ports['center_down'])
            
            # Tapered facet
            
            Mod2_facet_input= D.add_ref(GSGfacet(taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal))
            Mod2_facet_input.connect('lm', PM2SegElec1.ports['lm'])

            Mod2_facet_output= D.add_ref(GSGfacet(taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal))
            Mod2_facet_output.connect('lm', PM2SegElec1.ports['rm'])

            Crossinglength=50
            #Defines passes
            
            PM2bottom_main= pp.straight(length = ((mod_l+500)))
            PM2left_top1= pp.straight(length = (radius_wg_doublepass+ taperlength1+Crossinglength+500))
            # PM2right_side1= pp.straight(length = (gap_body2+signal_body_w-radius_wg))
            PM2left_side1= pp.straight(length = (signal_body_w+gap_body2+height_offset1))
           
            left_turn2 = pp.euler(radius = radius_wg_doublepass, angle = 90, p = 0.5, use_eff = True, num_pts = 5000) #For bragg
            right_turn2 = pp.euler(radius = radius_wg_doublepass, angle = -90, p = 0.5, use_eff = True, num_pts = 5000)
            
            PM2P1 = Path()
            PM2P2 = Path()
            PM2P3 = Path()
            PM2P4 = Path()
            PM2P5 = Path()
            PM2P6 = Path()

            PM2P6.append([
                pp.straight(length = (500)),
                right_turn2,
                pp.straight(length = (height_offset1)),
                right_turn2,
                pp.straight(length = (500))
            ])

            
            PM2P5.append([
                PM2bottom_main
            ])

            PM2P4.append([
                Taperpath1
            ])

            PM2P3.append([
                pp.straight(length = (Crossinglength))
            ])

            PM2P2.append([
                Taperpath1
            ])

            PM2P1.append([
            right_turn2, PM2left_side1, right_turn2,PM2left_top1
            ])

            PM2Ptemp1 = Path()
            PM2Ptemp1.append([
                PM2P1, PM2P2, PM2P3, PM2P4, PM2P5, PM2P6
            ])

            onearm_pathlength2=mod_l
            PM2Adj_length=Matchpath-PM2Ptemp1.length()-onearm_pathlength2
            PM2left_pass= pp.straight(length = PM2Adj_length/2)
            
            PM2Ptot = Path()
            PM2Ptot.append([
                PM2P1, PM2P2, PM2P3, PM2P4, PM2P5, PM2left_pass, PM2P6, PM2left_pass
            ])
            RoundinglengthPM2=PM2Ptot.length()

            PM2PM_armtop_output1= D.add_ref(Path().append([
            PM2left_pass, PM2P1, PM2left_pass
            ]).extrude(cross_section_multi)).connect('2', PM2WG1.ports['lt'])
            PM2PM_armtop_output2= D.add_ref(PM2P2.extrude(PositiveTaper1)).connect('2', PM2PM_armtop_output1.ports['1'])
            PM2PM_armtop_output3= D.add_ref(PM2P3.extrude(cross_section_single)).connect('2', PM2PM_armtop_output2.ports['1'])
            PM2PM_armtop_output4= D.add_ref(PM2P4.extrude(NegativeTaper1)).connect('2', PM2PM_armtop_output3.ports['1'])
            PM2PM_armtop_output5= D.add_ref(PM2P5.extrude(cross_section_multi)).connect('2', PM2PM_armtop_output4.ports['1'])
            PM2PM_armtop_output6= D.add_ref(Path().append([
            PM2P6
            ]).extrude(cross_section_multi)).connect('2', PM2PM_armtop_output5.ports['1'])
            


            PM2P7 = Path()
            PM2P8 = Path()
            PM2P9 = Path()
            PM2P10 = Path() 

            PM2output1= pp.straight(length = (PM2left_side1.length()-gap_body2-signal_body_w-Crossinglength/2))

            PM2P7.append([
              pp.straight(length = (500)),pp.straight(length = (Crossinglength/2)), left_turn2, PM2output1
            ])
# radius_wg+ taperlength1+Crossinglength+offset
            PM2P8.append([
            pp.straight(length = (taperlength1))
            ])

            PM2P9.append([
            pp.straight(length = (Crossinglength))
            ])

            PM2P10.append([
            pp.straight(length = (taperlength1))
            ])

            PM2PM_armbot_output1= D.add_ref(PM2P7.extrude(cross_section_multi)).connect('1', PM2WG1.ports['lb'])
            PM2PM_armbot_output2= D.add_ref(PM2P8.extrude(NegativeTaper1)).connect('1', PM2PM_armbot_output1.ports['2'])
            PM2PM_armbot_output3= D.add_ref(PM2P9.extrude(cross_section_single)).connect('1', PM2PM_armbot_output2.ports['2'])
            PM2PM_armbot_output4= D.add_ref(PM2P10.extrude(PositiveTaper1)).connect('1', PM2PM_armbot_output3.ports['2'])
            # PM2PM_armbot_output5= D.add_ref(Path().append([
            # left_turn2
            # ]).extrude(cross_section_multi)).connect('1', PM2PM_armbot_output4.ports['2'])

            # Put crossing
            PM2Crossing1= D.add_ref(WGCross(wg_single = wg_single, wg_taper = wg_taper,tlength=4,  clength=14, layer=layer_wg))
            PM2Crossing1.center=PM2PM_armbot_output3.center

            # #Connect two Mods
            Connect1 = D.add_ref(pr.route_smooth(PM1PM_armbot_output4.ports['2'], PM2WG1.ports['rt'], radius=radius_wg_doublepass, layer = layer_wg))

            #Output facet
            OutP1 = Path()
            OutP2 = Path() 
            OutP1.append([
                left_turn2
                ])
            OutP2.append([
                pp.straight(length = (taperlength1))
                ])
                
                
            Final_output1= D.add_ref(OutP1.extrude(cross_section_multi)).connect('1', PM2PM_armbot_output4.ports['2'])
            Final_output2= D.add_ref(OutP2.extrude(NegativeTaper1)).connect('1', Final_output1.ports['2'])
            
            
            #Make a window for large metal pads

            D12 = Device()
            PMSegElec1_temp= D12.add_ref(GSG_pad(pad_w=0, signal_w=signal_body_w+14+150, gap=0,  length1=period*num_i2, layer = layer_metal2))
            PMSegElec1_temp.connect('center_up', PMSegElec1.ports['center_down'])
            Window_facet_input= D12.add_ref(Sfacet(offset=150,taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal2))
            Window_facet_input.connect('lm', PMSegElec1_temp.ports['lm'])
            Window_facet_output= D12.add_ref(Sfacet(offset=150,taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal2))
            Window_facet_output.connect('lm', PMSegElec1_temp.ports['rm'])

            PM2SegElec1_temp= D12.add_ref(GSG_pad(pad_w=0, signal_w=signal_body_w+14+150, gap=0,  length1=period*num_i2, layer = layer_metal2))
            PM2SegElec1_temp.connect('center_up', PM2SegElec1.ports['center_down'])
            Window2_facet_input= D12.add_ref(Sfacet(offset=150,taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal2))
            Window2_facet_input.connect('lm', PM2SegElec1_temp.ports['lm'])
            Window2_facet_output= D12.add_ref(Sfacet(offset=150,taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_metal2))
            Window2_facet_output.connect('lm', PM2SegElec1_temp.ports['rm'])

            D13 = Device()
            Box=D13.add_ref(path(path_w = 3000, path_len = mod_l+1000, layer= layer_Aligncheck, orientation = 0))
            Box.center=((PMSegElec1_temp.x+PM2SegElec1_temp.x)/2,(PMSegElec1_temp.y+PM2SegElec1_temp.y)/2)
        
            NOT = D14.add_ref(pg.boolean(A = D13, B = D12, operation = 'not', precision = 1e-10,
                num_divisions = [1,1], layer = layer_metal2))
            
            Union = D.add_ref(pg.boolean(A = D14, B = D2, operation = 'or', precision = 1e-10,
                num_divisions = [1,1], layer = layer_metal))


            #Make a window for large metal pads

            # Window= D12.add_ref(Cascade_Signal_v4(offset=padoffset,pitch=pitch1, pad_w=pad_w,   signal_body_w=signal_body_w, gap_body=gap_body1,  period=period, num_i=num_i2,
            #  layer = layer_test, edge_width1=edge_width1, edge_width2=edge_width2, center_width1=center_width1, center_width2=center_width2,
            #    edge_length1=edge_length1, center_length1=center_length1, edge_length2=edge_length2, center_length2=center_length2))
            # Window.connect('center_up', PMSegElec1.ports['center_down'])
            
            # Window_facet_input= D12.add_ref(Sfacet(offset=padoffset,taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_test))
            # Window_facet_input.connect('lm', Window.ports['lm'])

            # Window_facet_output= D12.add_ref(Sfacet(offset=padoffset,taper_l=35,pad_w=pad_w, signal_end_w=100, signal_body_w=signal_body_w,gap_end=43,gap_body=14, facet_width=200, layer =layer_test))
            # Window_facet_output.connect('lm', Window.ports['rm'])

            #Label
             #Label

            temp1=200
            text0 = 'AsymAMPM-Dev ' + str(round(ii+1, 4)) + ', ' + str(round(jj+1, 4))
            text1 = 'Electrode gap' + str(round(gap_body1, 4))+'H' + str(round(edge_width1, 4))
            text2 = 'Asympath ' + str(round(turn_length1, 4))+'& WGwidth ' + str(round(wg_taper, 4))
            text3 = '^'
            text4 = 'RoundingPath ' + str(round(RoundinglengthPM1+mod_l, 4))+'& RFFSR'+ str(round(RFFSR1, 4))+'GHz'
            
            label0 = D.add_ref(pg.text(text0, size = 10, justify = 'center', layer = layer_label))
            label0.center = [PMSegElec1.xmin, PMSegElec1.ymax +200]
            label1 = D.add_ref(pg.text(text1, size = 10, justify = 'center', layer = layer_label))
            label1.center = [label0.center[0], label0.center[1] -20]
            label2 = D.add_ref(pg.text(text2, size = 10, justify = 'center', layer = layer_label))
            label2.center = [label0.center[0], label1.center[1] -20]
            label3 = D.add_ref(pg.text(text3, size = 10, justify = 'center', layer = layer_label))
            label3.center = [Mod1_facet_input.xmin+Probepoint, Mod1_facet_input.y-75]
            label4 = D.add_ref(pg.text(text3, size = 10, justify = 'center', layer = layer_label))
            label4.center = [Mod1_facet_output.xmax-Probepoint, Mod1_facet_output.y-75]
            label5 = D.add_ref(pg.text(text3, size = 10, justify = 'center', layer = layer_label))
            label5.center = [Mod1_facet_input.xmin+Probepoint/2, Mod1_facet_input.y-75]
            label6 = D.add_ref(pg.text(text3, size = 10, justify = 'center', layer = layer_label))
            label6.center = [Mod1_facet_output.xmax-Probepoint/2, Mod1_facet_output.y-75]
            label7 = D.add_ref(pg.text(text3, size = 10, justify = 'center', layer = layer_label))
            label7.center = [Mod1_facet_input.xmin, Mod1_facet_input.y-75]
            label8 = D.add_ref(pg.text(text3, size = 10, justify = 'center', layer = layer_label))
            label8.center = [Mod1_facet_output.xmax, Mod1_facet_output.y-75]
            label9 = D.add_ref(pg.text(text4, size = 10, justify = 'center', layer = layer_label))
            label9.center = [label0.center[0], label2.center[1] -20]

            temp1=0
            text00 = 'PM-Dev ' + str(round(ii+1, 4)) + ', ' + str(round(jj+1, 4))
            text11 = 'Electrode gap' + str(round(gap_body1, 4))+'H' + str(round(edge_width1, 4))
            text22 = 'RoundingPath ' + str(round(RoundinglengthPM2+mod_l, 4))+'& RFFSR'+ str(round(RFFSR1, 4))+'GHz'
            text33 = '^'
            
            label00 = D.add_ref(pg.text(text00, size = 10, justify = 'center', layer = layer_label))
            label00.center = [PM2SegElec1.xmin, PM2SegElec1.ymax +200]
            label11 = D.add_ref(pg.text(text11, size = 10, justify = 'center', layer = layer_label))
            label11.center = [label00.center[0], label00.center[1] -20]
            label22 = D.add_ref(pg.text(text22, size = 10, justify = 'center', layer = layer_label))
            label22.center = [label00.center[0], label00.center[1] -40]
            label33 = D.add_ref(pg.text(text33, size = 10, justify = 'center', layer = layer_label))
            label33.center = [Mod2_facet_input.xmin+Probepoint, Mod2_facet_input.y-75]
            label44 = D.add_ref(pg.text(text33, size = 10, justify = 'center', layer = layer_label))
            label44.center = [Mod2_facet_output.xmax-Probepoint, Mod2_facet_output.y-75]
            label55 = D.add_ref(pg.text(text33, size = 10, justify = 'center', layer = layer_label))
            label55.center = [Mod2_facet_input.xmin+Probepoint/2, Mod2_facet_input.y-75]
            label66 = D.add_ref(pg.text(text33, size = 10, justify = 'center', layer = layer_label))
            label66.center = [Mod2_facet_output.xmax-Probepoint/2, Mod2_facet_output.y-75]
            label77 = D.add_ref(pg.text(text33, size = 10, justify = 'center', layer = layer_label))
            label77.center = [Mod2_facet_input.xmin, Mod2_facet_input.y-75]
            label88 = D.add_ref(pg.text(text33, size = 10, justify = 'center', layer = layer_label))
            label88.center = [Mod2_facet_output.xmax, Mod2_facet_output.y-75]

            D.add_port(name='in1', port =  AM_arm_input4.ports['1'])
            D.add_port(name='out1', port = Final_output2.ports['2'])

            D.add_port(name='rt', port =  PMSegElec1.ports['rt'])
            D.add_port(name='rm', port = PMSegElec1.ports['rm'])
            D.add_port(name='rb', port = PMSegElec1.ports['rb'])

            D.add_port(name='lt', port =  PMSegElec1.ports['lt'])
            D.add_port(name='lm', port = PMSegElec1.ports['lm'])
            D.add_port(name='lb', port = PMSegElec1.ports['lb'])

            D.add_port(name = 'center_up',  midpoint = [0.0, 0.0], width = 10, orientation = 90)
            D.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = 10, orientation = 270)

            D12.add_port(name = 'center_up', midpoint = [0.0, 0.0], width = 10, orientation = 90)
            D12.add_port(name = 'center_down', midpoint = [0.0, 0.0], width = 10, orientation = 270)

            # return D, RoundinglengthPM1
            return D, onearm_pathlength1, RoundinglengthPM1, onearm_pathlength2, RoundinglengthPM2

        def HybridAMPMPM_Bragg_long_v1_250415():
            D = Device()
            D1 = Device()
            D12 = Device()
            #AsymAM
            Mod1= D1.add_ref(HybridAMPMPM_v1_250415()[0])
            Mod1.movey(GSG_offset/2)
            
            #Bottomout putpath- Braggmirror
            P13 = Path()
            P14 = Path()
            P15 = Path()
            P16 = Path()

            # P12 = Path()
            # P12.append([
            #  left_turn
            # ])

            # Mod_output= D1.add_ref(P12.extrude(cross_section_multi)).connect('1', Mod1.ports['out1'])

            
            Braggy=D1.add_ref(BraggedDC_v2(wg_single=DC_wg_single1,cp_len=DC_cp_len1,gap=DC_gap1,DC_offset=50,
                                            Bragg_grating_length=Bragg_grating_length1,Bragg_perturb=Bragg_perturb1,Bragg_width=Bragg_width1,Bragg_fin_gap_ratio=Bragg_fin_gap_ratio1,
                                            Bragg_tlength=Bragg_tlength1,Bragg_fin_tlength=Bragg_fin_tlength1,Bragg_wl_start=Bragg_wl_start1,Bragg_wl_end=Bragg_wl_end1,layer=layer_wg,symmetry=1))
            Braggy.connect('lt', Mod1.ports['out1'])
            
            # P14.append([
            # left_turn4, right_turn4
            # ])

            P15.append([
            pp.straight(length = (taperlength1))
            ])

            # Bragg_ref_output1= D1.add_ref(P14.extrude(cross_section_single)).connect('1',Braggy.ports['lb'])
            Bragg_ref_output2= D1.add_ref(P15.extrude(PositiveTaper1)).connect('1',Braggy.ports['lb'] )

            
            P16.append([
            left_turn,
            pp.straight(length = (Offset_deepetch)),
            left_turn,
            ])

            PM_armbot_output10= D1.add_ref(P16.extrude(cross_section_multi)).connect('1', Bragg_ref_output2.ports['2'])    
            

            # Bragg_armtop_output1= D1.add_ref(P14.extrude(cross_section_single)).connect('1',Braggy.ports['rt'] )
            Bragg_armtop_output2= D1.add_ref(P15.extrude(PositiveTaper1)).connect('1',Braggy.ports['rt'] )
            Bragg_armtop_output3= D1.add_ref(Path().append([
            pp.straight(length =  28500),
            Taperpath1,
            right_turn
            ]).extrude(cross_section_multi)).connect('1',Bragg_armtop_output2.ports['2'] )

            # Bragg_armbot_output1= D1.add_ref(P13.extrude(cross_section_single)).connect('1',Braggy.ports['rb'] )
            Bragg_armbot_output2= D1.add_ref(P15.extrude(PositiveTaper1)).connect('1',Braggy.ports['rb'] )
            Bragg_armbot_output3= D1.add_ref(Path().append([pp.straight(length =  28500),right_turn
            ]).extrude(cross_section_multi)).connect('1',Bragg_armbot_output2.ports['2'] )


            #Before finishing facets
            #Add anamolous dispersive WG for nonlinear broadeningcross_section_multi= CrossSection().add(width = wg_taper, offset = 0, name = 'wg', layer = layer_wg, ports = ['1','2'])
            cross_section_ADWG = CrossSection().add(width = 1.6, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
            
            PositiveTaper2 = pp.transition(cross_section1 = cross_section_ADWG, cross_section2 = cross_section_multi, width_type = 'linear')
            NegativeTaper2 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_ADWG, width_type = 'linear')
            
            right_turn_LNWG1 = pp.euler(radius = 250, angle = -90, p = 0.5, use_eff = True, num_pts = 10000)
            right_turn_LNWG2 = pp.euler(radius = 230, angle = -90, p = 0.5, use_eff = True, num_pts = 10000)
            right_turn_LNWG3 = pp.euler(radius = 210, angle = -90, p = 0.5, use_eff = True, num_pts = 10000)
            right_turn_LNWG4 = pp.euler(radius = 190, angle = -90, p = 0.5, use_eff = True, num_pts = 10000)
            right_turn_LNWG5 = pp.euler(radius = 90, angle = -90, p = 0.5, use_eff = True, num_pts = 10000)
            left_turn_LNWG1 = pp.euler(radius = 230, angle = 90, p = 0.5, use_eff = True, num_pts = 10000)
            left_turn_LNWG2 = pp.euler(radius = 210, angle = 90, p = 0.5, use_eff = True, num_pts = 10000)
            left_turn_LNWG3 = pp.euler(radius = 190, angle = 90, p = 0.5, use_eff = True, num_pts = 10000)
            left_turn_LNWG4 = pp.euler(radius = 90, angle = 90, p = 0.5, use_eff = True, num_pts = 10000)
            
            
            
            P17 = Path()
            P17.append([Taperpath1,Taperpath1])
            PM_armbot_output11= D1.add_ref(P17.extrude(NegativeTaper2)).connect('1', PM_armbot_output10.ports['2'])  

            
            P18 = Path()
            P18.append([pp.straight(length =  30000), right_turn_LNWG1, right_turn_LNWG1,
                        pp.straight(length =  30000), right_turn_LNWG2, right_turn_LNWG2,
                        pp.straight(length =  30000), right_turn_LNWG3, right_turn_LNWG3,
                        pp.straight(length =  30000), right_turn_LNWG4, right_turn_LNWG4,
                        pp.straight(length =  30000), right_turn_LNWG5, right_turn_LNWG5,
                        pp.straight(length =  30000), left_turn_LNWG4, left_turn_LNWG4,
                        pp.straight(length =  30000), left_turn_LNWG3, left_turn_LNWG3,
                        pp.straight(length =  30000), left_turn_LNWG2, left_turn_LNWG2,
                        pp.straight(length =  30000), left_turn_LNWG1, left_turn_LNWG1,
                        pp.straight(length =  30000)
            ])
            PM_armbot_output12= D1.add_ref(P18.extrude(cross_section_ADWG)).connect('1', PM_armbot_output11.ports['2']) 

            P19 = Path()
            P19.append([Taperpath1,Taperpath1
            ])
            PM_armbot_output13= D1.add_ref(P19.extrude(PositiveTaper2)).connect('1', PM_armbot_output12.ports['2']) 

            P20 = Path()
            P20.append([left_turn
            ])
            PM_armbot_output14= D1.add_ref(P20.extrude(cross_section_multi)).connect('1', PM_armbot_output13.ports['2']) 

            #PR mask

            PRmask= D1.add_ref(pg.rectangle(size = (PM_armbot_output12.xsize+50, PM_armbot_output12.ysize+50), layer = layer_wg_deep))
            PRmask.center =PM_armbot_output12.center

            # #Termination
            # Term1= D1.add_ref(GSGTermination_v2(taper_l=taper_l1,pad_w=pad_w, signal_end_w=signal_end_w1, signal_body_w=signal_body_w,gap_end=bar_l1,gap_body=gap_body2, bar_w=bar_w1, layer =layer_metal, layer2=layer_heater))
            # Term1.connect('lm', Mod1.ports['rm'])

            # Term2= D1.add_ref(GSGTermination_v2(taper_l=taper_l1,pad_w=pad_w, signal_end_w=signal_end_w1, signal_body_w=signal_body_w,gap_end=bar_l1,gap_body=gap_body2, bar_w=bar_w1, layer =layer_metal, layer2=layer_heater))
            # Term2.connect('lm', Mod2.ports['lm'])

            D1.center=[0,0]
            D1.add_port(name='in1', port =  Mod1.ports['in1'])
            D1.add_port(name='out1', port = PM_armbot_output14.ports['2'])
            D1.add_port(name='out2', port = Bragg_armbot_output3.ports['2'])
            D1.add_port(name='out3', port = Bragg_armtop_output3.ports['2'])

            D1.flatten()

            
            return D1

          
        def Bare_DC():
                D = Device()
                # AM 
                
                DC_left=D.add_ref(Directional_coupler_v2(width = DC_wg_single1, cp_len=DC_cp_len1, gap=DC_gap1, offset=50,taperlength=250,layer = layer_wg))
                TaperpathDC= pp.straight(length = (300))
                AM_arm_input2= D.add_ref(Path().append([
                TaperpathDC
                ]).extrude(NegativeTaper1)).connect('2', DC_left.ports['in1'])
                # AM_arm_input3= D.add_ref(Path().append([
                # left_turn
                # ]).extrude(cross_section_multi)).connect('2', AM_arm_input2.ports['1'])
                # AM_arm_input4= D.add_ref(Path().append([
                # TaperpathDC
                # ]).extrude(PositiveTaper1)).connect('2', AM_arm_input3.ports['1'])

                AM_arm2_input2= D.add_ref(Path().append([
                TaperpathDC, pp.straight(length = step)
                ]).extrude(NegativeTaper1)).connect('2', DC_left.ports['in2'])
                # AM_arm2_input3= D.add_ref(Path().append([
                # left_turn
                # ]).extrude(cross_section_multi)).connect('2', AM_arm2_input2.ports['1'])
                # AM_arm2_input4= D.add_ref(Path().append([
                # TaperpathDC
                # ]).extrude(PositiveTaper1)).connect('2', AM_arm2_input3.ports['1'])

                AM_arm_output2= D.add_ref(Path().append([
                TaperpathDC, pp.straight(length = step)
                ]).extrude(PositiveTaper1)).connect('1', DC_left.ports['out1'])
                # AM_arm_output3= D.add_ref(Path().append([
                # right_turn
                # ]).extrude(cross_section_multi)).connect('1', AM_arm_output2.ports['2'])

                AM_arm2_output2= D.add_ref(Path().append([
                TaperpathDC
                ]).extrude(PositiveTaper1)).connect('1', DC_left.ports['out2'])
                # AM_arm2_output3= D.add_ref(Path().append([
                # right_turn
                # ]).extrude(cross_section_multi)).connect('1', AM_arm2_output2.ports['2'])
            
                temp1=200
                text0 = 'SymDCMZI-Dev ' + str(round(ii+1, 4)) + ', ' + str(round(jj+1, 4))
                text1 = ' gap' + str(round(DC_cp_len1, 4))+'Clength' + str(round(DC_cp_len1, 4))
                text2 = '& WGwidth ' + str(round(wg_single, 4))

                label0 = D.add_ref(pg.text(text0, size = 10, justify = 'center', layer = layer_label))
                label0.center = [DC_left.xmin, DC_left.ymax +60]
                label1 = D.add_ref(pg.text(text1, size = 10, justify = 'center', layer = layer_label))
                label1.center = [label0.center[0], label0.center[1] -20]
                label2 = D.add_ref(pg.text(text2, size = 10, justify = 'center', layer = layer_label))
                label2.center = [label0.center[0], label1.center[1] -20]
               

                D.add_port(name='in1', port =  AM_arm_input2.ports['1'])
                D.add_port(name='out1', port = AM_arm_output2.ports['2'])
                D.add_port(name='in2', port =  AM_arm2_input2.ports['1'])
                D.add_port(name='out2', port = AM_arm2_output2.ports['2'])
                return D
      

        Mod1= D1.add_ref(HybridAMPMPM_Bragg_long_v1_250415())
        # main1=D.add_ref(D1)
        
        # # AM facets
        wg_couple_in_end1 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_in_end1.rotate(-90)
        wg_couple_in_end1.center = [ Mod1.ports['in1'].x, chip_sizey/2-facet_length1/2]
        D2.add_ref(pr.route_smooth(wg_couple_in_end1.ports['2'], Mod1.ports['in1'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer_wg))
            
            
           
        wg_couple_out_end1 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end1.rotate(-90)
        wg_couple_out_end1.center = [ Mod1.ports['out1'].x, -chip_sizey/2+facet_length1/2]
        D2.add_ref(pr.route_smooth(wg_couple_out_end1.ports['1'], Mod1.ports['out1'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer_wg))
                
        wg_couple_out_end2 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end2.rotate(-90)
        wg_couple_out_end2.center = [Mod1.ports['out2'].x, -chip_sizey/2+facet_length1/2]
        D2.add_ref(pr.route_smooth(wg_couple_out_end2.ports['1'], Mod1.ports['out2'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer_wg))
        
        wg_couple_out_end3 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end3.rotate(-90)
        wg_couple_out_end3.center = [Mod1.ports['out3'].x, -chip_sizey/2+facet_length1/2]
        D2.add_ref(pr.route_smooth(wg_couple_out_end3.ports['1'], Mod1.ports['out3'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer_wg))

        wg_couple_in_end2 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_in_end2.rotate(-90)
        wg_couple_in_end2.center = [ wg_couple_in_end1.x-700, chip_sizey/2-facet_length1/2]

        wg_couple_in_end3 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_in_end3.rotate(-90)
        wg_couple_in_end3.center = [ wg_couple_in_end2.x-50, chip_sizey/2-facet_length1/2]

        wg_couple_in_end4 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_in_end4.rotate(-90)
        wg_couple_in_end4.center = [ wg_couple_in_end3.x-50, chip_sizey/2-facet_length1/2]

        wg_couple_in_end5 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_in_end5.rotate(-90)
        wg_couple_in_end5.center = [ wg_couple_in_end4.x-50, chip_sizey/2-facet_length1/2]
        
        wg_couple_in_end6 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_in_end6.rotate(-90)
        wg_couple_in_end6.center = [ wg_couple_in_end5.x-50, chip_sizey/2-facet_length1/2]

        wg_couple_in_end7 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_in_end7.rotate(-90)
        wg_couple_in_end7.center = [ wg_couple_in_end6.x-50, chip_sizey/2-facet_length1/2]

        wg_couple_out_end4 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end4.rotate(-90)
        wg_couple_out_end4.center = [wg_couple_out_end1.x-700, -chip_sizey/2+facet_length1/2]

        wg_couple_out_end5 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end5.rotate(-90)
        wg_couple_out_end5.center = [wg_couple_out_end4.x-50, -chip_sizey/2+facet_length1/2]

        wg_couple_out_end6 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end6.rotate(-90)
        wg_couple_out_end6.center = [wg_couple_out_end5.x-50, -chip_sizey/2+facet_length1/2]

        wg_couple_out_end7 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end7.rotate(-90)
        wg_couple_out_end7.center = [wg_couple_out_end6.x-50, -chip_sizey/2+facet_length1/2]

        wg_couple_out_end8 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end8.rotate(-90)
        wg_couple_out_end8.center = [wg_couple_out_end7.x-50, -chip_sizey/2+facet_length1/2]

        wg_couple_out_end9 = D2.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
        wg_couple_out_end9.rotate(-90)
        wg_couple_out_end9.center = [wg_couple_out_end8.x-50, -chip_sizey/2+facet_length1/2]

        # output1= D1.add_ref(Path().append([
        # pp.straight(length =  abs(Mod2.ports['out1'].x-wg_couple_out_end1.ports['1'].x)-radius_wg),
        # right_turn1,
        # ]).extrude(cross_section_multi)).connect('1', Mod2.ports['out1'])

        # output2= D1.add_ref(Path().append([
        # Taperpath1,
        # ]).extrude(NegativeTaper1)).connect('1', output1.ports['2'])

        #Connect to the facet
        # D2.add_ref(pr.route_smooth(wg_couple_in_end1.ports['2'], Mod1.ports['in1'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer_wg))
        # D2.add_ref(pr.route_smooth(wg_couple_out_end1.ports['1'], Mod2.ports['out1'], path_type = 'straight', width_type = 'straight', num_path_pts = 99, layer = layer_wg))
        
        # D2.add_ref(pr.route_smooth(wg_couple_out_end2.ports['1'], wg_couple_in_end2.ports['2'], radius=radius_wg+50, layer = layer_wg, num_path_pts = 5000))
        # D2.add_ref(pr.route_smooth(wg_couple_out_end3.ports['1'], wg_couple_in_end3.ports['2'], radius=radius_wg, layer = layer_wg, num_path_pts = 5000))
    
        #labels

        # text00 = 'Ter_v2'
        # text11 = 'bar_w' + str(round(bar_w1, 4))+' bar_l' + str(round(bar_l1, 4))
        
        # label00 = D1.add_ref(pg.text(text00, size = 20, justify = 'center', layer = layer_metal))
        # # label00.rotate(90)
        # label00.center = [Term1.x+310,  Term1.y+200]
        # label11 = D1.add_ref(pg.text(text11, size = 20, justify = 'center', layer = layer_metal))
        # # label11.rotate(90)
        # label11.center = [label00.center[0]-30, label00.center[1]-40]

        # label22 = D1.add_ref(pg.text(text00, size = 20, justify = 'center', layer = layer_metal))
        # # label00.rotate(90)
        # label22.center = [Term2.x-310, Term2.y+310]
        # label33 = D1.add_ref(pg.text(text11, size = 20, justify = 'center', layer = layer_metal))
        # # label11.rotate(90)
        # label33.center = [label22.center[0]-30, label22.center[1]-40]

        # text_wg_1 = str(round(ii+1, 4)) + ',' + str(round(jj+1, 4))
        # text_wg_2 = '<'   # label for center of the feed waveguide
        # text_wg_3 = '<<<'  # end of feed waveguide on the edge
        # text_wg_4 = str(round(ii+2, 4)) + ',' + str(round(jj+1, 4)) 
        
        # label_wg_in = D1.add_ref(pg.text(text_wg_1, size = 7, justify = 'center', layer = layer_label))
        # label_wg_in.center = [wg_couple_in_end1.center[0] + step/2 ,wg_couple_in_end1.ymax - facet_length1]
        # label_wg_in_2 = D1.add_ref(pg.text(text_wg_2, size = 7, justify = 'center', layer = layer_label))
        # label_wg_in_2.center = [wg_couple_in_end1.center[0] + step/2 ,wg_couple_in_end1.ymax - facet_length1-20]
    
        # label_wg_out = D1.add_ref(pg.text(text_wg_1, size = 7, justify = 'center', layer = layer_label))
        # label_wg_out.center = [wg_couple_out_end1.center[0] + step/2 ,wg_couple_out_end1.ymin +facet_length1]
        # label_wg_out_2 = D1.add_ref(pg.text(text_wg_2, size = 7, justify = 'center', layer = layer_label))
        # label_wg_out_2.center = [wg_couple_out_end1.center[0] + step/2 ,wg_couple_out_end1.ymin + facet_length1-20]

D1.flatten()
D2.flatten()
main=D.add_ref(D1)
facets=D.add_ref(D2)
# D.add_ref(D16)


num_l=3
ll=0

#Test rings
#Basic Crosssections and paths
cross_section_single = CrossSection().add(width = wg_pulley_bus, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])
cross_section_facet = CrossSection().add(width = facet_width1, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])

cross_section_multi= CrossSection().add(width = wg_taper, offset = 0, name = 'wg', layer = layer_wg, ports = ['1','2'])

PositiveTaper1 = pp.transition(cross_section1 = cross_section_single, cross_section2 = cross_section_multi, width_type = 'linear')
NegativeTaper1 = pp.transition(cross_section1 = cross_section_multi, cross_section2 = cross_section_single, width_type = 'linear')
Taperpath1= pp.straight(length = (taperlength1))

PositiveTaper_facet = Cross_ArbTaper(wg_input=wg_pulley_bus,wg_output=facet_width1,offset=0,layer=layer_wg)
NegativeTaper_facet = Cross_ArbTaper(wg_input=facet_width1,wg_output=wg_pulley_bus,offset=0,layer=layer_wg)

Taperpath1= pp.straight(length = (taperlength1))
left_turn1 = pp.euler(radius = radius_wg, angle = 90, p = 0.5, use_eff = True)
right_turn1 = pp.euler(radius = radius_wg, angle = -90, p = 0.5, use_eff = True)

#Eulercurve Racetrack Resonator
step=50

def TestRT(RT_wgcp=1):
            D = Device()
            D1 = Device()
            D12 = Device()
            #AsymAM
            coupler_angle=RT_clength2/RT_radius/pi*180 #Coupling angle is defined by half
            ring_y_len1=0
            init_ring_x_len1=(NL_Matchpath-ring_y_len1*2-RT_radius*2*pi)/2
            wgcp=RT_wgcp

            init_ring1= D20.add_ref(nonuniform_ring_racetrack_v4(width1 = RT_wg_ring3,width2=RT_wg_ring4, ring_x_len = init_ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[0])
            init_ring_path= nonuniform_ring_racetrack_v4(width1 = RT_wg_ring3,width2=RT_wg_ring4, ring_x_len = init_ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[1]
            path_diff= NL_Matchpath-init_ring_path

            ring_x_len1=init_ring_x_len1+path_diff/2

            ring1= D1.add_ref(nonuniform_ring_racetrack_v4(width1 = RT_wg_ring3,width2=RT_wg_ring4, ring_x_len = ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[0])
            ring1.move([Tring_step2*(ll)+Tring_xoffset1, (-(num_l - 1)/2+ll+3.5)*Tring_dev_pitch_j2])
            ring_path2= nonuniform_ring_racetrack_v4(width1 = RT_wg_ring3,width2=RT_wg_ring4, ring_x_len = ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[1]


            coupler_wg1=D1.add_ref(coupler_pulley(width = wg_pulley_bus, radius = RT_radius,angle =coupler_angle, gap=0, layer = layer_wg, use_eff = True, p = 0)).connect('gap_center', ring1.ports['l'])
            coupler_wg1.movex(-wgcp)
            # #Termination
            # Term1= D1.add_ref(GSGTermination_v2(taper_l=taper_l1,pad_w=pad_w, signal_end_w=signal_end_w1, signal_body_w=signal_body_w,gap_end=bar_l1,gap_body=gap_body2, bar_w=bar_w1, layer =layer_metal, layer2=layer_heater))
            # Term1.connect('lm', Mod1.ports['rm'])

            # Term2= D1.add_ref(GSGTermination_v2(taper_l=taper_l1,pad_w=pad_w, signal_end_w=signal_end_w1, signal_body_w=signal_body_w,gap_end=bar_l1,gap_body=gap_body2, bar_w=bar_w1, layer =layer_metal, layer2=layer_heater))
            # Term2.connect('lm', Mod2.ports['lm'])

            # electrode
            testelect1 = D1.add_ref(path(path_w = 5, path_len = ring_x_len1, layer= layer_metal, orientation = 0))
            testelect1.connect('d', ring1.ports['u']).move([0,gap_body1/2- Tring_wg_ring2/2])
            testelect2 = D1.add_ref(path(path_w = 5, path_len = ring_x_len1, layer= layer_metal, orientation = 0))
            testelect2.connect('u', ring1.ports['u']).move([0,-gap_body1/2- Tring_wg_ring2/2-5])

            #Text
            text0 = 'gap ' + str(round(wgcp, 4)) + ' Elecgap ' + str(round(gap_body1, 4))
            text1 = 'WGW ' + str(round(RT_wg_ring3, 4)) +'& TaperRingW' + str(round(RT_wg_ring4, 4))

            text2 = 'Tlength ' + str(round(ring_path2, 1))

            label_ring0 = D1.add_ref(pg.text(text0, size = 7, justify = 'center', layer = layer_label))
            label_ring0.center = [ring1.center[0], ring1.center[1] + 30]
            label_ring1 = D1.add_ref(pg.text(text1, size = 7, justify = 'center', layer = layer_label))
            label_ring1.center = [label_ring0.center[0], label_ring0.center[1] -20]
            label_ring2 = D1.add_ref(pg.text(text2, size = 7, justify = 'center', layer = layer_label))
            label_ring2.center = [label_ring0.center[0], label_ring0.center[1] -40]


            D1.center=[0,0]
            D1.add_port(name='in1', port =  coupler_wg1.ports['u'])
            D1.add_port(name='out1', port = coupler_wg1.ports['d'])

            D1.flatten()

            
            return D1


def TestDeepRT():
            D = Device()
            D1 = Device()
            D12 = Device()
            #AsymAM
            coupler_angle=NLRT_clength2/RT_radius/pi*180 #Coupling angle is defined by half
            ring_y_len1=0
            init_ring_x_len1=(NL_Matchpath-ring_y_len1*2-RT_radius*2*pi)/2
            wgcp=NLRT_gap

            init_ring1= D10.add_ref(nonuniform_ring_racetrack_v5(width1 = NLRT_wg_ring3,width2=NLRT_wg_ring4, ring_x_len = init_ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[0])
            init_ring_path= nonuniform_ring_racetrack_v5(width1 = NLRT_wg_ring3,width2=NLRT_wg_ring4, ring_x_len = init_ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[1]
            path_diff= NL_Matchpath-init_ring_path

            ring_x_len1=init_ring_x_len1+path_diff/2
            
            ring2= D1.add_ref(nonuniform_ring_racetrack_v5(width1 = NLRT_wg_ring3,width2=NLRT_wg_ring4, ring_x_len = ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[0])
            ring_path1= nonuniform_ring_racetrack_v5(width1 = NLRT_wg_ring3,width2=NLRT_wg_ring4, ring_x_len = ring_x_len1,taperlength=taperlength1, radius = RT_radius, layer = layer_ring, use_eff = True, p = Euler_ratio)[1]
            
            coupler_wg2=D1.add_ref(coupler_pulley(width = wg_pulley_bus, radius = RT_radius,angle =coupler_angle, gap=0, layer = layer_wg, use_eff = True, p = 0))
            coupler_wg2.connect('gap_center', ring2.ports['l'])
            coupler_wg2.movex(-wgcp)

            coupler_input= D1.add_ref(Taperpath1.extrude(NegativeTaper1)).connect('2', coupler_wg2.ports['u'])    
            coupler_output= D1.add_ref(Taperpath1.extrude(PositiveTaper1)).connect('1', coupler_wg2.ports['d'])    
            #PR mask

            PRmask2= D1.add_ref(pg.rectangle(size = (ring2.xsize+50, ring2.ysize+50), layer = layer_wg_deep))
            PRmask2.center =ring2.center

            #Text
            text0 = 'gap ' + str(round(wgcp, 4)) + ' Elecgap ' + str(round(gap_body1, 4))
            text1 = 'WGW ' + str(round(RT_wg_ring3, 4)) +'& TaperRingW' + str(round(RT_wg_ring4, 4))

            text2 = 'Tlength ' + str(round(ring_path1, 1))

            label_ring0 = D1.add_ref(pg.text(text0, size = 7, justify = 'center', layer = layer_label))
            label_ring0.center = [ring2.center[0], ring2.center[1] + 30]
            label_ring1 = D1.add_ref(pg.text(text1, size = 7, justify = 'center', layer = layer_label))
            label_ring1.center = [label_ring0.center[0], label_ring0.center[1] -20]
            label_ring2 = D1.add_ref(pg.text(text2, size = 7, justify = 'center', layer = layer_label))
            label_ring2.center = [label_ring0.center[0], label_ring0.center[1] -40]


            D1.center=[0,0]
            D1.add_port(name='in1', port =  coupler_input.ports['1'])
            D1.add_port(name='out1', port = coupler_output.ports['2'])

            D1.flatten()

            
            return D1


RT= D6.add_ref(TestRT(RT_wgcp=RT_wgcp1[0,0]))
RT.connect('in1', wg_couple_in_end2.ports['2'])
RT.movey(-1250)
D6.add_ref(pr.route_smooth(RT.ports['in1'], wg_couple_in_end2.ports['2'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
D6.add_ref(pr.route_smooth(RT.ports['out1'], wg_couple_out_end4.ports['1'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))

RT2= D6.add_ref(TestRT(RT_wgcp=RT_wgcp1[1,0]))
RT2.connect('in1', wg_couple_in_end3.ports['2'])
RT2.movey(-1750)
D6.add_ref(pr.route_smooth(RT2.ports['in1'], wg_couple_in_end3.ports['2'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
D6.add_ref(pr.route_smooth(RT2.ports['out1'], wg_couple_out_end5.ports['1'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))

RT3= D6.add_ref(TestDeepRT())
RT3.connect('in1', wg_couple_out_end9.ports['1'])
RT3.movey(150)
D6.add_ref(pr.route_smooth(RT3.ports['out1'], wg_couple_in_end7.ports['2'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
D6.add_ref(pr.route_smooth(RT3.ports['in1'], wg_couple_out_end9.ports['1'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))



Braggy2= D6.add_ref(ramped_chirped_Bragg(chirped_Bragg_ramp_length=Bragg_fin_tlength1,Bragg_tlength=Bragg_tlength1,
                                    chirped_Bragg_length_guess=Bragg_grating_length1,single_width=wg_single,
                                    chirped_Bragg_width=Bragg_width1,chirped_Bragg_perturb=Bragg_perturb1,
                                    chirped_Bragg_wl_start_nm=Bragg_wl_start1,chirped_Bragg_wl_end_nm=Bragg_wl_end1,
                                    chirped_Bragg_fin_gap_ratio=Bragg_fin_gap_ratio1,layer=layer_wg,symmetry=1))

Braggy2.center=RT2.center
Braggy2.movey(-500)

D6.add_ref(pr.route_smooth(Braggy2.ports['lt'], wg_couple_in_end4.ports['2'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
D6.add_ref(pr.route_smooth(Braggy2.ports['rt'], wg_couple_out_end6.ports['1'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))


DCtest= D6.add_ref(Bare_DC())
DCtest.center=Braggy2.center
DCtest.movey(-250)

D6.add_ref(pr.route_smooth(DCtest.ports['in1'], wg_couple_in_end5.ports['2'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
D6.add_ref(pr.route_smooth(DCtest.ports['out1'], wg_couple_out_end7.ports['1'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
D6.add_ref(pr.route_smooth(DCtest.ports['in2'], wg_couple_in_end6.ports['2'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
D6.add_ref(pr.route_smooth(DCtest.ports['out2'], wg_couple_out_end8.ports['1'], radius=radius_wg, layer = layer_wg, num_path_pts = 2000))
         
D.add_ref(D6)
D.center=(0,0)
#%%
dev_name = 'YFAv7_250413_AsymAMPMPMDC_WG30cm_v2'

#EBL markers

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

D13.add_ref(marker_dice_array(marker_x = chip_sizex/2, marker_y = chip_sizey/2, layer = layer_wg))
D13.add_ref(marker_dice_array(marker_x = marker_dice_x, marker_y = marker_dice_y, layer = layer_wg))
D.add_ref(D13)

D12.add_ref(marker1_array(marker_x = marker1_x, marker_y = marker1_y,arm_length = 10, arm_width = 20, layer = layer_PM))
D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker1_y,arm_length = 5, arm_width = 10, layer = layer_PM))
D12.add_ref(marker1_array(marker_x = marker1_x, marker_y = marker3_y,arm_length = 50, arm_width = 5, layer = layer_PM))
D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker3_y,arm_length = 50, arm_width = 2, layer = layer_PM))

D12.add_ref(marker1_array(marker_x = marker3_x, marker_y = marker1_y,arm_length = 10, arm_width = 20, layer = layer_wg))
D12.add_ref(marker1_array(marker_x = marker4_x, marker_y = marker1_y,arm_length = 5, arm_width = 10, layer = layer_wg))
D12.add_ref(marker1_array(marker_x = marker3_x, marker_y = marker2_y,arm_length = 50, arm_width = 5, layer = layer_wg))
D12.add_ref(marker1_array(marker_x = marker4_x, marker_y = marker2_y,arm_length = 50, arm_width = 2, layer = layer_wg))
D12.add_ref(marker1_array(marker_x = (marker1_x+marker2_x)/2, marker_y = (marker1_y+marker3_y)/2,arm_length = 225, arm_width = 450, layer = layer_shield))
# D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker4_y,arm_length = 20, arm_width = 3, layer = layer_PM))

D12.add_ref(calipermarker_array(marker_x = marker1_x, marker_y = marker2_y, arm_length = 50, arm_width=2, num_notches=7, layer1= layer_PM, layer2=layer_Aligncheck))
D12.add_ref(DLalignmarker_array(marker_x = marker2_x, marker_y = marker2_y, arm_length = 40, layer1= layer_PM, layer2=layer_Aligncheck))
D12.move([0,800])
D12.flatten()
D.add_ref(D12)

# device name
file_name = dev_name +'.gds'
label_dev = D.add_ref(pg.text(file_name, size = 200, justify = 'center', layer = layer_label))
label_dev.center = [0,chip_sizey*-0.15]

# D.flatten()
pattern_area = D.area()*10**-6 # unit mm^2
#%%
D.write_gds(file_name,
             unit = 1e-6, precision = 1e-10)
print('GDS saved')
print('pattern area = %.3f mm^2' % pattern_area)
# print('PM1 rounding path = %.3f um' % (HybridAMPMPM_v1_250415()[1]))
# print('onearmrounding path = %.3f um' % (HybridAMPMPM_v1_250415()[2]))
# print('Total rounding path for PM1 = %.3f um' % (HybridAMPMPM_v1_250415()[1]+HybridAMPMPM_v1_250415()[2]))
# print('PM2 rounding path = %.3f um' % (HybridAMPMPM_v1_250415()[3]))
# print('onearmrounding path = %.3f um' % (HybridAMPMPM_v1_250415()[4]))
# print('Total rounding path for PM2 = %.3f um' % (HybridAMPMPM_v1_250415()[3]+HybridAMPMPM_v1_250415()[4]))


print('RF FSR = %.3f GHz' % RFFSR1)
print('GDS saved')


# %%