from pathlib import Path
import gdsfactory as gf
from layout.core.layers import Layers

# ==========================================================================================================================
# Setup
# ==========================================================================================================================
FNAME = "v9_recreation"
PRECISION = 1e-10

export = gf.Component(FNAME)
gf.kcl.dbu = PRECISION * 1e6  # Precision in um

# ==========================================================================================================================
# Current workspace
# ==========================================================================================================================
facet_in = gf.Component('input_facet')
wg_couple_end1 = gf.Component()

facet_length1 = 10
facet_width1 = 3
taperlength1 = 100
wg_single = 0.8

# cross_section_facet = CrossSection().add(width = facet_width1, offset = 0,  name = 'wg', layer = layer_wg, ports = ['1','2'])

cross_section_facet = gf.CrossSection(
    sections=[
        gf.Section(
            width=facet_width1,
            offset=0,
            layer=Layers.wg,
            name="wg",
        )
    ]
)

#Taperpath1= pp.straight(length = (taperlength1), num_pts = 10000)

Taperpath1 = gf.path.straight(
    length=taperlength1,
    npoints=10000,
)

# def Cross_ArbTaper(wg_input=0.8,wg_output=1.5,offset=0,layer=2):
        
#         #Crosssection for Arbitrary tapering
#         cross_section_input = CrossSection().add(width = wg_input, offset = 0,  name = 'wg', layer = layer, ports = ['1','2'])
#         cross_section_output= CrossSection().add(width = wg_output, offset = offset, name = 'wg', layer = layer, ports = ['1','2'])
        
#         PositiveTaper1 = pp.transition(cross_section1 = cross_section_input, cross_section2 = cross_section_output, width_type = 'linear')
#         return PositiveTaper1

import gdsfactory as gf

def Cross_ArbTaper(
    wg_input=0.8,
    wg_output=1.5,
    offset=0,
    layer=(1, 0),
):

    xs1 = gf.CrossSection(
        sections=[
            gf.Section(
                width=wg_input,
                offset=0,
                layer=layer,
                name="wg",
            )
        ]
    )

    xs2 = gf.CrossSection(
        sections=[
            gf.Section(
                width=wg_output,
                offset=offset,
                layer=layer,
                name="wg",
            )
        ]
    )

    return gf.path.transition(
        cross_section1=xs1,
        cross_section2=xs2,
        width_type="linear",
    )

NegativeTaper_facet = Cross_ArbTaper(wg_input=facet_width1,wg_output=wg_single,offset=0,layer=Layers.wg)

def input_facet():
    c = gf.Component()

    wg_ref = c << gf.Path(
        gf.path.straight(length=facet_length1)
    ).extrude(cross_section_facet)

    taper_ref = c << gf.Path(Taperpath1).extrude(NegativeTaper_facet)
    taper_ref.connect("o1", wg_ref.ports["o2"])

    c.add_port("in1", port=wg_ref.ports["o1"])
    c.add_port("out1", port=taper_ref.ports["o2"])

    return c

# def input_facet():
#         D=Device()
#         wg_couple_end1 = D.add_ref(Path().append([pp.straight(length = facet_length1)]).extrude(cross_section_facet))
#         # wg_couple_end1.rotate(180) # changed this to make the facet face the other way

#         Taper_out= D.add_ref(Path().append([
#         Taperpath1
#         ]).extrude(NegativeTaper_facet)).connect('1', wg_couple_end1.ports['2'])
        
#         D.add_port(name='in1', port =  wg_couple_end1.ports['1'])#to DC2
#         D.add_port(name='out1', port = Taper_out.ports['2'])#from OPA
        

#         return D

export.add_ref(input_facet())

# ==========================================================================================================================
# Components
# ==========================================================================================================================

# ==========================================================================================================================
# Export gds
# ==========================================================================================================================
out_dir = Path("out")
out_dir.mkdir(exist_ok=True)  # Create directory if it doesn't exist

out_path = out_dir / f"{FNAME}.gds"

export.write_gds(out_path)

print(f"Created GDS at {out_path.resolve()}")