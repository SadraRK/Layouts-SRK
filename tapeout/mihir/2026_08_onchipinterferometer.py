from pathlib import Path
import gdsfactory as gf
from layout.core.layers import Layers
from layout.components.couplers import directional_coupler, crossing
from layout.components.ppln import ppln_electrode
from layout.core.routing import connect
from layout.core.markers import marker_cross
from layout.core.text import text
from layout.components.interferometers import mzi

# ==========================================================================================================================
# Setup
# ==========================================================================================================================
FNAME = "2026_08_onchipinterferometer"
PRECISION = 1e-10

export = gf.Component(FNAME)
# gf.kcl.dbu = PRECISION * 1e6  # Precision in um

# ==========================================================================================================================
# Parameters
# ==========================================================================================================================
CHIP_SIZE = (20e3, 10e3) # Chip dimensions
EC_SEP = 127 # Vertical edge coupler separation
DC_SEP = 500 # Horizontal directional coupler separation
DC_EC_SEP = 1000 # Horizontal directional coupler separation from the edge coupler
DC_NUDGE = EC_SEP/2 # Vertical directional coupler nudge
LO_FIRST_SEP = 300 # Horizontal LO input separation from the chip edge
TOP_SEP = 300 # Vertical separation between top waveguide and top of the chip
WG_WIDTH = 0.8
DEV_SEP = EC_SEP*3+100 # Vertical separation of devications
LO_SEP = 100
PPLN_LEN = 16e3
MARKER_OFFSET = 150
PPLN_SEP = 500 # Horizontal separation between PPLN waveguide and WDM
CONNECT = True # Turn off for debugging
TEXT_OFFSET = 10
EXTRA_TESTS = 2 # Need crosses for WDM test and BS test
OUTPUT_OFFSET = 50 # Shift output down so it doesn't make a straight line with the input
EC_BUFFER = 50 # Keep the initial/final width for some bit
MODE_FILTER_LEN = 10
MODE_FILTER_TAPER_LENGTH = 5
DEFAULT_BEND = None

# ==========================================================================================================================
# Misc setup
# ==========================================================================================================================
chip = export.add_ref(gf.c.rectangle(size=(CHIP_SIZE[0], CHIP_SIZE[1]), centered=True, layer=(0,0)))
marker1 = export.add_ref(marker_cross(center=(-CHIP_SIZE[0]/2+MARKER_OFFSET, CHIP_SIZE[1]/2-MARKER_OFFSET)))
marker2 = export.add_ref(marker_cross(center=(CHIP_SIZE[0]/2-MARKER_OFFSET, CHIP_SIZE[1]/2-MARKER_OFFSET)))
marker3 = export.add_ref(marker_cross(center=(-CHIP_SIZE[0]/2+MARKER_OFFSET, -CHIP_SIZE[1]/2+MARKER_OFFSET)))
marker4 = export.add_ref(marker_cross(center=(CHIP_SIZE[0]/2-MARKER_OFFSET, -CHIP_SIZE[1]/2+MARKER_OFFSET)))

# ==========================================================================================================================
# Device definition
# ==========================================================================================================================
def ppln_wg(length):
    dev = gf.Component()

    ppln_width = 2

    ppln_cs = gf.CrossSection(
        sections=[
            gf.Section(
                width=ppln_width,
                offset=0,
                layer=Layers.wg,
                port_names=('o1', 'o2')
            )
        ]
    )

    wg = dev.add_ref(gf.components.straight(length=length, cross_section=ppln_cs))

    dev.add_port('o1', port=wg.ports['o1'])
    dev.add_port('o2', port=wg.ports['o2'])

    return dev

ec_width = 3
ec_length = 1e3
ec_spacing = 50

ec_cs = gf.CrossSection(
    sections=[
        gf.Section(
            width=ec_width,
            offset=0,
            layer=Layers.wg,
            port_names=('o1', 'o2')
        )
    ]
)

def lo_bus():
    dev = gf.Component()
    
    lo_cs = gf.CrossSection(
        sections=[
            gf.Section(
                width=WG_WIDTH,
                offset=0,
                layer=Layers.wg,
                port_names=('o1', 'o2')
            )
        ]
    )

    lo_len = 10
    wg = dev.add_ref(gf.components.straight(length=lo_len, cross_section=lo_cs))

    dev.add_port('o1', port=wg.ports['o1'])
    dev.add_port('o2', port=wg.ports['o2'])

    return dev

def mode_filter(filter_len, taper_len):
    dev = gf.Component()
        
    mf_cs = gf.CrossSection(
        sections=[
            gf.Section(
                width=0.25,
                offset=0,
                layer=Layers.wg,
                port_names=('o1', 'o2')
            )
        ]
    )

    mf_len = filter_len
    wg = dev.add_ref(gf.components.straight(length=mf_len, cross_section=mf_cs))
    taper_left = dev.add_ref(gf.components.taper(length=taper_len, width1=0.8, width2=0.25, layer=Layers.wg)).move((-taper_len, 0))
    taper_right = dev.add_ref(gf.components.taper(length=taper_len, width1=0.25, width2=0.8, layer=Layers.wg)).move((filter_len, 0))

    dev.add_port('o1', port=taper_left.ports['o1'])
    dev.add_port('o2', port=taper_right.ports['o2'])

    return dev
    

"""
make_device

This is a bit complicated because there are so many crossings, but it shouldn't be too bad

y0: Top waveguide y
x0: Left LO input x
N: Nth device from the bottom
dev_array: List of devices (should be ordered from top to bottom)
"""
def make_device(name="Give me a name", top=False, bottom=False, y0=CHIP_SIZE[1]/2-TOP_SEP, x0=-CHIP_SIZE[0]/2+LO_FIRST_SEP, N=0, dev_array=[None], wdm_type="dc", bs_type="dc"):
    dev = gf.Component()

    # Edge couplers
    ec_width = 3
    ec_length = 1e3
    ec_cs = gf.cross_section.strip(width=ec_width, layer=Layers.wg)

    taper_length=200

    ec_left= gf.Port(name="left", center=(-CHIP_SIZE[0]/2, y0+OUTPUT_OFFSET), orientation=0, width=ec_width, layer=Layers.wg)
    ec_right1 = gf.Port(name="right1", center=(CHIP_SIZE[0]/2, y0-OUTPUT_OFFSET), orientation=180, width=ec_width, layer=Layers.wg)
    ec_right2 = gf.Port(name="right2", center=(CHIP_SIZE[0]/2, y0-OUTPUT_OFFSET-EC_SEP), orientation=180, width=ec_width, layer=Layers.wg)
    ec_right3 = gf.Port(name="right3", center=(CHIP_SIZE[0]/2, y0-OUTPUT_OFFSET-2*EC_SEP), orientation=180, width=ec_width, layer=Layers.wg)
    ec_bottom = gf.Port(name="bottom", center=(x0, -CHIP_SIZE[1]/2), orientation=90, width=ec_width, layer=Layers.wg)

    ppln_wg_dev = dev.add_ref(ppln_wg(PPLN_LEN)).move((CHIP_SIZE[0]/2-DC_EC_SEP-DC_SEP-PPLN_SEP-PPLN_LEN, y0))
    ppln_elec = dev.add_ref(ppln_electrode(range_x=(0, PPLN_LEN), name=f'ppln_electrode_{N}')).move((CHIP_SIZE[0]/2-DC_EC_SEP-DC_SEP-PPLN_SEP-PPLN_LEN, y0))

    wdm = None
    if wdm_type == 'dc':
        wdm = dev.add_ref(directional_coupler(radius=500)).move((CHIP_SIZE[0]/2-DC_EC_SEP-DC_SEP, y0-OUTPUT_OFFSET-DC_NUDGE))
    if wdm_type == 'adiabatic':
        wdm = dev.add_ref(directional_coupler(radius=500)).move((CHIP_SIZE[0]/2-DC_EC_SEP-DC_SEP, y0-OUTPUT_OFFSET-DC_NUDGE))

    bs = None
    if bs_type == 'dc':
        bs = dev.add_ref(directional_coupler(radius=500)).move((CHIP_SIZE[0]/2-DC_EC_SEP, y0-OUTPUT_OFFSET-EC_SEP-DC_NUDGE))
    if bs_type == 'mzi_dc':
        bs = dev.add_ref(mzi()).move((CHIP_SIZE[0]/2-DC_EC_SEP, y0-OUTPUT_OFFSET-EC_SEP-DC_NUDGE))
    if bs_type == 'mzi_adiabatic':
        bs = dev.add_ref(directional_coupler(radius=500)).move((CHIP_SIZE[0]/2-DC_EC_SEP, y0-OUTPUT_OFFSET-EC_SEP-DC_NUDGE))

    lo1 = dev.add_ref(lo_bus()).move((0, y0-2*EC_SEP))

    filter = None
    if len(dev_array) > 0:
        filter = dev.add_ref(mode_filter(MODE_FILTER_LEN, MODE_FILTER_TAPER_LENGTH)).move((x0+MODE_FILTER_LEN/2+MODE_FILTER_TAPER_LENGTH/2, y0))

    crosses = []
    port_num = 1
    for i in range(N-1+EXTRA_TESTS):
        cross = dev.add_ref(crossing()).move((x0, y0-(i+1)*DEV_SEP))
        crosses.append(cross)
        dev.add_port(f'o{port_num}', port=cross.ports['o3'])
        dev.add_port(f'o{port_num+1}', port=cross.ports['o1'])
        port_num += 2

    dev.add_ref(text(name + ' IN %')).move((-CHIP_SIZE[0]/2+TEXT_OFFSET, y0+OUTPUT_OFFSET+TEXT_OFFSET))
    dev.add_ref(text(name + ' OUT %')).rotate(180).move((CHIP_SIZE[0]/2-TEXT_OFFSET, y0-OUTPUT_OFFSET-2*EC_SEP-TEXT_OFFSET))
    dev.add_ref(text(name + ' LO %')).rotate(90).move((x0-TEXT_OFFSET, -CHIP_SIZE[1]/2+TEXT_OFFSET))

    if CONNECT:
        # Edge coupler buffer connections
        ec_left_buffer = gf.Port(name="left", center=(-CHIP_SIZE[0]/2-EC_BUFFER, y0+OUTPUT_OFFSET), orientation=0, width=ec_width, layer=Layers.wg)
        ec_right1_buffer = gf.Port(name="right1", center=(CHIP_SIZE[0]/2+EC_BUFFER, y0-OUTPUT_OFFSET), orientation=180, width=ec_width, layer=Layers.wg)
        ec_right2_buffer = gf.Port(name="right2", center=(CHIP_SIZE[0]/2+EC_BUFFER, y0-OUTPUT_OFFSET-EC_SEP), orientation=180, width=ec_width, layer=Layers.wg)
        ec_right3_buffer = gf.Port(name="right3", center=(CHIP_SIZE[0]/2+EC_BUFFER, y0-OUTPUT_OFFSET-2*EC_SEP), orientation=180, width=ec_width, layer=Layers.wg)
        ec_bottom_buffer = gf.Port(name="bottom", center=(x0, -CHIP_SIZE[1]/2-EC_BUFFER), orientation=90, width=ec_width, layer=Layers.wg)

        # Copy the port with the reverse orientation
        def _copy_port(p):
            copy = p.copy()
            copy.orientation = (p.orientation + 180) % 360
            return copy

        connect(ec_left_buffer, _copy_port(ec_left), add_to_component=dev, radius=DEFAULT_BEND)
        if wdm:
            connect(ec_right1_buffer, _copy_port(ec_right1), add_to_component=dev, radius=DEFAULT_BEND)
        connect(ec_right2_buffer, _copy_port(ec_right2), add_to_component=dev, radius=DEFAULT_BEND)
        connect(ec_right3_buffer, _copy_port(ec_right3), add_to_component=dev, radius=DEFAULT_BEND)
        connect(ec_bottom_buffer, _copy_port(ec_bottom), add_to_component=dev, radius=DEFAULT_BEND)

        # Output connections
        if wdm:
            connect(ppln_wg_dev.ports['o2'], wdm.ports['o2'], add_to_component=dev, radius=DEFAULT_BEND)
            connect(wdm.ports['o3'], ec_right1, add_to_component=dev, radius=DEFAULT_BEND)
            connect(wdm.ports['o4'], bs.ports['o2'], add_to_component=dev, radius=DEFAULT_BEND)
        else:
            connect(ppln_wg_dev.ports['o2'], bs.ports['o2'], add_to_component=dev, radius=DEFAULT_BEND)
        connect(bs.ports['o3'], ec_right2, add_to_component=dev, radius=DEFAULT_BEND)
        connect(bs.ports['o4'], ec_right3, add_to_component=dev, radius=DEFAULT_BEND)

        connect(lo1.ports['o2'], bs.ports['o1'], add_to_component=dev, radius=DEFAULT_BEND)

        # LO connections
        start = ec_bottom
        end = lo1.ports['o1']

        for i in range(len(crosses)):
            end = crosses[-(i+1)].ports['o4']
            connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)
            start = crosses[-(i+1)].ports['o2']
        end = lo1.ports['o1']

        connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)

        # Visible pump
        start = ec_left
        end = ppln_wg_dev.ports['o1']
        if filter:
            connect(filter.ports['o2'], ppln_wg_dev.ports['o1'], add_to_component=dev, radius=DEFAULT_BEND)
            end = filter.ports['o1']
        for i in range(len(dev_array)):
            start = dev_array[-(i+1)].ports[f'o{2+i*2}']
            connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)
            end = dev_array[-(i+1)].ports[f'o{1+i*2}']
        start = ec_left

        connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)

    return dev

# Test/calibration devices
def just_ppln(y0):
    dev = gf.Component()

    # Edge couplers
    ec_width = 3
    ec_length = 1e3
    ec_cs = gf.cross_section.strip(width=ec_width, layer=Layers.wg)

    taper_length=200

    ec_left= gf.Port(
            name="left", center=(-CHIP_SIZE[0]/2, y0+OUTPUT_OFFSET),
            orientation=0, width=ec_width, layer=Layers.wg
        )
    ec_right = gf.Port(
        name="right1", center=(CHIP_SIZE[0]/2, y0-OUTPUT_OFFSET),
        orientation=180, width=ec_width, layer=Layers.wg
    )

    ppln_wg_dev = dev.add_ref(ppln_wg(PPLN_LEN)).move((CHIP_SIZE[0]/2-DC_EC_SEP-DC_SEP-PPLN_SEP-PPLN_LEN, y0))
    ppln_elec = dev.add_ref(ppln_electrode(range_x=(0, PPLN_LEN), name=f'ppln_electrode_{0}')).move((CHIP_SIZE[0]/2-DC_EC_SEP-DC_SEP-PPLN_SEP-PPLN_LEN, y0))

    connect(ec_left, ppln_wg_dev.ports['o1'], add_to_component=dev, radius=DEFAULT_BEND)
    connect(ppln_wg_dev.ports['o2'], ec_right, add_to_component=dev, radius=DEFAULT_BEND)

    dev.add_ref(text('Dev 0' + ' IN %')).move((-CHIP_SIZE[0]/2+TEXT_OFFSET, y0+OUTPUT_OFFSET+TEXT_OFFSET))
    dev.add_ref(text('Dev 0' + ' OUT %')).rotate(180).move((CHIP_SIZE[0]/2-TEXT_OFFSET, y0-OUTPUT_OFFSET-TEXT_OFFSET))
    
    return dev

def just_wdm(x0, y0, dev_array=[None]):
    dev = gf.Component()

    # Edge couplers
    ec_width = 3
    ec_length = 1e3
    ec_cs = gf.cross_section.strip(width=ec_width, layer=Layers.wg)

    taper_length=200

    ec_left= gf.Port(
                name="left", center=(-CHIP_SIZE[0]/2, y0+OUTPUT_OFFSET),
                orientation=0, width=ec_width, layer=Layers.wg
            )
    ec_right1 = gf.Port(
        name="right1", center=(CHIP_SIZE[0]/2, y0-OUTPUT_OFFSET),
        orientation=180, width=ec_width, layer=Layers.wg
    )
    ec_right2 = gf.Port(
        name="right2", center=(CHIP_SIZE[0]/2, y0-EC_SEP-OUTPUT_OFFSET),
        orientation=180, width=ec_width, layer=Layers.wg
    )

    dc1 = dev.add_ref(directional_coupler()).move((CHIP_SIZE[0]/2-DC_EC_SEP-DC_SEP, y0-DC_NUDGE))

    connect(dc1.ports['o3'], ec_right1, add_to_component=dev, radius=DEFAULT_BEND)
    connect(dc1.ports['o4'], ec_right2, add_to_component=dev, radius=DEFAULT_BEND)

    # Visible pump
    start = ec_left
    end = dc1.ports['o2']
    for i in range(len(dev_array)):
        start = dev_array[-(i+1)].ports[f'o{2+i*2}']
        connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)
        end = dev_array[-(i+1)].ports[f'o{1+i*2}']
    start = ec_left

    connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)

    dev.add_ref(text('Dev X1' + ' IN %')).move((-CHIP_SIZE[0]/2+TEXT_OFFSET, y0+OUTPUT_OFFSET+TEXT_OFFSET))
    dev.add_ref(text('Dev X1' + ' OUT %')).rotate(180).move((CHIP_SIZE[0]/2-TEXT_OFFSET, y0-OUTPUT_OFFSET-EC_SEP-TEXT_OFFSET))
    
    return dev

def just_bs(x0, y0, dev_array=[None]):
    dev = gf.Component()

    # Edge couplers
    ec_width = 3
    ec_length = 1e3
    ec_cs = gf.cross_section.strip(width=ec_width, layer=Layers.wg)

    taper_length=200

    ec_left= gf.Port(
                name="left", center=(-CHIP_SIZE[0]/2, y0+OUTPUT_OFFSET),
                orientation=0, width=ec_width, layer=Layers.wg
            )
    ec_right1 = gf.Port(
        name="right1", center=(CHIP_SIZE[0]/2, y0-OUTPUT_OFFSET),
        orientation=180, width=ec_width, layer=Layers.wg
    )
    ec_right2 = gf.Port(
        name="right2", center=(CHIP_SIZE[0]/2, y0-OUTPUT_OFFSET-EC_SEP),
        orientation=180, width=ec_width, layer=Layers.wg
    )
    ec_bottom= gf.Port(
        name="bottom", center=(x0, -CHIP_SIZE[1]/2),
        orientation=90, width=ec_width, layer=Layers.wg
    )

    dc1 = dev.add_ref(directional_coupler()).move((CHIP_SIZE[0]/2-DC_EC_SEP, y0-OUTPUT_OFFSET-DC_NUDGE))

    connect(dc1.ports['o3'], ec_right1, add_to_component=dev, radius=DEFAULT_BEND)
    connect(dc1.ports['o4'], ec_right2, add_to_component=dev, radius=DEFAULT_BEND)

    # Left side input
    start = ec_left
    end = dc1.ports['o2']
    for i in range(len(dev_array)):
        start = dev_array[-(i+1)].ports[f'o{2+(i+1)*2}']
        connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)
        end = dev_array[-(i+1)].ports[f'o{1+(i+1)*2}']
    start = ec_left

    connect(start, end, add_to_component=dev, radius=DEFAULT_BEND)

    # LO
    lo1 = dev.add_ref(lo_bus()).move((0, y0-EC_SEP))
    connect(lo1.ports['o2'], dc1.ports['o1'], add_to_component=dev, radius=DEFAULT_BEND)
    connect(ec_bottom, lo1.ports['o1'], add_to_component=dev, radius=DEFAULT_BEND)

    dev.add_ref(text('Dev X2' + ' IN %')).move((-CHIP_SIZE[0]/2+TEXT_OFFSET, y0+OUTPUT_OFFSET+TEXT_OFFSET))
    dev.add_ref(text('Dev X2' + ' OUT %')).rotate(180).move((CHIP_SIZE[0]/2-TEXT_OFFSET, y0-OUTPUT_OFFSET-EC_SEP-TEXT_OFFSET))
    dev.add_ref(text('Dev X2' + ' LO %')).rotate(90).move((x0-TEXT_OFFSET, -CHIP_SIZE[1]/2+TEXT_OFFSET))
    
    return dev

# ==========================================================================================================================
# Create devices
# ==========================================================================================================================
dev_params = [
    ['x', 'dc'],
    ['dc', 'dc'],
    ['adiabatic', 'dc'],
    ['x', 'mzi_dc'],
    ['dc', 'mzi_dc'],
    ['adiabatic', 'mzi_dc'],
    ['x', 'mzi_adiabatic'],
    ['dc', 'mzi_adiabatic'],
    ['adiabatic', 'mzi_adiabatic']
]
dev_list = []
y0=CHIP_SIZE[1]/2-TOP_SEP
x0 = -CHIP_SIZE[0]/2+LO_FIRST_SEP
export.add_ref(just_ppln(y0=y0))
y0 -= DEV_SEP
for i in range(len(dev_params)):
    top = False
    bottom = False
    if i == 0:
        top = True
    if i + 1 == len(dev_params):
        bottom = True

    dev = export.add_ref(make_device(f"Dev {i+1}", top=top, bottom=bottom, y0=y0, x0=x0, N=len(dev_params)-i, dev_array=dev_list, wdm_type=dev_params[i][0], bs_type=dev_params[i][1]))
    dev_list.append(dev)

    y0 -= DEV_SEP
    x0 += LO_SEP
export.add_ref(just_wdm(x0=x0, y0=y0, dev_array=dev_list))
y0 -= DEV_SEP
export.add_ref(just_bs(x0=x0, y0=y0, dev_array=dev_list))

# ==========================================================================================================================
# Export gds
# ==========================================================================================================================
out_dir = Path("out")
out_dir.mkdir(exist_ok=True)  # Create directory if it doesn't exist

out_path = out_dir / f"{FNAME}.gds"

export.write_gds(out_path)

print(f"Created GDS at {out_path.resolve()}")