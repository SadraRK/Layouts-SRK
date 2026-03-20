import numpy as np
from functools import partial

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'cavitypipeline')))

from layout.core.qrcodes import add_coordinate_qrcode

from layout.core.routing import route0, extend, route, bend_towards

from layout.components.resonators import ring_point
from layout.components.gratings import grating, test_grating

from cavitypipeline.cavities import Cavity
from cavitypipeline.mirrors import construct_mirrors, get_mirror_name, render_mirror

import gdsfactory as gf
gf.gpdk.PDK.activate()


# Setup
name = __file__.split("/")[-1].split(".")[0]
print(name)

fname = os.path.join(os.path.dirname(__file__), '..', '..', 'gds', f"{name}.gds")

fin = gf.Component("TOP")

shape = (4700, 2700)
# Make a square on layer 100 to mark the chip bounds
fin.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(100,1)))
fin.add_ref(gf.components.rectangle(size=tuple([s+300 for s in shape]), centered=True, layer=(0,0)))

for x in np.array([-1, 1]) * 1950:
    for y in np.array([-1, 1]) * 900:
        add_coordinate_qrcode(fin, (x, y), pattern_name=name, scale=5, layer=(1,0))


# Cavities

c = Cavity(
    n_mirrors={
        "left_taper" : 0,
        "left" : 20,
        "defect" : 20,
        "right" : -1,
        "right_taper" : 10,
    },
    mirrors=construct_mirrors(),
)
c.generate_path()
test_cavity = c.render_gdsfactory()

fin.add_ref(test_cavity).move((0, 0))

@gf.cell
def make_taper(w_max=.8, w_min=.2, length=100, extend=0):
    """
    Quadratic taper from w_min to w_max over the given length.
    """
    c = gf.Component()

    dx = 1
    x = np.arange(-length-extend, dx, dx)
    r = ((x+length) / length)
    r = np.clip(r, 0, 1)
    w = w_min + (w_max - w_min) * r ** 2

    points = np.hstack((np.vstack((x, w/2)), np.vstack((np.flip(x), -np.flip(w)/2)))).T
    c.add_polygon(points, layer=(1, 0))

    c.add_port(
        name="freespace",
        center=(-length, 0),
        width=w_min,
        orientation=180,
        layer=(1, 0),
    )
    c.add_port(
        name="waveguide",
        center=(0, 0),
        width=w_max,
        orientation=0,
        layer=(1, 0),
    )

    return c

@gf.cell
def edge_cavity(cavity=test_cavity, waveguide_x=200, taper_x=100, flip_cavity=False):
    c = gf.Component()

    if cavity is None:
        waveguide = gf.components.straight(
            length=waveguide_x,
            width=1,
        )
        c.add_ref(waveguide).connect(
            "o1",
            gf.port.Port(center=(0, 0), width=1, orientation=180, layer=1)
        )
    else:
        cav = c.add_ref(cavity)

        if flip_cavity:
            cav.rotate(180)

        taper_direction = "right" if not flip_cavity else "left"
        waveguide_direction = "left" if not flip_cavity else "right"

        taper = make_taper(
            w_max=cav.ports[taper_direction].width,
            length=taper_x-cav.ports[taper_direction].center[0]
        )
        c.add_ref(taper).connect("waveguide", cav.ports[taper_direction])

        waveguide = gf.components.straight(
            length=waveguide_x+cav.ports[waveguide_direction].center[0],
            width=cav.ports[waveguide_direction].width,
        )
        c.add_ref(waveguide).connect("o1", cav.ports[waveguide_direction])

        c.add_port(
            name="freespace",
            center=(taper_x, 0),
            width=taper.ports["freespace"].width,
            orientation=0,
            layer=(1, 0),
        )
        c.add_port(
            name="waveguide",
            center=(-waveguide_x, 0),
            width=waveguide.ports["o2"].width,
            orientation=180,
            layer=(1, 0),
        )

    return c

@gf.cell
def cavity_bank(cavity=edge_cavity, dy=10, N=9, name="A"):
    c = gf.Component()

    NN = np.arange(N) - (N-1)/2

    # Main cavities
    cav = cavity()
    for i, y in enumerate(NN):
        this_cav = c.add_ref(cav)
        this_cav.move((0, y*dy))
        c.add_port(
            name=f"cavity_{i}",
            center=this_cav.ports["waveguide"].center,
            width=cav.ports["waveguide"].width,
            orientation=180,
            layer=(1, 0),
        )

    # Makers above and below
    # marker_straight = gf.components.straight(length=100, width=1)
    marker_straight = edge_cavity(cavity=None, waveguide_x=210)
    for i in [-(N-1)/2-1, (N-1)/2+1]:
        c.add_ref(marker_straight).move((0, i*dy))

    # Label on the gds with 20 um tall letters
    if name != "":
        height = 20

        text = gf.components.text(
            text=name,
            size=height,
            layer=(1, 0),
            justify="right",
        )

        c.add_ref(text).move((-220, -height/2))

    # Add a layer for HF
    HF_start = -100
    HF_end = 200
    c.add_ref(
        gf.components.rectangle(size=(HF_end - HF_start, dy*N + 200), centered=True, layer=(200,0))
    ).move((HF_start + (HF_end - HF_start)/2, 0))

    return c

bank = cavity_bank()

XX = np.arange(-2250, 2250+1, 100)

for s in [1, -1]:
    for x in XX:
        y = 1250
        fin.add_ref(bank).rotate(90 + (180 if s == -1 else 0)).move((float(s*x), s*y))

# Fanout
fiber_pitch = 127

@gf.cell
def edge_couplers(coupler=make_taper, N=9, dy=fiber_pitch):
    c = gf.Component()

    for i, y in enumerate(np.arange(-(N-1)/2*dy, (N-1)/2*dy+1, dy)):
        cref = c.add_ref(coupler(extend=40)).move((0, y))
        c.add_port(
            name=f"coupler_{i}",
            center=cref.ports["waveguide"].center,
            width=cref.ports["waveguide"].width,
            orientation=0,
            layer=(1, 0),
        )

    return c

@gf.cell
def fanout(N=8, bank=cavity_bank, coupler=edge_couplers, bank_shift=(2250, 0), coupler_shift=(-2250, 0)):
    c = gf.Component()

    bref = c.add_ref(bank(cavity=partial(edge_cavity, flip_cavity=True), N=N, name="")).move(bank_shift)
    cref = c.add_ref(coupler(N=N)).move(coupler_shift)

    for i in range(N):
        begin_port = bref.ports[f"cavity_{i}"]
        end_port = cref.ports[f"coupler_{i}"]

        mid_port = extend(
            begin_port,
            distance=bank_shift[0] - coupler_shift[0] - 500,
            add_to_component=c,
        )

        dport = np.array(mid_port.center) - np.array(end_port.center)
        # dport = dport / np.linalg.norm(dport)
        dport[0] -= 200
        print(dport)
        dport_orientation = np.arctan2(dport[1], dport[0]) * 180 / np.pi - 180

        j = i

        if coupler_shift[1] > 0:
            j = N - 1 - i

        mid_port2 = bend_towards(
            mid_port,
            orientation=dport_orientation,
            add_to_component=c,
            bend=partial(gf.components.bend_euler_all_angle, radius=100+j*10, p=.1)
        )

        route0(
            c,
            mid_port2,
            end_port,
            bend=partial(gf.components.bend_euler_all_angle, radius=100, p=.1)
        )

    return c

for r in [0, 180]:
    s = 50
    fin.add_ref(fanout(bank_shift=(1750, s+100), coupler_shift=(-2250, fiber_pitch*4))).rotate(r).move((0, 0))
    fin.add_ref(fanout(bank_shift=(1750, s-100), coupler_shift=(-2250, -fiber_pitch*4))).rotate(r).move((0, 0))

@gf.cell
def grating_test(cavity=test_cavity, grating=grating, dx=180, dy=40):
    c = gf.Component()

    cav = c.add_ref(cavity).move((0, 0))
    g1 = c.add_ref_off_grid(grating(layer=1)).rotate(135).move((-dx/2, dy))
    g2 = c.add_ref_off_grid(grating(layer=1)).rotate(45).move((dx/2, dy))

    c.add_ref(gf.components.rectangle(size=(40, 15), centered=True, layer=(201,0)))

    print(g1.ports)

    R = 70

    route0(
        c,
        cav.ports["left"],
        g1.ports["o1"], taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=.1)
    )
    route0(
        c,
        cav.ports["right"],
        g2.ports["o1"], taper_length=0,
        bend=partial(gf.components.bend_euler_all_angle, radius=R, p=.1)
    )

    # c.add_ref(route(cav.ports["right"], g1.ports["o1"]))

    # g1.flatten()
    # g2.flatten()

    return c

X = np.arange(-1700, 1800, 200)
Y = np.concatenate((np.arange(-1000, -250, 15), np.arange(250-15, 1000-15, 15)))

print(f"grating cavities: {len(X) * len(Y)}")
print(f"edge cavities: {len(XX) * 2 * 9}")
print(f"fanout cavities: 40")

for x in X:
    for y in Y:
        fin.add_ref(grating_test()).move((float(x), float(y)))



gf.kcl.dbu = 0.001    # 1 nm precision required by PDK
fin.write_gds(fname)