import numpy as np
from functools import partial

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core import GDS
from layout.core.markers import marker_ebl
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, bend_towards, route0, extend
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode, add_coordinate_qrcode

from layout.electrooptics.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_crosssection
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.couplers import crossing, y_junction, directional_coupler, directional_coupler_straight, crossing_tapered
from layout.electrooptics.modulators import am_pm_pm, pm_pm, am_bent
from layout.electrooptics.weaving import pm_pm_trap, q_switch, am_bent_qswitch_test
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point
from layout.coupling.grating import grating, grating_loopback

import gdsfactory as gf

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

# data = [
#     ("2511_inspired_poling_v7",     ((0, 8), (-1, 1)), (5e3, 14e3), (0, -500)),
#     ("2511_inspired_poling_sqz_v7", ((-4, 4), (-1, 1)), (5e3, 6e3), (0, -250)),
# ]

@gf.cell
def lc_electrodes(
    length : float,
    segments : int,
    gap : float = 10,
    wire_base_length : float = 16.05e3,
    resistive : bool = True,
    output_left : bool = True,
    wire_shift : float = 0,
    wire_end_off : float = 0,
    electrode_output_centered : int = 0,
):
    c = gf.Component()

    gnd_width = 20

    bus_width = 12
    bus_pitch = 20

    electrode_width = 3

    segment_pitch = length / segments
    segment_length = segment_pitch - (0 if resistive else gap/2)

    segment_centers = np.arange(segments) * segment_pitch
    segment_centers -= np.mean(segment_centers)

    if resistive:
        wire_centers = np.arange(segments+1) * segment_pitch
        wire_centers -= np.mean(wire_centers)
    else:
        wire_centers = segment_centers

    for y in [-1, 1]:
        width = (electrode_width if y == 1 else gnd_width)
        ycen = y * (gap + width) / 2
        s_length = segment_pitch if resistive else segment_length

        # Make segments and wires
        for x in segment_centers:
            r = gf.components.rectangle(
                size=(s_length if y == 1 else segment_pitch, width),
                layer=Layers.metal1,
            )
            rect = c.add_ref(r)
            rect.x = x
            rect.y = ycen

        # Make connecting wire
        x_fin = wire_base_length - length/2
        x_dist = x_fin - length/2
        if not resistive: x_dist += segment_pitch/2
        if y == 1:
            if electrode_output_centered:
                N = len(wire_centers)
                for i, x in enumerate(wire_centers):
                    ii = i - (N - 1) / 2.
                    dx = x_fin - x
                    path = []
                    path.append((x, ycen))
                    path.append((x, ycen + wire_shift + 30 + 10*np.abs(ii)))
                    yfin = wire_shift + 38 + (x_dist/1e3)*bus_pitch + i * bus_pitch + wire_end_off
                    path.append((ii*bus_pitch, ycen + 100 + bus_pitch*np.abs(ii)))
                    fin = (ii*bus_pitch, ycen + electrode_output_centered)
                    path.append(fin)

                    path = gf.path.Path(path)

                    # Thicken wire and add
                    cross_section = gf.cross_section.strip(
                        width=bus_width,
                        layer=Layers.metal1,
                    )
                    wire = gf.path.extrude(path, cross_section)

                    c.add_ref(wire)

                    c.add_port(gf.Port("e" + str(i), orientation=90, center=fin, width=bus_width, layer=Layers.metal1))
            else:
                for i, x in enumerate(wire_centers):
                    dx = x_fin - x
                    path = []
                    path.append((x, ycen))
                    path.append((x, ycen + wire_shift + 30))
                    yfin = wire_shift + 38 + (x_dist/1e3)*bus_pitch + i * bus_pitch + wire_end_off
                    path.append((-x_fin + i*wire_end_off, yfin))
                    fin = (-x_fin-bus_width, yfin)
                    path.append(fin)

                    path = gf.path.Path(path)

                    # Thicken wire and add
                    cross_section = gf.cross_section.strip(
                        width=bus_width,
                        layer=Layers.metal1,
                    )
                    wire = gf.path.extrude(path, cross_section)

                    c.add_ref(wire)

                    c.add_port(gf.Port("e" + str(i), orientation=0, center=fin, width=bus_width, layer=Layers.metal1))


        # Make bent tapers out at ends.
        for s in [-1, 1]:
            bend = gf.components.bend_circular(
                angle=20,
                cross_section=gf.cross_section.strip(
                    width=width,
                    layer=Layers.metal1,
                ),
                radius=150 - width,
            )
            bent = c.add_ref(bend)

            if y == -1:
                bent.mirror_y()
            if s == -1:
                bent.mirror_x()

            bent.move("o1", (s*(length-(0 if resistive else gap))/2, ycen))

    if resistive:
        c.add_ref(
            gf.components.rectangle(
                size=(length + 100, 20),
                layer=Layers.via,
                centered=True,
            )
        )
        for s in [-1, 1]:
            via = gf.components.rectangle(
                size=(40, 55-20),
                layer=Layers.via,
                centered=True,
            )
            v = c.add_ref(via)
            v.move((s*(length/2 + 40), -10+10))

    return c

fnames = [
    # "250623_inpv4_die4",
    # "DCBragg_v3",
    "YFAv4_240923_AsymAMPMPMDC_WG27cm_v1",
]
# types =

for fname in fnames:
    fname_in =  os.path.join(GDS, "ichr_" + fname + ".gds")
    fname_out = os.path.join(GDS, "ichr_" + fname + "_lc.gds")
    dat = gf.read.import_gds(fname_in)

    c = gf.Component("FIN")
    c.add_ref(dat)

    waveguides = []

    for i, poly in enumerate(dat.get_polygons(by_spec=(33, 0))):
        x = np.mean(poly[:, 0])
        if fname == "DCBragg_v3" or fname == "YFAv4_240923_AsymAMPMPMDC_WG27cm_v1":   y = poly[:, 1].min()
        else:                       y = np.mean(poly[:, 1])
        l = poly[:, 0].max() - poly[:, 0].min()

        d = (x, y, l)
        waveguides.append(d)

    waveguides = sorted(waveguides, key=lambda x: x[1])

    if fname == "DCBragg_v3":

        right_elec_shift = 0


        for i, d in enumerate(waveguides):
            (x, y, l) = d

            elec = c.add_ref(
                lc_electrodes(
                    length=l,
                    segments=np.round(l / 1e3),
                    # gap=6,
                    resistive=(i % 2) == 0,
                    wire_base_length=1.5e3,
                    wire_shift=-5
                    # output_left=rotated,
                ),
            )
            elec.rotate(180)
            elec.move((x, y))

            for port in reversed(elec.ports.values()):
                pad_pitch = 200
                pad_x = -1.4e3 + 10 * right_elec_shift
                pad_y = -2.1e3
                pad = (pad_x, pad_y)
                route_y = -1.5e3
                route_x = 2.8e3
                path = []
                path.append(port.center)
                path.append((route_x + right_elec_shift, port.center[1]))
                # chamfer = 1e3 - .75 * right_elec_shift / np.sqrt(2)
                path.append((route_x + right_elec_shift, route_y - right_elec_shift))
                path.append((pad_x, route_y - right_elec_shift))
                path.append(pad)

                path = gf.path.Path(path)

                cross_section = gf.cross_section.strip(
                    width=12,
                    layer=Layers.metal1,
                )
                wire = gf.path.extrude(path, cross_section)
                c.add_ref(wire)

                marker = gf.components.rectangle(
                    size=(pad_pitch-40, 2*pad_pitch),
                    layer=Layers.metal1,
                    centered=True,
                )
                c.add_ref(marker).move(pad)


                right_elec_shift += 20

            # Ground
            if True:
                path = []
                ys = -5
                path.append((x - l/2, y+10))
                path.append((x - l/2, ys +y+50))
                path.append((x - l/2 - 100, ys +y+50))
                path.append((x - l/2 - 200, ys +y+150))
                path.append((x - l/2 - 200, ys +y+600))
                path = gf.path.Path(path)
                cross_section = gf.cross_section.strip(
                    width=40,
                    layer=Layers.metal1,
                )
                c.add_ref(gf.path.extrude(path, cross_section))

    elif fname == "YFAv4_240923_AsymAMPMPMDC_WG27cm_v1":

        right_elec_shift = -20 * 8.5


        for i, d in enumerate(waveguides):
            (x, y, l) = d

            elec = c.add_ref(
                lc_electrodes(
                    length=l,
                    segments=8,
                    # gap=6,
                    resistive=1,
                    wire_base_length=1.5e3,
                    wire_shift=-5,
                    wire_end_off=20,
                    electrode_output_centered=190
                    # output_left=rotated,
                ),
            )
            if i == 0:
                # elec.rotate(180)
                elec.mirror_y(y0=0)
            elec.move((x, y))

            s = 1

            if i == 0:
                s = -1
                portlist = reversed(elec.ports.values())
            else:
                portlist = elec.ports.values()

            for port in portlist:
                pad_pitch = 200
                pad_x = -17e3 + 10 * right_elec_shift
                pad_y = 1.7e3
                pad = (pad_x, pad_y)
                route_y = 1.5e3-50
                route_x = -17e3
                path = []
                path.append(port.center)
                path.append((port.center[0], port.center[1] + right_elec_shift))
                path.append((route_x + right_elec_shift, port.center[1] + right_elec_shift))
                # chamfer = 1e3 - .75 * right_elec_shift / np.sqrt(2)
                path.append((route_x + right_elec_shift, route_y - np.abs(right_elec_shift)))
                path.append((pad_x, route_y - np.abs(right_elec_shift)))
                path.append(pad)

                path = gf.path.Path(path)

                cross_section = gf.cross_section.strip(
                    width=12,
                    layer=Layers.metal1,
                )
                wire = gf.path.extrude(path, cross_section)
                c.add_ref(wire)

                marker = gf.components.rectangle(
                    size=(pad_pitch-40, 2*pad_pitch),
                    layer=Layers.metal1,
                    centered=True,
                )
                c.add_ref(marker).move(pad)


                right_elec_shift += 20

            # Ground
            if i == 0:
                for xx in (x + 100 + np.arange(0, 200, 20)):
                    path = []
                    ys = -50+25
                    path.append((xx - 100 + l/2, y+25))
                    # path.append((x + l/2, ys +y+50))
                    path.append((xx + l/2 + 100, ys +y+50))
                    path.append((xx + l/2 + 200, ys +y+150))
                    path.append((xx + l/2 + 200, ys +y+800))
                    path = gf.path.Path(path)
                    cross_section = gf.cross_section.strip(
                        width=25,
                        layer=Layers.metal1,
                    )
                    c.add_ref(gf.path.extrude(path, cross_section))


    else:

        left_elec_shift = 0
        right_elec_shift = 0

        for i, d in enumerate(waveguides):
            (x, y, l) = d

            rotated = i != 6
            print(i)

            elec = c.add_ref(
                lc_electrodes(
                    length=l,
                    segments=np.round(l / 1e3),
                    # gap=6,
                    resistive=(i % 2) == 0,
                    # output_left=rotated,
                ),
            )
            if rotated:
                elec.rotate(180)
            elec.move((x, y))

            # c.add_ports(elec.ports, prefix=str(i) + "_")

            if rotated:
                for port in reversed(elec.ports.values()):
                    pad_pitch = 200
                    pad_x = 6e3 - 10 * right_elec_shift
                    pad_y = 2.25e3
                    pad = (pad_x, pad_y)
                    route_y = 2e3
                    path = []
                    path.append(port.center)
                    path.append((9.2e3 - right_elec_shift, port.center[1]))
                    chamfer = 1e3 - .75 * right_elec_shift / np.sqrt(2)
                    path.append((9.2e3 - right_elec_shift, route_y - right_elec_shift - chamfer))
                    path.append((9.2e3 - right_elec_shift - chamfer, route_y- right_elec_shift))
                    path.append((pad_x, route_y - right_elec_shift))
                    path.append(pad)

                    path = gf.path.Path(path)

                    cross_section = gf.cross_section.strip(
                        width=12,
                        layer=Layers.metal1,
                    )
                    wire = gf.path.extrude(path, cross_section)
                    c.add_ref(wire)

                    marker = gf.components.rectangle(
                        size=(pad_pitch-40, 2*pad_pitch),
                        layer=Layers.metal1,
                        centered=True,
                    )
                    c.add_ref(marker).move(pad)


                    right_elec_shift += 20
            else:
                for port in elec.ports.values():
                    route_x = -8.25e3
                    route_y = 2e3 - 560
                    pad_pitch = 200
                    pad_x = -6e3 + 10 * left_elec_shift - 200
                    pad_y = 2.25e3
                    pad = (pad_x, pad_y)
                    path = []
                    path.append(port.center)
                    path.append((route_x + left_elec_shift, port.center[1]))
                    chamfer = 200 - .75 * left_elec_shift / np.sqrt(2)
                    path.append((route_x + left_elec_shift, route_y - left_elec_shift))
                    # path.append((route_x + left_elec_shift + chamfer, route_y - left_elec_shift))
                    path.append((pad_x, route_y - left_elec_shift))
                    path.append(pad)

                    path = gf.path.Path(path)

                    cross_section = gf.cross_section.strip(
                        width=12,
                        layer=Layers.metal1,
                    )
                    wire = gf.path.extrude(path, cross_section)
                    c.add_ref(wire)

                    marker = gf.components.rectangle(
                        size=(pad_pitch-40, 2*pad_pitch),
                        layer=Layers.metal1,
                        centered=True,
                    )
                    c.add_ref(marker).move(pad)


                    left_elec_shift += 20

            # Ground
            if rotated:
                c.add_ref(
                    gf.components.rectangle(
                        size=(50, (225 if i == 5 else 100)),
                        layer=Layers.metal1,
                        centered=False,
                    )
                ).move((x - l/2 + 100, y+10))

                path = []
                path.append((x - l/2 + 150, y+125))
                path.append((-8500, y+125))
                path = gf.path.Path(path)
                cross_section = gf.cross_section.strip(
                    width=50,
                    layer=Layers.metal1,
                )
                c.add_ref(gf.path.extrude(path, cross_section))



    if fname == "DCBragg_v3":
        path = []
        x = 1900
        y = 2600
        base = np.array([-1700-10, -2300])
        path.append(base)
        path.append(base + (0, x))
        path.append(base + (y, x + y))
        path = gf.path.Path(path)
        cross_section = gf.cross_section.strip(
            width=380,
            layer=Layers.metal1,
        )
        c.add_ref(gf.path.extrude(path, cross_section))

        c.add_ref(
            get_cal(width=500, layer=Layers.metal1)
        ).move((1.5e3, -.5e3))

        add_coordinate_qrcode(
            c,
            (.5e3, -.5e3),
            pattern_name=fname + "_lc",
            layer=Layers.metal1,
            scale=10,
        )
    elif fname == "YFAv4_240923_AsymAMPMPMDC_WG27cm_v1":
        c.add_ref(
            get_cal(width=500, layer=Layers.metal1)
        ).move((-12.5e3, 700))

        add_coordinate_qrcode(
            c,
            (-13.5e3, 700),
            pattern_name=fname + "_lc",
            layer=Layers.metal1,
            scale=10,
        )
    else:
        path = []
        chamfer = 500
        pad_y = 2.25e3
        base = np.array([-8500, -800])
        path.append(base)
        path.append((base[0], pad_y - chamfer))
        path.append((base[0] + chamfer, pad_y))
        path.append((-6300-20, pad_y))
        path = gf.path.Path(path)
        cross_section = gf.cross_section.strip(
            width=400,
            layer=Layers.metal1,
        )
        c.add_ref(gf.path.extrude(path, cross_section))

        c.add_ref(
            get_cal(width=500, layer=Layers.metal1)
        ).move((-5.5e3, -1.5e3))

        add_coordinate_qrcode(
            c,
            (-4e3, -1.5e3),
            pattern_name=fname + "_lc",
            layer=Layers.metal1,
            scale=10,
        )

        # add_coordinate_qrcode(
        #     c,
        #     (-4e3, -2e3),
        #     pattern_name=fname + "_lc",
        #     layer=Layers.metal1,
        #     scale=5,
        # )

        for n in [-1, 0, 1, 2, 3, 4, 5]:
            for y in range(10):
                l = 1000
                xx = -100 + n*1500
                yy = -1.5e3 - y*200
                wire = gf.components.rectangle(
                    size=(l+100, y),
                    layer=Layers.metal1,
                    centered=True,
                )
                c.add_ref(wire).move((xx, yy))
                uncover = gf.components.rectangle(
                    size=(l, 20),
                    layer=Layers.via,
                    centered=True,
                )
                c.add_ref(uncover).move((xx, yy))

                pad = gf.components.rectangle(
                    size=(400, 180),
                    layer=Layers.metal1,
                    centered=True,
                )
                for s in [-1, 1]:
                    c.add_ref(pad).move((xx + s*(l + 500)/2, yy))

    print(waveguides)

    c.write_gds(fname_out, tolerance=1e-10)




c = gf.Component("FIN")
fname_out = os.path.join(GDS, "ichr_nonlinear_lc.gds")


elec = c.add_ref(
    lc_electrodes(
        length=7e3-500,
        segments=8,
        # gap=6,
        resistive=1,
        # output_left=rotated,
        electrode_output_centered=300
    ),
)

left_elec_shift = 0

for port in elec.ports.values():
    route_x = -8.25e3
    route_y = 2e3 - 560
    pad_pitch = 200
    pad_y = 3e3 + 10 * left_elec_shift - 200
    pad_x = -2.5e3
    pad = (pad_x, pad_y)
    path = []
    path.append(port.center)
    path.append((port.center[0], pad_y))
    path.append(pad)

    path = gf.path.Path(path)

    cross_section = gf.cross_section.strip(
        width=12,
        layer=Layers.metal1,
    )
    wire = gf.path.extrude(path, cross_section)
    c.add_ref(wire)

    marker = gf.components.rectangle(
        size=(2*pad_pitch, pad_pitch-40),
        layer=Layers.metal1,
        centered=True,
    )
    c.add_ref(marker).move(pad)


    left_elec_shift += 20

c.add_ref(
    gf.components.rectangle(
        size=(400, 3.75e3/2),
        layer=Layers.metal1,
        centered=True,
    )
).move((-2.5e3, -3.75e3/4-10))

c.write_gds(fname_out, tolerance=1e-10)


if False:

    def touch_test(s=50, label=""):
        label += f"_s={s}"
        c = gf.Component(label)

        r1 = gf.components.rectangle(
            size=(s, s),
            layer=Layers.metal1,
            centered=True,
        )

        c1 = gf.components.rectangle(
            size=(10, 150),
            layer=Layers.metal1,
            centered=True,
        )

        rect1 = c.add_ref(r1).move((0, -60))
        rect2 = c.add_ref(r1).move((0, 60))
        connect = c.add_ref(c1)

        c.add_label(text=label, position=(0,0), layer=(Layers.metal1[0], 2))

        return c

    c = gf.Component("FIN")
    fname = "qr_test_wafer_v1"
    fname_out = os.path.join(GDS, "ichr_" + fname + ".gds")

    c.add_ref(gf.components.circle(radius=100/2*1e3, layer=(0,0)))

    i = 0

    for x in np.arange(-80, 80, 10):
        for y in np.arange(-80, 80, 10):
            r = np.sqrt(x**2 + y**2)
            if r < 90/2:
                add_coordinate_qrcode(
                    c,
                    (x*1e3, y*1e3),
                    pattern_name=fname,
                    layer=Layers.metal1,
                    scale=5,
                )

                for yy in np.arange(-4.5, 5, .5):
                    xx = np.random.uniform(-.05, .05)
                    rr = np.sqrt((x+xx)**2 + (y+yy)**2)
                    if np.abs(yy) >= .5 and rr < 90/2:
                        i += 1

                        test = c.add_ref(
                            touch_test(
                                s=50 if np.random.uniform() < 0.5 else 100,
                                label="pads_" + str(i),
                            )
                        ).move((x*1e3 + xx*1e3, y*1e3 + yy*1e3))


    c.write_gds(fname_out, tolerance=1e-10)