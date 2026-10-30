import os
import sys
from functools import partial

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.logos import get_cal
from layout.core.markers import calipermarker_array
from layout.core.ports import Port
from layout.core.qrcodes import add_coordinate_qrcode, qrcode_array
from layout.core.routing import connect
from layout.core.sweep import sweep
from layout.core.text import text
from layout.coupling.testing import connect_grating_couplers
from layout.devices.couplers import y_junction
from layout.devices.interferometers import mzi
from layout.pdk import load_component
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

# data = [
#     ("2511_inspired_poling_v7",     ((0, 8), (-1, 1)), (5e3, 14e3), (0, -500)),
#     ("2511_inspired_poling_sqz_v7", ((-4, 4), (-1, 1)), (5e3, 6e3), (0, -250)),
# ]


@gf.cell
def lc_electrodes(
    length: float,
    segments: int,
    gap: float = 10,
    wire_base_length: float = 16.05e3,
    resistive: bool = True,
    output_left: bool = True,
    wire_shift: float = 0,
    wire_end_off: float = 0,
    electrode_output_centered: int = 0,
):
    c = gf.Component()

    gnd_width = 20

    bus_width = 12
    bus_pitch = 20

    electrode_width = 3

    segment_pitch = length / segments
    segment_length = segment_pitch - (0 if resistive else gap / 2)

    segment_centers = np.arange(segments) * segment_pitch
    segment_centers -= np.mean(segment_centers)

    if resistive:
        wire_centers = np.arange(segments + 1) * segment_pitch
        wire_centers -= np.mean(wire_centers)
    else:
        wire_centers = segment_centers

    for y in [-1, 1]:
        width = electrode_width if y == 1 else gnd_width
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
        x_fin = wire_base_length - length / 2
        x_dist = x_fin - length / 2
        if not resistive:
            x_dist += segment_pitch / 2
        if y == 1:
            if electrode_output_centered:
                N = len(wire_centers)
                for i, x in enumerate(wire_centers):
                    ii = i - (N - 1) / 2.0
                    dx = x_fin - x
                    path = []
                    path.append((x, ycen))
                    path.append((x, ycen + wire_shift + 30 + 10 * np.abs(ii)))
                    yfin = (
                        wire_shift + 38 + (x_dist / 1e3) * bus_pitch + i * bus_pitch + wire_end_off
                    )
                    path.append((ii * bus_pitch, ycen + 100 + bus_pitch * np.abs(ii)))
                    fin = (ii * bus_pitch, ycen + electrode_output_centered)
                    path.append(fin)

                    path = gf.path.Path(path)

                    # Thicken wire and add
                    cross_section = gf.cross_section.strip(
                        width=bus_width,
                        layer=Layers.metal1,
                    )
                    wire = gf.path.extrude(path, cross_section)

                    c.add_ref(wire)

                    c.add_port(
                        "e" + str(i),
                        orientation=90,
                        center=fin,
                        width=bus_width,
                        layer=Layers.metal1,
                        port_type="electrical",
                    )
            else:
                for i, x in enumerate(wire_centers):
                    dx = x_fin - x
                    path = []
                    path.append((x, ycen))
                    path.append((x, ycen + wire_shift + 30))
                    yfin = (
                        wire_shift + 38 + (x_dist / 1e3) * bus_pitch + i * bus_pitch + wire_end_off
                    )
                    path.append((-x_fin + i * wire_end_off, yfin))
                    fin = (-x_fin - bus_width, yfin)
                    path.append(fin)

                    path = gf.path.Path(path)

                    # Thicken wire and add
                    cross_section = gf.cross_section.strip(
                        width=bus_width,
                        layer=Layers.metal1,
                    )
                    wire = gf.path.extrude(path, cross_section)

                    c.add_ref(wire)

                    c.add_port(
                        "e" + str(i),
                        orientation=0,
                        center=fin,
                        width=bus_width,
                        layer=Layers.metal1,
                        port_type="electrical",
                    )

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

            print(s * (length - (0 if resistive else gap)) / 2)

            p = Port(
                name="o" + str(s),
                orientation=0 if s == 1 else 180,
                center=(s * (length - (0 if resistive else gap)) / 2, ycen),
                width=width,
                layer=Layers.metal1,
                port_type="electrical",
            )

            bent.connect(
                "o1",
                p,
                allow_type_mismatch=True,
                allow_layer_mismatch=True,
            )

    if resistive:
        c.add_ref(
            gf.components.rectangle(
                size=(length + 100, 20),
                layer=Layers.metal_remove,
                centered=True,
            )
        )
        for s in [-1, 1]:
            via = gf.components.rectangle(
                size=(40, 55 - 20),
                layer=Layers.metal_remove,
                centered=True,
            )
            v = c.add_ref(via)
            v.move((s * (length / 2 + 40), -10 + 10))

    return c


@gf.cell
def waveguide(
    width: float = 1.6,
    length: float = 10e3,
    edge_width: float = 3,
    edge_length: float = 1.5e3,
    taper_length: float = 100,
    layer: tuple = Layers.wg,
):
    c = gf.Component()

    for ang in [0, 180]:
        p = gf.Port(
            name="o" + str(ang),
            orientation=ang,
            center=(0, 0),
            width=width,
            layer=layer,
        )
        p = p.extend(length / 2, add_to_component=c)
        p = p.extend(taper_length, new_width=edge_width, add_to_component=c)
        p = p.extend(edge_length, new_width=edge_width, add_to_component=c)

    t = text(
        text=f"{width:.1f}",
        size=50,
        layer=Layers.label,
        justify="center",
    )

    for s in [-1, 1]:
        c.add_ref(t).move((s * (length + edge_length) / 2, -100))

    return c


c = gf.Component("FIN")
fname_out = os.path.join(GDS, name + ".v2.gds")


@gf.cell
def lc_nonlinear(
    width: float = 1.6,
    length: float = 15e3,
    pad_offset: float = 2.9e3,
):
    c = gf.Component()

    elec = c.add_ref(
        lc_electrodes(
            length=length,
            segments=15,
            # gap=6,
            resistive=1,
            # output_left=rotated,
            electrode_output_centered=300,
        ),
    )

    i = 0
    N = len(elec.ports)
    for port in elec.ports:
        route_x = -8.25e3
        route_y = 2e3 - 560
        # pad_offset = 2.9e3
        pad_pitch = 200
        pad_x = pad_pitch * (i - (N - 1) / 2)
        pad_y = pad_offset
        pad = (pad_x, pad_y)
        path = []
        path.append(port.center)
        path.append((port.center[0], pad_y - 300 - abs((N - 1) / 2 - i) * 20))
        path.append((pad_x, pad_y - 250))
        path.append(pad)

        path = gf.path.Path(path)

        cross_section = gf.cross_section.strip(
            width=12,
            layer=Layers.metal1,
        )
        wire = gf.path.extrude(path, cross_section)
        c.add_ref(wire)

        marker = gf.components.rectangle(
            size=(pad_pitch - 40, 2 * pad_pitch),
            layer=Layers.metal1,
            centered=True,
        )
        c.add_ref(marker).move(pad)

        i += 1

    c.add_ref(
        waveguide(
            width=width,
            length=length,
            taper_length=50,
        )
    )
    c.add_ref(
        gf.components.rectangle(
            size=(length + 100, 500),
            layer=Layers.via,
            centered=True,
        )
    ).move((0, 0))

    return c


def make_ec(port, add_to_component, dy=0, chip_edge=10e3, routing_width=0.8):
    # p = port.copy(width=1.6)
    port = port.extend(20, new_width=0.8, add_to_component=add_to_component)
    if dy != 0:
        port_ = port.extend(100).translated((0, dy))

        connect(
            port_.flipped(),
            port,
            method="circular",
            add_to_component=add_to_component,
            routing_width=routing_width,
        )

        port = port_

    if port.orientation == 0:
        distance = (chip_edge - 1e3) - port.center[0]
    elif port.orientation == 180:
        distance = (chip_edge - 1e3) + port.center[0]
    else:
        raise ValueError("Port orientation must be 0 or 180 for edge coupler.")
    p = port.extend(distance)  # , new_width=1)

    connect(
        p.flipped(),
        port,
        method="ata",
        add_to_component=add_to_component,
        routing_width=routing_width,
    )

    p = p.extend(500, new_width=3, add_to_component=add_to_component)
    p = p.extend(1e3, add_to_component=add_to_component)


@gf.cell
def lc_nonlinear_chip(
    nonlinear_spec=lc_nonlinear,
    widths=[1.6, 1.6],
    chip_name="A",
):
    c = gf.Component()

    name_ = name + "_gratings_" + chip_name

    # Alignment marks in case there needs to be an MLA write or something
    c.add_ref(
        calipermarker_array(
            chip_shape=(15e3, 4000),
            arm_length=100,
            layer1=Layers.wg,
            layer2=None,  # If this layer is filled in caliper verniers will also be drawn
        )
    )

    # Dicing marks
    c.add_ref(
        calipermarker_array(
            chip_shape=(17e3, 7000),
            arm_length=100,
            layer1=Layers.wg,
            layer2=None,  # If this layer is filled in caliper verniers will also be drawn
        )
    )

    c.add_ref(
        qrcode_array(
            array_shape=(6, 2),
            array_offset=(0, 0),
            array_pitch=(2000, 2000),
            pattern_name=name,
            layer=Layers.label,
        )
    )

    for i in range(2):
        c.add_ref(
            nonlinear_spec(
                width=widths[i],
            )
        ).rotate(180 * i).move((0, -250 * (2 * i - 1)))

    M = 14

    gaps = np.arange(M) * 0.05 + 0.5

    invdes_dir = "ln600/etch300/cladSiO2/"

    files = {
        # 1.0 : "gc_1000nm_invdes_f250_bw100.json",
        1.3: "gc_1300nm_invdes_f250_bw100.json",
        1.55: "gc_1550nm_invdes_f300_bw100.json",
    }

    for i, (wl, invdes_file) in enumerate(files.items()):
        invdes = partial(load_component, invdes_dir, invdes_file)

        # Rings
        for j in range(2):
            c.add_ref(
                sweep(
                    partial(
                        connect_grating_couplers,
                        device_spec=partial(
                            ring_point,
                            width=1.0,
                            radius=150,
                            bus_length=50,
                        ),
                        grating_spec=invdes,
                        ports=("o2", "o1"),
                        bend_kwargs=dict(radius=50, taper_length=40),
                    ),
                    pitch=(1e3 / 3, 1e3 / 3),
                    sweep=({"gap": gaps}),
                    label=name_ + ("\n" + f"wavelength={wl}\nlc={not j}"),
                )
            ).move((2.5e3 * (2 * i - 1), j * (1e3)))

    # Racetracks
    race = connect_grating_couplers(
        device_spec=partial(
            racetrack,
            radius=150,
        ),
        grating_spec=invdes,
        ports=("o2", "o1"),
        bend_kwargs=dict(radius=50, taper_length=40),
        label=name_ + ("\n" + f"wavelength={wl}"),
    )

    for j in [-1, 1]:
        i = (1 + j) // 2
        x = 6400
        # Center
        c.add_ref(race).move((j * x, 0))

        # Above
        c.add_ref(race).move((j * x, j * (1000 * 2 / 3)))

        # Below
        for i in range(-1, 2):
            c.add_ref(race).move((j * x, j * (-1000 - i * 1e3 / 3)))

        # Other waveguides
        length = 15e3
        c.add_ref(
            waveguide(
                width=widths[i],
                length=length,
                taper_length=50,
            )
        ).move((0, j * (2500)))

    c.add_ref(
        gf.components.rectangle(
            size=(17e3, 7e3),
            layer=(0, 0),
            centered=True,
        )
    )

    # Electrodes around racetracks.
    for s in [-1, 1]:
        c.add_ref(
            gf.components.rectangle(
                size=(2.5e3, 20),
                layer=Layers.metal1,
                centered=True,
            )
        ).move((6.5e3, s*165))
        c.add_ref(
            gf.components.rectangle(
                size=(2.5e3, 20),
                layer=Layers.metal1,
                centered=True,
            )
        ).move((6.5e3-100, s*215))
        c.add_ref(
            gf.components.circle(
                radius=290//2,
                layer=Layers.metal1,
            )
        ).move((6.5e3+.75e3*s, 0))

    c.add_ref(
        gf.components.rectangle(
            size=(1.5e3, 290),
            layer=Layers.metal1,
            centered=True,
        )
    ).move((6.5e3, 0))
    c.add_ref(
        gf.components.rectangle(
            size=(100, 450),
            layer=Layers.metal1,
            centered=True,
        )
    ).move((5.1e3, 0))


    # Extra pads
    for i in range(4):
        pad_pitch = 200
        pad_x = pad_pitch * 10
        pad_y = -2.9e3 - 250.

        if i == 2:
            y = [-1., 1.]
        else:
            y = [1.,]

        for yy in y:
            pad = (pad_x + pad_pitch*i, pad_y*yy)
            marker = gf.components.rectangle(
                size=(pad_pitch - 40, 2 * pad_pitch),
                layer=Layers.metal1,
                centered=True,
            )
            c.add_ref(marker).move(pad)


    # Labels
    for s in [-1, 1]:
        c.add_ref(
            text(
                text=chip_name,
                layer=Layers.metal1,
                size=500,
                justify="center",
            )
        ).move((-s*1.5e3, -s*2e3-250))

        c.add_ref(
            text(
                text=name,
                layer=Layers.metal1,
                size=50,
                justify="center",
            )
        ).move((-s*1.5e3, -s*2e3-350))


    c.add_ref(get_cal())

    # MZI
    mzi_ = mzi(
        arrangement="horizontal-1arm",
        unbalance_length=20,
        coupler_spec=y_junction,
        distance=1e3,
        bend_kwargs=dict(radius=200, taper_length=40),
    )
    mzi1 = c.add_ref(mzi_).move((4e3, -1e3 + 1e3 / 6))
    mzi2 = c.add_ref(mzi_).move((4e3, -1e3 - 1e3 / 6))

    for i, dev in enumerate([mzi1, mzi2]):
        for port in dev.ports:
            make_ec(port, add_to_component=c, dy=0, chip_edge=17e3 / 2, routing_width=0.8)

        # Add rectangle above upper arm
        c.add_ref(
            gf.components.rectangle(
                size=(600, 50),
                layer=(14, 0),
                centered=True,
            )
        ).move((4e3, port.center[1] + 53))

        for s in [-1, 1]:
            c.add_ref(
                gf.components.rectangle(
                    size=(1e3, 20),
                    layer=Layers.metal1,
                    centered=True,
                )
            ).move((4e3 + s*50, port.center[1] + 53+15*s))

        x0 = 4e3 + s*50
        y0 = port.center[1] + 53-15

        x1 = 2e3 + i * 200
        y1 = -3150

        path = [(x0, y0), (x1, y0), (x1, y1)]
        
        cross_section = gf.cross_section.strip(
            width=12,
            layer=Layers.metal1,
        )

        c.add_ref(
            gf.path.extrude(gf.path.Path(path), cross_section)
        )

        c.add_ref(
            gf.components.rectangle(
                size=(50, 520),
                layer=Layers.metal1,
                centered=True,
            )
        ).move((4e3 + 550, y0 + 10 - 230))

    for s in [-1, 1]:
        x0 = 7650
        y0 = -205

        x1 = 2e3 + 2 * 200
        y1 = -3150

        yi = y1 + 1.5e3

        path = [(x0, s*y0), (x0, s*yi), (x1, s*yi), (x1, s*y1)]
        
        cross_section = gf.cross_section.strip(
            width=100,
            layer=Layers.metal1,
        )

        c.add_ref(
            gf.path.extrude(gf.path.Path(path), cross_section)
        )

    if True:
        x0 = 7750
        y0 = 170

        x1 = 2e3 + 3 * 200
        y1 = -3150

        yi = y1 + 1.3e3

        path = [(x0, y0), (x0, yi), (x1, yi), (x1, y1)]
        
        cross_section = gf.cross_section.strip(
            width=12,
            layer=Layers.metal1,
        )

        c.add_ref(
            gf.path.extrude(gf.path.Path(path), cross_section)
        )

    t = text(
        text="MZI",
        size=50,
        layer=Layers.label,
        justify="center",
    )

    for s in [-1, 1]:
        c.add_ref(t).move((s * (16.5e3) / 2, -1e3 - 25))

        c.add_ref(
            gf.components.rectangle(
                size=(100, 1e3),
                layer=(14, 0),
                centered=True,
            )
        ).move((s*6e3, -s*850))

        c.add_ref(
            gf.components.rectangle(
                size=(100, 600),
                layer=(14, 0),
                centered=True,
            )
        ).move((s*7e3, -s*700))

    return c


# c.add_ref(
#     gf.components.rectangle(
#         size=(400, 3.75e3/2),
#         layer=Layers.metal1,
#         centered=True,
#     )
# ).move((-2.5e3, -3.75e3/4-10))


c.add_ref(
    gf.components.rectangle(
        size=(30e3, 30e3),
        layer=(0, 0),
        centered=True,
    )
)

widths = [
    [1.4, 1.7],
    [1.6, 1.5],
    [1.8, 1.3],
]
names = ["A", "B", "C"]

for i in range(3):
    c.add_ref(
        lc_nonlinear_chip(
            widths=widths[i],
            chip_name=names[i],
        )
    ).move((0, (i - 1) * 7e3))

c.write_gds(fname_out)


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

        c.add_label(text=label, position=(0, 0), layer=(Layers.metal1[0], 2))

        return c

    c = gf.Component("FIN")
    fname = "qr_test_wafer_v1"
    fname_out = os.path.join(GDS, "ichr_" + fname + ".gds")

    c.add_ref(gf.components.circle(radius=100 / 2 * 1e3, layer=(0, 0)))

    i = 0

    for x in np.arange(-80, 80, 10):
        for y in np.arange(-80, 80, 10):
            r = np.sqrt(x**2 + y**2)
            if r < 90 / 2:
                add_coordinate_qrcode(
                    c,
                    (x * 1e3, y * 1e3),
                    pattern_name=fname,
                    layer=Layers.metal1,
                    scale=5,
                )

                for yy in np.arange(-4.5, 5, 0.5):
                    xx = np.random.uniform(-0.05, 0.05)
                    rr = np.sqrt((x + xx) ** 2 + (y + yy) ** 2)
                    if np.abs(yy) >= 0.5 and rr < 90 / 2:
                        i += 1

                        test = c.add_ref(
                            touch_test(
                                s=50 if np.random.uniform() < 0.5 else 100,
                                label="pads_" + str(i),
                            )
                        ).move((x * 1e3 + xx * 1e3, y * 1e3 + yy * 1e3))

    c.write_gds(fname_out)
