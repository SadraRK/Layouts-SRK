import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.core import GDS, start_tapeout
from layout.core.layers import Layers
from layout.core.diagnostics import lines_n_gaps
from layout.core.logos import get_cal, get_mj
from layout.core.markers import marker_caliper_array
from layout.core.qrcodes import qrcode_array
from layout.core.routing import connect
from layout.core.sweep import sweep
from layout.core.text import text
from layout.coupling.edge import edge_coupler
from layout.coupling.testing import connect_grating_couplers
from layout.devices.bragg import bragg
from layout.devices.couplers import directional_coupler, directional_coupler_straight
from layout.devices.interferometers import mzi
from layout.electrooptics.modulators import am
from layout.electrooptics.rf import coplanar, coplanar_pads, get_rf_crosssection
from layout.electrooptics.trees import tree
from layout.pdk import load_component
from layout.resonators.rings import ring_point

tapeout = start_tapeout(__file__)

W, H = 13e3, 4e3
side = 1  # Pads on the +y edge; -1 for the -y edge.
radius = 100
invdes_dir = "ln600/etch300/cladSiO2"
electrode = partial(get_rf_crosssection, width=20, gap=5, ground=100, layer=Layers.metal2)

# fin.add_ref(
#     tree(
#         layers=7,
#         length=9e3,
#         pitch=50,
#         skip=100,
#         adjacent=True,
#         modulator_spec=modulator,
#     ),
# ).move((0,3e3))


def qr_outline(name, shape):
    """Outline and the standard QR array of a test patch, in microns."""
    c = gf.Component(name + "_outline")
    c.add_ref(gf.components.rectangle(size=shape, centered=True, layer=Layers.outline))
    c.add_ref(
        qrcode_array(
            array_shape=(int(shape[0] // 1e3), int(shape[1] // 1e3)),
            array_offset=(0, 0),
            array_pitch=(1e3, 1e3),
            pattern_name=name,
            layer=Layers.label,
        )
    )
    return c


def test_loss(name, grating_spec, wavelength):
    """The upper-left 1 x 2 mm of ``2608_loss``, every device in it on ``grating_spec``."""
    name_ = name + "_loss"
    c = gf.Component(name_)
    c.add_ref(qr_outline(name_, (1e3, 2e3)))

    for y in (-500, 500):
        c.add_ref(
            sweep(
                partial(
                    connect_grating_couplers,
                    device_spec=partial(ring_point, width=1.0, radius=150, bus_length=50),
                    grating_spec=grating_spec,
                    ports=("o2", "o1"),
                    bend_kwargs=dict(radius=50, taper_length=40),
                ),
                pitch=(1e3 / 3, 1e3 / 3),
                sweep=({"gap": np.arange(3) * 0.1 + 0.6}, {"width": np.arange(3) * 0.5 + 0.5}),
                label=f"{name_}\nwavelength={wavelength}\nrow={y}",
            )
        ).move((0, y))
        c.add_ref(
            sweep(
                partial(
                    connect_grating_couplers,
                    device_spec=None,
                    grating_spec=grating_spec,
                    bend_kwargs=dict(radius=60),
                ),
                pitch=(1e3 / 3, 2e3 / 3),
                sweep=({"bias_gap": (np.arange(3) - 3) * 0.01}, {"bias_tooth": [0, 0.02]}),
                label=f"{name_}_grating\nwavelength={wavelength}\nrow={y}",
            )
        ).move((0, y))

    # Logo and fiducials of the cropped middle row.
    c.add_ref(get_mj(width=150, layer=Layers.label)).move((1e3 / 3, -500))
    c.add_ref(lines_n_gaps(support=-1, length=50, gap=0.6)).rotate(90).move((-1e3 / 3, -450))
    c.add_ref(lines_n_gaps(support=-1, length=50)).rotate(90).move((-1e3 / 3, -555))
    l = -3.5
    for pert in np.arange(3) * 0.1 + 0.2:
        for d_c in [0.25, 0.5]:
            c.add_ref(
                bragg(
                    perturbation=pert,
                    duty_cycle=d_c,
                    length=50,
                    width=0.2,
                    bus_width=0.8,
                    markers=False,
                )
            ).move((-1e3 / 3 - 25, -500 - l * 5))
            l += 1
    return c


def test_dc(name, dc_spec, grating_spec, wavelength):
    """The right 1 x 2 mm of the 2 x 2 mm MZI bias sweep, both rows on ``dc_spec``."""
    name_ = name + "_dc"
    c = gf.Component(name_)
    c.add_ref(qr_outline(name_, (1e3, 2e3)))

    unbalance_length = 120
    bias_widths = np.arange(5) * 0.05 - 0.1
    dev = 0
    for y in (500, -500):
        for x, bias_spacing in ((-300, 0.1), (300, 0.2)):
            for dy, bias_width in zip(np.arange(-2, 3) * 200.0, bias_widths):
                fields = dict(
                    kind="mzi",
                    wavelength=wavelength,
                    unbalance=unbalance_length,
                    dev=dev,
                    bias_width=round(bias_width, 3),
                    bias_spacing=bias_spacing,
                )
                c.add_ref(
                    connect_grating_couplers(
                        device_spec=partial(
                            mzi,
                            coupler_spec=partial(
                                directional_coupler_straight,
                                coupler_spec=dc_spec,
                                bias_width=bias_width,
                                bias_spacing=bias_spacing,
                            ),
                            unbalance_length=unbalance_length,
                            unbalance_width=0.8,
                            arrangement="vertical",
                            distance=150,
                            bend_kwargs=dict(radius=40, taper_length=10, method="ata"),
                        ),
                        grating_spec=grating_spec,
                        ports=("o2", "o3"),
                        bend_kwargs={"radius": 40, "taper_length": 10},
                        label=name_ + "".join(f"\n{k}={v}" for k, v in fields.items()),
                    )
                ).move((x, y + dy))
                dev += 1

        for s in [-1, 1]:
            c.add_ref(
                sweep(
                    partial(
                        connect_grating_couplers,
                        device_spec=None,
                        grating_spec=grating_spec,
                        bend_kwargs=dict(radius=40),
                    ),
                    pitch=(1e3, 1e3 / 6),
                    sweep=(
                        {"bias_tooth": [0.02]},
                        {"bias_gap": (2 * s + np.array([-1, 0])) * 0.01},
                    ),
                    label=f"{name_}\nkind=grating\nwavelength={wavelength}\nrow={y}\ns={s}",
                )
            ).move((0, y + s * 300))
    return c


def tree_chip(name, dc_spec, grating_spec, gap):
    """The 6-layer tree on a 13 x 4 mm chip, with loss and DC patches at one wavelength.

    Parameters
    ----------
    name : str
        Wavelength in nanometers, e.g. ``"1550"``, appended to the tape-out name for the chip,
        its cells and its waveguide-layer label.
    dc_spec : ComponentSpec
        2x2 coupler of the tree's modulators and of the DC patch.
    grating_spec : ComponentSpec
        Grating coupler of the test patches.
    gap : float
        Signal-to-ground gap of the modulators' coplanar electrodes, in microns; the signal is
        ``20 - gap`` wide, so the arms stay 20 microns apart. Also written in the metal1 label.
    """
    chip = f"{tapeout}_{name}"
    wavelength = int(name) / 1e3
    # A coupler whose arm ports leave horizontally is turned out as directional_coupler's are.
    ur = gf.get_component(dc_spec).ports["ur"]
    angle_out = 0 if abs(np.sin(np.deg2rad(ur.orientation))) > 1e-6 else 10
    fin = gf.Component(chip)
    fin.add_ref(gf.components.rectangle(size=(W, H), layer=Layers.outline, centered=True))

    modulator = partial(
        am,
        coupler_spec=dc_spec,
        angle_out=angle_out,
        coplanar_spec=partial(
            coplanar,
            cross_section=partial(get_rf_crosssection, gap=gap, width=20 - gap, ground=20),
            length=8e3,
            sides=None,
            segment_spec=None,
        ),
    )
    tc = tree(
        layers=6,
        length=9e3,
        pitch=50,
        skip=100,
        via_size=8,
        cross_section=electrode,
        side=side,
        modulator_spec=modulator,
    )

    # Center the modulators in x, and the electrodes plus the input U-turn in y; metal2 may overhang.
    u = tc.ports["o1"].bend_towards(90, radius=radius).bend_towards(180, radius=radius)
    m1 = tc.dbbox(gf.get_layer(Layers.metal1))
    t = fin.add_ref(tc).move((-m1.center().x, -(m1.bottom + u.center[1]) / 2))

    # Outputs to 3 um edge couplers at the east facet, 4 um apart; the coupler ends extend by a
    # triangle profile so every S-bend leaves at one angle, steep enough to clear the vernier.
    outputs = [t.ports[f"o{k + 2}"] for k in range(2**6)]
    coupler = edge_coupler(length=1.5e3, width=3, taper_width=outputs[0].width)
    y0 = np.mean([p.center[1] for p in outputs])
    ends = [
        fin.add_ref(coupler)
        .rotate(180)
        .move((W / 2 + coupler.ports["o1"].center[0], y0 + 4 * ((len(outputs) - 1) / 2 - k)))
        .ports["o2"]
        for k in range(len(outputs))
    ]
    span = ends[0].center[0] - outputs[0].center[0]
    dys = [abs(p.center[1] - e.center[1]) for p, e in zip(outputs, ends)]

    def reach(theta, dy):
        return 2 * radius * np.tan(theta / 2) + dy / np.tan(theta)

    theta = np.deg2rad(60)
    assert reach(theta, max(dys)) <= span, "the 60 deg fan does not fit before the couplers"
    for p, e, dy in zip(outputs, ends, dys):
        e = e.extend(round(span - reach(theta, dy), 3), add_to_component=fin)
        connect(p, e, method="ata", radius=radius, add_to_component=fin)

    # Input up and around, over the stack, then down under the corner crosses just before the coupler.
    ec = fin.add_ref(coupler).move((-W / 2 - coupler.ports["o1"].center[0], H / 2 - 325))
    p = t.ports["o1"]
    p = p.bend_towards(90, radius=radius, add_to_component=fin)
    p = p.bend_towards(180, radius=radius, add_to_component=fin)
    y_u = p.center[1]
    p = p.extend_to(x=ec.ports["o2"].center[0] + 2.5 * radius, add_to_component=fin)
    connect(p, ec.ports["o2"], method="ata", radius=radius, add_to_component=fin)

    # Each layer's column out to GSG pads past the U-turn; neighboring columns share ground pads.
    pads = coplanar_pads(width=280, gap=20, cross_section=electrode, style="square")
    for l in range(6):
        p = t.ports[f"rf{l + 1}"]
        y = max(p.center[1], y_u + 60) if side > 0 else p.center[1]
        pad = fin.add_ref(pads).rotate(-90 * side).move((p.center[0], y))
        if y != p.center[1]:
            connect(
                p, pad.ports["rf1"], method="linear", cross_section=electrode, add_to_component=fin
            )

    # Dice crosses inset 1 mm x 200 um from the corners, just above the input coupler; wg-to-metal1
    # verniers 2 mm x 200 um in.
    fin.add_ref(
        marker_caliper_array((W - 2e3, H - 400), layer1=Layers.wg, layer2=None, arm_length=100)
    )
    fin.add_ref(
        marker_caliper_array(
            (W - 4e3, H - 400), layer1=Layers.wg, layer2=Layers.metal1, arm_length=75
        )
    )

    # Chip name on wg and on metal1 under the input line's top run, a Cal between the middle
    # columns, and a Cal either side of the output facet.
    fin.add_ref(text(chip, size=50, layer=Layers.wg)).move((-4e3, y_u - 130))
    metal_label = text(f"{tapeout}_{gap:g}", size=50, justify="right", layer=Layers.metal1)
    fin.add_ref(metal_label).move((4e3, y_u - 130))
    fin.add_ref(get_cal(width=100, layer=Layers.wg)).move((0, 1835))
    fin.add_ref(get_cal(width=100, layer=Layers.wg)).move((W / 2 - 1.5e3, -735))
    fin.add_ref(get_cal(width=100, layer=Layers.wg)).move((W / 2 - 1.5e3, -1500))

    # Test patches in the free corners: loss beside the west turnarounds, DC above the output fan.
    fin.add_ref(test_loss(chip, grating_spec, wavelength)).move((-5e3, 0.5e3))
    fin.add_ref(test_dc(chip, dc_spec, grating_spec, wavelength)).move((5e3, 0.5e3))

    return fin


for name, dc_spec, grating_file, gap in (
    ("1550", directional_coupler, "gc_1550nm_invdes_f300_bw100", 6),
    (
        "1000",
        partial(load_component, invdes_dir, "dc_1064nm_magic_f385_TE"),
        "gc_1000nm_invdes_f250_bw100",
        4,
    ),
):
    fin = tree_chip(name, dc_spec, partial(load_component, invdes_dir, grating_file), gap)
    fin.write_gds(os.path.join(GDS, f"{fin.name}.gds"))
