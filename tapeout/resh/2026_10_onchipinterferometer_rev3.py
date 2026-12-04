from pathlib import Path
import os
import numpy as np
import gdsfactory as gf
from functools import partial
from layout.coupling.tapered import tapered_fiber_3d, tapered_fiber_coupler, tapered_fiber_linear
from layout.pdk import load_component
from layout.core.layers import Layers
from layout.devices.couplers import directional_coupler, crossing
from layout.nonlinear.ppln import ppln_electrode
from layout.core.routing import connect, connect_circular
from layout.core.markers import marker_cross, marker_dicing, marker_ebl
from layout.core.text import text
from layout.devices.interferometers import mzi
# from layout.components.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_crosssection

# ==========================================================================================================================
# Setup
# ==========================================================================================================================
FNAME = os.path.splitext(os.path.basename(__file__))[0]
PRECISION = 1e-10

gf.gpdk.PDK.activate()

export = gf.Component(FNAME)

# 2.5 was changed to 3 last minute, still called 2.5 in the name
param_list = [
    [16, 1520, "mc-2"],
    [16, 1550, "mc-2"],
    [16, 1580, "mc-2"],
    [16, 1520, "mc-2.5"],
    [16, 1550, "mc-2.5"],
    [16, 1580, "mc-2.5"],
    [20, 1520, "mc-2"],
    [20, 1550, "mc-2"],
    [20, 1580, "mc-2"],
    [20, 1520, "mc-2.5"],
    [20, 1550, "mc-2.5"],
    [20, 1580, "mc-2.5"],
]

param_list2 = [
    [18, 1520, "taper-nl"],
    [18, 1550, "taper-nl"],
    [18, 1580, "taper-nl"],
    [18, 1520, "taper-l30"],
    [18, 1550, "taper-l30"],
    [18, 1580, "taper-l30"],
    [18, 1520, "taper-l40"],
    [18, 1550, "taper-l40"],
    [18, 1580, "taper-l40"],
    [18, 1520, "taper-l50"],
    [18, 1550, "taper-l50"],
    [18, 1580, "taper-l50"],
]

# ==========================================================================================================================
# Parameters
# ==========================================================================================================================
CHIP_SIZEX = 2.8e4  # e4 is cm (3 cm max)
CHIP_SIZEY = 1.8e4  # e4 is cm (2 cm max, previously used 1.3e4)
MARKER_OFFSET = 150

WG_WIDTH = 0.8
DEFAULT_BEND = 250

FACET_PITCH = 250
TAPERED_FIBER_FACET_PITCH = 210  # Output port spacing for tapered-fiber devices only.
FACET_WIDTH = 3
FACET_HANG = 1000
# Increase this (in microns) to move tapered-fiber devices farther inboard
# than the minimum inset needed to contain the glue spots.
TAPER_FIBER_EXTRA_INSET = 1000
FACET_TAPER = 200
TETHER_SIDE = 1  # -1 routes above the fiber; +1 routes below it.
TETHER_GLUE_CLEARANCE = 100  # Gap from the 3 um tether edge to the glue circles.
TETHER_RETURN_BEND_RADIUS = 400  # Return bend radius, in microns.
LINEAR_TETHER_BEND_END_WIDTH = 0.6
INPUT_YOFF = 1000
INPUT_BEND_GAP = 100

DEVA_YOFF = 2250
DEVB_YOFF = 10750
# Vertical spacing for the DevB test and fiber-array rows, in microns.

MC_TAPER_LENGTH = 200
MC_BOX_REGION_OFFSET = 50
MC_BOX_REGION_WIDTH = 31

BS_MZI_LENGTH = 1000

PPLN_WIDTH = 2
PPLN_MIN_TAPER = 200
PPLN_LENGTH = 16000  # 16 mm from Tushar's paper

HEATER_WIDTH = 7
HEATER_GAP = 3
HEATER_PAD_BOX = 125

TEXT_XOFFSET = 20
TEXT_YOFFSET = 25


# ==========================================================================================================================
# Utility components
# ==========================================================================================================================
def make_heater_pad(name=None, orient="lu"):
    cs = gf.CrossSection(
        sections=[
            gf.Section(width=HEATER_WIDTH, offset=0, layer=Layers.heater, port_names=("o1", "o2"))
        ]
    )
    HEATER_BUMP = 50
    HEATER_RADIUS = 10

    c = gf.Component()

    points = []
    if orient == "ru":
        points = [
            (0, -HEATER_WIDTH / 2),
            (HEATER_PAD_BOX + HEATER_BUMP, -HEATER_WIDTH / 2),
            (HEATER_PAD_BOX + HEATER_BUMP, HEATER_PAD_BOX - HEATER_WIDTH / 2),
            (HEATER_BUMP, HEATER_PAD_BOX - HEATER_WIDTH / 2),
            (HEATER_BUMP / 4, HEATER_WIDTH - HEATER_WIDTH / 2),
        ]
    elif orient == "lu":
        points = [
            (0, -HEATER_WIDTH / 2),
            (-(HEATER_PAD_BOX + HEATER_BUMP), -HEATER_WIDTH / 2),
            (-(HEATER_PAD_BOX + HEATER_BUMP), HEATER_PAD_BOX - HEATER_WIDTH / 2),
            (-(HEATER_BUMP), HEATER_PAD_BOX - HEATER_WIDTH / 2),
            (-(HEATER_BUMP / 4), HEATER_WIDTH - HEATER_WIDTH / 2),
        ]
    elif orient == "rd":
        points = [
            (0, +HEATER_WIDTH / 2),
            (HEATER_PAD_BOX + HEATER_BUMP, +HEATER_WIDTH / 2),
            (HEATER_PAD_BOX + HEATER_BUMP, -HEATER_PAD_BOX + HEATER_WIDTH / 2),
            (HEATER_BUMP, -HEATER_PAD_BOX + HEATER_WIDTH / 2),
            (HEATER_BUMP / 4, -HEATER_WIDTH + HEATER_WIDTH / 2),
        ]
    elif orient == "ld":
        points = [
            (0, +HEATER_WIDTH / 2),
            (-(HEATER_PAD_BOX + HEATER_BUMP), +HEATER_WIDTH / 2),
            (-(HEATER_PAD_BOX + HEATER_BUMP), -HEATER_PAD_BOX + HEATER_WIDTH / 2),
            (-(HEATER_BUMP), -HEATER_PAD_BOX + HEATER_WIDTH / 2),
            (-(HEATER_BUMP / 4), -HEATER_WIDTH + HEATER_WIDTH / 2),
        ]

    pad = gf.Component()
    cnt = gf.Component()
    # tmp.add_polygon(points, layer=Layers.heater)

    # for p in tmp.get_polygons()[Layers.heater]:
    #     p_round = p.to_simple_polygon().round_corners(rinner=0, router=0, n=64,)
    #     c.add_polygon(list(p_round.each_point()), layer=Layers.heater)

    p = gf.kdb.DPolygon(points)
    p_round = p.round_corners(rinner=HEATER_RADIUS, router=HEATER_RADIUS, n=64)
    rounded_points = [(pt.x, pt.y) for pt in p_round.each_point_hull()]

    pad.add_polygon(rounded_points, layer=Layers.heater)
    ref = None
    if orient[0] == "r":
        ref = cnt.add_ref(gf.components.straight(length=HEATER_BUMP, cross_section=cs)).move(
            (0, HEATER_WIDTH / 2 - HEATER_WIDTH / 2)
        )
    else:
        ref = (
            cnt.add_ref(gf.components.straight(length=HEATER_BUMP, cross_section=cs))
            .rotate(180)
            .move((0, HEATER_WIDTH / 2 - HEATER_WIDTH / 2))
        )

    c.add_ref(
        gf.boolean(
            A=pad,
            B=cnt,
            operation="or",
            layer=Layers.heater,
            layer1=Layers.heater,
            layer2=Layers.heater,
        )
    )
    c.add_port("o1", port=ref.ports["o1"])

    return c


def make_heater(x1, x2, y):
    cs = gf.CrossSection(
        sections=[
            gf.Section(width=HEATER_WIDTH, offset=0, layer=Layers.heater, port_names=("o1", "o2"))
        ]
    )

    c = gf.Component()

    heater = c.add_ref(gf.components.straight(length=x2 - x1, cross_section=cs)).move((x1, y))

    c.add_port("o1", port=heater.ports["o1"])
    c.add_port("o2", port=heater.ports["o2"])

    c.add_ref(make_heater_pad(orient="lu")).move((heater.ports["o1"].dcenter))
    c.add_ref(make_heater_pad(orient="ru")).move((heater.ports["o2"].dcenter))

    return c


def make_wg_ppln(name=None, l=1e4, qpm=1560):
    cs = gf.CrossSection(
        sections=[gf.Section(width=PPLN_WIDTH, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )

    c = gf.Component(name)

    ppln_meta = dict(
        width=PPLN_WIDTH,
        cladding="SiO2",
        thicknness=0.4,
        etch=0.2,
        lambda1=qpm,
        lambda2=qpm,
        order=1,
    )

    wg = c.add_ref(gf.components.straight(length=l, cross_section=cs))
    electrodes = c.add_ref(ppln_electrode(range_x=(0, l), name=name, label_text=ppln_meta))
    heater = c.add_ref(
        make_heater(
            wg.ports["o1"].dcenter[0],
            wg.ports["o2"].dcenter[0],
            PPLN_WIDTH / 2 + HEATER_WIDTH / 2 + HEATER_GAP,
        )
    )

    c.add_port("o1", port=wg.ports["o1"])
    c.add_port("o2", port=wg.ports["o2"])

    return c


import klayout.db as kdb

_component_from_gds_tracker = 0


def component_from_gds(fname):
    global _component_from_gds_tracker
    layout = kdb.Layout()
    layout.read(fname)

    top = layout.top_cell()
    top.flatten(True)
    top.name = f"{_component_from_gds_tracker}"
    _component_from_gds_tracker += 1

    temp_path = "/tmp/flat.gds"
    layout.write(temp_path)

    return gf.import_gds(temp_path)


# ==========================================================================================================================
# Couplers
# ==========================================================================================================================
def make_taper_facet(
    x, y, edge_width, inner_width, taper_length, orientation, facet_hang=FACET_HANG
):
    cs = gf.CrossSection(
        sections=[gf.Section(width=FACET_WIDTH, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )

    dev = gf.Component()
    facet = (
        dev.add_ref(
            gf.components.taper(
                length=taper_length,
                width1=edge_width,
                width2=inner_width,
                port=None,
                layer=Layers.wg,
            )
        )
        .rotate(orientation)
        .move((x, y))
    )
    hang = (
        dev.add_ref(gf.components.straight(length=facet_hang, cross_section=cs))
        .rotate(orientation)
        .move(
            (
                x - facet_hang * np.cos(orientation * np.pi / 180),
                y - facet_hang * np.sin(orientation * np.pi / 180),
            )
        )
    )

    dev.add_port("o1", port=facet.ports["o2"])

    return dev


def make_mc(x, y, edge_width, inner_width, taper_length, orientation):
    cs = gf.CrossSection(
        sections=[gf.Section(width=edge_width, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )

    dev = gf.Component()
    facet = (
        dev.add_ref(
            gf.components.taper(
                length=taper_length,
                width1=inner_width,
                width2=inner_width,
                port=None,
                layer=Layers.wg,
            )
        )
        .rotate(orientation)
        .move((x, y))
    )
    # hang = dev.add_ref(gf.components.straight(length=FACET_HANG, cross_section=cs)).rotate(orientation).move((x-FACET_HANG*np.cos(orientation*np.pi/180),y-FACET_HANG*np.sin(orientation*np.pi/180)))
    # box_region = dev.add_ref(gf.components.rectangle((MC_TAPER_LENGTH + FACET_HANG + MC_BOX_REGION_OFFSET, MC_BOX_REGION_WIDTH), layer=Layers.mc2)).rotate(orientation).move(facet.ports['o2'].dcenter).move((MC_TAPER_LENGTH + FACET_HANG, MC_BOX_REGION_WIDTH / 2))

    file = ""
    if edge_width == 0.2:
        file = "layout/coupling/mc_gds/261112_LN400_3DMC_facet_tip200_adiabatic_taper100_m15.gds"
    elif edge_width == 0.3:
        file = "layout/coupling/mc_gds/261112_LN400_3DMC_facet_tip300_adiabatic_taper100_m15.gds"
    converter = (
        dev.add_ref(component_from_gds(file))
        .rotate(90)
        .move(facet.ports["o2"].dcenter)
        .move((600, 0))
    )

    dev.add_port("o1", port=facet.ports["o2"])

    return dev


def make_tapered_fiber(x, y, taper_type="200:NIR:NL", orientation=0, tether_side=None):
    """Place a 200 nm tapered-fiber coupler and return its tether parallel to the fiber."""
    if tether_side is None:
        tether_side = TETHER_SIDE
    tapers = {
        "200:NIR:NL": partial(
            load_component,
            "taperedfiber/ln200",
            "tf_1550nm_f384_TE_fabtol",
        ),
        # Hand-drawn linear tapers; each tapers over its full length.
        "200:NIR:L30": partial(
            tapered_fiber_linear,
            width1=0.85,
            width2=0.2,
            length=30,
        ),
        "200:NIR:L40": partial(
            tapered_fiber_linear,
            width1=0.85,
            width2=0.2,
            length=40,
        ),
        "200:NIR:L50": partial(
            tapered_fiber_linear,
            width1=0.85,
            width2=0.2,
            length=50,
        ),
    }
    if taper_type not in tapers:
        raise ValueError(
            f"Unknown tapered-fiber recipe {taper_type!r}; choose from {tuple(tapers)}"
        )

    linear_bend_kwargs = (
        {"output_bend_end_width": LINEAR_TETHER_BEND_END_WIDTH}
        if not taper_type.endswith(":NL")
        else {}
    )

    suspension_window_offset = 0
    coupler = partial(
        tapered_fiber_coupler,
        taper_spec=partial(tapered_fiber_3d, taper_spec=tapers[taper_type]),
        bend_side=tether_side,
        **linear_bend_kwargs,
        draw_logos=True,
        label=taper_type,
        suspension_window_offset=suspension_window_offset,
    )
    c = gf.Component()
    coupler_component = coupler()
    # Shift only as far inboard as needed to keep the complete glue circles
    # inside the chip, using their actual bounds from the coupler geometry.
    xmin, xmax, ymin, ymax = coupler_component.info["glue_spot_bbox"]
    glue_corners = np.array([[xmin, ymin], [xmin, ymax], [xmax, ymin], [xmax, ymax]])
    theta = np.radians(orientation)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    local_o1 = np.asarray(coupler_component.ports["o1"].center)
    world_glue_corners = (glue_corners - local_o1) @ rotation.T + np.array([x, y])
    chip_edge_x = np.sign(np.cos(theta)) * CHIP_SIZEX / 2
    if np.cos(theta) > 0:
        output_inset = max(0, world_glue_corners[:, 0].max() - chip_edge_x)
    elif np.cos(theta) < 0:
        output_inset = max(0, chip_edge_x - world_glue_corners[:, 0].min())
    else:
        output_inset = 0
    output_inset += TAPER_FIBER_EXTRA_INSET

    target_x = x - np.sign(np.cos(theta)) * output_inset
    # Extend the layer-14 suspension window to the same longitudinal endpoint
    # as the output waveguide facet. The alignment mark is the window's origin.
    facet_direction = np.radians(orientation)
    facet_axis = np.array([np.cos(facet_direction), np.sin(facet_direction)])
    facet_edge_x = np.sign(facet_axis[0]) * CHIP_SIZEX / 2
    facet_end = np.array([facet_edge_x, y]) + FACET_HANG * facet_axis
    window_start_local = np.array([-suspension_window_offset, 0.0])
    window_start_world = np.array([target_x, y]) + rotation @ (window_start_local - local_o1)
    suspension_window_length = max(0.0, float(np.dot(facet_end - window_start_world, facet_axis)))
    coupler_component = coupler(suspension_window_length=suspension_window_length)
    ref = c.add_ref(coupler_component).rotate(orientation)
    dx = target_x - ref.ports["o1"].center[0]
    dy = y - ref.ports["o1"].center[1]
    ref.move((dx, dy))
    # Carry the angled tether just far enough to pass the 200 um glue circles,
    # then return parallel to the fiber. The taper starts after the bend.
    tether = ref.ports["o2"]
    required_clearance = 10 + TETHER_GLUE_CLEARANCE + FACET_WIDTH / 2
    return_bend_drop = TETHER_RETURN_BEND_RADIUS * (1 - np.cos(np.radians(30)))
    lead_length = max(
        0,
        2 * (required_clearance + tether_side * (tether.center[1] - y) - return_bend_drop),
    )
    tether = tether.extend(lead_length, add_to_component=c)
    tether = tether.bend_by(
        30 * tether_side,
        radius=TETHER_RETURN_BEND_RADIUS,
        add_to_component=c,
    )
    tether = tether.extend(FACET_TAPER, new_width=FACET_WIDTH, add_to_component=c)
    # Match the outer end of the horn/MC overhang, even when the tapered-fiber
    # assembly is moved farther into the chip to keep its glue circles inboard.
    remaining_facet_length = np.dot(
        facet_end - np.asarray(tether.center),
        [np.cos(facet_direction), np.sin(facet_direction)],
    )
    facet = tether.extend(remaining_facet_length, new_width=FACET_WIDTH, add_to_component=c)
    c.add_port("o1", port=ref.ports["o1"])
    c.add_port("facet", port=facet)
    c.info["output_inset"] = output_inset
    return c


# ==========================================================================================================================
# Device definition
# ==========================================================================================================================
def makedev_fiberarray(
    name=None, y=0, input_xbump=0, ppln_l=PPLN_LENGTH, ppln_qpm=1560, coupler="horn"
):
    cs = gf.CrossSection(
        sections=[gf.Section(width=WG_WIDTH, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )
    cs2 = gf.CrossSection(
        sections=[gf.Section(width=2, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )
    BENDY_THING = FACET_PITCH

    c = gf.Component(name)

    # Setup inputs and outputs
    c_out1 = None
    c_out2 = None
    tapered_fiber_inset = None
    if coupler == "horn":
        c_out1 = c.add_ref(
            make_taper_facet(CHIP_SIZEX / 2, y, FACET_WIDTH, WG_WIDTH, FACET_TAPER, 180)
        )
        c_out2 = c.add_ref(
            make_taper_facet(
                CHIP_SIZEX / 2, y - FACET_PITCH, FACET_WIDTH, WG_WIDTH, FACET_TAPER, 180
            )
        )
    elif coupler == "mc-2":
        c_out1 = c.add_ref(make_mc(CHIP_SIZEX / 2, y, 0.2, WG_WIDTH, MC_TAPER_LENGTH, 180))
        c_out2 = c.add_ref(
            make_mc(CHIP_SIZEX / 2, y - FACET_PITCH, 0.2, WG_WIDTH, MC_TAPER_LENGTH, 180)
        )
    elif coupler == "mc-2.5":
        c_out1 = c.add_ref(make_mc(CHIP_SIZEX / 2, y, 0.3, WG_WIDTH, MC_TAPER_LENGTH, 180))
        c_out2 = c.add_ref(
            make_mc(CHIP_SIZEX / 2, y - FACET_PITCH, 0.3, WG_WIDTH, MC_TAPER_LENGTH, 180)
        )
    elif (
        "taper" in coupler
    ):  # This might not be possible for the interferometer due to setup difficulties
        taper_type = ""
        if coupler == "taper-nl":
            taper_type = "200:NIR:NL"
        if coupler == "taper-l30":
            taper_type = "200:NIR:L30"
        if coupler == "taper-l40":
            taper_type = "200:NIR:L40"
        if coupler == "taper-l50":
            taper_type = "200:NIR:L50"
        tapered_fiber_facet_pitch = TAPERED_FIBER_FACET_PITCH
        tapered_fiber_top = make_tapered_fiber(
            CHIP_SIZEX / 2 - MC_TAPER_LENGTH,
            y,
            taper_type=taper_type,
            orientation=0,
            tether_side=-TETHER_SIDE,
        )
        tapered_fiber_bottom = make_tapered_fiber(
            CHIP_SIZEX / 2 - MC_TAPER_LENGTH,
            y - tapered_fiber_facet_pitch,
            taper_type=taper_type,
            orientation=0,
            tether_side=TETHER_SIDE,
        )
        tapered_fiber_inset = max(
            tapered_fiber_top.info["output_inset"],
            tapered_fiber_bottom.info["output_inset"],
        )
        c_out1 = c.add_ref(tapered_fiber_top)
        c_out2 = c.add_ref(tapered_fiber_bottom)
    c_in1 = c.add_ref(
        make_taper_facet(-CHIP_SIZEX / 2, y + INPUT_YOFF, FACET_WIDTH, WG_WIDTH, FACET_TAPER, 0)
    )
    c_in2 = c.add_ref(
        make_taper_facet(
            -CHIP_SIZEX / 2, y + INPUT_YOFF - FACET_PITCH, FACET_WIDTH, WG_WIDTH, FACET_TAPER, 0
        )
    )

    cnt_in11 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .move(c_in1.ports["o1"].dcenter)
        .move((1 + INPUT_BEND_GAP + input_xbump, 0))
    )
    connect(c_in1.ports["o1"], cnt_in11.ports["o1"], add_to_component=c)
    cnt_in12 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move(cnt_in11.ports["o2"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in11.ports["o2"], cnt_in12.ports["o1"], add_to_component=c)
    cnt_in13 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move((cnt_in12.ports["o1"].dcenter[0], y + BENDY_THING))
    )
    connect(cnt_in12.ports["o2"], cnt_in13.ports["o1"], add_to_component=c)
    cnt_in14 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs))
        .move(cnt_in13.ports["o1"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in13.ports["o2"], cnt_in14.ports["o1"], add_to_component=c)
    cnt_in15 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs2))
        .move(cnt_in14.ports["o1"].dcenter)
        .move((FACET_TAPER, 0))
    )
    connect(cnt_in14.ports["o2"], cnt_in15.ports["o1"], add_to_component=c)

    cnt_in21 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .move(c_in2.ports["o1"].dcenter)
        .move((1 + input_xbump, 0))
    )
    connect(c_in2.ports["o1"], cnt_in21.ports["o1"], add_to_component=c)
    cnt_in22 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move(cnt_in21.ports["o2"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in21.ports["o2"], cnt_in22.ports["o1"], add_to_component=c)
    cnt_in23 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move((cnt_in22.ports["o1"].dcenter[0], y - FACET_PITCH + BENDY_THING))
    )
    connect(cnt_in22.ports["o2"], cnt_in23.ports["o1"], add_to_component=c)
    cnt_in24 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs))
        .move(cnt_in23.ports["o1"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in23.ports["o2"], cnt_in24.ports["o1"], add_to_component=c)
    cnt_in25 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs2))
        .move(cnt_in24.ports["o1"].dcenter)
        .move((FACET_PITCH, 0))
    )
    connect(cnt_in24.ports["o2"], cnt_in25.ports["o1"], add_to_component=c)

    in1 = cnt_in15.ports["o2"]
    in2 = cnt_in25.ports["o2"]
    out1 = c_out1.ports["o1"]
    out2 = c_out2.ports["o1"]

    BS_CONNECTOR_OFFSET = 500
    bs_dc = partial(load_component, "ln400/etch200/cladSiO2", "dc_1550nm_TE_bw100")
    bs = c.add_ref(
        mzi(
            arrangement="horizontal",
            unbalance_length=0,
            coupler_spec=bs_dc,
            distance=BS_MZI_LENGTH,
            heater_width=HEATER_WIDTH,
            heater_offset=HEATER_GAP,
        )
    )
    bs.move(c_out1.ports["o1"].dcenter).move((-BS_MZI_LENGTH - 500, -FACET_PITCH / 2))
    bs_center = (
        c_out1.ports["o1"].dcenter[0] - BS_MZI_LENGTH - 500,
        c_out1.ports["o1"].dcenter[1] - FACET_PITCH / 2,
    )
    c.add_ref(make_heater_pad(orient="lu")).move((bs.ports["e1"].dcenter))
    c.add_ref(make_heater_pad(orient="ru")).move((bs.ports["e2"].dcenter))
    c.add_ref(make_heater_pad(orient="ld")).move((bs.ports["e3"].dcenter))
    c.add_ref(make_heater_pad(orient="rd")).move((bs.ports["e4"].dcenter))

    c.add_ref(connect_circular(bs.ports["o3"], out1))
    c.add_ref(connect_circular(bs.ports["o4"], out2))
    cnt_bsin11 = c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs)).move(
        (bs.ports["o2"].dcenter[0] - BS_CONNECTOR_OFFSET, y)
    )
    c.add_ref(connect_circular(cnt_bsin11.ports["o2"], bs.ports["o2"]))
    cnt_bsin12 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs2))
        .move(cnt_bsin11.dcenter)
        .move((-FACET_TAPER, 0))
    )
    connect(cnt_bsin12.ports["o2"], cnt_bsin11.ports["o1"], add_to_component=c)
    cnt_bsin21 = c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs)).move(
        (bs.ports["o1"].dcenter[0] - BS_CONNECTOR_OFFSET, y - FACET_PITCH)
    )
    c.add_ref(connect_circular(cnt_bsin21.ports["o2"], bs.ports["o1"]))
    cnt_bsin22 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs2))
        .move(cnt_bsin21.dcenter)
        .move((-FACET_TAPER, 0))
    )
    connect(cnt_bsin22.ports["o2"], cnt_bsin21.ports["o1"], add_to_component=c)

    bs_in1 = cnt_bsin12.ports["o1"]
    bs_in2 = cnt_bsin22.ports["o1"]

    # PPLN
    # ppln = c.add_ref(make_wg_ppln(name+'_ppln1', l=ppln_l)).move(in1.dcenter).move((PPLN_MIN_TAPER,0))
    # connect(in1, ppln.ports['o1'], add_to_component=c)
    # connect(ppln.ports['o2'], bs_in1, add_to_component=c)

    ppln = (
        c.add_ref(make_wg_ppln(name + "_ppln1", l=ppln_l, qpm=ppln_qpm))
        .move(bs_in2.dcenter)
        .move((-PPLN_MIN_TAPER - ppln_l - 1, 0))
    )
    connect(in2, ppln.ports["o1"], add_to_component=c, taper_length=PPLN_MIN_TAPER)
    connect(ppln.ports["o2"], bs_in2, add_to_component=c, taper_length=PPLN_MIN_TAPER)

    # LO
    connect(in1, bs_in1, add_to_component=c)

    # Labels
    c.add_ref(text(name + " PPLN IN %")).move(
        (-CHIP_SIZEX / 2 + TEXT_XOFFSET, y + INPUT_YOFF + TEXT_YOFFSET)
    )
    c.add_ref(text(name + " LO IN %")).move(
        (-CHIP_SIZEX / 2 + TEXT_XOFFSET, y + INPUT_YOFF - FACET_PITCH + TEXT_YOFFSET)
    )
    if "taper" in coupler:
        bottom_output_label_y = c_out2.ports["facet"].dcenter[1] - TEXT_YOFFSET
        top_output_label_y = c_out1.ports["facet"].dcenter[1] - TEXT_YOFFSET
    else:
        bottom_output_label_y = y - TEXT_YOFFSET - FACET_PITCH
        top_output_label_y = y - TEXT_YOFFSET
    c.add_ref(text(name + " OUT BOTTOM %")).rotate(180).move(
        (CHIP_SIZEX / 2 - TEXT_XOFFSET, bottom_output_label_y)
    )
    c.add_ref(text(name + " OUT TOP %")).rotate(180).move(
        (CHIP_SIZEX / 2 - TEXT_XOFFSET, top_output_label_y)
    )

    return c


def makedev_pplntaper(name=None, y=0, input_xbump=0, ppln_l=PPLN_LENGTH, ppln_qpm=1560):
    cs = gf.CrossSection(
        sections=[gf.Section(width=WG_WIDTH, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )
    cs2 = gf.CrossSection(
        sections=[gf.Section(width=2, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )
    BENDY_THING = FACET_PITCH

    c = gf.Component(name)

    # Setup inputs and outputs
    c_out2 = c.add_ref(
        make_taper_facet(CHIP_SIZEX / 2, y - FACET_PITCH, FACET_WIDTH, WG_WIDTH, FACET_TAPER, 180)
    )
    c_in2 = c.add_ref(
        make_taper_facet(
            -CHIP_SIZEX / 2, y + INPUT_YOFF - FACET_PITCH, FACET_WIDTH, WG_WIDTH, FACET_TAPER, 0
        )
    )

    cnt_in21 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .move(c_in2.ports["o1"].dcenter)
        .move((1 + input_xbump, 0))
    )
    connect(c_in2.ports["o1"], cnt_in21.ports["o1"], add_to_component=c)
    cnt_in22 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move(cnt_in21.ports["o2"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in21.ports["o2"], cnt_in22.ports["o1"], add_to_component=c)
    cnt_in23 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move((cnt_in22.ports["o1"].dcenter[0], y - FACET_PITCH + BENDY_THING))
    )
    connect(cnt_in22.ports["o2"], cnt_in23.ports["o1"], add_to_component=c)
    cnt_in24 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs))
        .move(cnt_in23.ports["o1"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in23.ports["o2"], cnt_in24.ports["o1"], add_to_component=c)
    cnt_in25 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs))
        .move(cnt_in24.ports["o1"].dcenter)
        .move((FACET_PITCH, 0))
    )
    connect(cnt_in24.ports["o2"], cnt_in25.ports["o1"], add_to_component=c)
    cnt_in26 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs2))
        .move(cnt_in25.ports["o1"].dcenter)
        .move((FACET_TAPER, 0))
    )
    connect(cnt_in25.ports["o2"], cnt_in26.ports["o1"], add_to_component=c)

    in2 = cnt_in26.ports["o2"]
    out2 = c_out2.ports["o1"]

    # PPLN
    ppln = (
        c.add_ref(make_wg_ppln(name + "_ppln1", l=ppln_l, qpm=ppln_qpm))
        .move(out2.dcenter)
        .move((-PPLN_MIN_TAPER - ppln_l - 1, 0))
    )
    connect(in2, ppln.ports["o1"], add_to_component=c, taper_length=PPLN_MIN_TAPER)
    connect(ppln.ports["o2"], out2, add_to_component=c, taper_length=PPLN_MIN_TAPER)

    # Labels
    c.add_ref(text(name + " IN %")).move(
        (-CHIP_SIZEX / 2 + TEXT_XOFFSET, y + INPUT_YOFF - FACET_PITCH + TEXT_YOFFSET)
    )
    c.add_ref(text(name + " OUT %")).rotate(180).move(
        (CHIP_SIZEX / 2 - TEXT_XOFFSET, y - TEXT_YOFFSET - FACET_PITCH)
    )

    return c


def makedev_testppln(name=None, y=0, input_xbump=0, ppln_l=PPLN_LENGTH, ppln_qpm=1560):
    cs = gf.CrossSection(
        sections=[gf.Section(width=WG_WIDTH, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )
    cs2 = gf.CrossSection(
        sections=[gf.Section(width=2, offset=0, layer=Layers.wg, port_names=("o1", "o2"))]
    )
    BENDY_THING = FACET_PITCH

    c = gf.Component(name)

    # Setup inputs and outputs
    c_out2 = c.add_ref(
        make_taper_facet(CHIP_SIZEX / 2, y - FACET_PITCH, FACET_WIDTH, 2, FACET_TAPER, 180)
    )
    c_in2 = c.add_ref(
        make_taper_facet(
            -CHIP_SIZEX / 2, y + INPUT_YOFF - FACET_PITCH, FACET_WIDTH, WG_WIDTH, FACET_TAPER, 0
        )
    )

    cnt_in21 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .move(c_in2.ports["o1"].dcenter)
        .move((1 + input_xbump, 0))
    )
    connect(c_in2.ports["o1"], cnt_in21.ports["o1"], add_to_component=c)
    cnt_in22 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move(cnt_in21.ports["o2"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in21.ports["o2"], cnt_in22.ports["o1"], add_to_component=c)
    cnt_in23 = (
        c.add_ref(gf.components.straight(length=WG_WIDTH, cross_section=cs))
        .rotate(-90)
        .move((cnt_in22.ports["o1"].dcenter[0], y - FACET_PITCH + BENDY_THING))
    )
    connect(cnt_in22.ports["o2"], cnt_in23.ports["o1"], add_to_component=c)
    cnt_in24 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs))
        .move(cnt_in23.ports["o1"].dcenter)
        .move((BENDY_THING, -BENDY_THING))
    )
    connect(cnt_in23.ports["o2"], cnt_in24.ports["o1"], add_to_component=c)
    cnt_in25 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs))
        .move(cnt_in24.ports["o1"].dcenter)
        .move((FACET_PITCH, 0))
    )
    connect(cnt_in24.ports["o2"], cnt_in25.ports["o1"], add_to_component=c)
    cnt_in26 = (
        c.add_ref(gf.components.straight(length=1, cross_section=cs2))
        .move(cnt_in25.ports["o1"].dcenter)
        .move((FACET_TAPER, 0))
    )
    connect(cnt_in25.ports["o2"], cnt_in26.ports["o1"], add_to_component=c)

    in2 = cnt_in26.ports["o2"]
    out2 = c_out2.ports["o1"]

    # PPLN
    ppln = (
        c.add_ref(make_wg_ppln(name + "_ppln1", l=ppln_l, qpm=ppln_qpm))
        .move(out2.dcenter)
        .move((-PPLN_MIN_TAPER - ppln_l - 1, 0))
    )
    connect(in2, ppln.ports["o1"], add_to_component=c, taper_length=PPLN_MIN_TAPER)
    connect(ppln.ports["o2"], out2, add_to_component=c, taper_length=PPLN_MIN_TAPER)

    # Labels
    c.add_ref(text(name + " IN %")).move(
        (-CHIP_SIZEX / 2 + TEXT_XOFFSET, y + INPUT_YOFF - FACET_PITCH + TEXT_YOFFSET)
    )
    c.add_ref(text(name + " OUT %")).rotate(180).move(
        (CHIP_SIZEX / 2 - TEXT_XOFFSET, y - TEXT_YOFFSET - FACET_PITCH)
    )

    return c


# ==========================================================================================================================
# Chip, markers, grating tests, etc.
# ==========================================================================================================================
chip = export.add_ref(gf.c.rectangle(size=(CHIP_SIZEX, CHIP_SIZEY), centered=True, layer=(0, 0)))

dice_markers = export.add_ref(
    marker_dicing(chip_shape=(CHIP_SIZEX + 150 * 2, CHIP_SIZEY), facet_length=FACET_HANG)
)
ebl_markers = export.add_ref(marker_ebl(chip_shape=(CHIP_SIZEX + 150 * 2, CHIP_SIZEY)))
inner_dice_marker1 = export.add_ref(marker_cross(arm_width=2, label="d2", layer=Layers.wg)).move(
    (-CHIP_SIZEX / 2, -100)
)
inner_dice_marker2 = export.add_ref(marker_cross(arm_width=2, label="d2", layer=Layers.wg)).move(
    (CHIP_SIZEX / 2, -100)
)

loss = export.add_ref(
    gf.import_gds("gds/2610_loss.gds").rotate(90).move((0, CHIP_SIZEY / 2 - 1250))
)

# ==========================================================================================================================
# Build devices
# ==========================================================================================================================
dev_y_init = CHIP_SIZEY / 2 - DEVA_YOFF
# Sweep main devices
dev_y = dev_y_init
for i in range(len(param_list)):
    test = export.add_ref(
        makedev_testppln(
            f"testA-{i}",
            y=dev_y,
            input_xbump=(len(param_list) - 1 - i) * (3 * INPUT_BEND_GAP) + 2 * INPUT_BEND_GAP,
            ppln_l=param_list[i][0] * 1e3,
            ppln_qpm=param_list[i][1],
        )
    )
    dev_y -= 2 * FACET_PITCH - 150
    if "taper" in param_list[i][2]:
        dev_y -= 60
    dev = export.add_ref(
        makedev_fiberarray(
            f"devA-{i}",
            y=dev_y,
            input_xbump=(len(param_list) - 1 - i) * 3 * INPUT_BEND_GAP,
            ppln_l=param_list[i][0] * 1e3,
            ppln_qpm=param_list[i][1],
            coupler=param_list[i][2],
        )
    )
    dev_y -= 2 * FACET_PITCH - 326

dev_y_init = CHIP_SIZEY / 2 - DEVB_YOFF
# Place four test waveguides first, then all 12 taper-array sweep devices.
dev_y = dev_y_init
for i, test_params in enumerate(param_list2[:4]):
    test = export.add_ref(
        makedev_testppln(
            f"testB-{i}",
            y=dev_y,
            input_xbump=(3 - i) * (3 * INPUT_BEND_GAP) + 2 * INPUT_BEND_GAP + 4000,
            ppln_l=test_params[0] * 1e3,
            ppln_qpm=test_params[1],
        )
    )
    dev_y -= 275

dev_y -= 250  # Gap between the test-waveguide and array blocks.
for i, params in enumerate(param_list2):
    dev = export.add_ref(
        makedev_fiberarray(
            f"devB-{i}",
            y=dev_y,
            input_xbump=(len(param_list2) - 1 - i) * 3 * INPUT_BEND_GAP,
            ppln_l=param_list2[i][0] * 1e3,
            ppln_qpm=param_list2[i][1],
            coupler=param_list2[i][2],
        )
    )
    dev_y -= 475

# ==========================================================================================================================
# Export gds
# ==========================================================================================================================
out_dir = Path("out")
out_dir.mkdir(exist_ok=True)  # Create directory if it doesn't exist

out_path = out_dir / f"{FNAME}.gds"

export.write_gds(out_path)

print(f"Created GDS at {out_path.resolve()}")
