"""
Tiled modulators: :func:`tilable` is one device, :func:`tile` repeats it on a turned grid.

Two masks per entry of ``VARIANTS``, each with its own grating, coupler and grid pitch:
the amplitude modulator in ``2612_tiled_<variant>_am.gds`` and the phase modulator in
``2612_tiled_<variant>_pm.gds``. Each also gets a test tiling, ``..._tile.gds``.
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np

from layout.core import GDS, start_tapeout
from layout.core.layers import Layers
from layout.core.logos import get_cal
from layout.core.routing import bend_euler, connect
from layout.pdk import load_component

name = start_tapeout(__file__)

HEIGHT = 16
# Keyword arguments of tilable for each wavelength, with those of the amplitude modulator alone
# under "am".
VARIANTS = {
    "780": {
        "grating_spec": partial(
            load_component, "ln300/etch150/cladSiO2", "gc_780nm_invdes_f200_w6000"
        ),
        "pitch": 200,
        "height": HEIGHT,
        "length": 1.9e3,
        "am": {
            "coupler_spec": partial(
                load_component, "ln300/etch150/cladSiO2", "dc_780nm_magic_f292_TE"
            ),
            "length": 1.85e3,
        },
    },
    "1550": {
        "grating_spec": partial(
            load_component, "ln600/etch300/cladSiO2", "gc_1550nm_invdes_f300_bw100"
        ),
        "pitch": 400,
        "height": 28,
        "length": 4.3e3,
        "width": 2,
        "metal_width": 4,
        "metal_gap": 4,
        "metal_gap_nowaveguide": 2,
        "routing_space": 350,
        "taper_length": 100,
        "radius": 30,
        "scale": 2,
        "am": {
            "coupler_spec": partial(
                load_component, "ln600/etch300/cladSiO2", "dc_1550nm_magic_f547_TE"
            ),
        },
    },
}


def grid_angle(pitch, height=HEIGHT):
    """Turn of a square ``pitch`` grid, in radians, that steps ``height`` microns up per diagonal."""
    return np.arctan(height / (pitch * np.sqrt(2))) + np.pi / 4


@gf.cell
def tile(device_spec, pitch=200, angle=None, copies=(8, 8)):
    """Unturned copies of a device on a square ``pitch`` grid turned by ``angle`` about the origin.

    Parameters
    ----------
    pitch : float
        Grid pitch, in microns; each cell also gets a square outline of this side, turned with
        the grid, about the device origin.
    angle : float or None
        Turn of the grid, in radians; ``None`` takes :func:`grid_angle` of ``pitch``.
    copies : (int, int)
        Number of copies along the two grid axes.
    """
    angle = grid_angle(pitch) if angle is None else angle
    pitch = (pitch, pitch)
    c = gf.Component()
    device = device_spec()
    outline = gf.components.rectangle(size=pitch, centered=True, layer=Layers.outline)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for i in range(-copies[0], copies[0]):
        for j in range(-copies[1], copies[1]):
            x, y = np.round(turn @ (i * pitch[0], j * pitch[1]), 3)
            c.add_ref(device).move((x, y))
            c.add_ref_off_grid(outline).rotate(np.degrees(angle)).move((x, y))
    c.insert_vinsts()  # the outlines turn with the grid, off grid
    return c


@gf.cell
def tilable(
    grating_spec=VARIANTS["780"]["grating_spec"],
    coupler_spec=None,
    pitch=200,
    height=HEIGHT,
    length=1.9e3,
    width=1.5,
    metal_width=2,
    metal_gap=3,
    metal_gap_nowaveguide=1,
    routing_space=175,
    taper_length=50,
    radius=15,
    scale=1,
    grating_angle=None,
    output_angle=None,
):
    r"""Phase modulator, a guide out along one electrode gap and back along the other, or with
    ``coupler_spec`` an amplitude modulator, a Michelson interferometer with one arm per gap.

    The east grating sits at the origin and the west grating at :math:`(-\sqrt{2}\,P/2, 0)`,
    :math:`P` being ``pitch``, turned about the origin by ``output_angle``. Four electrodes,
    numbered 1 to 4 from the bottom and centered on y = 0, run from x = ``routing_space`` for
    ``length``; under them the guide runs in the gaps between electrodes 1 and 2 and between
    3 and 4, tapered at each end to the grating port width.

    Parameters
    ----------
    coupler_spec : callable or None
        2x2 PDK coupler, :func:`load_component` of a ``dc`` element. One coupler joins both
        gratings to both gaps, and a second, cropped at its S-bend inflections and its east
        ports joined in one loop, mirrors both gaps at their far end. ``None`` joins the
        far ends of the two gaps in that loop instead.
    pitch : float
        Pitch of the :func:`tile` grid the device is drawn for, in microns.
    height : float
        Step of that grid per diagonal, in microns, as in :func:`grid_angle`.
    length : float
        Electrode length and the length of each gap guide, tapers included, in microns.
    width : float
        Guide width in the electrode gaps between the tapers, in microns.
    metal_width, metal_gap : float
        Electrode width and the gap between electrodes that holds a guide, in microns.
    metal_gap_nowaveguide : float
        Gap between electrodes 2 and 3, which holds no guide, in microns.
    routing_space : float
        Start of the electrodes and guides in x, in microns.
    taper_length : float
        Length of each taper between the grating port width and ``width``, in microns.
    radius : float
        Bend radius of every route, in microns.
    scale : float
        Factor on the fixed lengths of the routing and marks: the waypoints, the guide spacing
        beside the east grating, the grating taper and the logo.
    grating_angle : float or None
        Turn of both gratings, in radians; the west grating faces 90 degrees clockwise of the
        east one. ``None`` takes 5 degrees short of the normal to the :func:`grid_angle`.
    output_angle : float or None
        Turn of the west grating, port and position together, about the origin, in radians.
        ``None`` takes the tilt of the :func:`grid_angle` off 45 degrees.
    """
    angle = grid_angle(pitch, height)
    grating_angle = np.pi / 2 - angle - np.radians(5) if grating_angle is None else grating_angle
    output_angle = angle - np.pi / 4 if output_angle is None else output_angle
    c = gf.Component()
    grating = grating_spec(adiabat=5 * scale)
    c.add_ref(get_cal(layer=Layers.wg, width=10 * scale)).move((25 * scale, 10 * scale))

    east = c.add_ref_off_grid(grating).rotate(np.degrees(grating_angle) + 45 - 180)
    west = c.add_ref_off_grid(grating).rotate(np.degrees(grating_angle) - 45 - 180)
    west.move((-np.sqrt(2) * pitch / 2, 0)).rotate(np.degrees(output_angle), center=(0, 0))
    for side, ref in (("east", east), ("west", west)):
        origin = ref.dcplx_trans.disp
        c.add_label(side, (origin.x, origin.y), layer=(Layers.wg[0], 1))

    gaps = (metal_gap, metal_gap_nowaveguide, metal_gap)
    lows = np.cumsum([0.0, *(metal_width + gap for gap in gaps)])
    lows -= (lows[-1] + metal_width) / 2
    electrode = gf.components.rectangle(size=(length, metal_width), layer=Layers.metal1)
    for low in lows:
        c.add_ref(electrode).move((routing_space, low))

    xs = gf.cross_section.cross_section(width=width, layer=Layers.wg)
    narrow = east.ports["o1"].width
    taper = gf.components.taper(taper_length, width1=narrow, width2=width, cross_section=xs)
    guide = gf.Component()
    start = guide.add_ref(taper)
    middle = guide.add_ref(gf.components.straight(length - 2 * taper_length, cross_section=xs))
    middle.connect("o1", start.ports["o2"])
    end = guide.add_ref(taper)
    end.connect("o2", middle.ports["o2"])
    guide.add_port("o1", port=start.ports["o1"])
    guide.add_port("o2", port=end.ports["o1"])
    lower, upper = (
        c.add_ref(guide).move((routing_space, lows[k] + metal_width + metal_gap / 2))
        for k in (0, 2)
    )

    R = radius
    bend = partial(bend_euler, p=0.2)
    route = partial(
        connect, method="circular", bend=bend, radius=R, taper_length=None, add_to_component=c
    )

    # East grating toward the lower guide at p1; west grating toward the upper at p4, by way of
    # p2 and p3; with a coupler, the coupler's west ports stand in for p1 and p4.
    e = east.ports["o1"].bend_east(add_to_component=c, bend=bend, radius=R)
    w = west.ports["o1"].bend_east(add_to_component=c, bend=bend, radius=R)
    l1, u1 = lower.ports["o1"], upper.ports["o1"]
    l2, u2 = lower.ports["o2"], upper.ports["o2"]
    p = 3 * scale
    p1 = l1.copy(center=(l1.center[0] - 75 * scale, l1.center[1] - 2 * scale))
    p2 = p1.copy(center=(p1.center[0] - 200 * scale, p1.center[1]))
    p3 = e.copy(center=(e.center[0], e.center[1] + p))
    if coupler_spec is None:
        p4 = p1.copy(center=(p1.center[0] + 5 * scale, p1.center[1] + p))
        route(p1.flipped(), l1)
        route(p4.flipped(), u1)
    else:
        coupler = c.add_ref(coupler_spec())
        coupler.move(np.subtract(p1.center, coupler.ports["o1"].center))
        p1, p4 = coupler.ports["o1"], coupler.ports["o2"]
        route(coupler.ports["o4"], l1)
        route(coupler.ports["o3"], u1)
    route(e, p1)
    route(w, p2)
    p2 = p2.flipped().extend(east.dxmin - 20 * scale - p2.center[0], add_to_component=c)
    route(p2, p3.flipped())
    route(p3, p4)

    # Far-end bulb: each port turns onto one R2 off their midline, joined by one route; with a
    # coupler, the bulb closes the coupler's east ports into a Sagnac loop mirror.
    if coupler_spec is not None:
        coupler = c.add_ref(coupler_spec(crop=0.5))
        west = np.add(coupler.ports["o1"].center, coupler.ports["o2"].center) / 2
        middle = (l2.center[1] + u2.center[1]) / 2
        coupler.move(np.subtract((l2.center[0] + R, middle), west))
        route(l2, coupler.ports["o1"])
        route(u2, coupler.ports["o2"])
        l2, u2 = coupler.ports["o4"], coupler.ports["o3"]
    x = l2.center[0] + 1.75 * R
    middle = (l2.center[1] + u2.center[1]) / 2
    R2 = height / 2 - scale
    l3 = l2.copy(center=(x, middle - 2 * R + R2), orientation=0)
    u3 = u2.copy(center=(x, middle + R2), orientation=0)
    route(l2, l3.flipped())
    route(l3, u3, method="ata")
    route(u3.flipped(), u2)
    c.insert_vinsts()  # the gratings sit at any angle, off grid
    return c


for variant, kwargs in VARIANTS.items():
    shared = {key: value for key, value in kwargs.items() if key != "am"}
    for kind, extra in (("am", kwargs["am"]), ("pm", {})):
        device = partial(tilable, **{**shared, **extra})
        fin = gf.Component(f"{name}_{variant}_{kind}")
        fin.add_ref(device())
        fin.write_gds(os.path.join(GDS, f"{name}_{variant}_{kind}.gds"))

        test = gf.Component(f"{name}_{variant}_{kind}_tile")
        test.add_ref(
            tile(
                device,
                pitch=kwargs["pitch"],
                angle=grid_angle(kwargs["pitch"], kwargs["height"]),
            )
        )
        test.write_gds(os.path.join(GDS, f"{name}_{variant}_{kind}_tile.gds"))
