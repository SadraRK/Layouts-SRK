import numpy as np
from functools import partial
import matplotlib.pyplot as plt

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'cavitypipeline')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'cavitypipeline')))

from layout.core.paths import GDS
from layout.core.qrcodes import add_coordinate_qrcode

from layout.core.routing import route0, extend, route, bend_towards

from layout.components.resonators import ring_point
from layout.components.gratings import grating, grating_loopback
from layout.core.text import text
from layout.core.logos import get_harq

from layout.components.cavities import cavity_bank, edge_cavity, get_modified_cavity

from cavitypipeline.cavity import Cavity #, Cavity_Tidy

# from cavitypipeline.TAPEOUT_0326.cavities import Cavity #, Cavity_Tidy
# from cavitypipeline.TAPEOUT_0326.mirrors import construct_mirrors, get_mirror_name, render_mirror

import gdsfactory as gf
gf.gpdk.PDK.activate()

import tidy3d as td

def n_pts_for(diameter, grid=0.001, n_min=8, n_max=128):
    """Vertices needed to render a circle of `diameter` on a `grid` write grid.

    A polygon of n points inscribed in a circle of radius r deviates from it
    by r*(1 - cos(pi/n)). Points beyond the deviation reaching half a grid
    step are quantised onto coordinates the previous point already occupies,
    so they cost file size and DRC runtime while changing no geometry.
    """
    r = np.asarray(diameter, dtype=float) / 2
    n = np.pi / np.arccos(np.clip(1 - (grid / 2) / np.maximum(r, grid), -1, 1))
    return np.clip(np.ceil(n), n_min, n_max).astype(int)


def get_cavity_res_test(holes, width, gaps, name="cavity_test", layer=(1, 0)):
    """
    Parameters
    ----------
    holes : array
        Hole sizes.
    width : float
        Waveguide width.
    gaps : float or array
        Gap between holes. If this is an array, it is meshgridded with
        `holes`, so the single cavity sweeps every hole size once per
        gap value (holes vary fastest).
    name : str, optional
        Name of the cavity.
    layer : tuple, optional
        GDS layer for the cavity.

    Returns
    -------
    (component, x) : the rendered cavity and its hole positions.
    """
    holes1 = holes[holes < width]

    # meshgrid holes against gaps, then flatten into one linear beam
    gaps1 = np.atleast_1d(gaps)
    holes_, gaps_ = np.meshgrid(holes1, gaps1, indexing="ij")
    holes_, gaps_ = holes_.ravel(), gaps_.ravel()

    period = holes_ + gaps_
    period_ = period - np.concatenate(([0], np.diff(period))) / 2
    x = np.cumsum(period_)

    xx = x[::len(gaps1)]

    c = Cavity()
    c.beam_layout["positions"] = x
    c.beam_layout["lattice"] = period
    c.beam_layout["hole_params"] = np.vstack((holes_, holes_)).T
    c.context["width"] = width
    c.context["geometry"] = "ellipse"

    c.n_cells = {
        "N_left_taper":   0,
        "N_left_mirror":  0,
        "N_defect":       len(x),
        "N_right_mirror": 0,
        "N_right_taper":  0,
    }

    return c.render_gdsfactory(
        name=name, layer=layer, label_layer=(1, 1)
    ), xx


if __name__ == "__main__":
    # Setup
    name = __file__.split(os.sep)[-1].split(".")[0]
    print(name)

    fname = os.path.join(GDS, f"{name}.gds")

    fin = gf.Component("TOP")
    # Cavities

    # layer 2 with datatype 1

    # for s in [1, -1]:
    #     fin.add_ref(wg).move((0, s*y))

    designs = ["s1", "s2", "3"]

    for i, design in enumerate(designs):
        fin.add_ref(
            cavity_bank(
                cavity_spec=partial(
                    get_modified_cavity,
                    class_name=design,
                ),
                edge_mapping_spec=partial(
                    edge_cavity,
                    waveguide_x=70
                ),
                layer=(2, 1),
                center_markers=i==1,
            )
        ).rotate(90).move((50 + i*100, 140))

    # X
    I = np.arange(6)
    X = I * 10 + 10
    W = [.3, .4, .5, .6, .7, .8]

    # Y
    J = np.arange(18)
    Y = J * 10 + 15
    G = J * .02

    # Test 45 um long?
    dh = .02
    H = np.arange(dh, .4+dh, dh)

    layer = (2, 1)
    z = 100

    for i, x, w in zip(I, X, W):
        # for j, y, g in zip(J, Y, G):
            j = 0
            jj = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[j % 26]
            code = f"w={w:.2f}"

            cav, xx = get_cavity_res_test(
                H, w, G, name=code, layer=layer # {name}
            )
            tg = 3.
            tl = .5
            tw = 0.2
            iii = 0
            jjj = 0
            for xxx in xx:
                for s in [-1,]:
                    cav.add_polygon(
                        [
                            [xxx-tw/2, s*(tg)],
                            [xxx+tw/2, s*(tg)],
                            [xxx+tw/2, s*(tg+tl)],
                            [xxx-tw/2, s*(tg+tl)]
                        ],
                        layer=layer
                    )
                    if iii % 2 == 0:
                        cav.add_ref(
                            text(str(jjj), size=2, layer=layer, justify="center")
                        ).move((xxx, -6))
                        jjj += 1
                    iii += 1

            fin.add_ref(cav).move((float(z), float(x)))

            # convert to alpha labels for readability

            fin.add_ref(
                text(code, size=2, layer=layer, justify="center")
            # ).move((float(x + xx[-1])+1, float(y)-4))
            ).move((z-10, float(x)-1))

    # Chip outline
    fin.add_ref(
        gf.components.rectangle(size=(300, 200), layer=(0,0))
    ).move((0, 0))


    # Labels and logos
    fin.add_ref(
        get_harq(width=15, layer=(2, 1))
    ).move((50, 50))

    fin.add_ref(
        text(name, size=2, layer=(2, 1), justify="center")
    ).move((50, 40))


    gf.kcl.dbu = 0.001    # 1 nm precision required by PDK
    fin.write_gds(fname)