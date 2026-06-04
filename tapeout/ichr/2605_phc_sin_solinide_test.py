import numpy as np
from functools import partial
import matplotlib.pyplot as plt

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'cavitypipeline')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'cavitypipeline')))

from layout.core.qrcodes import add_coordinate_qrcode

from layout.core.routing import route0, extend, route, bend_towards

from layout.components.resonators import ring_point
from layout.components.gratings import grating, test_grating

from cavitypipeline.cavity import Cavity #, Cavity_Tidy

# from cavitypipeline.TAPEOUT_0326.cavities import Cavity #, Cavity_Tidy
# from cavitypipeline.TAPEOUT_0326.mirrors import construct_mirrors, get_mirror_name, render_mirror

import gdsfactory as gf
gf.gpdk.PDK.activate()

import tidy3d as td

def get_cavity_test(H, w, g, name="cavity_test", layer=(1, 0)):
    c = Cavity() #mirrors=construct_mirrors())

    H1 = H[H < w]

    # print(H)

    period = H1 + g
    period_ = period - np.concatenate(([0], np.diff(period))) / 2
    x = np.cumsum(period_)

    # print(H1)
    # print(period)

    c.beam_layout["positions"] = x
    c.beam_layout["lattice"] = period
    c.beam_layout["hole_params"] = np.vstack((H1, H1)).T
    c.context["width"] = w

    # name += f"_h{np.max(H1):.2f}"

    # c.generate_path()

    # c.path["position"] = x

    return c.render_gdsfactory(name=name, layer=layer, label_layer=(1,1)), x


if __name__ == "__main__":
    # Setup
    name = __file__.split("/")[-1].split(".")[0]
    print(name)

    fname = os.path.join(os.path.dirname(__file__), '..', '..', 'gds', f"{name}.gds")

    fin = gf.Component("TOP")
    # Cavities

    # layer 2 with datatype 1

    # for s in [1, -1]:
    #     fin.add_ref(wg).move((0, s*y))

    # X
    I = np.arange(6)
    X = np.arange(6) * 50 + 10
    W = np.arange(6) * .05 + .2

    # Y
    J = np.arange(18)
    Y = np.arange(18) * 10 + 15
    G = np.arange(18) * .01

    # Test 45 um long?
    dh = .01
    H = np.arange(dh, .4+dh, dh)

    layer = (2, 1)

    for i, x, w in zip(I, X, W):
        for j, y, g in zip(J, Y, G):
            jj = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[j % 26]
            code = f"{i}{jj}"

            cav, xx = get_cavity_test(
                H, w, g, name=f"{code}_w{w:.2f}_g{g:.2f}", layer=layer # {name}
            )
            tg = 3.
            tl = 1
            tw = 0.2
            for xxx in xx[::10]:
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

            fin.add_ref(cav).move((float(x), float(y)))

            # convert to alpha labels for readability

            fin.add_ref(
                gf.components.text(code, size=1, layer=layer)
            ).move((float(x + xx[-1])+1, float(y)-4))

    fin.add_ref(
        gf.components.rectangle(size=(300, 200), layer=(0,0))
    ).move((0, 0))


    gf.kcl.dbu = 0.001    # 1 nm precision required by PDK
    fin.write_gds(fname)