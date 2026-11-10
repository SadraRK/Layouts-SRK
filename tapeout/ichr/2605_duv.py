import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from functools import partial

import gdsfactory as gf
import numpy as np
import tqdm

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.coupling.grating import grating, grating_loopback
from layout.resonators.rings import ring_point

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)


@gf.cell
def grating_tests(array_pitch, xshift=0):
    c = gf.Component()

    (dx, dy) = array_pitch

    # Columns
    M = 7
    N = 3 * M

    # Rows
    MM = 5

    xx = np.arange(-(N / 2 - 0.5), (N / 2 - 0.5) + 1) * dx
    yy = np.arange(-MM, MM + 0.1, 1) * dy

    # metal_options = [0, -3.7, 5]
    # gap_options = np.arange(.6, 1.15, 0.05)
    # gap_options = np.arange(.2, 1.3, 0.1)
    gap_options = np.arange(0.6, 1.1, 0.1)
    # bias = np.arange(-2.5, 3, 1) * .05
    bias = np.arange(M) * 0.05
    bias -= np.mean(bias)
    bias2 = np.arange(MM) * 0.05
    bias2 -= np.mean(bias2)

    y_reduce_etaloning = MM

    for i, x in tqdm.tqdm(enumerate(xx), total=len(xx)):
        for j, y in enumerate(yy):
            dev = "dev " + str(i) + ", " + str(j)

            reduce_etaloning = (j // y_reduce_etaloning) == 0

            bias_period = bias[i % M]
            bias_gap = bias2[j % MM]
            gap = gap_options[j % MM]

            if i // M == 0:
                # Devices with rings.
                dev = c.add_ref(
                    grating_loopback(
                        grating_spec=partial(grating, bias_period=bias_period),
                        device_spec=partial(ring_point, gap=gap),
                        reduce_etaloning=reduce_etaloning,
                        label=f"{dev}\n\ngrating\nreduce_etaloning={reduce_etaloning}\nbias_period={bias_period:.2f}\n\nring\ngap={gap:.2f}",
                    )
                )
                dev.move((x + xshift, y))
            else:
                # Make the grating-only more compact
                xshift0 = (i - M) * 390 - xshift + 100
                dev = c.add_ref(
                    grating_loopback(
                        grating_spec=partial(grating, bias_period=bias_period, bias_gap=bias_gap),
                        device_spec=None,
                        reduce_etaloning=reduce_etaloning,
                        label=f"{dev}\n\ngrating\nreduce_etaloning={reduce_etaloning}\nbias_period={bias_period:.2f}\nbias_gap={bias_gap:.2f}",
                    )
                )
                dev.move((x - xshift0, y))

    return c


gf.gpdk.PDK.activate()

fin = gf.Component("BASE")

fin.add_ref(
    qrcode_array(
        array_offset=(0, 0),
        array_pitch=(600 * 6, 350 * 2),
        array_shape=(3, 6),
        pattern_name="DUV_v1",
        layer=Layers.label,
    )
)

fin.add_ref(
    grating_tests(
        array_pitch=(600, 350),
        xshift=1200 * 2,
    )
)

fin.write_gds(os.path.join(GDS, "2605_duv_qr.gds"))
