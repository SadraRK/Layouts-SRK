import numpy as np
from functools import partial

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core import GDS
from layout.core.markers import marker_ebl
from layout.core.routing import route, bend_west, bend_north, bend_south, bend_east, bend_towards, route0, extend
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode, add_coordinate_qrcode, qrcode_array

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

@gf.cell
def grating_tests(array_pitch):
    c = gf.Component()

    N = 33

    pad_pitch = 3e3

    (dx, dy) = array_pitch

    xx = np.arange(-(N/2-.5), (N/2-.5)+1) * dx
    yy = np.arange(-11, 11.1, 1) * dy

    metal_options = [0, -3.7, 5]
    # gap_options = np.arange(.6, 1.15, 0.05)
    gap_options = np.arange(.2, 1.3, 0.1)
    # bias = np.arange(-2.5, 3, 1) * .05
    bias = np.arange(11) * .05
    bias -= np.mean(bias)

    y_total = 22
    y_reduce_etaloning = 11

    for i, x in enumerate(xx):
        for j, y in enumerate(yy):
            dev = "dev " + str(i) + ", " + str(j)

            reduce_etaloning = (j // y_reduce_etaloning) == 0

            if i // 11 == 0:
                dev = c.add_ref(
                    grating_loopback(
                        device_spec=partial(ring_point, gap=gap_options[j % 11]),
                        reduce_etaloning=reduce_etaloning,
                        label=f"{dev}\n\ngrating\nreduce_etaloning={reduce_etaloning}\n\nring\ngap={gap_options[j % 11]:.2f}"
                    )
                )
                dev.move((x, y))
            else:
                dev = c.add_ref(
                    grating_loopback(
                        grating_spec=partial(grating, bias_period=bias[i % 11], bias_gap=bias[j % 11]),
                        device_spec=ring_point,
                        reduce_etaloning=reduce_etaloning,
                        label=f"{dev}\n\ngrating\nreduce_etaloning={reduce_etaloning}\nbias_period={bias[i % 11]:.2f}\nbias_gap={bias[j % 11]:.2f}"
                    )
                )
                dev.move((x, y))

    return c

fnames = [
    os.path.join(GDS, "250302_Steppertest_TestAMPM_4halfcm_v1.gds"),
    os.path.join(GDS, "251118_16xNIRMODv6_Seg_MC_stepperv2.gds")
]

fnames_out = [
    os.path.join(GDS, "250302_Steppertest_TestAMPM_4halfcm_v1_ichr_edit.gds"),
    os.path.join(GDS, "251118_16xNIRMODv6_Seg_MC_stepperv2_ichr_edit.gds")
]

chip_shifts = [
    (0, 0),
    (900, 436.88*8.5 - 500)
]

for i, (fname, fname_out, chip_shift) in enumerate(zip(fnames, fnames_out, chip_shifts)):
    fin = gf.Component("BASE")

    old = gf.import_gds(fname)

    fin.add_ref(old)

    fin.add_ref(
        qrcode_array(
            array_offset=np.array(chip_shift) + (0, 0),
            array_pitch=(2400, 436.88*5),
            array_size=(9, 5),
            pattern_name="DUV_v1",
            layer=Layers.label,
        )
    )

    fin.add_ref(
        grating_tests(
            array_pitch=(600, 436.88)
        )
    ).move(chip_shift)

    # break

    fin.write_gds(fname_out, precision=1e-10)