import numpy as np
from functools import partial

import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from layout.core import GDS
from layout.core.text import text
from layout.core.markers import marker_ebl, marker_ebl2, marker_square_array, marker_cross_array
from layout.core.routing import route0, connect  # extend/bend_*/flipped are gf.Port methods
from layout.core.ports import Port  # factory: Port(center, orientation, ...), resolves layer tuples
from layout.core.logos import get_cal, get_mj
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode, add_coordinate_qrcode

from layout.electrooptics.rf import coplanar, coplanar_pads, coplanar_waveguide, get_rf_crosssection
from layout.devices.bragg import bragg_ramped_chirped, dispersive_element
from layout.devices.couplers import (
    crossing,
    y_junction,
    directional_coupler,
    directional_coupler_straight,
    crossing_tapered,
)
from layout.devices.interferometers import unbalance_fsr
from layout.electrooptics.modulators import am_pm_pm, pm_pm, am_bent, recycler, am, am_cascaded
from layout.electrooptics.weaving import pm_pm_trap, q_switch, am_bent_qswitch_test
from layout.resonators.racetracks import racetrack
from layout.resonators.rings import ring_point
from layout.coupling.grating import grating, grating_loopback
from layout.devices.coiled import coiled, width_profile

import gdsfactory as gf

gf.gpdk.PDK.activate()
gf.kcl.dbu = 0.0001  # 0.1 nm

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

fin = gf.Component(name)

fin.add_ref(
    am(
        coplanar_spec=partial(
            coplanar_waveguide,
            length=10e3,
            segment_spec=None,
        )
    )
).move((0, 3e3))
fin.add_ref(am()).move((0, 1e3))
fin.add_ref(am_cascaded()).move((0, -1e3))

# fin.flatten()
fin.show()
fin.write_gds(os.path.join(GDS, name + ".gds"))
