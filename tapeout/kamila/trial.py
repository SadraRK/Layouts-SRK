import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS
from layout.core.routing import (
    route0,
)
from layout.devices.couplers import (
    directional_coupler,
)
from layout.electrooptics.rf import coplanar

gf.gpdk.PDK.activate()


def eo_coefficient_mzi(length=1e4, pad_pitch=1350):
    c = gf.Component()

    # 1. Create the Active Arm (with Electrode Pads)
    active_arm = c.add_ref(coplanar(length=length, sides=[-1, 1]))

    # 2. Add Splitter and Combiner
    dc_in = c.add_ref(directional_coupler())
    dc_out = c.add_ref(directional_coupler())

    # Position couplers relative to your active arm
    dc_in.move((-length / 2 - 500, 0))
    dc_out.move((length / 2 + 500, 0))

    # 3. Route the Active Arm (e.g., Upper Arm)
    route0(c, dc_in.ports["o3"], active_arm.ports["ul"])
    route0(c, active_arm.ports["ur"], dc_out.ports["o2"])

    # 4. Route the Passive Reference Arm (e.g., Lower Arm, bent away to clear pads)
    # Use bend_south/route0 to pull the lower arm away from the active_arm's RF fields

    return c


chip = gf.Component("TOP")
fname_out = os.path.join(GDS, "trial" + ".gds")
