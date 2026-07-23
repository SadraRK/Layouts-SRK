import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from functools import partial
import numpy as np

import tqdm
import gdsfactory as gf

from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.components.resonators import ring_point
from layout.components.gratings import grating, test_grating

from layout.superconducting.resonators import stub, resonator, resonator_coupled

gf.gpdk.PDK.activate()

fin = gf.Component("TOP")

fin.add_ref(
    resonator_coupled()
)

fin.write_gds("gds/2607_duv_harq.gds")