import numpy as np
from functools import partial
import tqdm

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from layout.core.paths import GDS
from layout.core.asml import ASML_SHAPE_PATTERN, Reticle
from layout.core.diagnostics import feature_size_test
from layout.core.text import text

import gdsfactory as gf

gf.gpdk.PDK.activate()

# Allow duplicate names since we have a lot of repeated structures for testing
gf.config.allow_duplicate_cell_names = True

version = 1
name = __file__.split(os.sep)[-1].split(".")[0] + f".v{version}"
print(name)
fin = gf.Component("TOP")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")
fname_out_compiled = os.path.join(GDS, fname + "_compiled.gds")

shape = (30e3, 20e3)
shape = ASML_SHAPE_PATTERN

# Pattern outline
# fin.add_ref(gf.components.rectangle(size=shape, centered=True, layer=(0, 0)))

patterns = [
    os.path.join(GDS, "2606_tfln", "testinspired.gds"),
    os.path.join(GDS, "2606_tfln", "test3DMC.gds"),
    os.path.join(GDS, "2606_tfln", "testvisiblering.gds"),
    os.path.join(GDS, "2606_tfln", "testmodulator.gds"),
    os.path.join(GDS, "2606_tfln", "testgratingcoupler.gds"),
]
positions = [
    (-5e3, 6e3),
    (5e3, 6e3),
    (10e3, 6e3),
    (1.5e3, 0),
    (0, -6e3)
]

# for pattern, pos in zip(patterns, positions):
#     c = gf.import_gds(pattern)
#     fin.add_ref(c).move(pos)

fin.add_ref(feature_size_test())
fin.add_ref(text("The quick brown fox jumps over the lazy dog 0123456789 !@#$%^&*()_+-=~` ,.;'[]{}:\"<>?")).move((0, -10e3))

# gf.kcl.dbu = 0.0001
Reticle.write_gds(fin, os.path.join(GDS, "2607_yfa_duv.gds"), name="2607_yfa")
# Reticle.write_gds(fin, fname_out_compiled, name=name, compiled=True)