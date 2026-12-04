import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import importlib
from functools import partial

import gdsfactory as gf

from layout.acoustics.phononics import (
    jack_tether_large,
    jack_tether_large_doubled,
    jack_tether_small,
    jack_tether_small_doubled,
    phononic_shield,
    phononic_test,
)
from layout.core import GDS, start_tapeout
from layout.core.layers import Layers
from layout.core.text import text
from layout.superconducting.resonators import resonator_coupled

# PnC-shielded resonator pairs for 2610_harq_duv_phc.py, one per tether design and pitch of
# the straight runs, built as 2608_harq_duv_sc.py builds its PnC patterns, and the strip of
# straight shield tests beside them.
sc = importlib.import_module("2608_harq_duv_sc")

start_tapeout(__file__)

TETHERS = {
    "S": jack_tether_small,
    "SD": jack_tether_small_doubled,
    "L": jack_tether_large,
    "LD": jack_tether_large_doubled,
}
PITCHES = (2, 20)
BEND_PITCH = 2


def shielded(device, tether_spec, pitch, str_tether):
    """``device``'s resonator shielded by ``tether_spec``, ``pitch`` on straights."""
    base = sc.device_resonator(device)  # sets the device's slab width
    shield = partial(phononic_shield, tether_spec=tether_spec, slab_width=device["slab_width_um"])
    straight = partial(shield, pitch=pitch)
    return partial(
        base,
        phononic_shield_spec=straight,
        phononic_shield_coupler_spec=straight,
        phononic_shield_bend_spec=partial(shield, pitch=BEND_PITCH),
        str_tether=str_tether,
    )


# The longest pair, as in 2608_harq_duv_sc.py. Each pattern is named P{pitch}um{tether} and
# labeled P={pitch}um{tether}: the pitch of the straight runs, then S or L for the small or
# large tether, D when doubled.
narrow, wide = sc.device_pairs(sc.load_devices())[-1]
for tether, tether_spec in TETHERS.items():
    for pitch in PITCHES:
        code = f"P{pitch:02d}um{tether}"
        dev = sc.resonator_pair_chip(
            *(
                partial(
                    resonator_coupled,
                    resonator_spec=shielded(d, tether_spec, pitch, f"P={pitch:g}um{tether}"),
                )
                for d in (narrow, wide)
            )
        )
        dev.write_gds(os.path.join(GDS, f"2610_harq_duv_PnC_{code}.gds"))


# Test strip: two columns per tether, one at each plate pitch, swept over the tether bias
# (every edge moved in or out) and then over nominal pitches either side of the plate's.
# The bias stops at -50 nm, where the small tether's 0.2 um beam is down to 0.1 um.
# 14 mm wide, so its corners stay well inside the reticle's circular bound.
BIASES = (-0.05, -0.025, 0, 0.025, 0.05, 0.075, 0.1)
TEST_COLUMNS = {
    2: [(2, b) for b in BIASES] + [(p, 0) for p in (1.5, 3, 5)],
    20: [(20, b) for b in BIASES] + [(p, 0) for p in (10, 50, 100)],
}
TEST_LENGTH = 1300


def pnc_tests():
    """14 x 1 mm strip of straight shields: each jack tether by ``TEST_COLUMNS``."""
    c = gf.Component("2610_harq_duv_pnc_tests")
    c.add_ref(gf.components.rectangle(size=(14e3, 1e3), centered=True, layer=Layers.outline))
    columns = [(t, spec, rows) for t, spec in TETHERS.items() for rows in TEST_COLUMNS.values()]
    for column, (tether, tether_spec, rows) in enumerate(columns):
        x = (column - (len(columns) - 1) / 2) * 1750 + 120  # centers the strip, labels left
        for row, (pitch, bias) in enumerate(rows):
            y = (row - (len(rows) - 1) / 2) * 80
            code = f"P={pitch:g}um{tether}" + (f"{1000 * bias:+.0f}nm" if bias else "")
            shield = partial(
                phononic_shield,
                tether_spec=partial(tether_spec, _dilate=bias),
                pitch=pitch,
            )
            c.add_ref(phononic_test(TEST_LENGTH, phononic_shield_spec=shield)).move((x, y))
            c.add_label(code, position=(x, y), layer=(Layers.label[0], 1))
            label = text(code, size=20, justify="right", layer=Layers.wg_doubleetch)
            c.add_ref(label).move((x - TEST_LENGTH / 2 - 30, y - 10))
    return c


pnc_tests().write_gds(os.path.join(GDS, "2610_harq_duv_PnC_tests.gds"))
