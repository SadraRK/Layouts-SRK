#!/usr/bin/env python
"""Visual stress-render for ``layout.core.routing`` (a dev tool, not a test).

Builds ``routing_test_array`` grids for several width/radius/separation
policies, renders each to PNG (gdsfactory's klayout-based ``Component.plot``),
renders close-up tiles for tricky angle combos, and writes one combined stress
GDS.  Reuses the visual-test cell builders and failure-classification helpers
that live in ``tests.core.test_routing`` so the render sees exactly the routes
the pytest suite exercises.

Run from the repo root::

    python -m tests.core.render_routing            # arrays + closeups + GDS
    python -m tests.core.render_routing --no-arrays  # skip the array PNGs

Outputs land under ``<repo>/result`` (an untracked scratch directory).
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import gdsfactory as gf
gf.gpdk.PDK.activate()

import layout.core  # noqa: F401  (installs the routing methods on gf.Port)
from layout.core.layers import Layers
from tests.core.test_routing import (
    routing_test_tile, routing_test_array, ROUTING_STRATEGIES,
    count_outline_boxes, EXPECTED_FAIL_LAYER, UNEXPECTED_FAIL_LAYER,
    CROSSING_LAYER,
)

RESULT = REPO / "result"
RENDER_DIR = RESULT / "renders"

FINE_ANGLES = tuple(np.arange(0.0, 360.0, 30.0))

# (name, array kwargs) -- each exercises a different policy/regime.
CONFIGS = [
    ("default", dict(separation=200.0)),
    ("fine30", dict(separation=200.0, angles1=FINE_ANGLES, angles2=FINE_ANGLES,
                    pitch=700.0)),
    ("tight_sep60", dict(separation=60.0)),
    ("radius250", dict(separation=200.0, routing_radius=250.0, pitch=1400.0)),
    ("width_taper", dict(separation=400.0, width1=0.5, width2=2.0, pitch=900.0)),
    ("taper_curve", dict(separation=400.0, width1=0.5, width2=2.0,
                         taper_length=None, pitch=900.0)),
    ("bend_width", dict(separation=400.0, width=2.0, bend_width=0.8,
                        taper_length=50.0, pitch=900.0)),
    ("routing_width", dict(separation=600.0, width=0.5, routing_width=3.0,
                           pitch=1000.0)),
]

# Close-up combos rendered per strategy at higher zoom.
CLOSEUPS = [
    ("facing", 0.0, 180.0),
    ("back_to_back", 180.0, 0.0),
    ("same_dir", 0.0, 0.0),
    ("right_angle", 0.0, 90.0),
    ("hairpin", 90.0, 90.0),
    ("oblique", 45.0, 315.0),
]


def render(comp, path, w=2000, h=2000):
    fig = comp.plot(return_fig=True, show_labels=False, show_ruler=True,
                    pixel_buffer_options={"width": w, "height": h})
    fig.savefig(path)
    plt.close(fig)


def main():
    render_arrays = "--no-arrays" not in sys.argv
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    n_tiles_of = lambda kw: (len(kw.get("angles1", [0] * 8))
                             * len(kw.get("angles2", [0] * 8)))

    top = gf.Component(name="routing_stress_top")
    with open(RESULT / "array_summary.txt", "w") as summary:
        y = 0.0
        for name, kw in CONFIGS:
            row = gf.Component(name=f"stress_row_{name}")
            x = 0.0
            for strategy in ROUTING_STRATEGIES:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    arr = routing_test_array(strategy=strategy, **kw)
                n_exp = count_outline_boxes(arr, EXPECTED_FAIL_LAYER)
                n_unexp = count_outline_boxes(arr, UNEXPECTED_FAIL_LAYER)
                n_cross = count_outline_boxes(arr, CROSSING_LAYER)
                n = n_tiles_of(kw)
                line = (f"{name:14s} {strategy:9s}: ok={n - n_exp - n_unexp:3d}/{n}"
                        f"  expected_fail={n_exp:3d}  UNEXPECTED_fail={n_unexp:3d}"
                        f"  self_crossing={n_cross:3d}")
                print(line)
                summary.write(line + "\n")
                summary.flush()
                ref = row.add_ref(arr)
                bb = ref.dbbox()
                ref.movex(x - bb.left)
                x += (bb.right - bb.left) + 800.0
                if render_arrays:
                    png = RENDER_DIR / f"arr_{name}_{strategy}.png"
                    render(arr, png)
                    print(f"rendered {png}")

            rref = top.add_ref(row)
            bb = rref.dbbox()
            rref.move((-bb.left, y - bb.bottom))
            lbl = top.add_ref(gf.components.text(
                text=name, size=200.0, layer=Layers.label, justify="left"))
            lbl.move((0.0, y + (bb.top - bb.bottom) + 100.0))
            y += (bb.top - bb.bottom) + 800.0
            print(f"config {name} done")

    gds_path = RESULT / "routing_stress_test.gds"
    top.write_gds(gds_path)
    print(f"wrote {gds_path}")

    # Close-up tiles per strategy (default policy, sep=200).
    for strategy in ROUTING_STRATEGIES:
        for cname, a1, a2 in CLOSEUPS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = routing_test_tile(strategy=strategy, angle1=a1, angle2=a2,
                                      separation=200.0)
            render(t, RENDER_DIR / f"tile_{strategy}_{cname}.png", w=1200, h=1200)
    print("closeups done")


if __name__ == "__main__":
    main()
