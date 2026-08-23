"""Regenerate the example files of the ``tests`` PDK.

Produces authentic PDK files exercising every ``layout.components.pdk`` element kind:

* ``taper_1550nm.h5``      -- a photonicspipeline device layout (2D linear taper)
* ``gc_1550nm_analytic.h5`` -- a focusing grating coupler (:class:`FocusingGrating`)
* ``*.json``               -- frozen layout-native components (via ``layout.components.pdk.save``)

The element writers need only photonicspipeline (its ``Device`` and drawing code
import without MEEP). The component writers need gdsfactory (to import the
``layout.components`` modules); if gdsfactory is unavailable, that step is skipped
with a warning, so the elements can still be generated in a bare environment.

Run from any environment with ``photonicspipeline`` (and, for components,
``layout`` + gdsfactory) importable::

    python layout/components/pdk/tests/generate.py
"""

import functools
from pathlib import Path

import numpy as np

from photonicspipeline.core.sims.prop import Device
from photonicspipeline.devices.gratings import FocusingGrating

HERE = Path(__file__).parent          # the tests technology folder


def make_taper_element(path, *, length=30.0, n=12, w0=1.0, w1=2.0, layer="wg"):
    """Write a single-waveguide linear-taper device element via the real ``Device.save``."""
    device = Device.from_parameters({"L": length / n, "a": np.linspace(w0, w1, n)})
    device.save(str(path), layer=layer, wavelength=1.55,
                description="linear taper {}->{} um (fixture)".format(w0, w1))
    print("wrote", path)


def make_grating_element(path):
    """Write a focusing grating coupler element (a small illustrative tooth profile).

    Wavelength matches the ``tests`` technology (1.55 um) so ``load_element``'s
    wavelength cross-check passes.
    """
    teeth = np.column_stack([                                          # [advance_l, tooth_g] per tooth
        np.full(8, 0.60),
        np.linspace(0.40, 0.56, 8),
    ])
    FocusingGrating(
        teeth=teeth, neff_slab=2.0, focus_distance=10.0, wavelength=1.55,
        wg_width=0.8, layer="wg",
    ).save(str(path), name="gc_1550nm_analytic", description="focusing grating coupler (fixture)")
    print("wrote", path)


def make_components():
    """Freeze a couple of layout-native components (needs gdsfactory)."""
    try:
        from layout.components import pdk
        from layout.components.bragg import bragg_ramped_chirped
        from layout.components.couplers import directional_coupler
    except Exception as exc:                                           # pragma: no cover
        print("skipping component specs (layout/gdsfactory unavailable):", exc)
        return

    pdk.save("tests", "bragg_default", bragg_ramped_chirped, overwrite=True)
    pdk.save("tests", "dc_short",
             functools.partial(directional_coupler, length=40.0), overwrite=True)
    print("wrote component specs: bragg_default, dc_short")


if __name__ == "__main__":
    make_taper_element(HERE / "taper_1550nm.h5")
    make_grating_element(HERE / "gc_1550nm_analytic.h5")
    make_components()
    print("done.")
