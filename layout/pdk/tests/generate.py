"""
Regenerate the example files of the ``tests`` PDK.

Produces authentic PDK files exercising every ``layout.pdk`` element kind:

* ``taper_1550nm.h5``      -- a photonicspipeline device layout (2D linear taper)
* ``gc_1550nm_analytic.h5`` -- a focusing grating coupler (:class:`FocusingGrating`)
* ``tech.json``            -- the technology the elements are filed under
* ``*.json``               -- frozen layout-native components (via ``layout.pdk.save``)

The element writers need only photonicspipeline (its ``Device`` and drawing code
import without MEEP). The component writers need gdsfactory (to import the
``layout.devices`` modules); if they fail to import, that step is skipped with a
printed note, so the elements can still be generated in a bare environment.

Run from any environment with ``photonicspipeline`` (and, for components,
``layout`` + gdsfactory) importable::

    python layout/pdk/tests/generate.py
"""

import functools
import json
from pathlib import Path

import numpy as np
from photonicspipeline.core.sims.prop import Device
from photonicspipeline.devices.gratings import FocusingGrating

HERE = Path(__file__).parent  # the tests technology folder


def make_tech(path):
    """Write the technology the elements are filed under, declaring their wavelength."""
    path.write_text(
        json.dumps(
            {
                "__schema__": "layout.pdk.tech/1",
                "name": "tests",
                "stack": {
                    "film_material": "LN",
                    "film_thickness": 0.6,
                    "etch_depth": 0.3,
                    "slab_thickness": 0.3,
                    "sidewall_angle": 0.0,
                    "cladding_material": "SiO2",
                    "cladding_thickness": 2.0,
                    "box_thickness": 4.7,
                    "substrate_material": "SiO2",
                },
                "layers": ["wg", "grating"],
                "wavelengths": {
                    "1550nm": {
                        "design": {
                            "single_mode_width": {"wg": 0.8},
                            "bend_radius": {"min": 100},
                            "neff_slab": 2.0,
                        },
                        "provenance": {
                            "source": "layout/pdk/tests/generate.py",
                            "note": "Fixture technology for the layout.pdk test suite. The numbers are "
                            "plausible rather than characterized; nothing is taped out against "
                            "this stack.",
                        },
                    }
                },
            },
            indent=2,
        )
        + "\n"
    )
    print("wrote", path)


def make_taper_element(path, *, length=30.0, n=12, w0=1.0, w1=2.0, layer="wg"):
    """Write a single-waveguide linear-taper device element via the real ``Device.save``.

    Parameters
    ----------
    length : float
        Taper length, in microns.
    n : int
        Number of segments.
    w0, w1 : float
        Start and end widths, in microns.
    """
    device = Device.from_parameters({"L": length / n, "a": np.linspace(w0, w1, n)})
    device.save(
        str(path), layer=layer, wavelength=1.55, description=f"linear taper {w0}->{w1} um (fixture)"
    )
    print("wrote", path)


def make_grating_element(path):
    """Write a focusing grating coupler element (a small illustrative tooth profile).

    Wavelength matches the ``tests`` technology (1.55 microns) so ``load_element``'s
    wavelength cross-check passes.
    """
    teeth = np.column_stack(
        [  # [advance_l, tooth_g] per tooth
            np.full(8, 0.60),
            np.linspace(0.40, 0.56, 8),
        ]
    )
    FocusingGrating(
        teeth=teeth,
        neff_slab=2.0,
        focus_distance=10.0,
        wavelength=1.55,
        wg_width=0.8,
        layer="wg",
    ).save(str(path), name="gc_1550nm_analytic", description="focusing grating coupler (fixture)")
    print("wrote", path)


def make_components():
    """Freeze a couple of layout-native components (needs gdsfactory)."""
    try:
        from layout import pdk
        from layout.devices.bragg import bragg_ramped_chirped
        from layout.devices.couplers import directional_coupler
    except Exception as exc:  # pragma: no cover  # noqa: BLE001 -- printed; the specs are skipped.
        print("skipping component specs (layout/gdsfactory unavailable):", exc)
        return

    pdk.save("tests", "bragg_default", bragg_ramped_chirped, overwrite=True)
    pdk.save(
        "tests", "dc_short", functools.partial(directional_coupler, length=40.0), overwrite=True
    )
    print("wrote component specs: bragg_default, dc_short")


if __name__ == "__main__":
    make_tech(HERE / "tech.json")
    make_taper_element(HERE / "taper_1550nm.h5")
    make_grating_element(HERE / "gc_1550nm_analytic.h5")
    make_components()
    print("done.")
