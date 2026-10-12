"""
Fixtures for layout.pdk tests: a throwaway PDK library in a tmp dir.

Monkeypatches ``layout.pdk.LIBRARY`` so all path helpers resolve into a
temporary technology folder, letting tests write and read components/elements
without touching the committed library.
"""

import json

import pytest

from layout import pdk
from layout.coupling import grating

TECH = {
    "__schema__": "layout.pdk.tech/1",
    "name": "testtech",
    "wavelength": 1.55,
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
    "design": {
        "single_mode_width": {"wg": 0.8},
        "bend_radius": {"min": 100},
        "neff_slab": 2.0,
    },
}


@pytest.fixture
def tmp_lib(tmp_path, monkeypatch):
    """Return a PDK name whose library lives under ``tmp_path``."""
    monkeypatch.setattr(pdk, "LIBRARY", tmp_path)
    tech_dir = tmp_path / "testtech"
    tech_dir.mkdir()
    (tech_dir / "tech.json").write_text(json.dumps(TECH))
    return "testtech"


def render_element(data, stem):
    """The dispatch :func:`layout.pdk.photonicspipeline.load_element` does, minus its cell cache."""
    meta = data.get("__meta__", {})
    if meta.get("kind") == "device":
        return pdk.render_device(data, element_name=stem)
    params = dict(data)
    params["wavelength"] = float(meta["wavelength"])
    return grating.render_focusing_grating(params)
