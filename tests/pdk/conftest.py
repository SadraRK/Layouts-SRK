"""Fixtures for layout.pdk tests: a throwaway PDK library in a tmp dir.

Monkeypatches ``layout.pdk.LIBRARY`` so all path helpers resolve into a
temporary technology folder, letting tests write and read components/elements
without touching the committed library.
"""

import json

import pytest

from layout.components import pdk


TECH = {
    "__schema__": "layout.pdk.tech/1",
    "name": "testtech",
    "wavelength": 1.55,
    "stack": {
        "film_material": "LN",
        "film_thickness": 0.6,
        "etch_depth": 0.3,
        "cladding_material": "SiO2",
        "cladding_thickness": 2.0,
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
