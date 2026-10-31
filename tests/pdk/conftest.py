"""
Fixtures for layout.pdk tests: a throwaway technology in a tmp dir, and element writers.

``tmp_lib`` is an absolute path, which ``LIBRARY / pdk_name`` resolves to itself, so tests
read and write elements without touching the committed library. Each tmp dir is unique, so
no two tests share a cell name.
"""

import json

import numpy as np
import pytest

from layout import pdk

TECH = {
    "schema": "layout.pdk.tech/2",
    "stack": {
        "film_material": "LN",
        "film_thickness": 0.6,
        "etch_depth": 0.3,
        "sidewall_angle": 0.0,
        "cladding_material": "SiO2",
        "cladding_thickness": 2.0,
        "box_thickness": 4.7,
    },
    "wavelengths": {"1550nm": {"width": 0.8, "radius": 100.0, "neff_slab": 2.0}},
}

#: A focusing grating's ``geometry``: three teeth on a 0.4 um feed.
GRATING = {
    "focusing_grating": {
        "layer": "wg",
        "wg_width": 0.4,
        "neff_slab": 2.0,
        "focus_distance": 10.0,
        "NA": 0.12,
        "adiabat": 30.0,
        "support_width": 0.0,
        "support_inset": 0.0,
        "follow_taper": True,
        "teeth": [[0.3, 0.2], [0.35, 0.22], [0.4, 0.25]],
    }
}


@pytest.fixture
def tmp_lib(tmp_path):
    """Absolute path of a technology folder under ``tmp_path``, declaring 1550 nm."""
    folder = tmp_path / "testtech"
    folder.mkdir()
    (folder / "tech.json").write_text(json.dumps(TECH))
    return str(folder)


def ribbons(arms, width=0.7, x0=-10.0, x1=10.0, n=9):
    """A ``geometry`` of straight guides centered at ``arms``, numbered from the lower left."""
    x = np.linspace(x0, x1, n)
    out = [None] * len(arms)
    for rank, i in enumerate(np.argsort(arms)):
        out[i] = {
            "layer": "wg",
            "ports": [f"o{rank + 1}", f"o{2 * len(arms) - rank}"],
            "xyw": [[float(v), float(arms[i]), width] for v in x],
        }
    return {"ribbons": out}


def write_element(pdk_name, stem, geometry, **fields):
    """Write an element whose header is the stem's tokens; ``fields`` override or add keys."""
    header = {k: v for k, v in pdk.parse_element(stem).items() if v not in (None, ())}
    if "qualifiers" in header:
        header["qualifiers"] = list(header["qualifiers"])
    data = {
        "schema": "layout.pdk.element/2",
        **header,
        "description": "a test element",
        **fields,
        "geometry": geometry,
    }
    path = pdk.LIBRARY / pdk_name / f"{stem}.json"
    path.write_text(json.dumps(data))
    return path
