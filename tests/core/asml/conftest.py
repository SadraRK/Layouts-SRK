"""
Reticles the ASML read-back and wafer tests share.

Both fixtures are session-scoped: every cell name in a reticle is derived from
the patch name, so building the same reticle twice would collide in the layout.
"""

import gdsfactory as gf
import pytest

from layout.core.asml import Patch, Reticle
from layout.core.layers import Layers

#: (name, layer, geometry) of each patch in the fixtures, on the 500 um reticle grid.
PATCHES = [
    ("ALPHA", Layers.wg, (10000.0, 3500.0)),
    ("BETA", Layers.metal1, (2000.0, 2000.0)),
    ("GAMMA", Layers.wg, (2000.0, 2000.0)),
]

SHIFTS = [(0.0, 5000.0), (-8000.0, -6000.0), (8000.0, -6000.0)]


def device(name, size, layer):
    """A filled rectangle standing in for a real pattern."""
    c = gf.Component(name)
    c.add_ref(gf.components.rectangle(size=size, centered=True, layer=layer))
    return c


@pytest.fixture(scope="session")
def mask(tmp_path_factory):
    """A three-patch reticle on disk, as :meth:`.Reticle.write_gds` writes one."""
    fin = gf.Component("ASML_TEST_BASE")
    for (name, lay, size), shift in zip(PATCHES, SHIFTS):
        patch = Reticle.metadata(device(f"asml_mask_{name}", size, lay), name, layer=lay)
        fin.add_ref(patch).move(shift)

    filename = tmp_path_factory.mktemp("asml") / "asml_test.gds"
    Reticle.write_gds(fin, str(filename), name="asml_test")
    return filename


@pytest.fixture(scope="session")
def reticle():
    """The same three patches, built directly so no GDS has to be read."""
    patches = [
        Patch(
            name=name,
            layer=lay.name,
            size=size,
            shift=shift,
            cell=device(f"asml_reticle_{name}", size, lay),
        )
        for (name, lay, size), shift in zip(PATCHES, SHIFTS)
    ]
    return Reticle("asmltest", patches)
