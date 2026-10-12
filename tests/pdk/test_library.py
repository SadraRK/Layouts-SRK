"""
Every committed PDK element renders, against the real library on disk.

The other ``tests/pdk`` modules work in a monkeypatched ``tmp_lib``; this one walks
what the repository actually ships, so a technology whose elements stop rendering
fails here rather than in a tape-out script.
"""

import numpy as np
import pytest
from kfactory import kdb

from layout import pdk
from layout.pdk import photonicspipeline as ppl
from tests.helpers import drawn_region
from tests.pdk.conftest import render_element


def _elements():
    for tech in pdk.list_pdks():
        for path in sorted((pdk.LIBRARY / tech).glob("*.json")):
            if path.name != "tech.json":
                yield tech, path.stem


def _axis_features(c):
    """Lengths drawn along the grating axis past the taper and fill: gap, tooth, gap, ..."""
    band = kdb.Region(kdb.Box(-(10**9), -1, 10**9, 1))
    cut = (drawn_region(c, c.ports["o1"].layer).merged() & band).merged()
    edges = sorted(x for p in cut.each() for x in (p.bbox().left, p.bbox().right))
    return np.diff(edges)[1:] * c.kcl.dbu


def test_every_element_renders(subtests):
    rendered = 0
    for tech, stem in _elements():
        component = data = None
        with subtests.test(tech=tech, element=stem):
            # The committed .json, read explicitly: a local .h5 would otherwise be loaded instead.
            _, data = ppl._read_element(pdk.LIBRARY / tech, stem, ".json")
            assert data["__meta__"]["__schema__"] == ppl._ELEMENT_SCHEMA
            ppl._check_wavelength(data["__meta__"], tech)
            component = render_element(data, stem)
            assert sum(len(v) for v in component.get_polygons(merge=False).values()) > 0
            rendered += 1

        if component is None or data["__meta__"]["kind"] != "focusing_grating":
            continue
        stored = np.asarray(data["teeth"], float).ravel()
        drawn = _axis_features(component)
        # A zero leading gap merges the first tooth into the fill.
        merged = len(drawn) == len(stored) - 2
        # Every drawn edge sits on the 1 nm grid.
        with subtests.test(
            "the axis cut draws the stored teeth, fill-merged or not", tech=tech, element=stem
        ):
            assert drawn == pytest.approx(stored[2:] if merged else stored, abs=1.5e-3)

        with subtests.test(
            "the leading gap is merged or at least f, and no tooth or later gap is narrower",
            tech=tech,
            element=stem,
        ):
            assert drawn.min() >= pdk.parse_element(stem)["min_feature"] - 1.5e-3

    with subtests.test("the library is not empty"):
        assert rendered > 300
