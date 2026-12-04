"""
Every committed PDK element reads and renders, against the real library on disk.

The other ``tests/pdk`` modules work in a ``tmp_lib``; this one walks what the repository
actually ships, so a technology whose elements stop rendering fails here rather than in a
tape-out script.
"""

import numpy as np
import pytest
from kfactory import kdb

from layout import pdk
from tests.helpers import drawn_region, net_at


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
            data = pdk.load_element(tech, stem)
            component = pdk.load_component(tech, stem)
            assert sum(len(v) for v in component.get_polygons(merge=False).values()) > 0
            rendered += 1

        if component is not None and len(data["geometry"].get("ribbons", ())) == 2:
            with subtests.test(
                "a two-guide element is a 2x2: o1 under o2, o4 under o3, o1-o4 one guide",
                tech=tech,
                element=stem,
            ):
                ports = component.ports
                assert ports["o1"].center[1] < ports["o2"].center[1]
                assert ports["o4"].center[1] < ports["o3"].center[1]
                assert ports["o1"].center[0] < ports["o4"].center[0]
                guides = drawn_region(component, ports["o1"].layer).merged()
                nets = {n: net_at(guides, *ports[n].center) for n in ("o1", "o2", "o3", "o4")}
                assert all(net is not None for net in nets.values())
                assert nets["o1"] == nets["o4"] != nets["o2"] == nets["o3"]

        if component is None or "focusing_grating" not in data["geometry"]:
            continue
        stored = np.asarray(data["geometry"]["focusing_grating"]["teeth"], float).ravel()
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
            assert drawn.min() >= data["min_feature"] - 1.5e-3

    with subtests.test("the library is not empty"):
        assert rendered > 300
