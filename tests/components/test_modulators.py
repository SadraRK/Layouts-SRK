"""Tests for layout.components.modulators."""

import pytest
import gdsfactory as gf

from layout.components.modulators import (
    am_bent,
    am_pm_pm,
    pm_pm,
)
from layout.components.weaving import recycler
from tests.helpers import assert_has_ports, assert_valid_component


def _phantom_layers():
    """Number of anonymous (-1, -1) layers in the global layout."""
    return sum(
        1 for i in gf.kcl.layout.layer_indexes()
        if (li := gf.kcl.layout.get_info(i)).layer == -1 and li.datatype == -1
    )


class TestModulators:
    """layout.components.modulators"""

    def test_no_phantom_layer_leak(self):
        # Regression: connect_intersection's degenerate-route fallback drew a debug rectangle
        # with an *integer* layer (200). An int layer makes gdsfactory register
        # phantom (-1, -1) layers; these accumulate and are then *doubled* by
        # dup()/get_polygons(), so every later flatten()/text() iterates O(layers)
        # and the whole suite ground to a halt. Building am_bent (which exercises
        # that fallback) must not register any phantom layer.  The recycler
        # second coupler reproduces the original failing geometry.
        before = _phantom_layers()
        am_bent(coupler_spec2=recycler)
        assert _phantom_layers() == before, \
            "am_bent leaked phantom (-1,-1) layers — an integer layer= arg crept back in"

    def test_am_bent(self, subtests):
        with subtests.test("returns component with geometry (default plain DC)"):
            assert_valid_component(am_bent())

        with subtests.test("has rf ports"):
            assert_has_ports(am_bent(), "rf1", "rf2")

        with subtests.test("has optical ports"):
            assert_has_ports(am_bent(), "ul", "ll", "ur", "lr")

        with subtests.test("recycler as second coupler still builds"):
            assert_valid_component(am_bent(coupler_spec2=recycler))

    def test_am_pm_pm(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(am_pm_pm())

        with subtests.test("recycling couplers placed at the far (left) end"):
            # Regression: a loop variable clobbered the module-scale `length`
            # (3e4), silently pulling the recycling couplers ~14 mm to the
            # right while every existence-style test kept passing.
            c = am_pm_pm()
            xs = [float(ref.dcenter[0]) for ref in c.insts
                  if "directional_coupler" in ref.cell.name]
            assert sum(x < -1e4 for x in xs) >= 2, f"recycling couplers misplaced: {xs}"

        with subtests.test("has OUT/OUT2 ports"):
            assert_has_ports(am_pm_pm(), "OUT", "OUT2")

        with subtests.test("AM section adds instances"):
            assert len(am_pm_pm(am_length=500).insts) > len(am_pm_pm(am_length=0).insts)

    def test_pm_pm(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(pm_pm())

        with subtests.test("has OUT/OUT2 ports"):
            assert_has_ports(pm_pm(), "OUT", "OUT2")
