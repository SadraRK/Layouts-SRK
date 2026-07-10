"""Tests for layout.components.modulators."""

import pytest
import gdsfactory as gf

from layout.components.modulators import (
    q_switch,
    recycler,
    am_bent,
    am_pm_pm,
    pm_pm,
)
from test.helpers import assert_has_ports, assert_valid_component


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
        # that fallback) must not register any phantom layer.
        before = _phantom_layers()
        am_bent()
        assert _phantom_layers() == before, \
            "am_bent leaked phantom (-1,-1) layers — an integer layer= arg crept back in"

    def test_q_switch(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(q_switch())

        with subtests.test("has in/out ports"):
            assert_has_ports(q_switch(), "in", "out")

        with subtests.test("longer length wider bbox"):
            assert q_switch(length=1500).dbbox().width() > q_switch(length=800).dbbox().width()

    def test_recycler(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(recycler())

        with subtests.test("has four corner ports"):
            assert_has_ports(recycler(), "ul", "ll", "ur", "lr")

        with subtests.test("larger recycling length taller bbox"):
            assert recycler(recycling_length=3.5e3).dbbox().height() > recycler(recycling_length=2.0e3).dbbox().height()

        with subtests.test("too-small recycling length falls back to ata, with a warning"):
            # Below ~1.8e3 the delay-return ports have no forward ray
            # intersection for connect_intersection's fillet; this used to
            # ship an orphan bend + (200, 0) marker into the layout silently,
            # then raised, and now routes via the ata fallback.
            with pytest.warns(UserWarning, match="falling back"):
                c = recycler(recycling_length=1.5e3)
            assert_valid_component(c)

    def test_am_bent(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(am_bent())

        with subtests.test("has rf ports"):
            assert_has_ports(am_bent(), "rf1", "rf2")

        with subtests.test("has optical ports"):
            assert_has_ports(am_bent(), "ul", "ll", "ur", "lr")

    def test_am_pm_pm(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(am_pm_pm())

        with subtests.test("has OUT/OUT2 ports"):
            assert_has_ports(am_pm_pm(), "OUT", "OUT2")

        with subtests.test("AM section adds instances"):
            assert len(am_pm_pm(am_length=500).insts) > len(am_pm_pm(am_length=0).insts)

    def test_pm_pm(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(pm_pm())

        with subtests.test("has OUT/OUT2 ports"):
            assert_has_ports(pm_pm(), "OUT", "OUT2")
