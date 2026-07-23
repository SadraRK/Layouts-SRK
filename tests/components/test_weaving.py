"""Tests for layout.components.weaving."""

import pytest
import gdsfactory as gf

from layout.components.couplers import directional_coupler
from layout.components.weaving import q_switch, recycler
from tests.helpers import assert_has_ports, assert_valid_component


class TestWeaving:
    """layout.components.weaving"""

    def test_q_switch(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(q_switch())

        with subtests.test("has in/out ports"):
            assert_has_ports(q_switch(), "in", "out")

        with subtests.test("longer length wider bbox"):
            assert q_switch(length=1500).dbbox().width() > q_switch(length=800).dbbox().width()

        with subtests.test("in/out ports inherit the coupler arm pathlength"):
            arm = directional_coupler().ports["ur"].pathlength
            c = q_switch()
            assert arm > 0
            assert c.ports["in"].pathlength == pytest.approx(arm)
            assert c.ports["out"].pathlength == pytest.approx(arm)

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

        with subtests.test("corner ports inherit the coupler arm pathlength"):
            arm = directional_coupler(bend_angle=12).ports["ur"].pathlength
            c = recycler()
            for name in ("ul", "ll", "ur", "lr"):
                assert c.ports[name].pathlength == pytest.approx(arm)

    def test_legacy_modulators_access(self):
        # Tapeout scripts still import these from modulators; the lazy
        # __getattr__ shim must hand back the weaving objects.
        from layout.components import modulators, weaving
        assert modulators.q_switch is weaving.q_switch
        assert modulators.pm_pm_trap is weaving.pm_pm_trap
        assert modulators.am_bent_qswitch_test is weaving.am_bent_qswitch_test
        assert modulators.recycler is weaving.recycler
        with pytest.raises(AttributeError):
            modulators.no_such_thing
