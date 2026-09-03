"""Tests for :mod:`layout.superconducting.resonators`."""

import pytest
import gdsfactory as gf

from layout.core.layers import Layers
from layout.superconducting.resonators import stub
from tests.helpers import assert_valid_component


def _merged_metal1(component):
    """Disjoint ``metal1`` shapes, after merging touching geometry."""
    region = gf.kdb.Region()
    for polygon in component.get_polygons()[gf.get_layer(Layers.metal1)]:
        region.insert(polygon)
    region.merge()
    return len(list(region.each()))


class TestGalvanicStub:
    """A negative ``coupler_length`` taps the feedline galvanically."""

    def test_arms_reach_the_ground_pads(self, subtests):
        with subtests.test("inside the window the arms tie the stub to both pads"):
            for coupler_length in (-6.5, -10, -50, -84):
                c = stub(coupler_length=coupler_length)
                assert_valid_component(c)
                assert _merged_metal1(c) == 2, coupler_length

        with subtests.test("a capacitive tap leaves the stub separate"):
            c = stub(coupler_length=100)
            assert_valid_component(c)
            assert _merged_metal1(c) == 5

        with subtests.test("too wide and the arms would land past the pads"):
            for coupler_length in (-85, -100, -150):
                with pytest.raises(ValueError, match="past the ground pads"):
                    stub(coupler_length=coupler_length)

        with subtests.test("a long coupler stays clear of the feedline"):
            for coupler_length in (400, 500, 518):
                assert _merged_metal1(stub(coupler_length=coupler_length)) == 5, coupler_length

        with subtests.test("one that would touch it is refused"):
            for coupler_length in (518.75, 519, 520):
                with pytest.raises(ValueError, match="runs the coupler back onto the"):
                    stub(coupler_length=coupler_length)

        with subtests.test("too narrow and the arms cannot bend onto them"):
            for coupler_length in (-6, -4):
                with pytest.raises(ValueError, match="too short to bend"):
                    stub(coupler_length=coupler_length)

        with subtests.test("narrower still and the arm would fold back on itself"):
            with pytest.raises(ValueError, match="needs a positive one"):
                stub(coupler_length=-1)
