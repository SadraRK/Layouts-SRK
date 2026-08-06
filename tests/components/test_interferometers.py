"""Tests for layout.components.interferometers."""

import warnings
from functools import partial

import numpy as np
import pytest

import gdsfactory as gf

from layout.components.couplers import directional_coupler
from layout.components.interferometers import mzi
from layout.core.layers import Layers
from tests.helpers import assert_has_ports, assert_valid_component


@gf.cell
def _phase_shifter(length=200, width=0.8, heater_width=7):
    """Minimal in-line heater: a straight under a nicr strip, with contacts."""
    c = gf.Component()
    for w, layer in ((width, Layers.wg), (heater_width, Layers.nicr)):
        c.add_polygon([(0, -w / 2), (length, -w / 2), (length, w / 2), (0, w / 2)], layer=layer)
    c.add_port("o1", center=(0, 0), orientation=180, width=width, layer=Layers.wg)
    c.add_port("o2", center=(length, 0), orientation=0, width=width, layer=Layers.wg)
    for name, x, orientation in (("l", 0, 180), ("r", length, 0)):
        c.add_port(name, center=(x, 0), orientation=orientation, width=heater_width,
                   layer=Layers.nicr, port_type="electrical")
    c.ports["o2"].info["pathlength"] = float(length)
    return c


def _built_without_warnings(**kwargs):
    """Build an mzi, failing on any warning (a routing fallback is a bad arm)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return mzi(directional_coupler, **kwargs)


class TestMzi:
    """layout.components.interferometers.mzi"""

    def test_mzi(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(mzi(directional_coupler, distance=1000))

        with subtests.test("keeps the couplers' port naming"):
            assert_has_ports(mzi(directional_coupler, distance=1000),
                             "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")

        with subtests.test("couplers separated by (distance, 0)"):
            distance = 1000
            c = mzi(directional_coupler, distance=distance)
            dc = directional_coupler()
            for c_name, dc_name, dx in (("o1", "o1", 0), ("o3", "o3", distance)):
                np.testing.assert_allclose(
                    np.array(c.ports[c_name].center),
                    np.array(dc.ports[dc_name].center) + [dx, 0], atol=1e-3)

        with subtests.test("arms balanced and drawn without a routing fallback"):
            c = _built_without_warnings(distance=1000)
            assert c.info["unbalance"] == pytest.approx(0)
            assert c.info["arm_upper"] > 0

        with subtests.test("distance=None fits the couplers back to back"):
            auto = mzi(directional_coupler)
            wide = mzi(directional_coupler, distance=1000)
            assert auto.dxsize < wide.dxsize

        with subtests.test("a coupler without o1..o4 is rejected"):
            with pytest.raises(ValueError, match="o3"):
                mzi(gf.components.straight)

    def test_unbalance(self, subtests):
        for kind in ("y", "x"):
            for unbalance in (600, -600):
                with subtests.test(f"{kind} detour draws unbalance={unbalance}"):
                    c = _built_without_warnings(distance=2000, unbalance=unbalance,
                                                unbalance_type=kind)
                    assert c.info["unbalance"] == pytest.approx(unbalance, abs=1e-3)
                    assert (c.info["arm_upper"] - c.info["arm_lower"]
                            == pytest.approx(unbalance, abs=1e-3))

        with subtests.test("unbalance_type=None defaults to y"):
            auto = mzi(directional_coupler, distance=2000, unbalance=600)
            explicit = mzi(directional_coupler, distance=2000, unbalance=600, unbalance_type="y")
            assert auto.info == explicit.info

        with subtests.test("the detour bulges on the long arm's side"):
            up = mzi(directional_coupler, distance=2000, unbalance=600)
            down = mzi(directional_coupler, distance=2000, unbalance=-600)
            assert up.dbbox().top > 100 and up.dbbox().bottom > -100
            assert down.dbbox().bottom < -100 and down.dbbox().top < 100

        with subtests.test("x stays flatter than y for the same unbalance"):
            in_x = mzi(directional_coupler, distance=2000, unbalance=1500, unbalance_type="x")
            in_y = mzi(directional_coupler, distance=2000, unbalance=1500, unbalance_type="y")
            assert in_x.dysize < in_y.dysize

        with subtests.test("distance=None makes room for the detour"):
            for kind in ("y", "x"):
                c = _built_without_warnings(unbalance=1500, unbalance_type=kind)
                assert c.info["unbalance"] == pytest.approx(1500, abs=1e-3)

        with subtests.test("an unbalance no detour can draw is rejected"):
            with pytest.raises(ValueError, match="shorter than"):
                mzi(directional_coupler, distance=1000, unbalance=5)

        with subtests.test("a trombone longer than the arm is rejected"):
            with pytest.raises(ValueError, match="does not fit"):
                mzi(directional_coupler, distance=1000, unbalance=5000, unbalance_type="x")

        with subtests.test("an unknown unbalance_type is rejected"):
            with pytest.raises(ValueError, match="unbalance_type"):
                mzi(directional_coupler, distance=1000, unbalance=600, unbalance_type="z")

    def test_heater(self, subtests):
        with subtests.test("spliced into both arms, contacts re-exposed"):
            c = _built_without_warnings(distance=1000, heater_spec=_phase_shifter,
                                        heater_inset=50)
            assert_has_ports(c, "upper_l", "upper_r", "lower_l", "lower_r")
            assert c.info["unbalance"] == pytest.approx(0, abs=1e-3)

        with subtests.test("in-line: the heater replaces arm straight, not adds to it"):
            bare = mzi(directional_coupler, distance=1000)
            heated = mzi(directional_coupler, distance=1000, heater_spec=_phase_shifter)
            assert heated.info["arm_upper"] == pytest.approx(bare.info["arm_upper"], abs=1e-2)

        with subtests.test("distance=None makes room for the heater"):
            c = _built_without_warnings(heater_spec=_phase_shifter, heater_inset=50)
            assert c.dxsize > mzi(directional_coupler).dxsize + 250 - 1

        with subtests.test("combines with an unbalance"):
            c = _built_without_warnings(distance=2000, unbalance=600,
                                        heater_spec=_phase_shifter, heater_inset=50)
            assert c.info["unbalance"] == pytest.approx(600, abs=1e-3)

        with subtests.test("a heater without in-line optical ports is rejected"):
            with pytest.raises(ValueError, match="o1/o2"):
                mzi(directional_coupler, distance=1000, heater_spec=gf.components.pad)

        with subtests.test("a heater longer than the arm is rejected"):
            with pytest.raises(ValueError, match="overruns"):
                mzi(directional_coupler, distance=400,
                    heater_spec=partial(_phase_shifter, length=400))

    def test_pathlengths(self, subtests):
        with subtests.test("every port reports the through waveguide"):
            c = mzi(directional_coupler, distance=1000)
            through = (c.info["arm_upper"] + c.info["arm_lower"]) / 2
            for name in ("o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr"):
                assert c.ports[name].pathlength == pytest.approx(through)

        with subtests.test("arms grow with the coupler separation"):
            short = mzi(directional_coupler, distance=1000).info["arm_upper"]
            long_ = mzi(directional_coupler, distance=1500).info["arm_upper"]
            assert long_ - short == pytest.approx(500, abs=1e-2)
