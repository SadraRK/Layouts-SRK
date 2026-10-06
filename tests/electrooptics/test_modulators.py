"""Tests for layout.electrooptics.modulators."""

from functools import partial

import pytest
import gdsfactory as gf

from layout.core.constants import c0
from layout.electrooptics.modulators import am_bent, am_pm_pm, delay_length, pm_pm, recycler
from layout.electrooptics.rf import coplanar
from tests.helpers import assert_has_ports, assert_valid_component


@gf.cell
def _unstamped_electrode(length=5e3):
    """A coplanar electrode re-exported without the span on its rf1 port."""
    c = gf.Component()
    e = coplanar(length=length)
    c.add_ref(e)
    c.add_ports(e.ports, prefix="")
    c.ports["rf1"].info["pathlength"] = 0.0
    return c


def _phantom_layers():
    """Number of anonymous (-1, -1) layers in the global layout."""
    return sum(
        1 for i in gf.kcl.layout.layer_indexes()
        if (li := gf.kcl.layout.get_info(i)).layer == -1 and li.datatype == -1
    )


class TestModulators:
    """layout.electrooptics.modulators"""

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
            "am_bent leaked phantom (-1,-1) layers -- an integer layer= arg crept back in"

    def test_am_bent(self, subtests):
        with subtests.test("returns component with geometry (default plain DC)"):
            assert_valid_component(am_bent())

        with subtests.test("has rf ports"):
            assert_has_ports(am_bent(), "rf1", "rf2")

        with subtests.test("has optical ports"):
            assert_has_ports(am_bent(), "o1", "o2", "o3", "o4")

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
            xs = [float(ref.dcenter[0]) for ref in c.insts if ref.cell.name.startswith("recycler")]
            assert len(xs) == 1 and xs[0] < -1e4, f"recycler misplaced: {xs}"

        with subtests.test("through path, loop free ends and drive ports"):
            assert_has_ports(am_pm_pm(), "o1", "o2", "o3", "o4", "o5", "o6",
                             "rf1", "rf2", "rf3", "rf4")

        with subtests.test("without the loop, only the through path and drives"):
            assert_has_ports(am_pm_pm(coupler_spec2=None), "o1", "o2", "o4",
                             "rf1", "rf2", "rf3", "rf4")

        with subtests.test("AM section adds instances"):
            assert len(am_pm_pm(am_length=500).insts) > len(am_pm_pm(am_length=0).insts)

        with subtests.test("coupler_spec2 is the recycler, drawn at the device's pitch and arm width"):
            spec = partial(recycler, recycling_length=3.5e3, direction=1)
            recs = [i.cell for i in am_pm_pm(coupler_spec2=spec).insts if i.cell.name.startswith("recycler")]
            assert len(recs) == 1
            assert recs[0].info["length"] == pytest.approx(3.5e3)
            assert recs[0].name == spec(pitch=280, width=2.0).name

        with subtests.test("without coupler_spec2 or an AM section, no recycler"):
            for kw in ({"coupler_spec2": None}, {"am_length": 0}):
                assert not any(i.cell.name.startswith("recycler") for i in am_pm_pm(**kw).insts)

    def test_delay_length(self, subtests):
        with subtests.test("one RF period of group delay at the defaults"):
            assert delay_length() == pytest.approx(c0 / (2.52 * 30.7e9) * 1e6)

        with subtests.test("halving the frequency doubles the length"):
            assert delay_length(5e9) == pytest.approx(2 * delay_length(10e9))

        with subtests.test("a recycler built on it draws that length"):
            assert recycler(recycling_length=delay_length(10e9), direction=1).info["length"] \
                == pytest.approx(delay_length(10e9))

    def test_electrode_span(self, subtests):
        with subtests.test("the crossing follows the coplanar_spec's own length"):
            for length in (6e3, 3e4):
                c = pm_pm(coplanar_spec=partial(coplanar, length=length))
                xs = [float(i.dcenter[0]) for i in c.insts if "crossing" in i.cell.name]
                assert xs and max(xs) == pytest.approx(length / 2, abs=400)

        with subtests.test("both electrodes reference one cell"):
            names = {i.cell.name for i in am_pm_pm().insts
                     if i.cell.name.startswith("coplanar_")}
            assert len(names) == 1, names

        with subtests.test("an electrode that publishes no span raises"):
            with pytest.raises(ValueError, match="pathlength"):
                am_pm_pm(coplanar_spec=_unstamped_electrode)

    def test_pm_pm(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(pm_pm())

        with subtests.test("has o2/o4 ports"):
            assert_has_ports(pm_pm(), "o2", "o4")
