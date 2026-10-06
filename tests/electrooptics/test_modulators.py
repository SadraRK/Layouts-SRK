"""Tests for layout.electrooptics.modulators."""

from functools import partial

import pytest
import gdsfactory as gf
from kfactory import kdb

from layout.core.layers import Layers
from layout.electrooptics.modulators import am_bent, am_pm_pm, pm_pm
from layout.electrooptics.rf import coplanar
from layout.electrooptics.weaving import recycler
from tests.helpers import (assert_has_ports, assert_valid_component, column, merged_region,
                           mid_gap_offsets)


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

    def test_am_bent(self, subtests):
        with subtests.test("building it registers no anonymous layer"):
            # An integer layer= anywhere in the build would register a (-1, -1) layer.
            before = _phantom_layers()
            am_bent(coupler_spec2=recycler)
            assert _phantom_layers() == before

        with subtests.test("has rf ports"):
            assert_has_ports(am_bent(), "rf1", "rf2")

        with subtests.test("has optical ports"):
            assert_has_ports(am_bent(), "o1", "o2", "o3", "o4")

        with subtests.test("recycler as second coupler still builds"):
            assert_valid_component(am_bent(coupler_spec2=recycler))

        length = 2000
        c = am_bent(coplanar_spec=partial(coplanar, length=length))
        with subtests.test("it runs its arms down the middle of the gaps"):
            assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0, 0.0], abs=1e-3)

        with subtests.test("it keeps its guides off the metal between the pads"):
            span = kdb.Region(kdb.Box(-length // 2 * 1000, -10**9, length // 2 * 1000, 10**9))
            optical = merged_region(c, Layers.wg) + merged_region(c, Layers.ring)
            assert (optical & merged_region(c, Layers.metal1) & span).is_empty()

    def test_am_pm_pm(self, subtests):
        with subtests.test("the recycling couplers sit within 1.5 mm of the electrode's west end"):
            c = am_pm_pm()
            west = float(c.ports["rf2"].center[0])
            xs = [float(ref.dcenter[0]) for ref in c.insts
                  if "directional_coupler" in ref.cell.name]
            assert len(xs) >= 2 and all(west < x < west + 1500 for x in xs), xs

        with subtests.test("through path, loop free ends and drive ports"):
            assert_has_ports(am_pm_pm(), "o1", "o2", "o3", "o4", "o5", "o6",
                             "rf1", "rf2", "rf3", "rf4")

        with subtests.test("without the loop, only the through path and drives"):
            assert_has_ports(am_pm_pm(recycling_length=0), "o1", "o2", "o4",
                             "rf1", "rf2", "rf3", "rf4")

        with subtests.test("AM section adds instances"):
            assert len(am_pm_pm(am_length=500).insts) > len(am_pm_pm(am_length=0).insts)

        with subtests.test("both electrodes reference one cell"):
            names = {i.cell.name for i in am_pm_pm().insts
                     if i.cell.name.startswith("coplanar_")}
            assert len(names) == 1, names

        with subtests.test("an electrode that publishes no span raises"):
            with pytest.raises(ValueError, match="pathlength"):
                am_pm_pm(coplanar_spec=_unstamped_electrode)

        with subtests.test("it runs its four arms down the middle of the gaps"):
            c = am_pm_pm(coplanar_spec=partial(coplanar, length=6000))
            assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0] * 4, abs=1e-3)

        with subtests.test("the waveguide layer merges into the taped-out six pieces"):
            # The taped-out topology, hairline cracks included.
            assert merged_region(am_pm_pm(), Layers.wg).count() == 6

    def test_pm_pm(self, subtests):
        with subtests.test("has o2/o4 ports"):
            assert_has_ports(pm_pm(), "o2", "o4")

        with subtests.test("the crossing follows the coplanar_spec's own length"):
            for length in (6e3, 3e4):
                c = pm_pm(coplanar_spec=partial(coplanar, length=length))
                xs = [float(i.dcenter[0]) for i in c.insts if "crossing" in i.cell.name]
                assert xs and max(xs) == pytest.approx(length / 2, abs=400)

        with subtests.test("it runs its four arms down the middle of the gaps"):
            c = pm_pm(coplanar_spec=partial(coplanar, length=6000))
            assert mid_gap_offsets(c, 0.0) == pytest.approx([0.0] * 4, abs=1e-3)

        with subtests.test("o4 publishes the width of the guide drawn at it"):
            for width in (0.8, 2.0):
                c = pm_pm(coplanar_spec=partial(coplanar, length=6000, waveguide_width=width))
                port = c.ports["o4"]
                # o4 faces west onto its guide, so cut just east of the face.
                spans = column(merged_region(c, Layers.wg) + merged_region(c, Layers.ring),
                               port.center[0] + 0.05)
                near = min(spans, key=lambda s: abs(sum(s) / 2 - port.center[1]))
                assert port.width == pytest.approx(near[1] - near[0], abs=2e-3), width
