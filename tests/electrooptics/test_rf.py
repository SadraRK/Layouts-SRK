"""Tests for layout.electrooptics.rf."""

import numpy as np
import pytest
import gdsfactory as gf

from layout.electrooptics.rf import get_rf_crosssection, coplanar_segmented_electrode, coplanar_waveguide, coplanar_pads, coplanar, get_electrode_length
from tests.helpers import assert_has_ports, assert_valid_component


def _rf_wide():
    """A named cross-section factory, i.e. the callable form of a CrossSectionSpec."""
    return get_rf_crosssection(width=60, gap=20, ground=120)


class TestRf:
    """layout.electrooptics.rf"""

    def test_get_rf_crosssection(self, subtests):
        with subtests.test("returns cross section with three sections"):
            xs = get_rf_crosssection()
            assert isinstance(xs, gf.CrossSection) and len(xs.sections) == 3

        with subtests.test("signal section width"):
            assert get_rf_crosssection(width=60).sections[0].width == pytest.approx(60)

        with subtests.test("ground plane offset"):
            width, gap, ground = 50, 17.7, 100
            xs = get_rf_crosssection(width=width, gap=gap, ground=ground)
            expected = width / 2 + gap + ground / 2
            assert abs(xs.sections[1].offset) == pytest.approx(expected)
            assert abs(xs.sections[2].offset) == pytest.approx(expected)

        with subtests.test("larger width gives larger signal section"):
            assert get_rf_crosssection(width=80).sections[0].width > get_rf_crosssection(width=30).sections[0].width

        with subtests.test("ground planes symmetric"):
            xs = get_rf_crosssection(width=50, gap=20, ground=100)
            assert xs.sections[1].offset == pytest.approx(-xs.sections[2].offset)

    def test_coplanar_waveguide(self, subtests):
        with subtests.test("has wg, corner, and rf ports"):
            assert_has_ports(coplanar_waveguide(length=200),
                             "wg1", "wg2", "wg3", "wg4", "ll", "ul", "lr", "ur", "rf1", "rf2")

        with subtests.test("longer length wider bounding box"):
            assert coplanar_waveguide(length=500).dbbox().width() > coplanar_waveguide(length=200).dbbox().width()

        with subtests.test("wg ports inside inset bounds"):
            length, inset = 500, 20
            c = coplanar_waveguide(length=length, inset=inset)
            half = (length - inset * 2) / 2
            for name in ("wg1", "wg2", "wg3", "wg4"):
                assert abs(c.ports[name].center[0]) <= half + 1e-3

        with subtests.test("geometry is centered so the ports lie on the metal"):
            # Regression: the trace used to span [0, length] while every port
            # sat at +-length/2 -- only coplanar()'s compensating move hid it.
            length = 500
            bb = coplanar_waveguide(length=length).dbbox()
            assert bb.left == pytest.approx(-length / 2, abs=1e-3)
            assert bb.right == pytest.approx(length / 2, abs=1e-3)

        with subtests.test("rf ports at opposite ends"):
            length = 500
            c = coplanar_waveguide(length=length)
            x1, x2 = c.ports["rf1"].center[0], c.ports["rf2"].center[0]
            np.testing.assert_allclose(abs(x1), length / 2, atol=1e-3)
            np.testing.assert_allclose(abs(x2), length / 2, atol=1e-3)
            assert x1 * x2 < 0

        with subtests.test("rf ports report the trace length; wg helpers stay 0"):
            length = 500
            c = coplanar_waveguide(length=length)
            assert c.ports["rf1"].pathlength == pytest.approx(length)
            assert c.ports["rf2"].pathlength == pytest.approx(length)
            for name in ("wg1", "wg2", "wg3", "wg4", "ll", "ul", "lr", "ur"):
                assert c.ports[name].pathlength == 0

        with subtests.test("wg ports and loading fingers follow the caller's cross-section"):
            gap = 30
            xs = get_rf_crosssection(gap=gap)
            c = coplanar_waveguide(length=500, cross_section=xs)
            signal_width = xs.sections[0].width
            assert c.ports["wg2"].center[1] == pytest.approx(signal_width / 2 + gap / 2)
            fingers = [i.cell for i in c.insts if "segmented" in i.cell.name]
            assert fingers and all(f.settings["gap"] == pytest.approx(gap) for f in fingers)
            # the fingers must still bridge the trace edge to the ground plane
            assert fingers[0].dbbox().top == pytest.approx(
                xs.sections[1].offset - xs.sections[1].width / 2)

        with subtests.test("loading fingers are placed on their own segment_pitch"):
            pitch = coplanar_segmented_electrode().settings["segment_pitch"]
            length = 500
            c = coplanar_waveguide(length=length)
            xs_placed = sorted(i.dtrans.disp.x for i in c.insts if "segmented" in i.cell.name)
            assert len(xs_placed) == int(length / pitch)
            assert xs_placed[1] - xs_placed[0] == pytest.approx(pitch)

    def test_cross_section_spec(self, subtests):
        # A spec is anything gf.get_cross_section resolves, not only a built CrossSection.
        with subtests.test("coplanar_waveguide resolves a factory spec"):
            c = coplanar_waveguide(length=200, cross_section=_rf_wide)
            assert c.ports["wg2"].center[1] == pytest.approx(60 / 2 + 20 / 2)

        with subtests.test("coplanar_pads resolves a factory spec"):
            assert_valid_component(coplanar_pads(cross_section=_rf_wide))

        with subtests.test("coplanar passes the spec down to both"):
            c = coplanar(length=200, sides=[-1, 1], cross_section=_rf_wide)
            assert_valid_component(c)
            assert c.ports["wg2"].center[1] == pytest.approx(60 / 2 + 20 / 2)

    def test_coplanar_pads(self, subtests):
        with subtests.test("returns component with geometry and rf1 port"):
            c = coplanar_pads()
            assert_valid_component(c)
            assert_has_ports(c, "rf1")

        with subtests.test("every accepted style draws geometry"):
            for style in ("round", "square", "square_backconnect"):
                assert_valid_component(coplanar_pads(style=style))

        with subtests.test("unrecognized style raises"):
            with pytest.raises(ValueError):
                coplanar_pads(style="nonsense")

    def test_coplanar(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(coplanar(length=500, sides=[-1, 1]))

        with subtests.test("has wg ports"):
            assert_has_ports(coplanar(length=500, sides=[-1, 1]), "wg1", "wg2", "wg3", "wg4")

        with subtests.test("no sides => fewer instances than with pads"):
            assert len(coplanar(length=500, sides=[]).insts) < len(coplanar(length=500, sides=[-1, 1]).insts)

        with subtests.test("one side fewer instances than two"):
            assert len(coplanar(length=500, sides=[1]).insts) < len(coplanar(length=500, sides=[-1, 1]).insts)

        with subtests.test("re-exported ports keep their pathlength info"):
            c = coplanar(length=500, sides=[])
            assert c.ports["rf1"].pathlength == pytest.approx(500)
            assert c.ports["wg1"].pathlength == 0

    def test_get_electrode_length(self, subtests):
        with subtests.test("reads the span back off rf1"):
            assert get_electrode_length(coplanar(length=700, sides=[])) == pytest.approx(700)

        with subtests.test("an unstamped rf1 raises"):
            c = coplanar(length=700, sides=[]).dup()
            c.ports["rf1"].info["pathlength"] = 0.0
            with pytest.raises(ValueError, match="pathlength"):
                get_electrode_length(c)
