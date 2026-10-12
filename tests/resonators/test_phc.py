"""
Tests for layout.resonators.phc.
"""

from functools import partial

import numpy as np
import pytest
from kfactory import kdb

from layout.resonators import phc
from layout.resonators.phc import (
    cavity_bank,
    cavity_resolution_test,
    edge_cavity,
    edge_couplers,
    fanout,
    get_modified_cavity,
    grating_test,
    make_taper,
    thru_waveguide,
)
from tests.helpers import column, merged_region

#: Holes each class draws at zero perturbation: the sum of its five cell counts.
_HOLES = {
    "3": 86,
    "4": 86,
    "5": 85,
    "6": 95,
    "8": 95,
    "9": 95,
    "A": 86,
    "B": 86,
    "s1": 86,
    "s2": 86,
    "a10": 87,
    "a11": 87,
    "a20": 81,
    "a21": 83,
    "a31": 88,
    "a33": 89,
    "a41": 87,
}


def _holes(c, layer=(1, 0)):
    """``(x, y, diameter)`` of every hole cut in the guides on ``layer``, in microns, sorted."""
    boxes = [p.bbox() for p in merged_region(c, layer).holes().each()]
    return np.array(sorted((b.center().x, b.center().y, b.width()) for b in boxes)) * 1e-3


def _beam_width(c):
    """Drawn width of a cavity's beam, 10 nanometers in from its ``left`` end."""
    ((bottom, top),) = column(merged_region(c, (1, 0)), c.ports["left"].center[0] + 0.01)
    return top - bottom


class TestPhc:
    """layout.resonators.phc"""

    def test_index2hex(self, subtests):
        with subtests.test("negative indices count down from F"):
            assert [phc._index2hex(i) for i in (-1, -2, -6)] == ["F", "E", "A"]

        with subtests.test("0 to 9 are their own digit"):
            assert "".join(phc._index2hex(i) for i in range(10)) == "0123456789"

        for bad in (-7, 10, 1.0):
            with subtests.test(f"{bad!r} is refused"):
                with pytest.raises(ValueError):
                    phc._index2hex(bad)

    def test_get_class_name(self, subtests):
        with subtests.test(
            "the class is followed by one digit per axis: coupling, dilation, period"
        ):
            assert phc._get_class_name("s1", 1, -1, 2) == "s11F2"

    def test_beam(self, subtests):
        for n_d, center in ((4, 4.5), (5, 5)):
            with subtests.test(
                f"a uniform crystal sits on its lattice, centered on a {n_d}-cell defect"
            ):
                x, a, h = phc._beam((0, 3, n_d, 3, 0), [0.5] * 5, [0.2] * 5)
                np.testing.assert_allclose(x, (np.arange(n_d + 6) - center) * 0.5, atol=1e-12)
                assert set(a) == {0.5} and set(h) == {0.2}

        with subtests.test(
            "the defect blends as 1 - 3x^2 + 2x^3 from its center cell out to the mirror"
        ):
            _, a, _ = phc._beam((0, 1, 7, 1, 0), [0.6, 0.6, 0.33, 0.6, 0.6], [0.3] * 5)
            np.testing.assert_allclose(
                a, [0.6, 0.6, 0.53, 0.4, 0.33, 0.4, 0.53, 0.6, 0.6], atol=1e-12
            )

        with subtests.test("a taper runs linearly from its mirror out to its outermost cell"):
            _, a, h = phc._beam(
                (3, 1, 1, 1, 0), [0.4, 0.6, 0.6, 0.6, 0.6], [0.1, 0.3, 0.3, 0.3, 0.3]
            )
            np.testing.assert_allclose(a[:3], [0.4, 0.5, 0.6], atol=1e-12)
            np.testing.assert_allclose(h[:3], [0.1, 0.2, 0.3], atol=1e-12)

        for n_d in (6, 7):
            with subtests.test(
                f"a mirror-symmetric design is symmetric about its {n_d}-cell defect"
            ):
                x, a, h = phc._beam(
                    (2, 3, n_d, 3, 2), [0.4, 0.6, 0.5, 0.6, 0.4], [0.1, 0.3, 0.2, 0.3, 0.1]
                )
                np.testing.assert_allclose(x, -x[::-1], atol=1e-12)
                np.testing.assert_allclose(h, h[::-1], atol=1e-12)

    def test_nanobeam(self, subtests):
        c = phc._nanobeam([0, 1], [1, 1], [0.4, 0], 0.5, (1, 0), (1, 2), "x")

        with subtests.test("the beam ends at its end cells' outer edges, ported at both ends"):
            box = merged_region(c, (1, 0)).bbox()
            assert (box.left * 1e-3, box.right * 1e-3) == pytest.approx((-0.5, 1.5))
            assert c.ports["left"].center == pytest.approx((-0.5, 0))
            assert c.ports["right"].center == pytest.approx((1.5, 0))
            assert _beam_width(c) == pytest.approx(0.5) == c.ports["right"].width

        with subtests.test("each hole is cut where it sits, and a hole of no size is not cut"):
            np.testing.assert_allclose(_holes(c), [(0, 0, 0.4)], atol=2e-3)

    def test_get_modified_cavity(self, subtests):
        with subtests.test("every class in the design table has its hole count here"):
            assert set(_HOLES) == set(phc._DESIGNS)

        for k, n in _HOLES.items():
            with subtests.test(
                f"class {k} is one guide with its {n} holes cut out, on layer and label_layer only"
            ):
                c = get_modified_cavity(k, layer=(2, 1), label_layer=(2, 2))
                assert merged_region(c, (2, 1)).count() == 1
                assert len(_holes(c, (2, 1))) == n
                assert {tuple(layer) for layer in c.layers} == {(2, 1), (2, 2)}

        with subtests.test("a negative coupling index is refused"):
            with pytest.raises(ValueError, match="coupling_perturb"):
                get_modified_cavity("3", coupling_perturb=-1)

        for k, pitch in (("3", 0.6), ("s1", 0.29)):
            with subtests.test(
                f"class {k}: coupling p adds p**2 left-mirror holes and leaves the right half"
            ):
                base, more = (
                    _holes(get_modified_cavity(k)),
                    _holes(get_modified_cavity(k, coupling_perturb=2)),
                )
                assert len(more) - len(base) == 4
                np.testing.assert_allclose(more[more[:, 0] > 0], base[base[:, 0] > 0], atol=2e-3)
                assert base[0, 0] - more[0, 0] == pytest.approx(4 * pitch, abs=2e-3)

        for k in ("3", "s1", "a10"):
            with subtests.test(f"class {k}: period p scales every hole position by 1 + p/100"):
                base, scaled = (
                    _holes(get_modified_cavity(k)),
                    _holes(get_modified_cavity(k, period_perturb=3)),
                )
                np.testing.assert_allclose(scaled[:, 0], 1.03 * base[:, 0], atol=2e-3)
                np.testing.assert_allclose(scaled[:, 2], base[:, 2], atol=2e-3)

            with subtests.test(
                f"class {k}: dilation p widens the beam by p * 10 nm and shrinks every hole as much"
            ):
                c0, c1 = get_modified_cavity(k), get_modified_cavity(k, dilation_perturb=-1)
                np.testing.assert_allclose(_holes(c1)[:, 2], _holes(c0)[:, 2] + 0.01, atol=2e-3)
                np.testing.assert_allclose(_holes(c1)[:, 0], _holes(c0)[:, 0], atol=2e-3)
                assert _beam_width(c1) == pytest.approx(_beam_width(c0) - 0.01, abs=2e-3)

        with subtests.test("a taper hole biased to nothing is not drawn"):
            assert len(_holes(get_modified_cavity("s1", dilation_perturb=1))) == _HOLES["s1"] - 1

        with subtests.test("the label is the location, the class and its three digits"):
            c = get_modified_cavity("s1", 1, -1, 2, location="e", label_layer=(1, 2))
            assert [label.string for label in c.get_labels(layer=(1, 2))] == ["es11F2"]

        with subtests.test("an unknown class is refused"):
            with pytest.raises(ValueError, match="unknown class_name"):
                get_modified_cavity("7")

    def test_make_taper(self, subtests):
        c = make_taper(w_max=0.8, w_min=0.2, length=10)
        with subtests.test(
            "freespace is the narrow end at -length, waveguide the wide end at zero"
        ):
            assert c.ports["freespace"].center == pytest.approx((-10, 0))
            assert c.ports["freespace"].width == pytest.approx(0.2)
            assert c.ports["waveguide"].center == pytest.approx((0, 0))
            assert c.ports["waveguide"].width == pytest.approx(0.8)

        with subtests.test(
            "the width grows quadratically: a quarter of the way up at the midpoint"
        ):
            ((bottom, top),) = column(merged_region(c, (1, 0)), -5)
            assert top - bottom == pytest.approx(0.2 + 0.6 / 4, abs=2e-3)

        with subtests.test("a nonpositive length is refused"):
            with pytest.raises(ValueError):
                make_taper(length=0)

    def test_edge_cavity(self, subtests):
        drawn = {}
        for flip in (True, False):
            with subtests.test(
                f"flip_cavity={flip}: cavity, taper and bus are one guide from -100 to 30"
            ):
                c = edge_cavity(partial(get_modified_cavity, class_name="s1"), flip_cavity=flip)
                region = merged_region(c, (1, 0))
                box = region.bbox()
                assert region.count() == 1
                assert (box.left * 1e-3, box.right * 1e-3) == pytest.approx((-100, 30), abs=1e-3)
                assert c.ports["freespace"].center == pytest.approx((30, 0))
                assert c.ports["waveguide"].center == pytest.approx((-100, 0))
                drawn[flip] = _holes(c)

        with subtests.test("unflipped, every class tapers out to taper_x=40 as one guide"):
            for k in phc._DESIGNS:
                c = edge_cavity(
                    partial(get_modified_cavity, class_name=k), flip_cavity=False, taper_x=40
                )
                region = merged_region(c, (1, 0))
                assert region.count() == 1, k
                assert region.bbox().right * 1e-3 == pytest.approx(40, abs=1e-3), k

        with subtests.test("flip_cavity turns the cavity end for end about its defect"):
            np.testing.assert_allclose(drawn[True][:, 0], -drawn[False][::-1, 0], atol=2e-3)
            np.testing.assert_allclose(drawn[True][:, 2], drawn[False][::-1, 2], atol=2e-3)

        with subtests.test("cavity_spec=None draws the plain straight alone, with no ports"):
            c = edge_cavity(None, waveguide_x=70)
            box = merged_region(c, (1, 0)).bbox()
            assert (box.left * 1e-3, box.right * 1e-3) == pytest.approx((-70, 0))
            assert len(c.ports) == 0

    def test_cavity_bank(self, subtests):
        s1 = partial(get_modified_cavity, class_name="s1")

        with subtests.test("cavity_i sits on the dy pitch, centered on the bank"):
            c = cavity_bank(s1, N=3, dy=10, center_markers=False)
            assert [c.ports[f"cavity_{i}"].center[1] for i in range(3)] == pytest.approx(
                [-10, 0, 10]
            )

        with subtests.test("the rows sweep the period: hole spans in the ratio 0.99 : 1 : 1.01"):
            h = _holes(cavity_bank(s1, N=3, dy=10, center_markers=False))
            spans = [np.ptp(h[np.isclose(h[:, 1], y, atol=1e-3), 0]) for y in (-10, 0, 10)]
            assert spans == pytest.approx([0.99 * spans[1], spans[1], 1.01 * spans[1]], abs=2e-3)

        with subtests.test("center markers bracket the column one pitch beyond it"):
            region = merged_region(cavity_bank(s1, N=3, dy=10), (1, 0))
            markers = [p.bbox().center().y * 1e-3 for p in region.each() if not p.holes()]
            assert sorted(markers) == pytest.approx([-20, 20])

        with subtests.test("N > 13 is refused"):
            with pytest.raises(ValueError):
                cavity_bank(N=14)

    def test_cavity_resolution_test(self, subtests):
        with subtests.test(
            "every beam has its holes cut out, 18 gaps of each size under its width"
        ):
            # A hole as wide as its beam cuts it through: the 0.3 and 0.4 micron beams keep 14 and 19 of 20 sizes.
            assert len(_holes(cavity_resolution_test(), (2, 1))) == 18 * (14 + 19 + 4 * 20)

    def test_edge_couplers(self, subtests):
        with subtests.test("coupler_i sits on the fiber pitch at the wide end of its taper"):
            c = edge_couplers(N=3, pitch=127)
            ports = [c.ports[f"coupler_{i}"] for i in range(3)]
            np.testing.assert_allclose([p.center for p in ports], [(0, -127), (0, 0), (0, 127)])
            assert [p.width for p in ports] == pytest.approx([0.8] * 3)

    def test_fanout(self, subtests):
        with subtests.test("at its defaults, all eight cavities are drawn with every hole"):
            assert len(_holes(fanout())) == 8 * _HOLES["3"]

        # The shifts and classes the phc tapeouts route.
        for k, shifts in (
            ("3", ((1600, 150), (-2050, 508))),
            ("4", ((1600, 150), (-2050, 508))),
            ("A", ((1600, -50), (-2050, -508))),
            ("B", ((1600, -50), (-2050, -508))),
        ):
            with subtests.test(f"class {k}: every cavity gets its own guide out to its coupler"):
                bank = partial(cavity_bank, cavity_spec=partial(get_modified_cavity, class_name=k))
                c = fanout(N=8, bank=bank, bank_shift=shifts[0], coupler_shift=shifts[1])
                guides = [p for p in merged_region(c, (1, 0)).each() if p.holes()]
                assert [p.holes() for p in guides] == [_HOLES[k]] * 8
                assert [p.bbox().left * 1e-3 for p in guides] == pytest.approx([-2050 - 340] * 8)

    def test_grating_test(self, subtests):
        with subtests.test("the cavity is one guide with the stems of both gratings"):
            c = grating_test(partial(get_modified_cavity, class_name="3"))
            (guide,) = [kdb.Region(p) for p in merged_region(c, (1, 0)).each() if p.holes()]
            assert guide.holes().count() == _HOLES["3"]
            stems = [i.ports["o1"].center for i in c.insts if i.cell.name.startswith("grating")]
            assert len(stems) == 2
            for x, y in stems:
                tip = kdb.Box(
                    round(x * 1e3) - 2, round(y * 1e3) - 2, round(x * 1e3) + 2, round(y * 1e3) + 2
                )
                assert not (guide & kdb.Region(tip)).is_empty()

        with subtests.test("cavity=None draws the grating pair alone, labeled with name"):
            c = grating_test(cavity=None, name="ref")
            assert [label.string for label in c.get_labels(layer=(1, 2))] == ["ref"]
            assert len(_holes(c)) == 0

    def test_thru_waveguide(self, subtests):
        with subtests.test("one guide, length plus each taper's 40 um extension end to end"):
            region = merged_region(thru_waveguide(length=4700), (1, 0))
            assert region.count() == 1
            assert (region.bbox().left * 1e-3, region.bbox().right * 1e-3) == pytest.approx(
                (-2390, 2390)
            )
