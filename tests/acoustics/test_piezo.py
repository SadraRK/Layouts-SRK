"""Tests for :mod:`layout.acoustics.piezo`.

Every assertion is measured off the drawn metal rather than off the arguments: the
finger pitch and duty from a cut across the aperture, the aperture itself from the
overlap of the two comb electrodes, and the wiring from how many disjoint pieces the
metal merges into. A transducer whose combs are shorted, or whose aperture is a bus gap
longer than asked for, still has the right ports.
"""

import numpy as np
import pytest
import gdsfactory as gf

from layout.core.layers import Layers
from layout.acoustics.piezo import idt_standard, saw_reflect_standard, spudt_idt
from tests.helpers import assert_orientations, assert_has_ports, assert_valid_component

kdb = gf.kdb


def _merged(component, layer=Layers.metal1):
    """Disjoint shapes on ``layer``, after merging touching geometry."""
    region = kdb.Region(component.kdb_cell.begin_shapes_rec(gf.get_layer(layer)))
    region.merge()
    return region


def _boxes(region):
    """``(left, bottom, right, top)`` of every disjoint shape, in microns, sorted by x."""
    out = []
    for polygon in region.each():
        b = polygon.bbox()
        out.append((b.left * 1e-3, b.bottom * 1e-3, b.right * 1e-3, b.top * 1e-3))
    return sorted(out)


def _combs(region):
    """The merged pieces as separate regions, bottom-most first."""
    return sorted((kdb.Region(p) for p in region.each()), key=lambda r: r.bbox().bottom)


def _fingers(region, y):
    """``(left, width)`` of each metal run a horizontal cut at ``y`` crosses."""
    window = kdb.Region(kdb.DBox(-1e4, y - 5e-3, 1e4, y + 5e-3).to_itype(1e-3))
    cut = region & window
    cut.merge()
    return [(left, right - left) for left, _, right, _ in _boxes(cut)]


class TestIdtStandard:
    """Two interleaved combs, one per busline."""

    def test_the_fingers_land_on_the_pitch_at_the_duty_cycle(self, subtests):
        for pitch, n_cell, duty in ((2.0, 5, 0.5), (1.5, 4, 0.3), (3.0, 3, 0.7)):
            c = idt_standard(length=40, pitch=pitch, n_cell=n_cell, duty=duty)
            assert_valid_component(c)
            fingers = _fingers(_merged(c), 22.0)
            case = dict(pitch=pitch, n_cell=n_cell, duty=duty)

            with subtests.test("two fingers per cell", **case):
                assert len(fingers) == 2 * n_cell

            with subtests.test("each `duty * pitch` of metal", **case):
                widths = [w for _, w in fingers]
                assert widths == pytest.approx([duty * pitch] * len(widths), abs=1e-3)

            with subtests.test("on centers one pitch apart", **case):
                centers = [left + w / 2 for left, w in fingers]
                assert centers == pytest.approx(
                    [duty * pitch / 2 + i * pitch for i in range(2 * n_cell)], abs=1e-3
                )

    def test_the_transducer_stops_on_its_last_finger(self, subtests):
        length, pitch, n_cell, duty, bus_w, bus_gap = 40.0, 2.0, 5, 0.5, 4.0, 2.0
        c = idt_standard(
            length=length, pitch=pitch, n_cell=n_cell, duty=duty, bus_w=bus_w, bus_gap=bus_gap
        )
        width = 2 * pitch * n_cell - (1 - duty) * pitch
        aperture = length + 2 * bus_gap
        box = c.dbbox()

        with subtests.test("the buslines run no further than the fingers do"):
            assert box.left == pytest.approx(0.0, abs=1e-3)
            assert box.right == pytest.approx(width, abs=1e-3)

        with subtests.test("and the fingers span the aperture plus its two buslines"):
            assert box.bottom == pytest.approx(-bus_w, abs=1e-3)
            assert box.top == pytest.approx(aperture + bus_w, abs=1e-3)

        with subtests.test("the extent ports sit on the two ends of the metal"):
            assert_has_ports(c, "a1", "a2", "e1", "e2")
            assert c.ports["a1"].center[0] == pytest.approx(box.left, abs=1e-3)
            assert c.ports["a2"].center[0] == pytest.approx(box.right, abs=1e-3)
            assert_orientations(c, {"a1": 180, "a2": 0, "e1": 270, "e2": 90})

        with subtests.test("and the electrical ports on the two buslines"):
            assert c.ports["e1"].center[1] == pytest.approx(box.bottom, abs=1e-3)
            assert c.ports["e2"].center[1] == pytest.approx(box.top, abs=1e-3)

    def test_length_is_the_acoustic_aperture(self, subtests):
        for length in (20.0, 40.0):
            for bus_gap in (1.0, 2.0, 5.0):
                low, high = _combs(_merged(
                    idt_standard(length=length, pitch=2, n_cell=4, bus_gap=bus_gap)
                ))
                # The two combs only face each other over the aperture.
                overlap = low.bbox().top * 1e-3 - high.bbox().bottom * 1e-3
                with subtests.test(length=length, bus_gap=bus_gap):
                    assert overlap == pytest.approx(length, abs=1e-3)

    def test_alternate_fingers_reach_opposite_buses(self, subtests):
        length, pitch, n_cell, duty, bus_gap = 40.0, 2.0, 5, 0.5, 2.0
        region = _merged(
            idt_standard(length=length, pitch=pitch, n_cell=n_cell, duty=duty, bus_gap=bus_gap)
        )

        with subtests.test("an open transducer is two separate combs"):
            assert region.count() == 2

        low, high = _combs(region)
        y = (length + 2 * bus_gap) / 2

        with subtests.test("the lower bus takes the odd fingers"):
            centers = [left + w / 2 for left, w in _fingers(low, y)]
            assert centers == pytest.approx(
                [duty * pitch / 2 + 2 * pitch * i for i in range(n_cell)], abs=1e-3
            )

        with subtests.test("the upper bus takes the even ones, one pitch along"):
            centers = [left + w / 2 for left, w in _fingers(high, y)]
            assert centers == pytest.approx(
                [pitch + duty * pitch / 2 + 2 * pitch * i for i in range(n_cell)], abs=1e-3
            )


class TestSawReflectStandard:
    """The same fingers with the coupling gap closed, so both buses are shorted."""

    def test_the_reflector_shorts_what_the_transducer_leaves_open(self, subtests):
        kwargs = dict(length=40, pitch=2, n_cell=5, duty=0.5, bus_w=4)
        reflector = _merged(saw_reflect_standard(**kwargs))

        with subtests.test("the reflector is one connected grating"):
            assert reflector.count() == 1

        with subtests.test("while the transducer it is built from is two combs"):
            assert _merged(idt_standard(bus_gap=2, **kwargs)).count() == 2

        with subtests.test("it is exactly that transducer with the bus gap closed"):
            shorted = _merged(idt_standard(bus_gap=0, **kwargs))
            assert (reflector ^ shorted).area() == 0

    def test_the_reflector_keeps_the_finger_pitch_and_the_aperture(self, subtests):
        length, pitch, n_cell, duty, bus_w = 40.0, 2.0, 5, 0.5, 4.0
        c = saw_reflect_standard(
            length=length, pitch=pitch, n_cell=n_cell, duty=duty, bus_w=bus_w
        )
        box = c.dbbox()

        with subtests.test("the fingers span the aperture bus to bus"):
            assert box.bottom == pytest.approx(-bus_w, abs=1e-3)
            assert box.top == pytest.approx(length + bus_w, abs=1e-3)

        with subtests.test("on the same pitch and duty as the transducer"):
            fingers = _fingers(_merged(c), length / 2)
            assert len(fingers) == 2 * n_cell
            widths = [w for _, w in fingers]
            assert widths == pytest.approx([duty * pitch] * len(widths), abs=1e-3)


def test_round_corner_rounds_nothing():
    """Pins ``round_corner`` as inert: it is declared, defaulted and never read.

    The two calls differ only in the cell name, so the flag silently doubles the cell
    count of any layout that sweeps it. Delete this test when the corners are actually
    rounded.
    """
    kwargs = dict(length=40, pitch=2, n_cell=5)
    rounded = idt_standard(round_corner=True, **kwargs)
    square = idt_standard(round_corner=False, **kwargs)

    assert rounded.name != square.name
    assert (_merged(rounded) ^ _merged(square)).area() == 0


class TestSpudtIdt:
    """Three electrodes per period: two narrow drivers and one wide reflection center."""

    def test_the_cell_carries_two_eighth_period_drivers_and_a_quarter_period_reflector(
        self, subtests
    ):
        length, period, n_cell, bus_gap = 40.0, 4.0, 3, 2.0
        c = spudt_idt(length=length, period=period, n_cell=n_cell, bus_gap=bus_gap)
        assert_valid_component(c)
        fingers = _fingers(_merged(c), (length + 2 * bus_gap) / 2)

        with subtests.test("three electrodes per period"):
            assert len(fingers) == 3 * n_cell

        with subtests.test("sized P/8, P/8 and P/4"):
            widths = [w for _, w in fingers]
            expected = [period / 8, period / 8, period / 4] * n_cell
            assert widths == pytest.approx(expected, abs=1e-3)

        with subtests.test("at 0, P/4 and 9P/16 into each period"):
            lefts = [left for left, _ in fingers]
            expected = [
                i * period + offset
                for i in range(n_cell)
                for offset in (0.0, period / 4, 9 * period / 16)
            ]
            assert lefts == pytest.approx(expected, abs=1e-3)

    def test_the_reflector_shares_a_bus_with_the_leading_driver(self, subtests):
        length, period, n_cell, bus_gap = 40.0, 4.0, 3, 2.0
        region = _merged(spudt_idt(length=length, period=period, n_cell=n_cell, bus_gap=bus_gap))

        with subtests.test("the transducer is two separate electrodes"):
            assert region.count() == 2

        low, high = _combs(region)
        y = (length + 2 * bus_gap) / 2

        with subtests.test("the lower bus carries the leading driver and the reflector"):
            assert _fingers(low, y) == pytest.approx(
                [
                    v
                    for i in range(n_cell)
                    for v in (
                        (i * period, period / 8),
                        (i * period + 9 * period / 16, period / 4),
                    )
                ],
                abs=1e-3,
            )

        with subtests.test("and the upper bus only the trailing driver"):
            assert _fingers(high, y) == pytest.approx(
                [(i * period + period / 4, period / 8) for i in range(n_cell)], abs=1e-3
            )

    def test_the_transducer_spans_a_whole_number_of_periods(self, subtests):
        length, period, n_cell, bus_w, bus_gap = 40.0, 4.0, 3, 2.0, 2.0
        c = spudt_idt(
            length=length, period=period, n_cell=n_cell, bus_w=bus_w, bus_gap=bus_gap
        )
        box = c.dbbox()

        with subtests.test("the buslines set the extent, at one period per cell"):
            assert box.left == pytest.approx(0.0, abs=1e-3)
            assert box.right == pytest.approx(n_cell * period, abs=1e-3)

        with subtests.test("and the aperture plus its two buslines the height"):
            assert box.bottom == pytest.approx(-bus_w, abs=1e-3)
            assert box.top == pytest.approx(length + 2 * bus_gap + bus_w, abs=1e-3)

        with subtests.test("the extent port is as wide as the aperture and its bus gaps"):
            assert c.ports["a1"].width == pytest.approx(length + 2 * bus_gap, abs=1e-3)
            assert_orientations(c, {"a1": 180, "e1": 270, "e2": 90})


class TestTheDrawnLayerIsContained:
    """Everything an IDT draws must land on the layer it was handed; stray geometry on a
    neighbouring mask level is invisible in a bbox check and fatal on a real reticle."""

    def test_the_requested_layer_is_the_only_one_drawn(self, subtests):
        component = idt_standard(length=50, pitch=4, n_cell=5, layer=Layers.metal2)
        drawn = [
            component.kcl.layout.get_info(index)
            for index in component.kcl.layout.layer_indexes()
            if not kdb.Region(component.kdb_cell.begin_shapes_rec(index)).is_empty()
        ]
        with subtests.test("nothing lands beside the requested layer"):
            assert len(drawn) == 1
        with subtests.test("and that layer carries the two combs"):
            region = kdb.Region(
                component.kdb_cell.begin_shapes_rec(gf.get_layer(Layers.metal2))).merged()
            assert region.count() == 2
