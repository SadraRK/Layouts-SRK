"""
Tests for :mod:`layout.superconducting.resonators`.
"""

import inspect
from functools import partial

import gdsfactory as gf
import pytest

from layout.acoustics.phononics import phononic_shield
from layout.core.layers import Layers
from layout.core.text import text
from layout.electrooptics.rf import get_rf_crosssection
from layout.superconducting.microwave import feed_crosssection
from layout.superconducting.resonators import (
    ALP_PAD_PITCH,
    resonator,
    resonator_coupled,
    resonator_pair,
    stub,
)
from tests.helpers import assert_valid_component, mid_gap_offsets, poly_count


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


class TestStubCrossSection:
    """``cross_section`` takes a spec as well as a built cross section."""

    def test_a_spec_draws_the_same_feedline(self):
        spec = partial(get_rf_crosssection, width=160, gap=5.6, ground=150, layer=Layers.metal1)
        c = stub(cross_section=spec)
        assert_valid_component(c)
        assert c.dbbox() == stub().dbbox()
        assert poly_count(c) == poly_count(stub())


DBU = 1000.0

# The smallest meander the ground-pad outline allows, three straights; the 56 mm
# default takes seconds and a hundred thousand polygons to draw.
SHORT = dict(length=1278.3, meander_length=300, radius=100)
# The same, with the first straight run out to full length so the cross section
# can be probed well clear of the turns and the ground-pad wires.
WIDE = dict(length=1728.3, meander_length=400, first_length=0.0, radius=100)


def _region(component, layer):
    """Flattened geometry of ``component`` on ``layer``."""
    return gf.kdb.Region(component.kdb_cell.begin_shapes_rec(gf.get_layer(layer)))


def _clip(region, x0, x1, y0, y1):
    """``region`` inside the (x0, y0)-(x1, y1) window, in microns."""
    box = gf.kdb.Box(*(int(round(v * DBU)) for v in (x0, y0, x1, y1)))
    return region & gf.kdb.Region(box)


def _y_bands(component, layer, x, y_limit, half_width=0.25):
    """Y intervals ``layer`` covers in a thin vertical slice at ``x``, in microns."""
    strip = _clip(
        _region(component, layer), x - half_width, x + half_width, -y_limit, y_limit
    ).merged()
    return sorted((p.bbox().bottom / DBU, p.bbox().top / DBU) for p in strip.each())


def _drawn_centerline(component, wg_width=1):
    """Length of the meander centerline, read off the waveguides drawn along it.

    The cross section carries two ``wg_width`` guides at equal and opposite
    offsets, so what one gains on a turn the other loses and their combined area
    is twice the centerline length times the width. Only the serpentine is
    wanted, so the labels and logos are dropped on their bounding-box width.
    """
    area = sum(
        p.area() / DBU**2
        for p in _region(component, Layers.wg).each()
        if p.bbox().width() > 100 * DBU
    )
    return area / (2 * wg_width)


class TestResonatorLength:
    """The meander is drawn as long as ``length`` asks for."""

    def test_the_drawn_meander_is_the_requested_length(self, subtests):
        for shape in (SHORT, WIDE):
            with subtests.test(length=shape["length"], meander=shape["meander_length"]):
                c = resonator(**shape)
                drawn = _drawn_centerline(c)
                assert drawn == pytest.approx(shape["length"], abs=0.05)
                assert c.info["length"] == pytest.approx(drawn, abs=0.05)


class TestResonatorCrossSection:
    """Signal, two grounds and two waveguides, extruded along one centerline."""

    GROUND_GAP = 20
    GROUND_WIDTH = 2
    WIRE_WIDTH = 0.2
    WG_WIDTH = 1

    def _built(self, wire_width=WIRE_WIDTH):
        """A resonator whose stub is nothing like the default, so nothing can be hard coded."""
        stub_spec = partial(stub, ground_gap=self.GROUND_GAP, ground_width=self.GROUND_WIDTH)
        c = resonator(stub_spec=stub_spec, wire_width=wire_width, **WIDE)
        # transition_length past the stub's far end is where the meander starts.
        return c, stub_spec().ports["r1"].center[0] + 50

    def test_five_sections_sit_symmetrically_about_the_wire(self, subtests):
        c, x0 = self._built()
        probes = [x0 + 100, x0 + 200, x0 + 300]
        offset = (self.GROUND_GAP + self.GROUND_WIDTH) / 2

        with subtests.test("signal on the axis, one ground either side of it"):
            for x in probes:
                bands = _y_bands(c, Layers.metal1, x, y_limit=offset + 2)
                assert len(bands) == 3, (x, bands)
                assert bands[1] == pytest.approx(
                    (-self.WIRE_WIDTH / 2, self.WIRE_WIDTH / 2), abs=0.01
                )
                assert bands[0] == pytest.approx(
                    (-offset - self.GROUND_WIDTH / 2, -offset + self.GROUND_WIDTH / 2), abs=0.01
                )
                assert bands[2] == pytest.approx(
                    (offset - self.GROUND_WIDTH / 2, offset + self.GROUND_WIDTH / 2), abs=0.01
                )

        with subtests.test("two optical waveguides, mirrored about the wire"):
            for x in probes:
                bands = _y_bands(c, Layers.wg, x, y_limit=offset + 2)
                assert len(bands) == 2, (x, bands)
                for band in bands:
                    assert band[1] - band[0] == pytest.approx(self.WG_WIDTH, abs=0.01)
                assert bands[0] == pytest.approx((-bands[1][1], -bands[1][0]), abs=0.01)

        with subtests.test("the whole cross section mirrors about the wire axis"):
            mirror = gf.kdb.Trans(0, True, 0, 0)
            for layer in (Layers.metal1, Layers.wg):
                window = _clip(_region(c, layer), x0 + 50, x0 + 350, -offset - 2, offset + 2)
                assert not window.is_empty()
                assert (window ^ window.transformed(mirror)).is_empty()

        with subtests.test("every optical guide runs down the middle of its gap at any wire width"):
            for wire_width in (0.2, 0.5, 1.0):
                # Two guides on each of the three meander rows this cut crosses.
                offsets = mid_gap_offsets(self._built(wire_width)[0], x0 + 200)
                assert offsets == pytest.approx([0.0] * 6, abs=1e-3), wire_width


class TestResonatorMeanderBounds:
    """The meander arithmetic refuses shapes the ground-pad outline cannot carry."""

    BASE = dict(meander_length=300, radius=100)

    def test_length_bounds(self, subtests):
        with subtests.test("two segments collapse the ground-pad outline"):
            with pytest.raises(ValueError, match="needs three segments"):
                resonator(length=970, **self.BASE)

        with subtests.test("just past that bound it draws three, and the full length"):
            c = resonator(length=980, **self.BASE)
            assert _drawn_centerline(c) == pytest.approx(980, abs=0.05)

        with subtests.test("segments that spend the whole length leave no last straight"):
            with pytest.raises(ValueError, match="leaves nothing for the last"):
                resonator(length=900, n_segments=3, **self.BASE)

        with subtests.test("a last straight past meander_length warns"):
            with pytest.warns(UserWarning, match="past meander_length"):
                resonator(length=1328.32, n_segments=3, **self.BASE)


class TestResonatorLabel:
    """The die label reports the shield the spec actually draws."""

    def test_the_tether_pitch_label_follows_the_spec(self):
        pitch = 2.5
        c = resonator(phononic_shield_spec=partial(phononic_shield, pitch=pitch), **SHORT)

        want = gf.Component()
        want.add_ref(
            text(f"p={pitch:g}um", size=50, justify="center", layer=Layers.wg_doubleetch)
        ).move((-450, -25))

        drawn = _clip(_region(c, Layers.wg_doubleetch), -800, -100, -60, 60)
        assert not drawn.is_empty()
        assert (drawn ^ _region(want, Layers.wg_doubleetch)).is_empty()

    def test_a_label_adds_that_text_beside_the_part(self):
        added = _region(resonator(label="A1", **SHORT), Layers.metal1) - _region(
            resonator(**SHORT), Layers.metal1
        )

        want = gf.Component()
        want.add_ref(text("A1", size=50, justify="center", layer=Layers.metal1)).move((-450, 175))

        assert not added.is_empty()
        assert (added ^ _region(want, Layers.metal1)).is_empty()


class TestResonatorCoupled:
    """The feedline reaches the bond pads without wandering outside them."""

    @staticmethod
    def _spec():
        return partial(resonator, **SHORT)

    def test_the_pads_sit_on_the_standard_pitch_and_the_routes_stay_between(self):
        c = resonator_coupled(resonator_spec=self._spec())

        pad_spec = inspect.signature(resonator_coupled).parameters["pad_spec"].default
        pads = pad_spec(cross_section=feed_crosssection).dbbox()
        body = self._spec()().dbbox()
        want = (
            pads.moved(0, ALP_PAD_PITCH / 2)
            + pads.moved(0, -ALP_PAD_PITCH / 2)
            + body.moved(500, 100)
        )

        assert c.dbbox() == want


class TestResonatorPair:
    """Two padded resonators back to back, the second turned around."""

    def test_the_pair_is_a_half_turn_of_itself(self, subtests):
        spec = partial(resonator_coupled, resonator_spec=partial(resonator, **SHORT))
        c = resonator_pair(resonator_coupled_spec1=spec, resonator_coupled_spec2=spec)

        half_turn = gf.kdb.Trans(2, False, 0, 0)
        for layer in (Layers.metal1, Layers.wg, Layers.wg_doubleetch):
            with subtests.test(layer=str(layer)):
                r = _region(c, layer).merged()
                assert not r.is_empty()
                assert (r ^ r.transformed(half_turn)).is_empty()

        with subtests.test("the two halves sit 8 mm apart"):
            single = spec().dbbox()
            turned = gf.kdb.DBox(-single.right, -single.top, -single.left, -single.bottom)
            assert c.dbbox() == single.moved(-4000, 0) + turned.moved(4000, 0)
