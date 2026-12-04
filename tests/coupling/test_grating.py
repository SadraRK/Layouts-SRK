"""
Tests for layout.coupling.grating.
"""

import gdsfactory as gf
import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.coupling.grating import grating, grating_loopback, render_focusing_grating
from layout.coupling.testing import connect_grating_couplers

# The stub grating is a cell factory, so it has to be declared once for the whole session.
from tests.coupling.test_testing import MARKER, _grating_offset, _region, _spans, _stub_grating
from tests.helpers import assert_has_ports, assert_valid_component

ELEMENT = {  # a pdk focusing_grating payload; teeth are (gap, tooth)
    "teeth": [[0.3, 0.2], [0.35, 0.22], [0.4, 0.25]],
    "neff_slab": 2.0,
    "focus_distance": 10.0,
    "wavelength": 0.78,
    "wg_width": 0.4,
    "support_width": 0.0,
    "layer": "wg",
}


@gf.cell
def _straight_device(length=30.0):
    """A plain waveguide straight, ``o1`` facing west and ``o2`` east."""
    c = gf.Component()
    c.add_polygon([(0, -0.4), (length, -0.4), (length, 0.4), (0, 0.4)], layer=Layers.wg)
    c.add_port("o1", center=(0, 0), width=0.8, orientation=180, layer=Layers.wg)
    c.add_port("o2", center=(length, 0), width=0.8, orientation=0, layer=Layers.wg)
    return c


def _at_origin(region):
    """*region* translated so its bounding box starts at the origin."""
    b = region.bbox()
    return region.transformed(kdb.Trans(-kdb.Vector(b.left, b.bottom)))


def _tip_count(c, width, tol=0.01):
    """Number of drawn edges *width* microns long -- a taper's narrow end, say."""
    return sum(
        abs(e.length() * c.kcl.dbu - width) < tol
        for poly in _region(c, Layers.wg).each()
        for e in poly.each_edge()
    )


def _first_period(c, y=0.0005):
    """Drawn ``(tooth, gap)`` of the leading grating period, cut just off ``y = 0``."""
    xs = []
    polys = c.copy().get_polygons(merge=True, by="tuple", layers=[Layers.wg])
    for poly in polys[tuple(Layers.wg)]:
        pts = np.array([[p.x, p.y] for p in poly.each_point_hull()], float) / 1000
        for (x1, y1), (x2, y2) in zip(pts, np.roll(pts, -1, axis=0)):
            if (y1 - y) * (y2 - y) < 0:
                xs.append(x1 + (x2 - x1) * (y - y1) / (y2 - y1))
    xs.sort()
    return xs[3] - xs[2], xs[4] - xs[3]  # past the taper and the fill it sits on


class TestGratings:
    """layout.coupling.grating"""

    def test_grating(self, subtests):
        with subtests.test("returns component with geometry and o1 port"):
            c = grating()
            assert_valid_component(c)
            assert_has_ports(c, "o1")

        with subtests.test("o1 port width matches parameter"):
            np.testing.assert_allclose(grating(width=1.2).ports["o1"].width, 1.2, atol=1e-3)

        with subtests.test("different period produces different geometry"):
            bb1 = grating(period=0.7).dbbox()
            bb2 = grating(period=1.0).dbbox()
            assert bb1.width() != pytest.approx(
                bb2.width(), rel=1e-3
            ) or bb1.height() != pytest.approx(bb2.height(), rel=1e-3)

        with subtests.test("each bias lands on its own half, so either lengthens the period"):
            for period in (0.8, 1.0):
                for bias_tooth in (-0.1, 0, 0.05):
                    for bias_gap in (-0.1, 0, 0.1):
                        tooth, gap = _first_period(
                            grating(period=period, bias_tooth=bias_tooth, bias_gap=bias_gap)
                        )
                        np.testing.assert_allclose(
                            [tooth, gap, tooth + gap],
                            [
                                period / 2 + bias_tooth,
                                period / 2 + bias_gap,
                                period + bias_tooth + bias_gap,
                            ],
                            atol=2e-3,
                        )

        with subtests.test("bias_period splits evenly between tooth and gap"):
            for bias_period in (-0.1, 0.05):
                for bias_tooth, bias_gap in ((0, 0), (0.05, -0.02)):
                    tooth, gap = _first_period(
                        grating(bias_period=bias_period, bias_tooth=bias_tooth, bias_gap=bias_gap)
                    )
                    np.testing.assert_allclose(
                        [tooth, gap],
                        [0.4 + bias_period / 2 + bias_tooth, 0.4 + bias_period / 2 + bias_gap],
                        atol=2e-3,
                    )

        with subtests.test("nothing is drawn off the waveguide layer"):
            assert list(grating().layers) == [tuple(Layers.wg)]

        with subtests.test("n_periods, taper_length, taper_angle and wavelength are forwarded"):
            for kwargs in (
                {"n_periods": 30},
                {"taper_length": 60},
                {"taper_angle": 45},
                {"wavelength": 1.31},
            ):
                settings = dict(n_periods=12, taper_length=20, taper_angle=20, wavelength=1.55)
                settings.update(kwargs)
                ref = gf.Component()
                ref.add_ref(
                    gf.components.grating_coupler_elliptical_uniform(
                        period=0.8,
                        bias_gap=0,
                        layer_slab=None,
                        cross_section=gf.cross_section.strip(width=0.8, layer=Layers.wg),
                        **settings,
                    )
                ).move((-24, 0))
                drawn = _region(grating(**kwargs), Layers.wg)
                assert (drawn ^ _region(ref, Layers.wg)).is_empty(), kwargs
                assert not (drawn ^ _region(grating(), Layers.wg)).is_empty(), kwargs

        with subtests.test("layer_slab draws a slab on its layer"):
            slab = grating(layer_slab=Layers.globalmarker)
            assert not _region(slab, Layers.globalmarker).is_empty()
            assert (_region(slab, Layers.wg) ^ _region(grating(), Layers.wg)).is_empty()


class TestGratingLoopback:
    """layout.coupling.grating.grating_loopback"""

    def test_places_its_pair_like_connect_grating_couplers(self, subtests):
        """The two builders draw the same grating pair, indexed by the rotation each is placed at.

        Their docstrings claim opposite ``separation`` conventions, but the sign flip and the
        swapped input/output roles cancel, so the geometry is identical up to a translation.
        """
        for separation in ((-50, 50), (0, 100), (-20, 30), (30, -40)):
            paired = _at_origin(
                _region(
                    connect_grating_couplers(grating_spec=_stub_grating, separation=separation),
                    MARKER,
                )
            )
            for reduce_etaloning in (False, True):
                with subtests.test(f"separation={separation}, etaloning={reduce_etaloning}"):
                    looped = _at_origin(
                        _region(
                            grating_loopback(
                                grating_spec=_stub_grating,
                                separation=separation,
                                reduce_etaloning=reduce_etaloning,
                            ),
                            MARKER,
                        )
                    )
                    assert (looped ^ paired).area() == 0

    def test_separation_displaces_the_output_grating(self):
        """``separation`` displaces the pair from each other by exactly that, whatever its sign."""
        reference = (-50, 50)
        base = _grating_offset(grating_loopback(grating_spec=_stub_grating, separation=reference))
        for separation in ((0, 200), (-100, 150), (60, -40)):
            moved = _grating_offset(
                grating_loopback(grating_spec=_stub_grating, separation=separation)
            )
            np.testing.assert_allclose(
                moved - base, np.array(reference) - np.array(separation), atol=1e-3
            )

    def test_through_guide(self, subtests):
        teeth = _region(grating(), Layers.wg).count() - 1  # a body, plus one poly per tooth
        plain = _region(grating_loopback(reduce_etaloning=False), Layers.wg)

        with subtests.test("the route joins both gratings into a single guide"):
            assert plain.count() == 2 * teeth + 1

        with subtests.test("reduce_etaloning hangs one separate tap arm off it"):
            tapped = _region(grating_loopback(reduce_etaloning=True), Layers.wg)
            assert tapped.count() == plain.count() + 1
            assert tapped.area() > plain.area()

        with subtests.test("and terminates both of the tap's dumped ends in a radiating taper"):
            for reduce_etaloning, tips in ((False, 0), (True, 2)):
                c = grating_loopback(grating_spec=_stub_grating, reduce_etaloning=reduce_etaloning)
                assert _tip_count(c, 0.2) == tips

        with subtests.test("a device is spliced into the guide, not hung off it"):
            spliced = _region(
                grating_loopback(device_spec=_straight_device, reduce_etaloning=False), Layers.wg
            )
            assert spliced.count() == 2 * teeth + 1
            assert spliced.area() > plain.area()

        with subtests.test("nothing is drawn off the waveguide layer"):
            c = grating_loopback()
            assert [layer for layer in c.layers if not _region(c, layer).is_empty()] == [
                tuple(Layers.wg)
            ]


class TestRenderFocusingGrating:
    """layout.coupling.grating.render_focusing_grating"""

    def test_render_focusing_grating(self, subtests, monkeypatch):
        with subtests.test("a layer override moves the whole element"):
            default = render_focusing_grating(ELEMENT, num_points=20)
            moved = render_focusing_grating(ELEMENT, num_points=20, layer=Layers.grating)
            assert list(default.layers) == [tuple(Layers.wg)]
            assert list(moved.layers) == [tuple(Layers.grating)]
            assert moved.ports["o1"].layer == gf.get_layer(Layers.grating)
            assert (_region(moved, Layers.grating) ^ _region(default, Layers.wg)).area() == 0

        with subtests.test("the payload's own layer is the drawn layer"):
            stored = render_focusing_grating({**ELEMENT, "layer": "grating"}, num_points=20)
            assert list(stored.layers) == [tuple(Layers.grating)]

        with subtests.test("a width override reopens the taper without moving the teeth"):
            default = render_focusing_grating(ELEMENT, num_points=64)
            wider = render_focusing_grating(ELEMENT, num_points=64, width=1.0)
            assert default.ports["o1"].width == pytest.approx(ELEMENT["wg_width"])
            assert wider.ports["o1"].width == pytest.approx(1.0)

            for c, width in ((default, ELEMENT["wg_width"]), (wider, 1.0)):
                narrow_end = float(c.ports["o1"].center[0]) + 0.05
                ((lo, hi),) = _spans(c, Layers.wg, x=narrow_end)
                assert hi - lo == pytest.approx(width, abs=0.02)

            # The fiber spot sets the teeth, so every arc still crosses the axis where it did.
            assert _spans(wider, Layers.wg, y=0.0) == pytest.approx(
                _spans(default, Layers.wg, y=0.0)
            )

        with subtests.test("without an active PDK it draws what it draws with one"):
            reference = render_focusing_grating(ELEMENT, num_points=20)
            monkeypatch.setattr(gf.pdk, "_ACTIVE_PDK", None)
            bare = render_focusing_grating(ELEMENT, num_points=20)
            assert (_region(bare, Layers.wg) ^ _region(reference, Layers.wg)).is_empty()

        with subtests.test("a gap bias opens no slit where the leading tooth is merged"):
            params = {
                "teeth": [[0.0, 0.3], [0.3, 0.3], [0.3, 0.3]],
                "neff_slab": 2.0,
                "focus_distance": 10.0,
                "wavelength": 1.55,
                "wg_width": 0.5,
                "support_width": 0.0,
            }
            plain = render_focusing_grating(params)
            biased = render_focusing_grating(params, bias_gap=0.02)
            assert len(_spans(biased, Layers.wg, y=0.0)) == len(_spans(plain, Layers.wg, y=0.0))
