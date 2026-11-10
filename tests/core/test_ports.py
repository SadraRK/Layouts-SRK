"""
Tests for layout.core.ports.

The `Port(center, orientation)` convenience factory, the port helper free
functions (`flipped` / `rotated` / `copy` / `translated` / `measure` / `extend_to`),
and `install()`, which attaches the helpers as methods on ``gf.Port`` itself.
The method tests deliberately cover the three round-trips that silently
demote a Port *subclass* (direct construction, component read-back, instance
read-back) -- the reason the methods are patched onto ``gf.Port`` instead.
"""

from functools import partial

import gdsfactory as gf
import kfactory as kf
import numpy as np
import pytest

from layout.core.layers import Layers
from layout.core.ports import (
    Port,
    bend_by,
    bend_left,
    bend_right,
    bend_towards,
    bind,
    copy,
    extend,
    extend_to,
    flipped,
    get_direction,
    get_intersection,
    install,
    measure,
    mirrored,
    rotated,
    route_to,
    translated,
)

LAYER = 1


def _poly_count(c):
    return sum(len(v) for v in c.get_polygons().values())


class TestPortFactory:
    """layout.core.ports.Port"""

    def test_factory(self, subtests):
        with subtests.test("positional center and orientation"):
            p = Port((3.0, -2.0), 90)
            assert isinstance(p, gf.Port)
            np.testing.assert_allclose(p.center, (3.0, -2.0))
            assert p.orientation == pytest.approx(90)

        with subtests.test("defaults: width, layer, name"):
            p = Port((0, 0), 0)
            assert p.width == pytest.approx(1.0)
            assert p.layer == gf.get_layer(Layers.wg)
            assert p.name == "o1"

        with subtests.test("layer tuple is resolved to an index"):
            p = Port((0, 0), 0, layer=(2, 0))
            assert p.layer == gf.get_layer((2, 0))

        with subtests.test("orientation duck-types: vector and Port"):
            assert Port((0, 0), (0, 1)).orientation == pytest.approx(90)
            assert Port((0, 0), (-1, -1)).orientation == pytest.approx(
                225
            )  # normalized to [0, 360)
            ref = Port((5, 5), 37)
            assert Port((0, 0), ref).orientation == pytest.approx(37)

        with subtests.test("center duck-types: Port"):
            ref = Port((7, 8), 0)
            np.testing.assert_allclose(Port(ref, 90).center, (7, 8))

        with subtests.test("port_type"):
            assert Port((0, 0), 0).port_type == "optical"
            assert Port((0, 0), 0, port_type="electrical").port_type == "electrical"

        with subtests.test("plain gf.Port comes back from a component"):
            c = gf.Component()
            c.add_port(name="o1", port=Port((5, 5), 180, width=0.5))
            q = c.ports["o1"]
            np.testing.assert_allclose(q.center, (5, 5))
            assert q.orientation == pytest.approx(180)


class TestPortHelpers:
    """flipped / rotated / copy / translated / measure free functions."""

    def test_helpers(self, subtests):
        p = Port((1.0, 2.0), 30, width=0.8, layer=LAYER, name="sig")

        with subtests.test("flipped rotates orientation 180"):
            q = flipped(p)
            assert q.orientation == pytest.approx(210)
            np.testing.assert_allclose(q.center, p.center)
            assert flipped(q).orientation == pytest.approx(30)

        with subtests.test("rotated in place changes orientation only"):
            q = rotated(p, 60)
            assert q.orientation == pytest.approx(90)
            np.testing.assert_allclose(q.center, p.center)

        with subtests.test("rotated about a center moves the port"):
            q = rotated(Port((10, 0), 0), 90, center=(0, 0))
            np.testing.assert_allclose(q.center, (0, 10), atol=1e-9)
            assert q.orientation == pytest.approx(90)

        with subtests.test("translated duck-types the displacement"):
            np.testing.assert_allclose(translated(p, 10, -3).center, (11, -1))
            np.testing.assert_allclose(translated(p, (10, -3)).center, (11, -1))
            np.testing.assert_allclose(translated(p, 10).center, (11, 2))
            assert translated(p, 10).orientation == pytest.approx(p.orientation)

    def test_copy_overrides(self, subtests):
        p = Port((1, 2), 30, width=0.5, name="sig")

        with subtests.test("no-args copy defers to kfactory"):
            q = copy(p)
            np.testing.assert_allclose(q.center, p.center)
            assert q.width == pytest.approx(p.width)

        with subtests.test("keyword overrides construct a fresh port"):
            q = copy(p, center=(9, 9), orientation=45, width=1.5, name="new")
            np.testing.assert_allclose(q.center, (9, 9))
            assert q.orientation == pytest.approx(45)
            assert q.width == pytest.approx(1.5)
            assert q.name == "new"
            # p untouched
            np.testing.assert_allclose(p.center, (1, 2))
            assert p.width == pytest.approx(0.5)

        with subtests.test("overrides duck-type: layer tuple, vector orientation, Port center"):
            q = copy(p, layer=(2, 0), orientation=(0, -1), center=Port((4, 4), 0))
            assert q.layer == gf.get_layer((2, 0))
            assert q.orientation == pytest.approx(270)  # normalized to [0, 360)
            np.testing.assert_allclose(q.center, (4, 4))

        with subtests.test("info is preserved"):
            src = Port((0, 0), 0)
            src.info["pathlength"] = 42.0
            assert copy(src, width=2.0).info.get("pathlength") == pytest.approx(42.0)

        with subtests.test("port_type survives every override-copy path"):
            e = Port((0, 0), 0, width=2.0, port_type="electrical")
            assert copy(e, width=3.0).port_type == "electrical"
            assert translated(e, 10).port_type == "electrical"
            assert extend(e, 25).port_type == "electrical"
            assert copy(e, port_type="optical").port_type == "optical"

        with subtests.test("pathlength override resets the accounting"):
            q = extend(Port((0, 0), 0), 25)
            assert copy(q, pathlength=0).pathlength == pytest.approx(0.0)

        with subtests.test("kfactory trans keyword still works through the wrapper"):
            q = copy(p, trans=kf.kdb.Trans.R0)
            np.testing.assert_allclose(q.center, p.center)

        with subtests.test("unknown fields rejected"):
            with pytest.raises(TypeError, match="unknown field"):
                copy(p, widht=2.0)

        with subtests.test("trans + overrides rejected"):
            with pytest.raises(TypeError):
                copy(p, "bogus", width=2.0)
            with pytest.raises(TypeError):
                copy(p, trans=kf.kdb.Trans.R0, width=2.0)

    def test_mirror(self, subtests):
        with subtests.test("across a vertical line"):
            q = mirrored(Port((2, 5), 0), x=10)
            np.testing.assert_allclose(q.center, (18, 5))
            assert q.orientation == pytest.approx(180)

        with subtests.test("across a horizontal line"):
            q = mirrored(Port((2, 5), 90), y=0)
            np.testing.assert_allclose(q.center, (2, -5))
            assert q.orientation == pytest.approx(270)

        with subtests.test("across a port's line"):
            axis = Port((0, 0), 45)
            q = mirrored(Port((10, 0), 0), axis)
            np.testing.assert_allclose(q.center, (0, 10), atol=1e-9)
            assert q.orientation == pytest.approx(90)

        with subtests.test("involution: mirroring twice restores"):
            p = Port((3, 7), 33)
            q = mirrored(mirrored(p, x=5), x=5)
            np.testing.assert_allclose(q.center, p.center, atol=1e-9)
            assert q.orientation == pytest.approx(p.orientation)

        with subtests.test("exactly one line required"):
            with pytest.raises(ValueError):
                mirrored(Port((0, 0), 0))
            with pytest.raises(ValueError):
                mirrored(Port((0, 0), 0), x=1, y=2)

    def test_measure(self, subtests):
        p = Port((0, 0), 45)  # diagonal port at origin

        with subtests.test("euclidean to a port or point"):
            assert measure(p, Port((3, 4), 0)) == pytest.approx(5.0)
            assert measure(p, (3, 4)) == pytest.approx(5.0)

        with subtests.test("plain axis distance"):
            assert measure(Port((2, 7), 0), x=10) == pytest.approx(8.0)
            assert measure(Port((2, 7), 0), y=10) == pytest.approx(3.0)

        with subtests.test("along: projection onto the port direction"):
            # target at (10, 0); port runs at 45 deg -> projection 10/sqrt(2)
            assert measure(p, (10, 0), along=True) == pytest.approx(10 / np.sqrt(2))
            # target behind the port is negative
            assert measure(p, (-10, -10), along=True) == pytest.approx(-np.sqrt(200))

        with subtests.test("along: ray hits an axis line"):
            assert measure(p, x=10, along=True) == pytest.approx(10 * np.sqrt(2))
            assert measure(p, y=5, along=True) == pytest.approx(5 * np.sqrt(2))
            assert measure(Port((20, 0), 180), x=5, along=True) == pytest.approx(15.0)

        with subtests.test("parallel to the axis line raises"):
            with pytest.raises(ValueError, match="parallel"):
                measure(Port((0, 0), 90), x=10, along=True)

        with subtests.test("exactly one target required"):
            with pytest.raises(ValueError):
                measure(p)
            with pytest.raises(ValueError):
                measure(p, (1, 1), x=5)

    def test_extend_to(self, subtests):
        with subtests.test("to a vertical line"):
            q = extend_to(Port((2, 7), 0), x=50)
            np.testing.assert_allclose(q.center, (50, 7))

        with subtests.test("to another port's perpendicular"):
            q = extend_to(Port((0, 0), 0), Port((30, 99), 90))
            np.testing.assert_allclose(q.center, (30, 0))

        with subtests.test("target behind the port raises unless opted in"):
            with pytest.raises(ValueError, match="behind"):
                extend_to(Port((50, 0), 0), x=30)
            q = extend_to(Port((50, 0), 0), x=30, allow_backwards=True)
            np.testing.assert_allclose(q.center, (30, 0))

    def test_bend_by(self, subtests):
        """A relative turn carries a direction as well as a size: an orientation alone cannot
        tell a CW half turn from a CCW one, nor +270 from -90, so these measure where it lands."""
        radius = 200

        def end(angle, **kwargs):
            port = gf.Port(
                name="p",
                center=(0.0, 0.0),
                width=1.0,
                orientation=0,
                layer=gf.get_layer(Layers.wg),
                port_type="optical",
            )
            out = bend_by(port, angle, add_to_component=gf.Component(), radius=radius, **kwargs)
            return np.asarray(out.dcenter, float)

        with subtests.test("positive turns left and negative turns right"):
            assert bend_by(Port((0, 0), 45, width=0.5), angle=90).orientation % 360 == (
                pytest.approx(135)
            )
            assert bend_by(Port((0, 0), 90, width=0.5), angle=-90).orientation % 360 == (
                pytest.approx(0)
            )

        with subtests.test("bend_left and bend_right are quarter turns either way"):
            assert bend_left(Port((0, 0), 45, width=0.5)).orientation % 360 == pytest.approx(135)
            assert bend_right(Port((0, 0), 45, width=0.5)).orientation % 360 == pytest.approx(315)

        with subtests.test("zero is a no-op"):
            p = Port((3.0, 4.0), 30, width=0.5)
            r = bend_by(p, angle=0)
            np.testing.assert_allclose(r.center, p.center)
            assert r.orientation == pytest.approx(30)

        with subtests.test("a CCW half turn goes up and a CW one down"):
            assert end(180) == pytest.approx(np.array([0.0, 2 * radius]), abs=1e-3)
            assert end(-180) == pytest.approx(np.array([0.0, -2 * radius]), abs=1e-3)

        with subtests.test("a turn past a half circle takes the long way"):
            assert end(270) == pytest.approx(np.array([-radius, radius]), abs=1e-3)
            assert end(-270) == pytest.approx(np.array([-radius, -radius]), abs=1e-3)

        with subtests.test("an almost whole turn comes back beside the start"):
            # R sin(359 deg), +-R (1 - cos(359 deg)), on the side the winding took it round.
            radians = np.deg2rad(359)
            x, y = radius * np.sin(radians), radius * (1 - np.cos(radians))
            assert end(359) == pytest.approx(np.array([x, y]), abs=1e-2)
            assert end(-359) == pytest.approx(np.array([x, -y]), abs=1e-2)

        with subtests.test("turns below a half circle are untouched"):
            for angle, expected in (
                (90, (200.0, 200.0)),
                (-90, (200.0, -200.0)),
                (45, (141.42, 58.58)),
            ):
                assert end(angle) == pytest.approx(np.array(expected), abs=0.02), angle

        with subtests.test("an explicit direction override still wins"):
            assert end(90, direction_override=1) == pytest.approx(
                np.array([radius, radius]), abs=1e-3
            )
            assert end(90, direction_override=-1) == pytest.approx(
                np.array([-radius, -radius]), abs=1e-3
            )
            # Where bend_by derives an override of its own, the caller's must still win.
            assert end(270, direction_override=-1) == pytest.approx(
                np.array([radius, -radius]), abs=1e-3
            )

        with subtests.test("a whole turn is refused"):
            with pytest.raises(ValueError, match="full turn"):
                end(360)


class TestInstalledMethods:
    """Helpers as methods on gf.Port (installed by layout.core import)."""

    def test_methods_present_after_roundtrips(self, subtests):
        # These three round-trips reconstruct a fresh DPort each time; a
        # subclass would lose its methods here.
        with subtests.test("on a directly constructed port"):
            p = Port((0, 0), 0)
            assert p.flipped().orientation == pytest.approx(180)

        with subtests.test("on a component read-back port"):
            c = gf.Component()
            c.add_port(name="o1", port=Port((0, 0), 0, width=0.5))
            assert c.ports["o1"].flipped().orientation == pytest.approx(180)

        with subtests.test("on an instance port"):
            inner = gf.Component()
            inner.add_polygon([(0, 0), (10, 0), (10, 1)], layer=LAYER)
            inner.add_port(name="o1", center=(0, 0.5), width=0.5, orientation=180, layer=LAYER)
            outer = gf.Component()
            ref = outer.add_ref(inner)
            assert ref.ports["o1"].flipped().orientation == pytest.approx(0)

        with subtests.test("on a port.copy()"):
            p = Port((0, 0), 0).copy()
            assert p.flipped().orientation == pytest.approx(180)

    def test_methods_match_free_functions(self, subtests):
        p = Port((0, 0), 30, width=0.5)
        q = Port((100, 50), 120, width=0.5)

        with subtests.test("extend"):
            a, b = p.extend(25), extend(p, 25)
            np.testing.assert_allclose(a.center, b.center)
            assert a.orientation == pytest.approx(b.orientation)

        with subtests.test("bend_towards dry run"):
            a = p.bend_towards(orientation=90)
            b = bend_towards(p, orientation=90)
            np.testing.assert_allclose(a.center, b.center)
            assert a.orientation == pytest.approx(b.orientation)

        with subtests.test("bend_towards duck-types the direction"):
            by_angle = p.bend_towards(orientation=90)
            by_vector = p.bend_towards(orientation=(0, 1))
            by_port = p.bend_towards(orientation=Port((0, 0), 90))
            np.testing.assert_allclose(by_vector.center, by_angle.center)
            np.testing.assert_allclose(by_port.center, by_angle.center)

        with subtests.test("bend_towards duck-types a scalar bend as its radius"):
            r100 = p.bend_towards(orientation=90, bend=100)
            r300 = p.bend_towards(orientation=90, bend=300)
            assert np.mod(r100.orientation, 360) == pytest.approx(90, abs=0.5)
            d100 = np.linalg.norm(np.array(r100.center) - np.array(p.center))
            d300 = np.linalg.norm(np.array(r300.center) - np.array(p.center))
            assert d300 > 2 * d100  # bigger radius -> bigger bend footprint

        with subtests.test("radius= overrides the bend's own radius"):
            fac = partial(gf.components.bend_circular_all_angle, radius=150)
            baked = p.bend_towards(orientation=90, bend=fac)
            forced = p.bend_towards(orientation=90, bend=fac, radius=300)
            direct = p.bend_towards(
                orientation=90, bend=partial(gf.components.bend_circular_all_angle, radius=300)
            )
            assert forced.pathlength == pytest.approx(direct.pathlength)
            assert forced.pathlength > baked.pathlength
            np.testing.assert_allclose(forced.center, direct.center, atol=1e-6)
            # also over a scalar bend and over the default
            assert p.bend_towards(orientation=90, bend=100, radius=300).pathlength == pytest.approx(
                p.bend_towards(orientation=90, radius=300).pathlength
            )
            with pytest.raises(ValueError, match="radius must be positive"):
                p.bend_towards(orientation=90, radius=0)

        with subtests.test("cardinal and relative bends take radius="):
            for turn in (
                p.bend_west,
                p.bend_east,
                p.bend_north,
                p.bend_south,
                p.bend_left,
                p.bend_right,
            ):
                small = turn(radius=50)
                big = turn(radius=200)
                assert np.mod(small.orientation, 360) == pytest.approx(np.mod(big.orientation, 360))
                # rel tolerance: the drawn bend snaps to the layout grid
                assert big.pathlength == pytest.approx(4 * small.pathlength, rel=1e-3)
            assert p.bend_by(45, radius=200).pathlength == pytest.approx(
                4 * p.bend_by(45, radius=50).pathlength, rel=1e-3
            )

        with subtests.test("cardinal and relative bends"):
            assert np.mod(p.bend_east().orientation, 360) == pytest.approx(0)
            assert np.mod(p.bend_west().orientation, 360) == pytest.approx(180)
            assert np.mod(p.bend_north().orientation, 360) == pytest.approx(90)
            assert np.mod(p.bend_south().orientation, 360) == pytest.approx(270)
            assert np.mod(p.bend_by(45).orientation, 360) == pytest.approx(75)

        with subtests.test("direction and position properties"):
            np.testing.assert_allclose(p.direction, get_direction(p))
            np.testing.assert_allclose(p.position, np.asarray(p.center, dtype=float))
            assert isinstance(p.position, np.ndarray)
            np.testing.assert_allclose(q.position - p.position, (100, 50))

        with subtests.test("intersect"):
            np.testing.assert_allclose(p.intersect(q), get_intersection(p, q))

        with subtests.test("intersect duck-types a (point, direction) ray"):
            a = Port((0, 0), 0)
            expected = get_intersection(a, Port((5, -3), 90))
            np.testing.assert_allclose(a.intersect(((5, -3), 90)), expected)
            np.testing.assert_allclose(a.intersect(((5, -3), (0, 1))), expected)
            np.testing.assert_allclose(get_intersection(((0, 0), 0), ((5, -3), 90)), expected)

        with subtests.test("measure / rotated / translated / copy"):
            assert p.measure(q) == pytest.approx(measure(p, q))
            assert p.measure(x=50, along=True) == pytest.approx(measure(p, x=50, along=True))
            assert p.rotated(15).orientation == pytest.approx(45)
            assert p.copy(orientation=77).orientation == pytest.approx(77)
            np.testing.assert_allclose(p.translated(5, 5).center, (5, 5))
            np.testing.assert_allclose(p.translated((5, 5)).center, (5, 5))

        with subtests.test("extend_to"):
            np.testing.assert_allclose(Port((0, 0), 0).extend_to(x=40).center, (40, 0))

        with subtests.test("route_to returns the far-end port with accumulated pathlength"):
            c = gf.Component()
            a = Port((0, 0), 0, width=0.5, layer=LAYER).extend(40, add_to_component=c)
            b = Port((340, 300), 90, width=0.5, layer=LAYER)
            end = a.route_to(b, method="ata", radius=100, add_to_component=c)
            assert isinstance(end, gf.Port)
            np.testing.assert_allclose(end.center, b.center)
            assert end.orientation == pytest.approx(b.orientation)
            assert end.pathlength > 40 + 450  # extend + at least the separation
            assert _poly_count(c) > 1  # route geometry actually placed
            free = route_to(a, b, method="ata", radius=100)  # dry: no placement
            assert free.pathlength == pytest.approx(end.pathlength)
            off = a.route_to(b, method="ata", radius=100, add_to_component=False)
            # A dry run measures the analytic path; a placed one is grid-snapped.
            assert off.pathlength == pytest.approx(end.pathlength, abs=2 * gf.kcl.dbu)

    def test_pathlength_accumulates_on_info(self, subtests):
        with subtests.test("extend and bends accumulate, dry run"):
            p = Port((0, 0), 0, width=0.5)
            q = p.extend(50).bend_towards(orientation=90).extend(30)
            bend_len = bend_towards(Port((0, 0), 0, width=0.5), orientation=90).pathlength
            assert q.info["pathlength"] == pytest.approx(80 + bend_len)

        with subtests.test("survives copy/flipped/override-copy"):
            p = Port((0, 0), 0, width=0.5).extend(25)
            assert p.copy().info.get("pathlength") == pytest.approx(25)
            assert p.flipped().info.get("pathlength") == pytest.approx(25)
            assert p.copy(width=3.0).info.get("pathlength") == pytest.approx(25)

        with subtests.test("drawn chain matches dry chain"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER)
            drawn = p.extend(50, add_to_component=c).bend_towards(
                orientation=90, add_to_component=c
            )
            dry = p.extend(50).bend_towards(orientation=90)
            assert drawn.info["pathlength"] == pytest.approx(dry.info["pathlength"])

    def test_chaining_draws_geometry(self):
        c = gf.Component()
        p = Port((0, 0), 0, width=0.5, layer=LAYER)
        out = (
            p.extend(50, add_to_component=c)
            .bend_towards(orientation=90, add_to_component=c)
            .extend(30, add_to_component=c)
        )
        assert np.mod(out.orientation, 360) == pytest.approx(90)
        # flatten realizes the bend's off-grid virtual instance; the touching
        # straights and bend fuse into one polygon spanning the whole chain
        # (east 50, euler up to north at r=200, north 30).
        c.flatten()
        assert sum(len(v) for v in c.get_polygons().values()) >= 1
        bb = c.dbbox()
        np.testing.assert_allclose(
            (bb.right, bb.top), np.array(out.center) + (out.width / 2, 0), atol=1.0
        )

    def test_pathlength_property(self, subtests):
        with subtests.test("zero when nothing drawn"):
            assert Port((0, 0), 0).pathlength == pytest.approx(0.0)

        with subtests.test("reads the accumulated info value"):
            q = Port((0, 0), 0).extend(25).extend(10)
            assert q.pathlength == pytest.approx(35.0)

        with subtests.test("mirrored/rotated ports keep it"):
            q = Port((0, 0), 0).extend(25)
            assert q.mirrored(x=100).pathlength == pytest.approx(25.0)
            assert q.rotated(90).pathlength == pytest.approx(25.0)

    def test_bind(self, subtests):
        with subtests.test("bound chains draw into the component without kwargs"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c)
            out = p.extend(50).bend_north().extend(30)
            assert np.mod(out.orientation, 360) == pytest.approx(90)
            c.flatten()
            assert _poly_count(c) >= 1

        with subtests.test("binding lives in info and propagates through the chain"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c)
            assert p.info.get("bind_component") == c.name
            out = p.extend(10).bend_north().flipped().copy(width=1.0)
            assert out.info.get("bind_component") == c.name

        with subtests.test("explicit add_to_component overrides the binding"):
            c1, c2 = gf.Component(), gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c1)
            p.extend(50, add_to_component=c2)
            assert _poly_count(c1) == 0 and _poly_count(c2) == 1

        with subtests.test("bind(None) unbinds; dry chain again"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c).bind(None)
            p.extend(50).bend_north()
            assert _poly_count(c) == 0

        with subtests.test("pathlength matches an unbound chain"):
            c = gf.Component()
            bound = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c)
            drawn = bound.extend(50).bend_towards(90).extend(30)
            dry = Port((0, 0), 0, width=0.5).extend(50).bend_towards(orientation=90).extend(30)
            assert drawn.pathlength == pytest.approx(dry.pathlength)

        with subtests.test("route_to draws into the binding and carries it to the far end"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c)
            end = p.extend(40).route_to(
                Port((340, 300), 90, width=0.5, layer=LAYER), method="ata", radius=100
            )
            np.testing.assert_allclose(end.center, (340, 300))
            assert end.pathlength > 40 + 450
            assert end.info.get("bind_component") == c.name
            assert _poly_count(c) > 1  # route geometry landed in the bound component

        with subtests.test("an unbound route_to does not take the target's bindings"):
            host = gf.Component()
            target = Port((340, 300), 180, width=0.5, layer=LAYER).bind(host, bend=77)
            end = Port((0, 0), 0, width=0.5, layer=LAYER).route_to(target, method="ata", radius=100)
            assert not end.info.get("bind_component")
            assert not end.info.get("bind_bend")

        with subtests.test("binding on the original port object is untouched"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER)
            _ = bind(p, c)
            assert not p.info.get("bind_component")  # bind returns a copy

        with subtests.test("bound scalar bend applies to every bend step"):
            c = gf.Component()
            r100 = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c, bend=100.0).bend_north()
            r300 = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c, bend=300.0).bend_north()
            assert np.linalg.norm(r300.position) > 2 * np.linalg.norm(r100.position)

        with subtests.test("per-call bend overrides the binding"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c, bend=300.0)
            r = p.bend_north(bend=100.0)
            assert np.linalg.norm(r.position) < 250

        with subtests.test("bound bend factory goes through the object registry"):
            c = gf.Component()
            factory = partial(gf.components.bend_circular_all_angle, radius=150)
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c, bend=factory)
            assert str(p.info.get("bind_bend")).startswith("!bind_bend:")
            r = p.bend_north()
            assert np.mod(r.orientation, 360) == pytest.approx(90, abs=0.5)
            np.testing.assert_allclose(np.abs(r.position), (150, 150), atol=1)

        with subtests.test("stale object token warns and falls back to the default"):
            p = Port((0, 0), 0, width=0.5, layer=LAYER)
            p.info["bind_bend"] = "!bind_bend:deadbeef"
            with pytest.warns(UserWarning, match="stale"):
                r = p.bend_north()  # default r=200 euler, no raise
            assert np.mod(r.orientation, 360) == pytest.approx(90, abs=0.5)

        with subtests.test("bound cross_section object reaches extend"):
            c = gf.Component()
            xs = gf.cross_section.cross_section(width=0.5, layer=LAYER)
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c, cross_section=xs)
            p.extend(50)
            # extruded cross-section, not a quad: geometry runs the full 50
            assert _poly_count(c) >= 1
            assert c.dbbox().right == pytest.approx(50, abs=0.01)

        with subtests.test("bind sets exactly what is passed; omitted bindings clear"):
            c1, c2 = gf.Component(), gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c1, bend=100.0)
            assert p.info.get("bind_bend") == pytest.approx(100.0)
            p2 = p.bind(c2)  # rebinding the target clears bend
            assert p2.info.get("bind_component") == c2.name
            assert not p2.info.get("bind_bend")
            p3 = p.bind()  # bind() clears everything
            assert not p3.info.get("bind_component")
            assert not p3.info.get("bind_bend")

        with subtests.test("stale component binding warns and is treated as unbound"):
            p = Port((0, 0), 0, width=0.5, layer=LAYER)
            p.info["bind_component"] = "no_such_component_xyz"
            with pytest.warns(UserWarning, match="stale"):
                q = p.extend(50)
            np.testing.assert_allclose(q.center, (50, 0))

        with subtests.test("connect_intersection probe never draws into the bound component"):
            # connect_intersection (route_to's default) dry-probes a bend to find its
            # intersection; the probe must not land in the bound component.
            # Port b faces south (270) so the pair is single-bend routable
            # under the head-on arrival convention.
            c_bound, c_ref = gf.Component(), gf.Component()
            a = Port((0, 0), 0, width=0.5, layer=LAYER)
            b = Port((340, 300), 270, width=0.5, layer=LAYER)
            a.bind(c_bound).route_to(b)
            route_to(a, b, add_to_component=c_ref)
            assert _poly_count(c_bound) == _poly_count(c_ref)
            assert c_bound.dbbox().bottom == pytest.approx(c_ref.dbbox().bottom, abs=0.01)

        with subtests.test("bound bend flows into route_to as radius"):
            c = gf.Component()
            p = Port((0, 0), 0, width=0.5, layer=LAYER).bind(c, bend=80.0)
            end = p.route_to(Port((340, 300), 90, width=0.5, layer=LAYER), method="ata")
            np.testing.assert_allclose(end.center, (340, 300))
            assert _poly_count(c) >= 1  # equal-width ata fuses into one polygon
            # bend/cross_section bindings continue at the far end
            assert end.info.get("bind_bend") == pytest.approx(80.0)
            assert end.info.get("bind_component") == c.name

        with subtests.test("bound bend factory's radius reaches route_to"):
            b = Port((340, 300), 90, width=0.5, layer=LAYER)
            c1 = gf.Component()
            factory = partial(gf.components.bend_circular_all_angle, radius=150)
            end_fac = (
                Port((0, 0), 0, width=0.5, layer=LAYER)
                .bind(c1, bend=factory)
                .route_to(b, method="ata")
            )
            c2 = gf.Component()
            end_ref = (
                Port((0, 0), 0, width=0.5, layer=LAYER)
                .bind(c2)
                .route_to(b, method="ata", radius=150, bend=gf.components.bend_circular_all_angle)
            )
            # the factory's baked radius=150 must govern the solve, matching
            # an explicit radius=150 run (not connect's default 200)
            assert end_fac.pathlength == pytest.approx(end_ref.pathlength)

    def test_install_idempotent(self):
        install()
        install()
        p = Port((0, 0), 0)
        assert p.flipped().orientation == pytest.approx(180)
        assert p.copy(width=2.0).width == pytest.approx(2.0)


class TestBendIntoAPlainComponent:
    """A bend drawn into a component nothing else flushes."""

    def test_the_bend_is_drawn_without_a_cell_decorator(self, subtests):
        """``add_ref_off_grid`` leaves a pending vinst, so an unwrapped target must be flushed.

        Only the ``@gf.cell`` decorator, ``write``, ``flatten`` and ``KCLayout.write`` insert
        vinsts, so a bare component would otherwise carry the bend as a gap while the port
        still reported the full arc.
        """
        import klayout.db as kdb

        def area(c):
            li = c.kdb_cell.layout().layer(Layers.wg.layer, Layers.wg.datatype)
            return kdb.Region(c.kdb_cell.begin_shapes_rec(li)).merged().area() * 1e-6

        def draw(c):
            p = Port((0, 0), 0, width=0.8, layer=Layers.wg)
            return p.bend_by(90, bend=50, add_to_component=c)

        bare = gf.Component()
        end = draw(bare)

        @gf.cell
        def celled():
            c = gf.Component()
            draw(c)
            return c

        with subtests.test("the bare component carries the same metal as a celled one"):
            assert area(bare) == pytest.approx(area(celled()), rel=1e-9)

        with subtests.test("and it is not empty, so the comparison means something"):
            assert area(bare) > 0

        with subtests.test("the reported pathlength matches the drawn arc"):
            assert end.pathlength == pytest.approx(area(bare) / 0.8, rel=1e-3)
