"""
Tests for layout.coupling.testing.

Only `connect_edge_couplers` publishes ports (the device's own and its ``ec_*`` facets), so
most assertions here measure the drawn polygons: stub devices and stub gratings are drawn on
layers no router touches, which makes every placement recoverable from the GDS itself.
"""

import warnings
from functools import partial

import gdsfactory as gf
import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from layout.coupling.grating import grating
from layout.coupling.tapered import tapered_fiber_1550, tapered_fiber_inout
from layout.coupling.testing import (
    connect_edge_couplers,
    connect_grating_couplers,
    waveguide_grating,
    waveguide_grating_nest,
)
from layout.devices.bragg import bragg, dispersive_element
from layout.devices.couplers import directional_coupler, sagnac, y_junction
from layout.devices.interferometers import mzi
from layout.resonators.racetracks import racetrack
from tests.helpers import overlap_area

DEVICE = Layers.ring  # stub-device bodies: a layer no router draws on
MARKER = Layers.grating  # stub-grating bodies, likewise


def _region(c, layer):
    """Merged drawn polygons of *c* on *layer*."""
    c.insert_vinsts()
    return kdb.Region(c.kdb_cell.begin_shapes_rec(gf.get_layer(layer))).merged()


def _bbox(c, layer):
    """``(left, bottom, right, top)`` of the drawn geometry on *layer*, in microns."""
    b = _region(c, layer).bbox()
    return np.array([b.left, b.bottom, b.right, b.top]) * c.kcl.dbu


def _covers(c, layer, point):
    """True where a drawn polygon on *layer* contains *point*, in microns."""
    dbu = c.kcl.dbu
    p = kdb.Point(int(round(point[0] / dbu)), int(round(point[1] / dbu)))
    return any(poly.inside(p) for poly in _region(c, layer).each())


def _spans(c, layer, *, x=None, y=None):
    """Sorted spans of the geometry on *layer* cut by a 10 nm sliver at *x* or *y*, in microns."""
    dbu = c.kcl.dbu
    big = 10**9
    v = int(round((x if x is not None else y) / dbu))
    half = int(round(0.005 / dbu))
    box = (
        kdb.Box(v - half, -big, v + half, big)
        if x is not None
        else kdb.Box(-big, v - half, big, v + half)
    )
    clipped = (_region(c, layer) & kdb.Region(box)).merged()
    sides = (lambda b: (b.bottom, b.top)) if x is not None else (lambda b: (b.left, b.right))
    return sorted((lo * dbu, hi * dbu) for lo, hi in (sides(p.bbox()) for p in clipped.each()))


def _clusters(values, gap):
    """Group sorted *values* into runs no more than *gap* apart."""
    groups = [[values[0]]]
    for v in values[1:]:
        if v - groups[-1][-1] > gap:
            groups.append([])
        groups[-1].append(v)
    return groups


@gf.cell
def _cross_device():
    """A 10 um square with one port on each cardinal edge."""
    c = gf.Component()
    c.add_polygon([(-5, -5), (5, -5), (5, 5), (-5, 5)], layer=DEVICE)
    for name, center, orientation in (
        ("o1", (-5, 0), 180),
        ("o2", (0, 5), 90),
        ("o3", (5, 0), 0),
        ("o4", (0, -5), 270),
    ):
        c.add_port(name, center=center, width=0.8, orientation=orientation, layer=Layers.wg)
    return c


@gf.cell
def _fan_device(offsets=(0.0, 30.0, 90.0)):
    """West-facing ports at *offsets*, spaced unevenly so a re-pitch is measurable."""
    c = gf.Component()
    c.add_polygon(
        [
            (-5, min(offsets) - 5),
            (5, min(offsets) - 5),
            (5, max(offsets) + 5),
            (-5, max(offsets) + 5),
        ],
        layer=DEVICE,
    )
    for i, y in enumerate(offsets):
        c.add_port(f"o{i + 1}", center=(-5, y), width=0.8, orientation=180, layer=Layers.wg)
    return c


@gf.cell
def _twice_named_device():
    """One physical port carrying both an ``o``-number and a corner name."""
    c = gf.Component()
    c.add_polygon([(-5, -5), (5, -5), (5, 5), (-5, 5)], layer=DEVICE)
    for name in ("ul", "o1"):
        c.add_port(name, center=(-5, 0), width=0.8, orientation=180, layer=Layers.wg)
    return c


@gf.cell
def _skew_device():
    """A single port off the 90 deg grid."""
    c = gf.Component()
    c.add_polygon([(-5, -5), (5, -5), (5, 5), (-5, 5)], layer=DEVICE)
    c.add_port("o1", center=(-5, 0), width=0.8, orientation=45, layer=Layers.wg)
    return c


@gf.cell
def _stub_grating():
    """A `grating` stand-in whose body is drawn off the routing layer.

    The body spans 10 x 7 um, so a 180 deg placement measures wider than tall and a
    270 deg one taller than wide; ``o1`` sits at the origin facing 180, the frame
    :func:`layout.coupling.grating.grating` uses.
    """
    c = gf.Component()
    c.add_polygon([(0, -2), (10, -2), (10, 2), (0, 2)], layer=MARKER)
    c.add_polygon([(6, 2), (10, 2), (10, 5)], layer=MARKER)
    c.add_port("o1", center=(0, 0), width=0.8, orientation=180, layer=Layers.wg)
    return c


def _grating_centers(c):
    """Centers of the two `_stub_grating` bodies, keyed by the rotation each was placed at."""
    out = {}
    for poly in _region(c, MARKER).each():
        b = poly.bbox()
        out[180 if b.width() > b.height() else 270] = (
            np.array([(b.left + b.right) / 2, (b.bottom + b.top) / 2]) * c.kcl.dbu
        )
    return out


def _grating_offset(c):
    """Vector from the 270 deg-placed grating to the 180 deg one, in microns."""
    centers = _grating_centers(c)
    assert set(centers) == {180, 270}, "expected one grating at each of 180 and 270 deg"
    return centers[180] - centers[270]


@gf.cell
def _west_device():
    """Two west-facing ports on a 40 um square."""
    c = gf.Component()
    c.add_polygon([(0, -20), (40, -20), (40, 20), (0, 20)], layer=DEVICE)
    c.add_port("o1", center=(0, 10), width=0.8, orientation=180, layer=Layers.wg)
    c.add_port("o2", center=(0, -10), width=0.8, orientation=180, layer=Layers.wg)
    return c


@gf.cell
def _vertical_device(width=100.0, flipped=False):
    """A *width* x 60 um box with a south-facing ``o1`` and a north-facing ``o2``.

    *flipped* swaps the two names over the same drawn body, leaving the ports where
    they are.
    """
    c = gf.Component()
    c.add_polygon([(0, 0), (width, 0), (width, 60), (0, 60)], layer=DEVICE)
    south, north = ("o2", "o1") if flipped else ("o1", "o2")
    c.add_port(south, center=(width / 2, 0), width=0.8, orientation=270, layer=Layers.wg)
    c.add_port(north, center=(width / 2, 60), width=0.8, orientation=90, layer=Layers.wg)
    return c


@gf.cell
def _three_port_device():
    """Three west-facing ports, ``o2`` between ``o1`` and ``o3``."""
    c = gf.Component()
    c.add_polygon([(0, -100), (40, -100), (40, 20), (0, 20)], layer=DEVICE)
    for name, y in (("o1", 10), ("o2", -50), ("o3", -90)):
        c.add_port(name, center=(0, y), width=0.8, orientation=180, layer=Layers.wg)
    return c


@gf.cell
def _frame_device():
    """An open 800 x 300 um frame whose west and east ports face out 100 um below its center."""
    c = gf.Component()
    for x0, y0, x1, y1 in (
        (-400, -150, 400, -140),
        (-400, 140, 400, 150),
        (-400, -150, -390, 150),
        (390, -150, 400, 150),
    ):
        c.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=DEVICE)
    c.add_port("o1", center=(-300, -100), width=0.8, orientation=180, layer=Layers.wg)
    c.add_port("o2", center=(300, -100), width=0.8, orientation=0, layer=Layers.wg)
    return c


@gf.cell
def _north_pair():
    """Two north-facing ports on the top edge of an 80 um box."""
    c = gf.Component()
    c.add_polygon([(-10, -40), (80, -40), (80, 20), (-10, 20)], layer=DEVICE)
    for name, x in (("o1", 0), ("o2", 60)):
        c.add_port(name, center=(x, 20), width=0.8, orientation=90, layer=Layers.wg)
    return c


def _port_is_routed(c, port_name):
    """True where drawn waveguide sits just outside `_three_port_device`'s *port_name*."""
    d = _three_port_device()
    height = float(d.ports[port_name].center[1]) - d.dbbox().bottom
    left, bottom = _bbox(c, DEVICE)[:2]
    return _covers(c, Layers.wg, (left - 2, bottom + height))


class TestConnectEdgeCouplers:
    """layout.coupling.testing.connect_edge_couplers"""

    def test_facets(self, subtests):
        chip = 4000
        reach = chip / 2 + 500  # the default 1 mm coupler straddles each facet

        with subtests.test("the device lands at position"):
            c = connect_edge_couplers(_cross_device(), (300, -200), chip)
            left, bottom, right, top = _bbox(c, DEVICE)
            np.testing.assert_allclose(
                [(left + right) / 2, (bottom + top) / 2], [300, -200], atol=1e-3
            )

        with subtests.test(
            "every coupler ends half an edge_length past a facet, wherever the device sits"
        ):
            for position in ((0, 0), (300, -200)):
                for edge_length in (1e3, 2e3):
                    c = connect_edge_couplers(
                        _cross_device(), position, chip, edge_length=edge_length
                    )
                    facets = {
                        p.name: float(p.center[0]) for p in c.ports if p.name.startswith("ec_")
                    }
                    assert sorted(facets) == ["ec_o1", "ec_o2", "ec_o3", "ec_o4"]
                    end = chip / 2 + edge_length / 2
                    np.testing.assert_allclose(sorted(set(facets.values())), [-end, end], atol=1e-3)

        with subtests.test("the couplers straddle the facets as the tapered composites' do"):
            for length in (5e3, 8e3):
                tapered = tapered_fiber_inout(
                    tapered_fiber_spec=tapered_fiber_1550, chip_length=length
                )
                c = connect_edge_couplers(_cross_device(), (0, 0), length)
                np.testing.assert_allclose(
                    _bbox(c, Layers.wg)[::2], _bbox(tapered, Layers.wg)[::2], atol=1e-3
                )

        with subtests.test("only the couplers run past the facets; the labels stay inside"):
            c = connect_edge_couplers(_cross_device(), (0, 0), chip)
            left, _, right, _ = _bbox(c, Layers.wg)
            np.testing.assert_allclose([left, right], [-reach, reach], atol=1e-3)
            for x in (-chip / 2, chip / 2):
                spans = _spans(c, Layers.wg, x=x)
                assert len(spans) == 2
                np.testing.assert_allclose([hi - lo for lo, hi in spans], 3, atol=1e-3)
            label_left, _, label_right, _ = _bbox(c, Layers.label)
            assert -chip / 2 < label_left and label_right < chip / 2

        with subtests.test("only optical ports get a coupler; placement helpers are carried over"):
            ring = racetrack()
            assert {p.port_type for p in ring.ports} == {"optical", "placement"}
            c = connect_edge_couplers(ring, (0, 0), 6000)
            facets = sorted(p.name for p in c.ports if p.name.startswith("ec_"))
            assert facets == ["ec_o1", "ec_o2"]
            assert {p.name for p in ring.ports} <= {p.name for p in c.ports}

        with subtests.test("horizontal picks the axis and folds the cross-axis ports into a Z"):
            for horizontal, expected in (
                # per device port: the facet's axis, and which end of it
                (True, {"ec_o1": (0, -1), "ec_o2": (0, -1), "ec_o3": (0, 1), "ec_o4": (0, 1)}),
                (False, {"ec_o1": (1, 1), "ec_o2": (1, 1), "ec_o3": (1, -1), "ec_o4": (1, -1)}),
            ):
                c = connect_edge_couplers(_cross_device(), (0, 0), chip, horizontal=horizontal)
                for p in (p for p in c.ports if p.name.startswith("ec_")):
                    axis, sign = expected[p.name]
                    assert float(p.center[axis]) == pytest.approx(sign * reach), p.name
                    outward = (90 * axis + (0 if sign > 0 else 180)) % 360
                    assert p.orientation % 360 == outward, p.name

    def test_facet_pitch(self, subtests):
        chip = 4000
        offsets = (0.0, 30.0, 90.0)

        with subtests.test("no dy keeps every coupler on its port's own line"):
            c = connect_edge_couplers(_fan_device(offsets), (0, 0), chip)
            spans = _spans(c, Layers.wg, x=-chip / 2 + 1)
            np.testing.assert_allclose([(lo + hi) / 2 for lo, hi in spans], offsets, atol=1e-3)

        with subtests.test("and every guide starts at the port it came from"):
            left = _bbox(c, DEVICE)[0]
            for y in offsets:
                assert _covers(c, Layers.wg, (left - 1, y))

        with subtests.test("dy re-pitches the fan, centered on where it sat"):
            dy = 200
            c = connect_edge_couplers(_fan_device(offsets), (0, 0), chip, dy=dy)
            spans = _spans(c, Layers.wg, x=-chip / 2 + 1)
            centers = np.array([(lo + hi) / 2 for lo, hi in spans])
            np.testing.assert_allclose(np.diff(centers), dy, atol=1e-3)
            np.testing.assert_allclose(centers.mean(), np.mean(offsets), atol=1e-3)

        with subtests.test(
            "couplers are edge_width wide either side of the facet and never overlap"
        ):
            for edge_width in (3, 6):
                c = connect_edge_couplers(
                    _fan_device(offsets), (0, 0), chip, dy=200, edge_width=edge_width
                )
                for x in (-chip / 2 - 499, -chip / 2 + 499):
                    spans = _spans(c, Layers.wg, x=x)
                    assert len(spans) == len(offsets)
                    np.testing.assert_allclose([hi - lo for lo, hi in spans], edge_width, atol=1e-3)

    def test_labels(self, subtests):
        chip, edge_length, label_size = 4000, 1000, 20
        offsets = (0.0, 30.0, 90.0)
        c = connect_edge_couplers(
            _fan_device(offsets),
            (0, 0),
            chip,
            dy=200,
            edge_length=edge_length,
            label_size=label_size,
            label="ec",
        )

        ys = sorted(
            (p.bbox().bottom + p.bbox().top) / 2 * c.kcl.dbu
            for p in _region(c, Layers.label).each()
        )
        rows = _clusters(ys, gap=label_size)

        with subtests.test("one label per coupler"):
            assert len(rows) == len(offsets)

        with subtests.test("each label sits beside its own coupler, inside the facet"):
            left, _, right, _ = _bbox(c, Layers.label)
            assert (left + right) / 2 == pytest.approx(-chip / 2 + edge_length / 2, abs=label_size)
            couplers = [(lo + hi) / 2 for lo, hi in _spans(c, Layers.wg, x=-chip / 2 + 1)]
            for row, coupler in zip(rows, couplers):
                assert np.mean(row) == pytest.approx(coupler + 2 * label_size, abs=label_size)

    def test_route_lengths(self, subtests):
        chip = 4000
        reach = chip / 2 + 500
        offsets = (0.0, 30.0, 90.0)

        with subtests.test("a straight coupler's pathlength is the distance to its facet end"):
            c = connect_edge_couplers(_fan_device(offsets), (0, 0), chip)
            for p in (p for p in c.ports if p.name.startswith("ec_")):
                assert p.info["pathlength"] == pytest.approx(reach - 5, abs=1e-3)

        with subtests.test("a re-pitched coupler's route is longer, but shorter than the L"):
            dy = 200
            c = connect_edge_couplers(_fan_device(offsets), (0, 0), chip, dy=dy)
            facets = dict(
                zip(
                    ("o1", "o2", "o3"),
                    [(lo + hi) / 2 for lo, hi in _spans(c, Layers.wg, x=-chip / 2 + 1)],
                )
            )
            for name, y in zip(("o1", "o2", "o3"), offsets):
                dx, lateral = reach - 5, abs(facets[name] - y)
                length = c.ports[f"ec_{name}"].info["pathlength"]
                assert np.hypot(dx, lateral) <= length + 1e-6 <= dx + lateral

        with subtests.test("moving the facet out lengthens every route"):
            near = connect_edge_couplers(_fan_device(offsets), (0, 0), chip)
            far = connect_edge_couplers(_fan_device(offsets), (0, 0), chip + 200)
            for p in (p for p in near.ports if p.name.startswith("ec_")):
                assert far.ports[p.name].info["pathlength"] - p.info["pathlength"] == pytest.approx(
                    100, abs=1e-3
                )

    def test_port_bookkeeping(self, subtests):
        with subtests.test("the device's own ports come through untouched"):
            c = connect_edge_couplers(_cross_device(), (300, -200), 4000)
            assert {p.name for p in c.ports} == {
                "o1",
                "o2",
                "o3",
                "o4",
                "ec_o1",
                "ec_o2",
                "ec_o3",
                "ec_o4",
            }

        with subtests.test("a twice-named port is routed once, under its o-number"):
            c = connect_edge_couplers(_twice_named_device(), (0, 0), 3000)
            assert [p.name for p in c.ports if p.name.startswith("ec_")] == ["ec_o1"]
            assert len(_spans(c, Layers.wg, x=-1499)) == 1

        with subtests.test("a port off the 90 deg grid raises"):
            with pytest.raises(ValueError, match="off the 90 deg grid"):
                connect_edge_couplers(_skew_device(), (0, 0), 3000)


class TestConnectGratingCouplers:
    """layout.coupling.testing.connect_grating_couplers"""

    def test_separation(self, subtests):
        """``separation`` displaces one grating from the other by exactly that, every branch."""
        cases = {
            "loopback": dict(),
            "west-facing device": dict(device_spec=_west_device),
            "vertical device, narrow": dict(device_spec=partial(_vertical_device, width=100)),
            "vertical device, wide": dict(device_spec=partial(_vertical_device, width=600)),
            "explicit shape": dict(device_spec=_west_device, shape=(600, 400)),
            "device open inside": dict(
                device_spec=_frame_device, bend_kwargs={"method": "ata", "radius": 50}
            ),
        }
        reference = (-50, 50)
        for name, kwargs in cases.items():
            with subtests.test(name):
                base = _grating_offset(
                    connect_grating_couplers(
                        grating_spec=_stub_grating, separation=reference, **kwargs
                    )
                )
                for separation in ((0, 200), (-100, 150), (60, -40)):
                    moved = _grating_offset(
                        connect_grating_couplers(
                            grating_spec=_stub_grating, separation=separation, **kwargs
                        )
                    )
                    np.testing.assert_allclose(
                        moved - base, np.array(reference) - np.array(separation), atol=1e-3
                    )

    def test_west_facing_device(self, subtests):
        c = connect_grating_couplers(device_spec=_west_device, grating_spec=_stub_grating)

        with subtests.test("both gratings go on the device's left"):
            device_left = _bbox(c, DEVICE)[0]
            assert _bbox(c, MARKER)[2] < device_left

        with subtests.test("both device ports are routed"):
            left, bottom, _, top = _bbox(c, DEVICE)
            for y in (bottom + 10, top - 10):  # the ports sit 10 um off center
                assert _covers(c, Layers.wg, (left - 2, y))

    def test_port_choice(self, subtests):
        with subtests.test("o3 takes precedence over o2"):
            c = connect_grating_couplers(device_spec=_three_port_device, grating_spec=_stub_grating)
            assert _port_is_routed(c, "o1") and _port_is_routed(c, "o3")
            assert not _port_is_routed(c, "o2")

        with subtests.test("an explicit pair overrides it"):
            c = connect_grating_couplers(
                device_spec=_three_port_device, grating_spec=_stub_grating, ports=("o1", "o2")
            )
            assert _port_is_routed(c, "o1") and _port_is_routed(c, "o2")
            assert not _port_is_routed(c, "o3")

        with subtests.test("ports all facing one way give the outermost two"):
            c = connect_grating_couplers(
                device_spec=_three_port_device, grating_spec=_stub_grating, ports=None
            )
            assert _port_is_routed(c, "o1") and _port_is_routed(c, "o3")
            assert not _port_is_routed(c, "o2")

        with subtests.test("fewer than two optical ports is refused"):
            with pytest.raises(ValueError, match="two optical ports"):
                connect_grating_couplers(device_spec=_skew_device, grating_spec=_stub_grating)

    def test_every_case_routes_cleanly(self, subtests):
        frame = partial(racetrack, length=3000, radius=150, straight_coupling=0, coupler_length=100)
        mzi_kw = dict(
            distance=130, unbalance_length=200, bend_kwargs={"radius": 40, "method": "ata"}
        )
        cases = {
            "W,W close (sagnac)": dict(device_spec=sagnac),
            "W,E outside (west-east guide)": dict(
                device_spec=partial(bragg, length=100, markers=False)
            ),
            "W,E outside (outside-bus racetrack)": dict(device_spec=partial(frame, gap=0.6)),
            "W,E inward (inside-bus racetrack)": dict(
                device_spec=partial(frame, gap=-0.6), bend_kwargs={"radius": 40, "method": "ata"}
            ),
            "E,E (horizontal mzi)": dict(device_spec=partial(mzi, **mzi_kw), ports=("o3", "o4")),
            "E,W (dispersive element o1,o2)": dict(
                device_spec=dispersive_element, ports=("o1", "o2")
            ),
            "N,N": dict(device_spec=_north_pair),
            "off the grid (2x2 coupler)": dict(device_spec=directional_coupler),
            "off the grid (y junction)": dict(device_spec=y_junction),
        }
        for name, kwargs in cases.items():
            with subtests.test("routes with no warning and draws nothing twice", case=name):
                kwargs = {"grating_spec": grating, "bend_kwargs": {"radius": 40}, **kwargs}
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    c = connect_grating_couplers(**kwargs)
                own = overlap_area(kwargs["device_spec"](), Layers.wg) + 2 * overlap_area(
                    grating(), Layers.wg
                )
                assert overlap_area(c, Layers.wg) == pytest.approx(own, abs=1e-2)

        with subtests.test("center=False leaves the device at the origin"):
            c = connect_grating_couplers(
                device_spec=_frame_device,
                grating_spec=_stub_grating,
                center=False,
                bend_kwargs={"method": "ata", "radius": 50},
            )
            np.testing.assert_allclose(_bbox(c, DEVICE), [-400, -150, 400, 150], atol=1e-3)

    def test_loop_height(self, subtests):
        frame = partial(
            racetrack, length=3000, radius=150, straight_coupling=0, coupler_length=100, gap=-0.6
        )
        kwargs = dict(device_spec=frame, grating_spec=grating, center=False)
        kwargs["bend_kwargs"] = {"radius": 40, "method": "ata"}
        low, high = (connect_grating_couplers(loop_height=h, **kwargs) for h in (None, 120))
        ring = _region(frame(), Layers.wg)
        ring = kdb.Region(max(ring.each(), key=lambda p: p.bbox().width()))

        def top(c):
            inside = _region(c, Layers.wg) - ring
            return inside.bbox().top * c.kcl.dbu

        with subtests.test("the top run rises by loop_height less one bend radius"):
            assert top(high) - top(low) == pytest.approx(120 - 40, abs=1e-2)

        with subtests.test("routes with no warning and draws nothing twice"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                c = connect_grating_couplers(loop_height=120, **kwargs)
            own = overlap_area(frame(), Layers.wg) + 2 * overlap_area(grating(), Layers.wg)
            assert overlap_area(c, Layers.wg) == pytest.approx(own, abs=1e-2)

    def test_device_open_inside(self, subtests):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            c = connect_grating_couplers(
                device_spec=_frame_device,
                grating_spec=_stub_grating,
                bend_kwargs={"method": "ata", "radius": 50},
            )
        left, bottom, right, top = _bbox(c, DEVICE)

        with subtests.test("both gratings and every route stay inside the frame"):
            for layer in (MARKER, Layers.wg):
                x0, y0, x1, y1 = _bbox(c, layer)
                assert left + 10 < x0 and x1 < right - 10 and bottom + 10 < y0 and y1 < top - 10

        with subtests.test("both device ports are routed"):
            y = bottom + 50  # the ports sit 100 um below the frame's center
            for x in (left + 100 - 2, right - 100 + 2):
                assert _covers(c, Layers.wg, (x, y))

        with subtests.test("the input grating caps the west port"):
            assert _bbox(c, MARKER)[0] < left + 100 - 10 and _covers(
                c, Layers.wg, (left + 100 - 5, bottom + 50)
            )

    def test_vertical_device(self, subtests):
        padding = 8

        with subtests.test("a narrow box is looped around its right and over its top"):
            c = connect_grating_couplers(
                device_spec=partial(_vertical_device, width=100), grating_spec=_stub_grating
            )
            _, bottom, right, top = _bbox(c, DEVICE)
            # The loop turns a padding clear of each corner, so it runs *along* those cuts
            # rather than merely crossing them, and never through the box itself.
            assert max(hi - lo for lo, hi in _spans(c, Layers.wg, x=right + padding)) > 10
            assert max(hi - lo for lo, hi in _spans(c, Layers.wg, y=top + padding)) > 10
            assert not _covers(c, Layers.wg, (right - padding, (bottom + top) / 2))

        with subtests.test("a 500 um box is wide enough to route straight out instead"):
            for width, loops in ((499, True), (501, False)):
                c = connect_grating_couplers(
                    device_spec=partial(_vertical_device, width=width), grating_spec=_stub_grating
                )
                assert bool(_bbox(c, Layers.wg)[2] > _bbox(c, DEVICE)[2]) is loops

        with subtests.test("the ports' orientations pick the roles, not their names"):
            for width in (100, 600):
                drawn = [
                    _region(
                        connect_grating_couplers(
                            device_spec=partial(_vertical_device, width=width, flipped=flipped),
                            grating_spec=_stub_grating,
                        ),
                        Layers.wg,
                    )
                    for flipped in (False, True)
                ]
                assert (drawn[0] ^ drawn[1]).area() == 0

        with subtests.test("shift_grating_x slides the wide-box gratings along +x"):
            gratings = []
            for shift in (0, 100):
                c = connect_grating_couplers(
                    device_spec=partial(_vertical_device, width=600),
                    grating_spec=_stub_grating,
                    shift_grating_x=shift,
                )
                gratings.append(_bbox(c, MARKER)[0] - _bbox(c, DEVICE)[0])
            assert gratings[1] - gratings[0] == pytest.approx(100, abs=1e-3)

        with subtests.test("the wide-box gratings clear the device by three bend radii"):
            gratings = []
            for radius in (50, 100):
                c = connect_grating_couplers(
                    device_spec=partial(_vertical_device, width=600),
                    grating_spec=_stub_grating,
                    bend_kwargs=dict(radius=radius),
                )
                gratings.append(_bbox(c, MARKER)[0] - _bbox(c, DEVICE)[0])
            assert gratings[1] - gratings[0] == pytest.approx(-3 * 50, abs=1e-3)

    def test_shape_override(self, subtests):
        # A radius whose bends fit inside the shape, so the route can turn where the shape says.
        shape, bend_kwargs = (600, 400), dict(radius=100)
        c = connect_grating_couplers(
            device_spec=_west_device,
            grating_spec=_stub_grating,
            shape=shape,
            bend_kwargs=bend_kwargs,
        )

        with subtests.test("the device is moved 40 um clear of the input grating"):
            assert _bbox(c, DEVICE)[0] - _bbox(c, MARKER)[2] == pytest.approx(40, abs=1e-3)

        with subtests.test("the route turns at the shape, so each side sets one extent"):
            base = _bbox(c, Layers.wg)
            for axis, grown in enumerate(((900, 400), (600, 700))):
                extent = _bbox(
                    connect_grating_couplers(
                        device_spec=_west_device,
                        grating_spec=_stub_grating,
                        shape=grown,
                        bend_kwargs=bend_kwargs,
                    ),
                    Layers.wg,
                )
                delta = (
                    (extent[2] - extent[0]) - (base[2] - base[0]),
                    (extent[3] - extent[1]) - (base[3] - base[1]),
                )
                assert delta[axis] == pytest.approx(grown[axis] - shape[axis], abs=1e-3)
                assert delta[1 - axis] == pytest.approx(0, abs=1e-3)

    def test_only_the_waveguide_layer_is_drawn(self):
        c = connect_grating_couplers()
        drawn = [layer for layer in c.layers if not _region(c, layer).is_empty()]
        assert drawn == [tuple(Layers.wg)]


class TestWaveguideGrating:
    """layout.coupling.testing.waveguide_grating and waveguide_grating_nest"""

    def test_waveguide_grating(self, subtests):
        with subtests.test("info['length'] is the U drawn between its open ends"):
            c = waveguide_grating(width=0.8, length=600, grating_spec=_stub_grating)
            dbu = c.kcl.dbu
            right = kdb.Region(kdb.Box(round(-300 / dbu), -(10**9), 10**9, 10**9))
            drawn = (_region(c, Layers.wg) & right).area() * dbu**2 / 0.8
            assert c.info["length"] == pytest.approx(drawn, abs=0.05)

        c = waveguide_grating(width=2, length=600, grating_spec=_stub_grating)
        with subtests.test("the arms sit spacing apart about the origin, at width"):
            assert _spans(c, Layers.wg, x=0) == pytest.approx([(-76, -74), (74, 76)], abs=2e-3)

        with subtests.test("the gratings sit past the open ends in the usual pattern"):
            assert _bbox(c, MARKER)[2] < -300
            west = connect_grating_couplers(device_spec=_west_device, grating_spec=_stub_grating)
            np.testing.assert_allclose(_grating_offset(c), _grating_offset(west), atol=1e-3)

        bent = waveguide_grating(width=0.8, length=600, radius=20, grating_spec=_stub_grating)
        with subtests.test("two 90 deg bends close the U with a straight between them"):
            x = 300 + 20 + 0.4  # the straight's outer edge, one radius past the arms
            assert _bbox(bent, Layers.wg)[2] == pytest.approx(x, abs=2.0)
            assert _spans(bent, Layers.wg, y=0)[-1] == pytest.approx((x - 0.8, x), abs=2.0)

        with subtests.test("a radius over half the spacing raises"):
            with pytest.raises(ValueError, match="over half of spacing"):
                waveguide_grating(width=0.8, length=600, radius=100, grating_spec=_stub_grating)

    def test_waveguide_grating_nest(self, subtests):
        c = waveguide_grating_nest(n=4, pitch=(150, 20), length=400, grating_spec=_stub_grating)
        with subtests.test("the U's never touch"):
            assert _region(c, Layers.wg).count() == 4

        with subtests.test("each U is longer than the one inside it"):
            assert np.all(np.diff(c.info["lengths"]) > 4 * 100)
