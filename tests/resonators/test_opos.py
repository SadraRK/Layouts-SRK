"""
Tests for layout.resonators.opos.
"""

from functools import partial

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory import kdb

from layout import pdk
from layout.core.layers import Layers
from layout.devices.couplers import directional_coupler_straight
from layout.resonators.opos import mux_rep, opo
from tests.helpers import assert_has_ports, assert_ports_clockwise, assert_valid_component


def _region(c, layer=Layers.wg):
    """Merged drawn geometry on ``layer``; ``get_polygons`` is locked on a @gf.cell."""
    return kdb.Region(c.kdb_cell.begin_shapes_rec(gf.get_layer(tuple(layer)))).merged()


def _area(c):
    """Drawn waveguide area in square microns."""
    return _region(c).area() * c.kcl.dbu**2


def _rails(c, region=None):
    """The connected pieces of drawn waveguide, as a list of polygons."""
    return list((_region(c) if region is None else region).each())


def _rail_of(c, rails, x, y, pad=0.05):
    """Index of the drawn piece covering ``(x, y)``, or None."""
    dbu = c.kcl.dbu
    probe = kdb.Region(
        kdb.Box(
            int((x - pad) / dbu), int((y - pad) / dbu), int((x + pad) / dbu), int((y + pad) / dbu)
        )
    )
    for i, poly in enumerate(rails):
        if (kdb.Region(poly) & probe).area() > 0:
            return i
    return None


def _port_rails(c, region=None):
    """Map every port name to the index of the drawn piece it sits on."""
    rails = _rails(c, region)
    return {p.name: _rail_of(c, rails, *p.center) for p in c.ports}


def _beyond(c, port, distance, region=None):
    """True when drawn material lies ``distance`` microns outside ``port``."""
    rails = _rails(c, region)
    angle = np.deg2rad(port.orientation)
    return (
        _rail_of(
            c,
            rails,
            port.center[0] + distance * np.cos(angle),
            port.center[1] + distance * np.sin(angle),
        )
        is not None
    )


def _cut(c, x, region=None):
    """Sorted ``(ymin, ymax)`` of the material a vertical line at ``x`` crosses."""
    region = _region(c) if region is None else region
    dbu = c.kcl.dbu
    bb = c.dbbox()
    col = int(round(x / dbu))
    slab = kdb.Region(kdb.Box(col, int((bb.bottom - 5) / dbu), col + 1, int((bb.top + 5) / dbu)))
    return sorted((p.bbox().bottom * dbu, p.bbox().top * dbu) for p in (region & slab).each())


#: A PDK mux whose two guides differ in width.
PDK_MUX = partial(
    pdk.load_component, "ln600/etch300/cladSiO2", "mux_780+1550nm_adiabatic", bias_width=0
)


#: A 2x2 whose ports sit closer together than a dumped end swings.
TIGHT = partial(directional_coupler_straight, radius=20, bend_angle=2)


@pytest.fixture(scope="module")
def pdk_mux():
    try:
        return PDK_MUX()
    except FileNotFoundError as error:
        pytest.skip(f"PDK mux is unavailable: {error}")


class TestMuxElements:
    """Every PDK mux, as the loader publishes it"""

    def test_every_mux_follows_the_2x2_port_contract(self, subtests):
        """``o1``/``o2`` west, ``o1``/``o4`` lower, and ``o1``/``o4`` one rail.

        ``mux_rep`` joins one east port, radiates the other, and exports a west one,
        so it silently crosses arms the day an element numbers its guides otherwise.
        """
        elements = sorted(pdk.LIBRARY.rglob("mux_*.json"))
        if not elements:
            pytest.skip("no mux elements in the PDK library")

        for path in elements:
            tech = path.parent.relative_to(pdk.LIBRARY).as_posix()
            with subtests.test(element=f"{tech}/{path.stem}"):
                c = pdk.load_component(tech, path.stem, bias_width=0)
                ports = {p.name: p for p in c.ports}
                assert sorted(ports) == ["ll", "lr", "o1", "o2", "o3", "o4", "ul", "ur"]

                assert ports["o1"].orientation % 360 == 180
                assert ports["o2"].orientation % 360 == 180
                assert ports["o3"].orientation % 360 == 0
                assert ports["o4"].orientation % 360 == 0

                assert ports["o1"].center[1] < ports["o2"].center[1]
                assert ports["o4"].center[1] < ports["o3"].center[1]

                rails = _rails(c)
                assert len(rails) == 2
                where = {n: _rail_of(c, rails, *p.center) for n, p in ports.items()}
                assert where["o1"] == where["o4"]
                assert where["o2"] == where["o3"]
                assert where["o1"] != where["o2"]


class TestMuxRep:
    """layout.resonators.opos.mux_rep"""

    def test_two_muxes_span_the_requested_join(self, subtests):
        c = mux_rep()
        assert_valid_component(c)

        with subtests.test("the straight run stretches the assembly one for one"):
            for extra in (200, 400):
                grown = mux_rep(length=200 + extra)
                assert grown.dbbox().width() - c.dbbox().width() == pytest.approx(extra, abs=2e-3)

        with subtests.test("both tapers count, so taper_length stretches it twice"):
            longer = mux_rep(taper_length=150)
            assert longer.dbbox().width() - c.dbbox().width() == pytest.approx(100, abs=2e-3)

        with subtests.test("span is two muxes plus the tapers and the straight"):
            mux_length = directional_coupler_straight().dbbox().width()
            assert c.dbbox().width() == pytest.approx(2 * mux_length + 2 * 100 + 200, abs=2e-3)

    def test_the_join_is_drawn_at_the_requested_width(self, subtests):
        for width in (1.6, 2.4):
            c = mux_rep(width=width)
            with subtests.test("a mid-span cut is one guide of that width", width=width):
                crossings = _cut(c, 0.0)
                assert len(crossings) == 1
                assert crossings[0][1] - crossings[0][0] == pytest.approx(width, abs=2e-3)

            with subtests.test("a longer straight adds exactly its own area", width=width):
                grown = mux_rep(width=width, length=400)
                assert _area(grown) - _area(c) == pytest.approx(200 * width, abs=1e-2)

    def test_the_two_muxes_mirror_each_other(self):
        """The pair faces east-west, so the drawn ribbon is its own mirror image."""
        c = mux_rep()
        r = _region(c)
        mirrored = r.transformed(kdb.Trans(kdb.Trans.M90))
        assert (r ^ mirrored).area() * c.kcl.dbu**2 < 1e-4 * _area(c)

    def test_cross_joins_the_guide_opposite_the_export(self, subtests):
        """An adiabatic mux hands the exported mode to the other guide.

        With ``cross``, the join lands on that guide, so the exported ``o1``/``o2``
        stubs end in their own radiating tapers and it is ``oo1``/``oo2`` that the
        drawn straight ties together. Without it, the roles swap.
        """
        with subtests.test(cross=True):
            rails = _port_rails(mux_rep())
            assert rails["oo1"] == rails["oo2"]
            assert rails["o1"] != rails["o2"]

        with subtests.test(cross=False):
            rails = _port_rails(mux_rep(cross=False))
            assert rails["o1"] == rails["o2"]
            assert rails["oo1"] != rails["oo2"]

        for small_join in (False, True):
            for cross in (False, True):
                with subtests.test(
                    "every dumped end turns away from the other guide",
                    small_join=small_join,
                    cross=cross,
                ):
                    c = mux_rep(
                        mux_spec=TIGHT, small_join=small_join, cross=cross, terminate_visible=True
                    )
                    assert len(_rails(c)) == 3

    def test_small_join_exports_the_narrow_guide(self, subtests, pdk_mux):
        widths = {p.name: p.width for p in pdk_mux.ports}
        assert widths["o1"] != pytest.approx(widths["o2"])

        with subtests.test("the wide guide is exported by default"):
            c = mux_rep(mux_spec=PDK_MUX)
            assert c.ports["o1"].width == pytest.approx(widths["o1"])
            assert c.ports["oo1"].width == pytest.approx(widths["o2"])

        with subtests.test("small_join swaps which guide comes out as o1/o2"):
            c = mux_rep(mux_spec=PDK_MUX, small_join=True)
            assert c.ports["o1"].width == pytest.approx(widths["o2"])
            assert c.ports["oo1"].width == pytest.approx(widths["o1"])

        with subtests.test("a bias bound into mux_spec reaches the mux"):
            c = mux_rep(mux_spec=partial(PDK_MUX, bias_width=0.1))
            assert c.ports["o1"].width == pytest.approx(widths["o1"] + 0.1)

    def test_west_ports_face_out_and_end_the_drawn_guide(self, subtests):
        c = mux_rep()
        assert_has_ports(c, "o1", "o2", "oo1", "oo2")
        region = _region(c)
        rails = _rails(c, region)

        for name, orientation in (("o1", 180), ("oo1", 180), ("o2", 0), ("oo2", 0)):
            port = c.ports[name]
            with subtests.test(port=name):
                assert port.orientation % 360 == orientation
                assert _rail_of(c, rails, *port.center) is not None
                assert not _beyond(c, port, 2.0, region)

    def test_terminate_visible_radiates_the_west_stubs(self, subtests):
        plain = mux_rep()
        terminated = mux_rep(terminate_visible=True)
        stub = plain.ports["oo1"]

        with subtests.test("the dumped west ends stop being ports"):
            assert sorted(p.name for p in terminated.ports) == ["o1", "o2"]

        with subtests.test("and grow a taper past where the port used to be"):
            assert _beyond(terminated, stub, 2.0)
            assert not _beyond(plain, stub, 2.0)
            assert _area(terminated) > _area(plain)


class TestOpo:
    """layout.resonators.opos.opo"""

    def test_ports_are_the_only_free_ends(self, subtests):
        c = opo()
        assert_valid_component(c)
        assert_has_ports(c, "o1", "o2", "oo1", "oo2")
        region = _region(c)
        rails = _rails(c, region)

        for port in c.ports:
            with subtests.test(port=port.name):
                assert _rail_of(c, rails, *port.center) is not None
                assert not _beyond(c, port, 2.0, region)

        with subtests.test("the coupler ties o1 to o2, the mux straight ties oo1 to oo2"):
            where = _port_rails(c, region)
            assert where["o1"] == where["o2"]
            assert where["oo1"] == where["oo2"]
            assert where["o1"] != where["oo1"]

        with subtests.test("o1 and o2 run clockwise from the lower left"):
            assert_ports_clockwise(c)

    def test_the_mux_dumps_pass_straight_through(self, subtests):
        c = opo()
        inner = mux_rep()
        for name in ("oo1", "oo2"):
            with subtests.test(port=name):
                assert c.ports[name].center == pytest.approx(inner.ports[name].center)
                assert c.ports[name].width == pytest.approx(inner.ports[name].width)
                assert c.ports[name].orientation == pytest.approx(inner.ports[name].orientation)

    def test_the_return_bends_turn_back_by_two_radii(self, subtests, pdk_mux):
        rep = partial(mux_rep, mux_spec=PDK_MUX)
        base = opo(mux_wg_spec=rep, radius=20)

        with subtests.test("a 180 degree bend offsets the return path by 2 radii"):
            for radius in (30, 40):
                turned = opo(mux_wg_spec=rep, radius=radius)
                assert turned.dbbox().top - base.dbbox().top == pytest.approx(
                    2 * (radius - 20), abs=2e-3
                )

        with subtests.test("a matched bend_width needs no widening taper"):
            matched = opo(mux_wg_spec=rep, bend_width=rep().ports["o1"].width)
            assert base.dbbox().width() - matched.dbbox().width() == pytest.approx(40, abs=0.5)

    def test_a_terminated_mux_cannot_be_closed(self):
        """``opo`` passes the mux dumps through, so the mux must still export them."""
        with pytest.raises(KeyError, match="oo1"):
            opo(mux_wg_spec=partial(mux_rep, terminate_visible=True))
