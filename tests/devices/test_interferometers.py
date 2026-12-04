"""
Tests for layout.devices.interferometers.
"""

import re
import warnings
from functools import partial

import gdsfactory as gf
import numpy as np
import pytest

from layout.core.layers import Layers
from layout.devices.couplers import (
    directional_coupler,
    directional_coupler_straight,
    sagnac,
    y_junction,
)
from layout.devices.interferometers import homodyne, mzi, unbalance_fsr
from tests.helpers import (
    assert_has_ports,
    assert_valid_component,
    drawn_length,
    drawn_region,
    merged_region,
    overlap_area,
)


def _no_warnings(coupler_spec=directional_coupler, **kwargs):
    """Build an mzi, failing on any warning (a routing fallback is a bad arm)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return mzi(coupler_spec, **kwargs)


def _guides_east_of(c, x, width=0.8):
    """Lengths of the separate guides ``c`` draws east of ``x``, longest first: area over width."""
    dbu = c.kcl.dbu
    east = gf.kdb.Region(gf.kdb.Box(round(x / dbu), -(10**9), 10**9, 10**9))
    return sorted(
        (p.area() * dbu**2 / width for p in (merged_region(c, Layers.wg) & east).each()),
        reverse=True,
    )


def test_unbalance_fsr(subtests):
    c = 299792458.0
    with subtests.test("a frequency FSR gives c / (n_g dnu)"):
        assert unbalance_fsr(0.1, is_thz=True, group_index=2.0) == pytest.approx(
            c / (2.0 * 0.1e12) * 1e6
        )

    with subtests.test("a wavelength FSR gives lambda^2 / (n_g dlambda)"):
        assert unbalance_fsr(8e-4, group_index=2.0) == pytest.approx(1.55**2 / (2.0 * 8e-4))
        assert unbalance_fsr(8e-4, wavelength=0.78, group_index=2.0) == pytest.approx(
            0.78**2 / (2.0 * 8e-4)
        )

    with subtests.test("a non-positive FSR, or a wavelength given with THz, raises"):
        for kw in (dict(fsr=0), dict(fsr=-1e-3), dict(fsr=0.1, is_thz=True, wavelength=1.55)):
            with pytest.raises(ValueError):
                unbalance_fsr(**kw)


class TestMzi:
    """layout.devices.interferometers.mzi"""

    def test_mzi(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(mzi(directional_coupler, distance=1000))

        with subtests.test("keeps the couplers' port naming"):
            assert_has_ports(
                mzi(directional_coupler, distance=1000),
                "o1",
                "o2",
                "o3",
                "o4",
                "ll",
                "ul",
                "ur",
                "lr",
            )

        with subtests.test("couplers sit at +-distance/2: o1/o3 keep the bare coupler's offset"):
            distance = 1000
            c = mzi(directional_coupler, distance=distance)
            dc = directional_coupler()
            for name, dx in (("o1", -distance / 2), ("o3", distance / 2)):
                np.testing.assert_allclose(
                    np.array(c.ports[name].center),
                    np.array(dc.ports[name].center) + [dx, 0],
                    atol=1e-3,
                )

        with subtests.test("distance=None fits the couplers back to back"):
            auto = mzi(directional_coupler)
            wide = mzi(directional_coupler, distance=1000)
            assert auto.dxsize < wide.dxsize

        with subtests.test("built without a routing fallback at the default unbalance"):
            _no_warnings(distance=1000)

        with subtests.test("coupler_spec2 defaults to coupler_spec but can be overridden"):
            c = mzi(
                directional_coupler,
                distance=1000,
                coupler_spec2=partial(directional_coupler, width=1.2),
            )
            assert c.ports["o1"].width == pytest.approx(0.8)
            assert c.ports["o3"].width == pytest.approx(1.2)

        with subtests.test("a coupler missing o1..o4 is rejected"):
            with pytest.raises(KeyError, match="o3"):
                mzi(gf.components.straight)

    def test_unbalance_length(self, subtests):
        with subtests.test("None leaves both arms unbent (flat, near-zero y-extent)"):
            c = mzi(directional_coupler, distance=1000, unbalance_length=None)
            assert c.dysize < 20

        with subtests.test("0 still bends both arms (bends cancel, but add nothing)"):
            flat = mzi(directional_coupler, distance=1000, unbalance_length=None)
            zero = mzi(directional_coupler, distance=1000, unbalance_length=0)
            assert zero.dysize > flat.dysize + 100

        with subtests.test("a positive scalar only grows the upper arm's bulge"):
            # The other arm still gets the "0 still bends" bulge, same as unbalance_length=0.
            zero = mzi(directional_coupler, distance=1000, unbalance_length=0).dbbox()
            bb = mzi(directional_coupler, distance=1000, unbalance_length=300).dbbox()
            assert bb.top > zero.top
            assert bb.bottom == pytest.approx(zero.bottom)

        with subtests.test("a negative tuple entry is rejected in every arrangement"):
            for arrangement in ("horizontal", "vertical"):
                for u in ((-50, 0), (0, -300)):
                    with pytest.raises(ValueError, match=">= 0"):
                        mzi(
                            directional_coupler,
                            arrangement=arrangement,
                            distance=1000,
                            unbalance_length=u,
                        )

        with subtests.test("a negative scalar only grows the lower arm's bulge"):
            zero = mzi(directional_coupler, distance=1000, unbalance_length=0).dbbox()
            bb = mzi(directional_coupler, distance=1000, unbalance_length=-300).dbbox()
            assert bb.bottom < zero.bottom
            assert bb.top == pytest.approx(zero.top)

        with subtests.test("a scalar decomposes to (u, 0) or (0, -u), not (u, None)"):
            scalar = mzi(directional_coupler, distance=1000, unbalance_length=300)
            explicit = mzi(directional_coupler, distance=1000, unbalance_length=(300, 0))
            assert scalar.info == explicit.info
            np.testing.assert_allclose(scalar.dbbox().top, explicit.dbbox().top, atol=1e-3)
            np.testing.assert_allclose(scalar.dbbox().bottom, explicit.dbbox().bottom, atol=1e-3)

        with subtests.test("a larger unbalance bulges the arm further"):
            small = mzi(directional_coupler, distance=1000, unbalance_length=300)
            large = mzi(directional_coupler, distance=1000, unbalance_length=900)
            assert large.dbbox().top > small.dbbox().top

        with subtests.test("built without a routing fallback across the sweep"):
            for u in (None, 0, 300, -300):
                _no_warnings(distance=1000, unbalance_length=u)

        with subtests.test("the drawn arm-length difference equals the unbalance"):
            flat = drawn_length(
                mzi(directional_coupler, distance=1000, unbalance_length=(0, 0)), Layers.wg, 0.8
            )
            for u in ((150, 0), (0, 150), (300, 0)):
                c = mzi(directional_coupler, distance=1000, unbalance_length=u)
                lengths = c.info["arm_lengths"]
                assert lengths[0] - lengths[1] == pytest.approx(u[0] - u[1], abs=1e-2), u
                assert drawn_length(c, Layers.wg, 0.8) - flat == pytest.approx(sum(u), abs=0.05), u

        with subtests.test("an arm bent opposite a straight one adds exactly its unbalance"):
            straight = drawn_length(
                mzi(directional_coupler, distance=1000, unbalance_length=None), Layers.wg, 0.8
            )
            for u in ((300, None), (None, 300), (50, None)):
                c = _no_warnings(distance=1000, unbalance_length=u)
                want = (u[0] or 0) - (u[1] or 0)
                lengths = c.info["arm_lengths"]
                assert lengths[0] - lengths[1] == pytest.approx(want, abs=1e-2), u
                assert drawn_length(c, Layers.wg, 0.8) - straight == pytest.approx(
                    abs(want), abs=0.05
                ), u
            for kw in (dict(coupler_spec2=y_junction), dict(bend_kwargs=dict(radius=40))):
                lengths = _no_warnings(unbalance_length=(300, None), **kw).info["arm_lengths"]
                assert lengths[0] - lengths[1] == pytest.approx(300, abs=1e-2), kw

        with subtests.test("no arm overlaps another"):
            for arrangement in ("horizontal", "horizontal-1arm"):
                for u in ((0, 0), (150, 0), (0, 150), None):
                    c = mzi(distance=1000, arrangement=arrangement, unbalance_length=u)
                    assert overlap_area(c, Layers.wg) == pytest.approx(0, abs=1e-3), (
                        arrangement,
                        u,
                    )

    def test_unbalance_width(self, subtests):
        with subtests.test("equal to the coupler width: no taper, no extra back-to-back room"):
            plain = mzi(directional_coupler)
            same = mzi(directional_coupler, unbalance_width=0.8)  # == coupler's own width
            assert same.dxsize == pytest.approx(plain.dxsize)

        with subtests.test("a different width tapers in, widening the back-to-back fit"):
            plain = mzi(directional_coupler)
            wide = mzi(directional_coupler, unbalance_width=2.0)
            assert wide.dxsize > plain.dxsize

    def test_arrangement_vertical(self, subtests):
        with subtests.test("keeps the couplers' numbered ports, with no corners to alias"):
            c = mzi(directional_coupler, arrangement="vertical", distance=1000)
            assert_valid_component(c)
            assert [p.name for p in c.ports] == ["o1", "o2", "o3", "o4"]

        with subtests.test("couplers stack along y, not x"):
            c = mzi(directional_coupler, arrangement="vertical", distance=1000)
            assert c.ports["o1"].center[0] == pytest.approx(c.ports["o3"].center[0], abs=1e-3)
            assert (c.ports["o1"].center[1] - c.ports["o3"].center[1]) == pytest.approx(1000)

        unbalances = {50: 50, (150, 0): 150, (300, 100): 200}
        pairs = (
            (directional_coupler_straight, directional_coupler_straight),
            (directional_coupler, directional_coupler),
            (y_junction, directional_coupler),
        )
        for coupler, coupler2 in pairs:
            for distance in (None, 400):
                kw = dict(coupler_spec2=coupler2, arrangement="vertical", distance=distance)
                case = dict(couplers=f"{coupler.__name__}/{coupler2.__name__}", distance=distance)
                with subtests.test("the drawn arm-length difference equals the unbalance", **case):
                    # The arms part from the couplers east of both couplers' east ports.
                    x = max(spec().ports["o3"].center[0] for spec in (coupler, coupler2))
                    for u, want in unbalances.items():
                        c = _no_warnings(coupler, unbalance_length=u, **kw)
                        lengths = c.info["arm_lengths"]
                        assert lengths[0] - lengths[1] == pytest.approx(want, abs=1e-2), u
                        arms = _guides_east_of(c, x)
                        assert len(arms) == 2, u
                        assert arms[0] - arms[1] == pytest.approx(want, abs=1e-2), u

                with subtests.test("no arm overlaps another", **case):
                    for u in unbalances:
                        c = mzi(coupler, unbalance_length=u, **kw)
                        assert overlap_area(c, Layers.wg) == pytest.approx(0, abs=1e-3), u

        with subtests.test("the default distance fits the route's radius, however it is given"):
            for bend_kwargs in (
                dict(radius=40),
                dict(bend=partial(gf.components.bend_euler_all_angle, radius=40), radius=200),
                dict(bend=gf.components.bend_circular_all_angle, radius=40),
            ):
                c = _no_warnings(
                    arrangement="vertical", unbalance_length=200, bend_kwargs=bend_kwargs
                )
                lengths = c.info["arm_lengths"]
                assert lengths[0] - lengths[1] == pytest.approx(200, abs=1e-2), bend_kwargs
                assert overlap_area(c, Layers.wg) == pytest.approx(0, abs=1e-3), bend_kwargs

        with subtests.test("the upper arm must enclose the lower one at the couplers' spacing"):
            # Both couplers' port spacings separate the loops, once at each end of the U.
            spacing = np.ptp(
                [
                    p.center[1]
                    for p in directional_coupler_straight().ports
                    if p.name in ("o3", "o4")
                ]
            )
            kw = dict(arrangement="vertical", distance=400)
            for u in (0, (0, 150), -150, None, 4 * spacing - 0.01):
                with pytest.raises(ValueError, match="upper arm must be at least"):
                    mzi(directional_coupler_straight, unbalance_length=u, **kw)
            c = mzi(directional_coupler_straight, unbalance_length=4 * spacing + 0.01, **kw)
            assert overlap_area(c, Layers.wg) == pytest.approx(0, abs=1e-3)

    def test_arrangement_horizontal_1arm(self, subtests):
        kw = dict(arrangement="horizontal-1arm", distance=1000)

        # First, before any @gf.cell cache hit skips a build entirely.
        with subtests.test("built without a routing fallback across regimes"):
            for u in (None, 0, 50, 500, -50, -500):
                _no_warnings(**kw, unbalance_length=u)
            _no_warnings(**kw, unbalance_length=500, heater_width=5)

        with subtests.test("returns a valid component with the same port names"):
            c = mzi(directional_coupler, **kw, unbalance_length=500)
            assert_valid_component(c)
            assert_has_ports(c, "o1", "o2", "o3", "o4", "ll", "ul", "ur", "lr")

        with subtests.test("a positive unbalance keeps the lower arm straight"):
            flat = mzi(directional_coupler, **kw, unbalance_length=None).dbbox()
            bb = mzi(directional_coupler, **kw, unbalance_length=500).dbbox()
            assert bb.top > flat.top
            assert bb.bottom == pytest.approx(flat.bottom)

        with subtests.test("a negative unbalance keeps the upper arm straight"):
            flat = mzi(directional_coupler, **kw, unbalance_length=None).dbbox()
            bb = mzi(directional_coupler, **kw, unbalance_length=-500).dbbox()
            assert bb.bottom < flat.bottom
            assert bb.top == pytest.approx(flat.top)

        with subtests.test("the drawn arm-length difference equals the unbalance"):
            for u in (5, 50, 200, 500, 900):
                lengths = mzi(directional_coupler, **kw, unbalance_length=u).info["arm_lengths"]
                assert lengths[0] - lengths[1] == pytest.approx(u, abs=1e-2)
            lengths = mzi(directional_coupler, **kw, unbalance_length=-50).info["arm_lengths"]
            assert lengths[1] - lengths[0] == pytest.approx(50, abs=1e-2)

        with subtests.test("a bend-dominated unbalance shrinks the tilt, not the length"):
            big = mzi(directional_coupler, **kw, unbalance_length=500).dbbox()
            small = mzi(directional_coupler, **kw, unbalance_length=50).dbbox()
            assert small.top < big.top

        with subtests.test("a negative tuple entry is rejected"):
            with pytest.raises(ValueError, match=">= 0"):
                mzi(directional_coupler, **kw, unbalance_length=(-50, 0))

        with subtests.test("asymmetric couplers warn about their unequal joins"):
            with pytest.warns(UserWarning, match="asymmetric"):
                mzi(
                    directional_coupler,
                    **kw,
                    unbalance_length=200,
                    coupler_spec2=partial(directional_coupler, width=1.2),
                )

    def test_y_junction(self, subtests):
        with subtests.test("two junctions give a 1x1 with ports o1 (west) and o2 (east)"):
            c = mzi(y_junction, distance=1000)
            assert_valid_component(c)
            assert [p.name for p in c.ports] == ["o1", "o2"]
            assert c.ports["o1"].orientation == pytest.approx(180)
            assert c.ports["o2"].orientation == pytest.approx(0)

        with subtests.test("a junction on either side numbers the ports west to east"):
            c = mzi(y_junction, coupler_spec2=directional_coupler, distance=1000)
            assert_has_ports(c, "o1", "o2", "o3", "ur", "lr")
            assert c.ports["o1"].center[0] < 0 < c.ports["o3"].center[0]
            assert c.ports["o2"].center[1] > c.ports["o3"].center[1]
            c = mzi(directional_coupler, coupler_spec2=y_junction, distance=1000)
            assert_has_ports(c, "o1", "o2", "o3", "ll", "ul")
            assert c.ports["o3"].center[0] > 0

        with subtests.test("vertical junctions both leave westwards"):
            c = mzi(y_junction, arrangement="vertical", distance=1000)
            assert [p.name for p in c.ports] == ["o1", "o2"]
            assert all(p.orientation == pytest.approx(180) for p in c.ports)

        with subtests.test("the arms still meet the unbalance, including horizontal-1arm"):
            for kw in (dict(), dict(arrangement="horizontal-1arm")):
                lengths = mzi(y_junction, distance=1000, unbalance_length=300, **kw).info[
                    "arm_lengths"
                ]
                assert lengths[0] - lengths[1] == pytest.approx(300, abs=1e-2)

        with subtests.test("a Y-2x2 mzi is itself a 1x2 coupler_spec"):
            c = mzi(
                partial(mzi, y_junction, coupler_spec2=directional_coupler, distance=500),
                distance=1200,
                unbalance_length=200,
            )
            assert [p.name for p in c.ports] == ["o1", "o2"]

        with subtests.test("built without a routing fallback"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                mzi(y_junction, distance=1000, unbalance_length=300, heater_width=5)
                mzi(y_junction)

    def test_heater(self, subtests):
        with subtests.test("None draws no electrical ports"):
            c = mzi(directional_coupler, distance=1000)
            assert not any(p.port_type == "electrical" for p in c.ports)

        with subtests.test("a scalar strip width exposes e1..e4"):
            c = mzi(directional_coupler, distance=1000, heater_width=5)
            assert_has_ports(c, "e1", "e2", "e3", "e4")
            for name in ("e1", "e2", "e3", "e4"):
                assert c.ports[name].port_type == "electrical"
                assert c.ports[name].width == pytest.approx(5)

        with subtests.test("a non-scalar heater_width is not implemented"):
            with pytest.raises(NotImplementedError, match="scalar"):
                mzi(directional_coupler, distance=1000, heater_width=(1, 2))

        with subtests.test("heater_offset moves the strip's contacts outward"):
            near = mzi(directional_coupler, distance=1000, heater_width=5, heater_offset=0)
            far = mzi(directional_coupler, distance=1000, heater_width=5, heater_offset=20)
            assert far.ports["e1"].center[0] == pytest.approx(
                near.ports["e1"].center[0] - 20, abs=1e-3
            )

        with subtests.test("combines with an unbalance without raising"):
            _no_warnings(distance=1000, unbalance_length=300, heater_width=5)

        def heater(c):
            return drawn_region(c, Layers.heater).merged()

        # The last case turns tightly enough for the inner contacts to crowd the inner U-turn.
        cases = (
            dict(unbalance_length=150, heater_width=3, heater_offset=2),
            dict(unbalance_length=300, heater_width=3, heater_offset=2),
            dict(
                unbalance_length=150, heater_width=2, heater_offset=25, bend_kwargs=dict(radius=40)
            ),
        )
        for kw in cases:
            c = mzi(directional_coupler_straight, arrangement="vertical", **kw)
            strip = heater(c)
            case = {k: v for k, v in kw.items() if k != "bend_kwargs"}

            with subtests.test("a vertical heater runs beside the whole of both arms", **case):
                assert strip.bbox().left > -1e9 and strip.bbox().right < 1e9
                dbu = c.kcl.dbu
                x = directional_coupler_straight().ports["o3"].center[0] + 1
                arms = merged_region(c, Layers.wg) & gf.kdb.Region(
                    gf.kdb.Box(round(x / dbu), -(10**9), 10**9, 10**9)
                )
                # Every point of a 0.8 um guide lies within heater_offset + 0.4 of its strip.
                reach = round((kw["heater_offset"] + 0.4 + 0.05) / dbu)
                assert not arms.is_empty()
                assert (arms - strip.sized(reach)).is_empty()

            with subtests.test("no heater strip or contact overlaps another", **case):
                assert overlap_area(c, Layers.heater) == pytest.approx(0, abs=1e-3)

            with subtests.test(
                "each vertical heater is one strip carrying its own two contacts", **case
            ):
                pieces = list(strip.each())

                def holders(name):
                    x, y = (round(v / c.kcl.dbu) for v in c.ports[name].center)
                    return [
                        k
                        for k, p in enumerate(pieces)
                        if p.touches(gf.kdb.Box(x - 2, y - 2, x + 2, y + 2))
                    ]

                assert len(pieces) == 2
                assert holders("e1") == holders("e2")
                assert holders("e3") == holders("e4")
                assert sorted(holders("e1") + holders("e3")) == [0, 1]

            with subtests.test("a heater offset clear of its own guide lies on no guide", **case):
                assert (strip & drawn_region(c, Layers.wg).merged()).is_empty()

        with subtests.test("a vertical inner heater past the U-turn's tightest radius raises"):
            euler_min = gf.path.euler(radius=40, angle=90, use_eff=True).info["Rmin"]
            for bend_kwargs, tightest in (
                (dict(radius=40), euler_min),
                (dict(bend=gf.components.bend_circular_all_angle, radius=40), 40),
            ):
                kw = dict(
                    arrangement="vertical",
                    unbalance_length=150,
                    heater_width=2,
                    bend_kwargs=bend_kwargs,
                )
                with pytest.raises(ValueError, match="tightest radius") as err:
                    mzi(directional_coupler_straight, heater_offset=tightest - 1, **kw)
                limit = float(re.search(r"radius, ([\d.]+) um", str(err.value))[1])
                assert limit == pytest.approx(tightest, abs=0.1)
                with pytest.raises(ValueError, match="tightest radius"):
                    mzi(directional_coupler_straight, heater_offset=limit - 2 + 0.01, **kw)
                c = mzi(directional_coupler_straight, heater_offset=limit - 2 - 0.01, **kw)
                assert overlap_area(c, Layers.heater) == pytest.approx(0, abs=1e-3)

    def test_bend_kwargs(self, subtests):
        with subtests.test("a larger arm radius widens the back-to-back fit"):
            tight = mzi(directional_coupler)
            loose = mzi(directional_coupler, bend_kwargs=dict(radius=300))
            assert loose.dxsize > tight.dxsize

        with subtests.test("the turnouts take radius over the bend's own, as the route does"):
            c = _no_warnings(
                bend_kwargs=dict(
                    bend=partial(gf.components.bend_euler_all_angle, radius=40), radius=200
                )
            )
            ref = mzi(
                directional_coupler,
                bend_kwargs=dict(bend=partial(gf.components.bend_euler_all_angle, radius=200)),
            )
            assert c.info["arm_lengths"] == pytest.approx(ref.info["arm_lengths"], abs=1e-3)
            assert (merged_region(c, Layers.wg) ^ merged_region(ref, Layers.wg)).is_empty()


class TestHomodyne:
    """layout.devices.interferometers.homodyne"""

    def test_homodyne(self, subtests):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            c = homodyne(sagnac, bend_kwargs={"radius": 50})
            plain = mzi(
                directional_coupler_straight, arrangement="vertical", bend_kwargs={"radius": 50}
            )

        with subtests.test("west-facing ports where a vertical mzi's are"):
            assert [p.name for p in c.ports] == ["o1", "o2", "o3", "o4"]
            for p in plain.ports:
                assert c.ports[p.name].center == pytest.approx(p.center)
                assert c.ports[p.name].orientation == pytest.approx(180)

        with subtests.test("the device sits east of the reference loop, nothing drawn twice"):
            assert c.dbbox().right > plain.dbbox().right + sagnac(radius=50).dbbox().width() - 1
            assert overlap_area(c, Layers.wg) == pytest.approx(
                overlap_area(plain, Layers.wg), abs=1e-3
            )

        with subtests.test("unbalance_length lengthens the device arm alone"):
            longer = homodyne(sagnac, bend_kwargs={"radius": 50}, unbalance_length=100)
            x = c.ports["o1"].center[0] + 200  # east of the couplers, west of the device
            (arm, loop), (arm2, loop2) = _guides_east_of(c, x), _guides_east_of(longer, x)
            assert arm2 - arm == pytest.approx(100, abs=1e-2)
            assert loop2 == pytest.approx(loop, abs=1e-3)
