r"""
Tests for :mod:`layout.superconducting.microwave`.

The Klopfenstein taper is a physical design, not just a shape, so the tests here check
the model rather than the drawing: the closed-form coplanar impedance at the symmetric
point, kinetic inductance entering in series with the geometric inductance, the
:math:`\phi` series against direct quadrature, and the taper's defining property that
its drawn ends sit exactly one ripple inside the design impedances.
"""

import gdsfactory as gf
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import i1

from layout.core.layers import Layers
from layout.superconducting.microwave import (
    _phi,
    cpw_impedance,
    get_wire_crosssection,
    klopfenstein_taper,
    klopfenstein_widths,
    taper_path,
)
from tests.helpers import assert_valid_component, column, merged_region, mid_gap_offsets

LIGHT_SPEED = 299792458.0


def _metal1_region(component):
    """Merged ``metal1`` geometry of a component, as a ``kdb.Region``."""
    region = gf.kdb.Region()
    for polygon in component.get_polygons()[gf.get_layer(Layers.metal1)]:
        region.insert(polygon)
    region.merge()
    return region


def _trapezoid(y, x):
    """Trapezoidal integral, spelled out so the tests do not track numpy's renames."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


class TestCoplanarImpedance:
    """:func:`cpw_impedance` against the closed forms it is built from."""

    def test_hits_the_closed_form_at_the_symmetric_point(self, subtests):
        r"""At :math:`k^2 = 1/2` the elliptic ratio is one: :math:`Z = 30\pi/\sqrt{\epsilon_e}`."""
        gap = 3.0
        width = 2 * gap / (np.sqrt(2) - 1)  # k = width/(width + 2*gap) = 1/sqrt(2)

        for permittivity in (1.0, 4.0, 11.7):
            with subtests.test(permittivity=permittivity):
                effective = (1 + permittivity) / 2
                assert cpw_impedance(
                    width, gap, permittivity=permittivity, sheet_inductance=0
                ) == pytest.approx(30 * np.pi / np.sqrt(effective), rel=1e-12)

    def test_is_monotonic_in_width_and_gap(self, subtests):
        """Widening the center conductor lowers the impedance; opening the gap raises it."""
        widths = np.geomspace(0.1, 500, 60)

        with subtests.test("decreasing in width at fixed gap"):
            for sheet_inductance in (0, 17e-12):
                z = cpw_impedance(widths, gap=5, sheet_inductance=sheet_inductance)
                assert np.all(np.diff(z) < 0), sheet_inductance

        with subtests.test("increasing in gap at fixed width"):
            gaps = np.geomspace(0.1, 200, 60)
            z = cpw_impedance(10, gaps)
            assert np.all(np.diff(z) > 0)

        with subtests.test("a wider conductor at fixed gap is lower impedance"):
            assert cpw_impedance(50, 5) < cpw_impedance(2.5, 5)

    def test_the_geometric_part_depends_only_on_the_width_to_gap_ratio(self):
        """The zero-thickness model is scale free, so only ``width/gap`` sets ``Z``."""
        reference = cpw_impedance(4, 5, sheet_inductance=0)
        for scale in (0.1, 2.0, 37.0):
            assert cpw_impedance(4 * scale, 5 * scale, sheet_inductance=0) == pytest.approx(
                reference, rel=1e-12
            )

    def test_kinetic_inductance_adds_in_series(self, subtests):
        r""":math:`Z = \sqrt{(L_g + L_s/w)/C}`, against an :math:`L_g` and :math:`C` of its own."""
        width, gap, permittivity = 3.0, 5.0, 11.7
        velocity = LIGHT_SPEED / np.sqrt((1 + permittivity) / 2)
        geometric = cpw_impedance(width, gap, permittivity, sheet_inductance=0)
        inductance, capacitance = geometric / velocity, 1 / (geometric * velocity)

        with subtests.test("the lumped model reproduces the returned impedance"):
            for sheet_inductance in (0, 5e-12, 17e-12, 200e-12):
                kinetic = sheet_inductance / (width * 1e-6)  # width is in microns
                assert cpw_impedance(width, gap, permittivity, sheet_inductance) == pytest.approx(
                    np.sqrt((inductance + kinetic) / capacitance), rel=1e-12
                )

        with subtests.test("the kinetic term scales inversely with width"):
            # Same geometry, so the same L_g and C; only L_s/w differs between the two.
            narrow = cpw_impedance(width, gap, permittivity, 17e-12) ** 2 - geometric**2
            wide = (
                cpw_impedance(2 * width, 2 * gap, permittivity, 17e-12) ** 2
                - cpw_impedance(2 * width, 2 * gap, permittivity, 0) ** 2
            )
            assert wide == pytest.approx(narrow / 2, rel=1e-12)

        with subtests.test("kinetic inductance can only raise the impedance"):
            assert cpw_impedance(2.5, 5, sheet_inductance=17e-12) > 3 * cpw_impedance(
                2.5, 5, sheet_inductance=0
            )


class TestPhiSeries:
    r""":func:`_phi` is the Klopfenstein :math:`\phi(u, A)` integral."""

    @staticmethod
    def _quadrature(u, a):
        r""":math:`\int_0^u I_1(A\sqrt{1-y^2})/(A\sqrt{1-y^2})\,dy` by direct quadrature."""

        def integrand(y):
            argument = a * np.sqrt(1 - y**2)
            return 0.5 if argument == 0 else i1(argument) / argument

        return quad(integrand, 0, u, limit=200)[0]

    def test_matches_direct_quadrature(self, subtests):
        """The series is an independent construction from the integral it stands for."""
        for a in (0.5, 2.0, 4.5):
            for u in (-1.0, -0.6, 0.0, 0.25, 1.0):
                with subtests.test(a=a, u=u):
                    assert _phi(u, a) == pytest.approx(self._quadrature(u, a), rel=1e-9, abs=1e-12)

    def test_is_odd_in_u_and_flat_at_zero_taper_parameter(self, subtests):
        r"""An even integrand makes :math:`\phi` odd; ``a=0`` leaves the exponential taper."""
        with subtests.test("odd in u"):
            for u in (0.2, 0.7, 1.0):
                assert _phi(-u, 3.0) == pytest.approx(-_phi(u, 3.0), rel=1e-12)

        with subtests.test("a=0 gives u/2, the exponential taper"):
            for u in (-1.0, 0.3, 1.0):
                assert _phi(u, 0.0) == pytest.approx(u / 2, rel=1e-12)


class TestKlopfensteinProfile:
    """:func:`klopfenstein_widths` inverts the impedance profile into a width profile."""

    def test_the_drawn_ends_sit_one_ripple_inside_the_design_impedances(self, subtests):
        r"""The defining Klopfenstein property: end steps of exactly :math:`\Gamma_m` each."""
        width, gap = (2.5, 50), 5

        for reflection in (0.02, 0.01, 0.005, 0.001):
            x, w, _, _ = klopfenstein_widths(
                width=width, gap=gap, reflection=reflection, transition_length=0
            )
            design = cpw_impedance(np.asarray(width), gap)
            drawn = cpw_impedance(w[[0, -1]], gap)

            with subtests.test(reflection=reflection, end="narrow"):
                # The narrow end is the high-impedance end, so it starts one ripple low.
                assert np.log(drawn[0] / design[0]) == pytest.approx(-reflection, rel=0.05)

            with subtests.test(reflection=reflection, end="wide"):
                assert np.log(drawn[1] / design[1]) == pytest.approx(reflection, rel=0.05)

    def test_a_smaller_ripple_does_not_shorten_the_taper(self, subtests):
        """Tightening the ripple keeps the length and pushes the drawn ends further apart."""
        spans, widths = [], []
        for reflection in (0.05, 0.02, 0.01, 0.005, 0.001):
            x, w, _, _ = klopfenstein_widths(reflection=reflection, transition_length=0)
            spans.append(x[-1] - x[0])
            widths.append(w[-1] - w[0])

        with subtests.test("the taper length is what was asked for, whatever the ripple"):
            assert spans == pytest.approx([4500.0] * len(spans), rel=1e-12)

        with subtests.test("and the drawn width span grows as the ripple tightens"):
            assert np.all(np.diff(widths) > 0)
            assert widths[-1] < 50 - 2.5  # still inside the design endpoints

    def test_a_ripple_above_the_total_mismatch_is_refused(self, subtests):
        r"""``reflection`` must stay below :math:`|\ln(Z_2/Z_1)|/2`, the whole match."""
        impedance = cpw_impedance(np.array([2.5, 50.0]), 5)
        limit = abs(np.log(impedance[1] / impedance[0]) / 2)

        with subtests.test("just inside the limit still designs"):
            klopfenstein_widths(reflection=limit * 0.999)

        with subtests.test("at or above it is refused"):
            for reflection in (limit, limit * 1.001, 5.0):
                with pytest.raises(ValueError, match="must be below"):
                    klopfenstein_widths(reflection=reflection)

    def test_the_profile_is_monotonic_and_lands_on_the_pad(self, subtests):
        """Width, ground and gap each run one way, from the taper into the bond pad."""
        npoints, pad, transition_length = 401, (300.0, 200.0), 100.0
        ground = (1.0, 150.0)
        x, w, g, gp = klopfenstein_widths(
            length=4500,
            ground=ground,
            pad=pad,
            transition_length=transition_length,
            pad_gap=100,
            npoints=npoints,
        )

        with subtests.test("x spans the taper, the transition and the pad"):
            assert x[0] == 0
            assert x[npoints - 1] == pytest.approx(4500)
            assert x[-1] == pytest.approx(4500 + transition_length + pad[0])
            assert np.all(np.diff(x) > 0)

        with subtests.test("the signal widens monotonically and ends at the pad width"):
            assert np.all(np.diff(w[:npoints]) > 0)
            assert np.all(np.diff(w) >= 0)
            assert w[-1] == pytest.approx(pad[1])

        with subtests.test("the ground is not part of the match, so it hits both ends exactly"):
            assert (g[0], g[npoints - 1]) == pytest.approx(ground)

        with subtests.test("the ground follows the normalized signal profile"):
            taper = slice(0, npoints)
            assert (g[taper] - g[0]) / (g[npoints - 1] - g[0]) == pytest.approx(
                (w[taper] - w[0]) / (w[npoints - 1] - w[0]), abs=1e-12
            )

        with subtests.test("and then holds level through the transition and pad"):
            assert np.ptp(g[npoints - 1 :]) == 0

        with subtests.test("the gap is constant along the taper proper"):
            assert np.ptp(gp[:npoints]) == 0

        with subtests.test("and opens monotonically to pad_gap over the transition"):
            assert np.all(np.diff(gp[npoints - 1 :]) >= 0)
            assert gp[-1] == pytest.approx(100)

    def test_the_pad_is_reached_by_a_smoothstep(self, subtests):
        """Width and gap ease in and out of the transition, so the pad joins without a corner."""
        npoints = 401
        x, w, _, gp = klopfenstein_widths(npoints=npoints, transition_length=100, pad_gap=100)
        transition = slice(npoints - 1, len(x) - 1)  # taper end through the last drawn step

        for name, profile in (("width", w), ("gap", gp)):
            steps = np.diff(profile[transition])
            with subtests.test(profile=name):
                assert steps.argmax() == pytest.approx(len(steps) // 2, abs=2)
                assert steps[0] < 0.05 * steps.max()
                assert steps[-1] < 0.05 * steps.max()

    def test_pad_gap_none_holds_the_taper_gap_all_the_way(self):
        """``pad_gap=None`` is documented to keep ``gap``, not to open out."""
        _, _, _, gp = klopfenstein_widths(gap=7, pad_gap=None)
        assert np.ptp(gp) == 0
        assert gp[-1] == pytest.approx(7)

    def test_no_transition_returns_the_bare_taper(self):
        """``transition_length=0`` drops the pad, so every array is ``npoints`` long."""
        npoints = 201
        x, w, g, gp = klopfenstein_widths(npoints=npoints, transition_length=0, pad_gap=100)
        assert x.shape == w.shape == g.shape == gp.shape == (npoints,)
        assert x[-1] == pytest.approx(4500)
        assert np.ptp(gp) == 0  # the pad is gone, so pad_gap never arrives


class TestTaperPath:
    """:func:`taper_path` places the four coplanar edges off the profile arrays."""

    def test_the_edges_stack_outward_by_gap_then_ground(self, subtests):
        """signal -> gap center -> inner ground edge -> outer ground edge."""
        x = np.linspace(0, 10, 5)
        width, ground, gap = np.linspace(1, 3, 5), np.linspace(2, 4, 5), np.linspace(5, 7, 5)

        edges = {
            name: taper_path(x, width, ground, gap, name, 1).points[:, 1]
            for name in ("signal", "gap", "inner", "outer")
        }

        with subtests.test("the signal edge is the half width"):
            assert edges["signal"] == pytest.approx(width / 2)

        with subtests.test("the waveguide edge sits at the middle of the gap"):
            assert edges["gap"] == pytest.approx(edges["signal"] + gap / 2)

        with subtests.test("the ground starts a full gap out"):
            assert edges["inner"] == pytest.approx(edges["signal"] + gap)

        with subtests.test("and is `ground` wide"):
            assert edges["outer"] - edges["inner"] == pytest.approx(ground)

        with subtests.test("side=-1 mirrors every edge"):
            for name, values in edges.items():
                assert taper_path(x, width, ground, gap, name, -1).points[:, 1] == pytest.approx(
                    -values
                )

        with subtests.test("x rides through untouched"):
            assert taper_path(x, width, ground, gap, "outer", 1).points[:, 0] == pytest.approx(x)


class TestWireCrossSection:
    """:func:`get_wire_crosssection`: the wire, its grounds, and a guide down each gap."""

    def test_get_wire_crosssection(self, subtests):
        for wire_width, ground_width, ground_gap in ((0.2, 1, 11), (0.5, 15, 11.7), (1.0, 2, 20)):
            c = gf.path.extrude(
                gf.path.straight(length=20),
                cross_section=get_wire_crosssection(
                    wire_width, ground_width, ground_gap, wg_width=1
                ),
            )
            case = dict(wire_width=wire_width, ground_width=ground_width, ground_gap=ground_gap)

            with subtests.test("the grounds open ground_gap around the wire", **case):
                edge = ground_gap / 2
                assert np.ravel(column(merged_region(c, Layers.metal1), 10)) == pytest.approx(
                    [
                        -edge - ground_width,
                        -edge,
                        -wire_width / 2,
                        wire_width / 2,
                        edge,
                        edge + ground_width,
                    ],
                    abs=1e-3,
                )

            with subtests.test("each guide runs down the middle of its gap", **case):
                assert mid_gap_offsets(c, 10) == pytest.approx([0.0, 0.0], abs=1e-3)


class TestKlopfensteinTaper:
    """The drawn taper: geometry against the profile it was built from."""

    def test_the_drawn_metal_integrates_the_profile(self):
        """Area of ``metal1`` is exactly the signal plus two grounds, integrated along x."""
        c = klopfenstein_taper()
        assert_valid_component(c)

        x, w, g, _ = klopfenstein_widths()
        assert _metal1_region(c).area() * c.kcl.dbu**2 == pytest.approx(
            _trapezoid(w + 2 * g, x), rel=1e-6
        )

    def test_the_two_ground_traces_are_mirror_images(self):
        """The coplanar cross section is symmetric about the signal axis."""
        c = klopfenstein_taper(pad_gap=100)
        region = _metal1_region(c)
        mirrored = region.transformed(gf.kdb.Trans(gf.kdb.Trans.M0))
        assert (region ^ mirrored).area() == 0

    def test_the_ports_report_the_pathlength_the_profile_spans(self, subtests):
        """``e2.info["pathlength"]`` is the x span of :func:`klopfenstein_widths` -- the
        identity :func:`layout.superconducting.transducers.transducer` squeezes an arm into
        one meander row with."""
        for length, transition_length, pad in [
            (1000, 100, (300, 200)),
            (1300, 100, (300, 200)),
            (6200, 100, (300, 200)),
            (2000, 250, (700, 200)),
        ]:
            with subtests.test(length=length):
                c = klopfenstein_taper(length=length, transition_length=transition_length, pad=pad)
                x = klopfenstein_widths(
                    length=length, transition_length=transition_length, pad=pad
                )[0]
                span = float(x[-1] - x[0])

                assert span == pytest.approx(length + transition_length + pad[0])
                for name in ("e1", "e2"):
                    assert c.ports[name].info["pathlength"] == pytest.approx(span)

    def test_the_ports_carry_the_drawn_cross_section(self, subtests):
        """Port widths are the drawn widths -- one ripple inside ``width``, then the pad."""
        width, gap, reflection = (2.5, 50.0), 5.0, 0.01
        c = klopfenstein_taper(width=width, gap=gap, reflection=reflection, pad=(300, 200))
        x, w, _, _ = klopfenstein_widths(
            width=width, gap=gap, reflection=reflection, pad=(300, 200)
        )

        with subtests.test("e1 faces back out of the narrow end, at the origin"):
            assert c.ports["e1"].center == pytest.approx((0.0, 0.0))
            assert c.ports["e1"].orientation % 360 == pytest.approx(180)

        with subtests.test("e2 sits at the far end of the pad"):
            assert c.ports["e2"].center[0] == pytest.approx(float(x[-1]))
            assert c.ports["e2"].orientation % 360 == pytest.approx(0)

        with subtests.test("e1 is narrower than the design end by one ripple"):
            assert c.ports["e1"].width == pytest.approx(w[0], abs=0.005)
            assert cpw_impedance(c.ports["e1"].width, gap) < cpw_impedance(width[0], gap)

        with subtests.test("e2 is the pad, not the taper's wide end"):
            assert c.ports["e2"].width == pytest.approx(200)

    def test_the_pad_is_not_part_of_the_match(self, subtests):
        """Reshaping the pad may not touch the taper proper -- only ``gap`` sets its profile."""
        npoints = 401
        reference = klopfenstein_widths(npoints=npoints)

        for pad, pad_gap in [((900, 500), None), ((300, 200), 100), ((50, 60), 40)]:
            with subtests.test(pad=pad, pad_gap=pad_gap):
                x, w, g, gp = klopfenstein_widths(pad=pad, pad_gap=pad_gap, npoints=npoints)
                for drawn, expected in zip((x, w, g, gp), reference):
                    assert drawn[:npoints] == pytest.approx(expected[:npoints], abs=1e-12)

        with subtests.test("but the gap does"):
            assert klopfenstein_widths(gap=20)[1][:npoints] != pytest.approx(reference[1][:npoints])

    def test_a_falling_width_is_refused(self, subtests):
        """``np.interp`` needs a rising width, so a descending taper must raise, not clamp.

        Without the guard the impedance inversion returns a flat width profile and an
        all-NaN ground array behind a bare ``RuntimeWarning``.
        """
        for width in [(50, 2.5), (10, 10)]:
            with subtests.test(width=width):
                with pytest.raises(ValueError, match="narrow end first"):
                    klopfenstein_widths(width=width, ground=(150, 1))

        with subtests.test("the rising case still solves to a finite ground"):
            _, w, g, _ = klopfenstein_widths(width=(2.5, 50))
            assert np.all(np.isfinite(g)) and w[-1] > w[0]


class TestTabulatedProfile:
    """A ``filename`` profile is drawn as tabulated, narrow end first."""

    ROWS = ((0, 200, 8, 150), (500, 200, 8, 150), (900, 10, 6, 20), (1000, 0.2, 5.6, 15))

    def test_a_pad_first_file_is_read_narrow_end_first(self, subtests, tmp_path):
        path = tmp_path / "profile.csv"
        path.write_text(
            "x,width,gap,ground,z\n"
            + "".join(f"{x},{w},{gp},{g},50\n" for x, w, gp, g in self.ROWS)
        )
        x, w, g, gp = klopfenstein_widths(filename=path)
        x_file, w_file, gp_file, g_file = np.array(self.ROWS[::-1], float).T

        with subtests.test("positions run from the narrow end at zero"):
            assert x == pytest.approx(1000 - x_file)
        with subtests.test("columns are width, gap, ground"):
            assert (w, g, gp) == (
                pytest.approx(w_file),
                pytest.approx(g_file),
                pytest.approx(gp_file),
            )

        c = klopfenstein_taper(filename=path)
        assert_valid_component(c)
        with subtests.test("the ports sit on the file's ends"):
            assert c.ports["e1"].x == pytest.approx(0)
            assert c.ports["e2"].x == pytest.approx(1000)
            assert c.ports["e2"].width == pytest.approx(200)
