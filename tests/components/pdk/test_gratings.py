"""Tests for the focusing-grating renderer in layout.components.gratings (port of grating4)."""

import numpy as np
import pytest

from layout.components import gratings


PARAMS = {
    "teeth": [[0.3, 0.2], [0.35, 0.22], [0.4, 0.25]],
    "neff_slab": 2.0,
    "focus_distance": 10.0,
    "wavelength": 0.78,
    "wg_width": 0.4,
    "NA": 0.12,
    "adiabat": 30.0,
}


BARE = dict(PARAMS, support_width=0.0)


def test_geometry_polygon_count_and_port():
    polys, port = gratings._focusing_grating_geometry(BARE, num_points=20)
    assert len(polys) == 2 + len(PARAMS["teeth"])       # taper + leading fill + one per tooth
    assert port["orientation"] == 180.0                  # input faces back along -x
    assert port["width"] == pytest.approx(0.4)
    # Each tooth polygon has 2*num_points vertices (parabola + reversed parabola).
    for tooth in polys[2:]:
        assert tooth.shape == (40, 2)


def test_teeth_advance_monotonically():
    polys, _ = gratings._focusing_grating_geometry(BARE, num_points=8)
    # Mean x of each tooth polygon should increase along the grating.
    means = [poly[:, 0].mean() for poly in polys[2:]]
    assert all(b > a for a, b in zip(means, means[1:]))


def test_taper_joins_port_to_fill():
    polys, port = gratings._focusing_grating_geometry(BARE, num_points=20)
    taper, fill = polys[0], polys[1]
    # Narrow end is the port, at wg_width; wide end matches the fill's flat base.
    assert taper[:2, 0] == pytest.approx(port["center"][0])
    assert taper[1, 1] - taper[0, 1] == pytest.approx(PARAMS["wg_width"])
    assert taper[2:, 0] == pytest.approx(fill[-1, 0])
    assert sorted(taper[2:, 1]) == pytest.approx(sorted(fill[-2:, 1]))


def test_support_rails_span_grating_at_both_ends():
    num_points = 21
    polys, _ = gratings._focusing_grating_geometry(PARAMS, num_points=num_points)
    assert len(polys) == 2 + len(PARAMS["teeth"]) + 2     # a rail at each end

    fill, last_tooth = polys[1], polys[-3]
    lower, upper = polys[-2:]
    assert lower[:, 1].max() < 0 and upper[:, 1].min() > 0
    # support_inset is 0, so a rail runs tip-to-tip from the fill to the last tooth.
    for rail, fill_tip, tooth_tip in ((upper, fill[num_points - 1], last_tooth[num_points]),
                                      (lower, fill[0], last_tooth[-1])):
        outer, inner = rail[:num_points], rail[num_points:][::-1]
        assert outer[0] == pytest.approx(fill_tip)
        assert outer[-1] == pytest.approx(tooth_tip)
        assert abs(outer[:, 1]) - abs(inner[:, 1]) == pytest.approx(0.3)


def _arc_shape(arc):
    """``(half_width, curvature)`` of one sampled equiphase arc."""
    half = abs(arc[:, 1]).max()
    apex = arc[:, 0].max()
    return half, (apex - arc[0, 0]) / arc[0, 1] ** 2


def test_arcs_flatten_with_distance_from_the_point_source():
    # A point source at the waveguide base: the further a tooth sits, the flatter it is.
    polys, _ = gratings._focusing_grating_geometry(BARE, num_points=201)
    curvatures = [_arc_shape(tooth[:201])[1] for tooth in polys[2:]]
    assert all(b < a for a, b in zip(curvatures, curvatures[1:]))


def test_beam_term_uses_the_gaussian_phase_front_radius():
    """R(z) = z(1+(zr/z)^2). grating4 line 48 had the width's ratio here; they differ off z = zr."""
    n = 201
    Z = 50.0                                              # well past zr, where the two diverge
    params = dict(BARE, focus_distance=Z)
    polys, _ = gratings._focusing_grating_geometry(params, num_points=n)
    port_x, arc = polys[0][0, 0], polys[1][:n]
    apex = arc[:, 0].max()
    # x = apex - c*y^2 exactly, so any edge vertex recovers c = 1/(2*R*neff) + 1/(2*d).
    c = (apex - arc[0, 0]) / arc[0, 1] ** 2
    beam = c - 1 / (2 * (apex - port_x))                  # strip the point-source term
    lam, NA, neff = params["wavelength"], params["NA"], params["neff_slab"]
    w = lam / (np.pi * NA)
    zr = np.pi * w * w / lam
    assert beam == pytest.approx(1 / (2 * Z * (1 + (zr / Z) ** 2) * neff))
    assert beam != pytest.approx(1 / (2 * Z * (1 + (Z / zr) ** 2) * neff), rel=0.5)


def test_waist_at_the_grating_contributes_no_beam_curvature():
    # z = 0 is a flat phase front: R is infinite, and only the point source curves the arcs.
    polys, _ = gratings._focusing_grating_geometry(dict(BARE, focus_distance=0.0), num_points=21)
    assert np.all(np.isfinite(np.vstack(polys)))


def test_follow_taper_widens_arcs_at_the_taper_angle():
    straight, _ = gratings._focusing_grating_geometry(dict(BARE, follow_taper=False), num_points=201)
    flared, _ = gratings._focusing_grating_geometry(BARE, num_points=201)

    W = straight[0][2, 1]                                 # the flat run holds every arc at W
    halves = [_arc_shape(arc[:201])[0] for arc in straight[1:]]
    assert halves == pytest.approx([W] * len(halves))

    taper = flared[0]
    base_half, wg_half = taper[2, 1], taper[1, 1]
    port_x = taper[0, 0]
    slope = (base_half - wg_half) / PARAMS["adiabat"]
    flared_halves = []
    for polygon in flared[1:]:
        arc = polygon[:201]                               # leading arc of the fill / of each tooth
        half, _ = _arc_shape(arc)
        # One cone: every arc lies on the taper's edge, extended.
        assert half == pytest.approx(wg_half + slope * (arc[:, 0].max() - port_x))
        assert half > base_half                           # every arc sits past the taper base
        flared_halves.append(half)
    # The cone reaches the fiber-matched W inside the grating, not at its entry.
    assert min(flared_halves) < W < max(flared_halves)


def _merged_piece_count(params, num_points=201):
    """Number of disjoint bodies the drawn polygons merge into, on the layout grid."""
    kdb = pytest.importorskip("klayout.db")
    polys, _ = gratings._focusing_grating_geometry(params, num_points=num_points)
    region = kdb.Region()
    for poly in polys:
        region.insert(kdb.Polygon([kdb.Point(round(x * 1000), round(y * 1000)) for x, y in poly]))
    region.merge()
    return region.count()


def test_support_rails_leave_no_free_standing_tooth():
    # The point of the rails: every tooth is tied into one body, so resist cannot collapse.
    assert _merged_piece_count(PARAMS) == 1
    assert _merged_piece_count(BARE) == 1 + len(PARAMS["teeth"])     # taper+fill, then loose teeth
    assert _merged_piece_count(dict(BARE, follow_taper=False)) == 1 + len(PARAMS["teeth"])


def test_support_rails_survive_coarse_sampling():
    # The rail band is far narrower than the arc; it must not vanish at low num_points.
    polys, _ = gratings._focusing_grating_geometry(PARAMS, num_points=4)
    assert len(polys) == 2 + len(PARAMS["teeth"]) + 2


def test_oversized_support_warns_and_is_omitted():
    params = dict(PARAMS, support_width=50.0)
    with pytest.warns(UserWarning, match="support rails"):
        polys, _ = gratings._focusing_grating_geometry(params, num_points=20)
    assert len(polys) == 2 + len(PARAMS["teeth"])


def test_parabola_apex_sign():
    # Forward-opening parabola: the apex (y=0) leads the edges (y=+/-W) along +x.
    polys, _ = gratings._focusing_grating_geometry(PARAMS, num_points=21)
    fill = polys[1]
    arc = fill[:21]                                      # the parabola part of the fill polygon
    apex = arc[10, 0]
    edges = arc[[0, -1], 0]
    assert apex > edges.max()


def test_render_builds_component_with_port():
    pytest.importorskip("gdsfactory")
    c = gratings.render_focusing_grating(PARAMS, num_points=20)
    assert "o1" in c.ports
    assert c.ports["o1"].info["pathlength"] == 0.0


def _drawn_teeth(**bias):
    """The ``(gap, tooth)`` lengths actually drawn, measured off the rendered arcs."""
    n = 21
    polys, _ = gratings._focusing_grating_geometry(BARE, num_points=n, **bias)
    apex = lambda arc: arc[:, 0].max()               # each arc's crossing of the grating axis
    gaps, teeth, prev = [], [], apex(polys[1][:n])   # the leading fill's arc
    for poly in polys[2:]:
        start, end = apex(poly[:n]), apex(poly[n:])
        gaps.append(start - prev)
        teeth.append(end - start)
        prev = end
    return np.array(gaps), np.array(teeth)


def test_bias_gap_widens_the_space_not_the_metal():
    drawn = np.asarray(PARAMS["teeth"], dtype=float)
    gaps, teeth = _drawn_teeth(bias_gap=0.02)
    assert gaps == pytest.approx(drawn[:, 0] + 0.02)             # the gap, an over-etch
    assert teeth == pytest.approx(drawn[:, 1])                   # the drawn tooth, untouched


def test_bias_tooth_fattens_the_metal():
    drawn = np.asarray(PARAMS["teeth"], dtype=float)
    gaps, teeth = _drawn_teeth(bias_tooth=0.02)
    assert gaps == pytest.approx(drawn[:, 0])
    assert teeth == pytest.approx(drawn[:, 1] + 0.02)


def test_opposed_biases_hold_the_period():
    """gdsfactory's period-preserving bias_gap, spelled as the two independent knobs."""
    drawn = np.asarray(PARAMS["teeth"], dtype=float)
    gaps, teeth = _drawn_teeth(bias_tooth=-0.02, bias_gap=0.02)
    assert gaps + teeth == pytest.approx(drawn.sum(axis=1))
    assert teeth == pytest.approx(drawn[:, 1] - 0.02)            # metal lost to the etch


def test_bias_that_would_invert_a_tooth_clamps_to_zero():
    # The narrowest drawn tooth is 0.2 um, so a -0.2 um tooth bias eats it entirely
    # rather than driving it negative; the other (wider) teeth just shrink normally.
    drawn = np.asarray(PARAMS["teeth"], dtype=float)
    gaps, teeth = _drawn_teeth(bias_tooth=-0.2)
    assert gaps == pytest.approx(drawn[:, 0])
    assert teeth == pytest.approx(np.clip(drawn[:, 1] - 0.2, 0, None))
    assert teeth[0] == pytest.approx(0)


def test_bias_lengthens_the_rendered_grating():
    pytest.importorskip("gdsfactory")
    plain, _ = gratings._focusing_grating_geometry(BARE, num_points=20)
    wider, _ = gratings._focusing_grating_geometry(BARE, num_points=20, bias_tooth=0.05)
    # Same tooth count, but each of the three periods is 0.05 um longer.
    assert len(wider) == len(plain)
    assert (wider[-1][:, 0].max() - wider[1][:, 0].min()
            == pytest.approx(plain[-1][:, 0].max() - plain[1][:, 0].min() + 3 * 0.05))


def test_port_frame_matches_the_uniform_grating():
    """A pdk element has to drop into a `grating_spec` next to `grating`: same port frame."""
    pytest.importorskip("gdsfactory")
    element = gratings.render_focusing_grating(PARAMS, num_points=20)
    uniform = gratings.grating()
    for c in (element, uniform):
        port = c.ports["o1"]
        assert port.orientation == 180.0                 # input faces back along -x
        assert port.center[1] == pytest.approx(0.0)      # sits on the axis
        assert c.bbox().right > port.center[0]           # ...and the body runs +x from it


def test_drawn_polygons_are_the_teeth_not_the_gaps():
    """pp stores [gap, tooth, ...]: a fatter tooth must add metal, a wider gap must not."""
    def area(**bias):
        polys, _ = gratings._focusing_grating_geometry(BARE, num_points=201, **bias)
        return sum(abs(np.diff(p[:, 0]) @ (p[:-1, 1] + p[1:, 1])) / 2 for p in polys[2:])

    assert area(bias_tooth=0.05, bias_gap=0) > area()
    assert area(bias_tooth=0, bias_gap=0.05) == pytest.approx(area(), rel=0.02)
