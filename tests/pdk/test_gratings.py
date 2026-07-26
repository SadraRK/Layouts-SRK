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
    polys, port = gratings._focusing_grating_geometry(BARE, res=20)
    assert len(polys) == 2 + len(PARAMS["teeth"])       # taper + leading fill + one per tooth
    assert port["orientation"] == 270.0                  # input faces back along -y
    assert port["width"] == pytest.approx(0.4)
    # Each tooth polygon has 2*res vertices (parabola + reversed parabola).
    for tooth in polys[2:]:
        assert tooth.shape == (40, 2)


def test_teeth_advance_monotonically():
    polys, _ = gratings._focusing_grating_geometry(BARE, res=8)
    # Mean y of each tooth polygon should increase along the grating.
    means = [poly[:, 1].mean() for poly in polys[2:]]
    assert all(b > a for a, b in zip(means, means[1:]))


def test_taper_joins_port_to_fill():
    polys, port = gratings._focusing_grating_geometry(BARE, res=20)
    taper, fill = polys[0], polys[1]
    # Narrow end is the port, at wg_width; wide end matches the fill's flat base.
    assert taper[:2, 1] == pytest.approx(port["center"][1])
    assert taper[1, 0] - taper[0, 0] == pytest.approx(PARAMS["wg_width"])
    assert taper[2:, 1] == pytest.approx(fill[-1, 1])
    assert sorted(taper[2:, 0]) == pytest.approx(sorted(fill[-2:, 0]))


def test_support_rails_span_grating_at_both_ends():
    res = 21
    polys, _ = gratings._focusing_grating_geometry(PARAMS, res=res)
    assert len(polys) == 2 + len(PARAMS["teeth"]) + 2     # a rail at each end

    fill, last_tooth = polys[1], polys[-3]
    left, right = polys[-2:]
    assert left[:, 0].max() < 0 and right[:, 0].min() > 0
    # support_inset is 0, so a rail runs tip-to-tip from the fill to the last tooth.
    for rail, fill_tip, tooth_tip in ((right, fill[res - 1], last_tooth[res]),
                                      (left, fill[0], last_tooth[-1])):
        outer, inner = rail[:res], rail[res:][::-1]
        assert outer[0] == pytest.approx(fill_tip)
        assert outer[-1] == pytest.approx(tooth_tip)
        assert abs(outer[:, 0]) - abs(inner[:, 0]) == pytest.approx(0.3)


def _arc_shape(arc):
    """``(half_width, curvature)`` of one sampled equiphase arc."""
    half = abs(arc[:, 0]).max()
    apex = arc[:, 1].max()
    return half, (apex - arc[0, 1]) / arc[0, 0] ** 2


def test_arcs_flatten_with_distance_from_the_point_source():
    # A point source at the waveguide base: the further a tooth sits, the flatter it is.
    polys, _ = gratings._focusing_grating_geometry(BARE, res=201)
    curvatures = [_arc_shape(tooth[:201])[1] for tooth in polys[2:]]
    assert all(b < a for a, b in zip(curvatures, curvatures[1:]))


def test_follow_taper_widens_arcs_at_the_taper_angle():
    straight, _ = gratings._focusing_grating_geometry(dict(BARE, follow_taper=False), res=201)
    flared, _ = gratings._focusing_grating_geometry(BARE, res=201)

    W = straight[0][2, 0]                                 # the flat run holds every arc at W
    halves = [_arc_shape(arc[:201])[0] for arc in straight[1:]]
    assert halves == pytest.approx([W] * len(halves))

    taper = flared[0]
    base_half, wg_half = taper[2, 0], taper[1, 0]
    port_y = taper[0, 1]
    slope = (base_half - wg_half) / PARAMS["adiabat"]
    flared_halves = []
    for polygon in flared[1:]:
        arc = polygon[:201]                               # leading arc of the fill / of each tooth
        half, _ = _arc_shape(arc)
        # One cone: every arc lies on the taper's edge, extended.
        assert half == pytest.approx(wg_half + slope * (arc[:, 1].max() - port_y))
        assert half > base_half                           # every arc sits past the taper base
        flared_halves.append(half)
    # The cone reaches the fiber-matched W inside the grating, not at its entry.
    assert min(flared_halves) < W < max(flared_halves)


def _merged_piece_count(params, res=201):
    """Number of disjoint bodies the drawn polygons merge into, on the layout grid."""
    kdb = pytest.importorskip("klayout.db")
    polys, _ = gratings._focusing_grating_geometry(params, res=res)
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
    # The rail band is far narrower than the arc; it must not vanish at low res.
    polys, _ = gratings._focusing_grating_geometry(PARAMS, res=4)
    assert len(polys) == 2 + len(PARAMS["teeth"]) + 2


def test_oversized_support_warns_and_is_omitted():
    params = dict(PARAMS, support_width=50.0)
    with pytest.warns(UserWarning, match="support rails"):
        polys, _ = gratings._focusing_grating_geometry(params, res=20)
    assert len(polys) == 2 + len(PARAMS["teeth"])


def test_parabola_apex_sign():
    # Downward parabola: apex (x=0) is above the edges (x=+/-W).
    polys, _ = gratings._focusing_grating_geometry(PARAMS, res=21)
    fill = polys[1]
    arc = fill[:21]                                      # the parabola part of the fill polygon
    apex = arc[10, 1]
    edges = arc[[0, -1], 1]
    assert apex > edges.max()


def test_render_builds_component_with_port():
    pytest.importorskip("gdsfactory")
    c = gratings.render_focusing_grating(PARAMS, res=20)
    assert "o1" in c.ports
    assert c.ports["o1"].info["pathlength"] == 0.0
