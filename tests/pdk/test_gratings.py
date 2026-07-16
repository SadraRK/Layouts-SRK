"""Tests for the focusing-grating renderer in layout.components.gratings (port of grating4)."""

import numpy as np
import pytest

from layout.components import gratings


PARAMS = {
    "teeth": [[0.3, 0.2], [0.35, 0.22], [0.4, 0.25]],
    "fill_length": 1.0,
    "neff_slab": 2.0,
    "focus_distance": 10.0,
    "wavelength": 0.78,
    "wg_width": 0.4,
    "NA": 0.12,
    "adiabat": 30.0,
}


def test_geometry_polygon_count_and_port():
    polys, port = gratings._focusing_grating_geometry(PARAMS, res=20)
    assert len(polys) == 1 + len(PARAMS["teeth"])       # leading fill + one per tooth
    assert port["orientation"] == 270.0                  # input faces back along -y
    assert port["width"] == pytest.approx(0.4)
    # Each tooth polygon has 2*res vertices (parabola + reversed parabola).
    for tooth in polys[1:]:
        assert tooth.shape == (40, 2)


def test_teeth_advance_monotonically():
    polys, _ = gratings._focusing_grating_geometry(PARAMS, res=8)
    # Mean y of each tooth polygon should increase along the grating.
    means = [poly[:, 1].mean() for poly in polys[1:]]
    assert all(b > a for a, b in zip(means, means[1:]))


def test_parabola_apex_sign():
    # Downward parabola: apex (x=0) is above the edges (x=+/-W).
    polys, _ = gratings._focusing_grating_geometry(PARAMS, res=21)
    fill = polys[0]
    arc = fill[:21]                                      # the parabola part of the fill polygon
    apex = arc[10, 1]
    edges = arc[[0, -1], 1]
    assert apex > edges.max()


def test_render_builds_component_with_port():
    pytest.importorskip("gdsfactory")
    c = gratings.render_focusing_grating(PARAMS, res=20)
    assert "o1" in c.ports
    assert c.ports["o1"].info["pathlength"] == 0.0
