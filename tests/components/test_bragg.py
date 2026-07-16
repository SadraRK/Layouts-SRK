"""Tests for layout.components.bragg."""

import pytest
import numpy as np
import gdsfactory as gf

from layout.components.bragg import ramped_chirped_bragg, dispersive_element
from layout.core.layers import Layers
from tests.helpers import assert_has_ports, assert_orientations, assert_valid_component


class TestBragg:
    """layout.components.bragg"""

    def test_ramped_chirped_bragg(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(ramped_chirped_bragg(length=200, length_padding=1))

        with subtests.test("has o1/o2 ports facing outward"):
            c = ramped_chirped_bragg(length=200, length_padding=1)
            assert_has_ports(c, "o1", "o2")
            assert_orientations(c, {"o1": 180, "o2": 0})

        with subtests.test("port width equals base_width"):
            c = ramped_chirped_bragg(base_width=0.9, length=200, length_padding=1)
            assert c.ports["o1"].width == pytest.approx(0.9)
            assert c.ports["o2"].width == pytest.approx(0.9)

        with subtests.test("length_padding scales bbox width"):
            w = lambda c: c.dbbox().right - c.dbbox().left
            assert w(ramped_chirped_bragg(length=400, length_padding=2)) > 1.5 * w(ramped_chirped_bragg(length=400, length_padding=1))

        with subtests.test("o2 right of o1"):
            c = ramped_chirped_bragg(length=300, length_padding=1)
            assert c.ports["o2"].center[0] > c.ports["o1"].center[0]

        with subtests.test("port pathlength equals the o1-o2 span"):
            c = ramped_chirped_bragg(length=300, length_padding=1)
            span = c.ports["o2"].center[0] - c.ports["o1"].center[0]
            assert span > 0
            assert c.ports["o1"].pathlength == pytest.approx(span)
            assert c.ports["o2"].pathlength == pytest.approx(span)

        with subtests.test("larger perturbation makes taller grating fins"):
            # Fin height = base_width + 2*perturbation. The component bbox is
            # swamped by alignment markers at y=±30 (same layer as the grating),
            # so measure the single widest polygon — the grating itself.
            def fin_height(pert):
                c = ramped_chirped_bragg(perturbation=pert, length=300, length_padding=1, base_width=0.8)
                polys = c.get_polygons(by="tuple")[tuple(Layers.wg)]
                grating = max(polys, key=lambda p: p.bbox().width())
                return grating.bbox().height() * c.kcl.dbu
            assert fin_height(0.25) > fin_height(0.05)

    def test_dispersive_element(self, subtests):
        with subtests.test("returns component with geometry"):
            assert_valid_component(dispersive_element())

        with subtests.test("has four ports"):
            assert_has_ports(dispersive_element(), "o1", "o2", "o3", "o4")

        with subtests.test("outcoupling=None still valid"):
            assert_valid_component(dispersive_element(outcoupling=None))

        with subtests.test("outcoupling=left o1 faces west"):
            assert abs(dispersive_element(outcoupling="left").ports["o1"].orientation % 360 - 180) < 10

        with subtests.test("outcoupling=updown ports vertical"):
            c = dispersive_element(outcoupling="updown")
            for name in ("o1", "o2"):
                ori = c.ports[name].orientation % 360
                assert ori in (90, 270) or abs(ori - 90) < 10 or abs(ori - 270) < 10

        with subtests.test("pathlengths pair up across the coupler"):
            c = dispersive_element()
            pl = {name: c.ports[name].pathlength for name in ("o1", "o2", "o3", "o4")}
            assert pl["o1"] == pytest.approx(pl["o4"])  # lower arm + its Bragg
            assert pl["o2"] == pytest.approx(pl["o3"])  # upper arm + its Bragg
            # every waveguide contains a full Bragg plus the coupler arm
            bragg_length = ramped_chirped_bragg().ports["o2"].pathlength
            assert min(pl.values()) > bragg_length > 0
            # "testing" outcoupling draws two bends on o1 vs one small one on o2
            assert pl["o1"] > pl["o2"]
