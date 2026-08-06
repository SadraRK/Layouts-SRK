"""Load the committed example files of the ``tests`` PDK.

Verifies both the on-disk files (schema tags, no gdsfactory needed) and that they
build real gdsfactory components/elements through the public ``layout.pdk`` API.
The build tests require gdsfactory and so are skipped in a bare environment.
"""

import json
from pathlib import Path

import pytest

# layout/tests/pdk/<this> -> repo root is parents[2]; the tests technology lives at layout/pdk/tests.
TESTS_PDK = Path(__file__).resolve().parents[2] / "layout" / "pdk" / "tests"

COMPONENTS = ["bragg_default", "dc_short"]
ELEMENTS = ["taper_1550nm", "gc_1550nm_analytic"]


def test_committed_files_present_and_tagged():
    tech = json.loads((TESTS_PDK / "tech.json").read_text())
    assert tech["__schema__"] == "layout.pdk.tech/1"
    assert tech["wavelength"] == 1.55

    for name in COMPONENTS:
        spec = json.loads((TESTS_PDK / (name + ".json")).read_text())
        assert spec["__schema__"] == "layout.pdk.component/1"
        assert spec["module"].startswith("layout.components")
        assert isinstance(spec["settings"], dict) and spec["settings"]

    h5py = pytest.importorskip("h5py")
    for name in ELEMENTS:
        path = TESTS_PDK / (name + ".h5")
        assert path.exists()
        with h5py.File(path, "r") as f:
            assert f["__meta__"]["__schema__"][()].decode() == "pp.pdk.element/1"


def test_tests_pdk_listed():
    pytest.importorskip("gdsfactory")
    from layout.components import pdk
    assert "tests" in pdk.list_pdks()
    assert pdk.load_tech("tests")["design"]["single_mode_width"]["wg"] == 0.8


def test_load_committed_components():
    pytest.importorskip("gdsfactory")
    from layout.components import pdk

    bragg = pdk.load_component("tests", "bragg_default")
    assert {"o1", "o2"} <= {p.name for p in bragg.ports}

    # dc_short was frozen from partial(directional_coupler, length=40.0).
    dc = pdk.load_component("tests", "dc_short")
    assert dc is not None
    # The frozen full-settings round-trip reproduces the identical cell. `layer` is frozen as
    # the (10, 0) tuple rather than the Layers member, whose int is a volatile kcl index, and
    # gdsfactory names the two forms differently -- so the reference pins the same one.
    from functools import partial
    from layout.components.couplers import directional_coupler
    from layout.core.layers import layer
    assert dc.name == partial(directional_coupler, length=40.0, layer=layer("wg"))().name


def test_load_committed_elements():
    pytest.importorskip("gdsfactory")
    from layout.components import pdk

    taper = pdk.load_element("tests", "taper_1550nm")
    assert {p.name for p in taper.ports} == {"o1", "o2"}
    assert taper.ports["o2"].width == pytest.approx(2.0)     # taper widens 1 -> 2 um

    grating = pdk.load_element("tests", "gc_1550nm_analytic")
    assert "o1" in grating.ports
