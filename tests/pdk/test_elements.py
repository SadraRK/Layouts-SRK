"""
Tests for layout.pdk.photonicspipeline: loading pp element .h5 into gf components.

Synthesizes element files by hand with h5py (mirroring pp's save_h5 byte/str
conventions) so the layout reader is tested independently of photonicspipeline.
"""

import json

import numpy as np
import pytest

from layout import pdk
from layout.pdk import photonicspipeline as ppl


def _write_device(path, *, with_ports=True, wavelength=1.55):
    h5py = pytest.importorskip("h5py")
    verts = np.array([[0, 0], [10, 0], [10, 1], [0, 1]], dtype=float)
    offsets = np.array([0, 4], dtype=np.int64)
    with h5py.File(path, "w") as f:
        meta = f.create_group("__meta__")
        meta["__schema__"] = b"pp.pdk.element/1"
        meta["kind"] = b"device"
        meta["wavelength"] = float(wavelength)
        wg = f.create_group("polygons").create_group("wg")
        wg["vertices"] = verts
        wg["offsets"] = offsets
        if with_ports:
            port = f.create_group("ports").create_group("o1")
            port["center"] = np.array([0.0, 0.5])
            port["width"] = 1.0
            port["orientation"] = 180.0
            port["layer"] = b"wg"
            port["port_type"] = b"optical"
            port["pathlength"] = 10.0


def test_device_element_polygons_and_ports(tmp_lib):
    pytest.importorskip("gdsfactory")
    path = pdk.LIBRARY / tmp_lib / "dc_1550nm_probe.h5"
    _write_device(path)

    c = ppl.load_element(tmp_lib, "dc_1550nm_probe")
    assert "o1" in c.ports
    assert c.ports["o1"].width == pytest.approx(1.0)
    assert c.ports["o1"].info["pathlength"] == pytest.approx(10.0)
    polys = c.get_polygons()
    assert sum(len(v) for v in polys.values()) >= 1


def test_device_element_missing_ports_tolerated(tmp_lib):
    pytest.importorskip("gdsfactory")
    # A distinct stem: elements are cached by <pdk>_<element> cell name.
    path = pdk.LIBRARY / tmp_lib / "dc_1550nm_noports.h5"
    _write_device(path, with_ports=False)
    c = ppl.load_element(tmp_lib, "dc_1550nm_noports")
    assert len(c.ports) == 0


def _write_device_json(path, *, port_width, wavelength=1.55):
    """The readable ``.json`` copy of a device element; ``port_width`` marks which file was read."""
    path.write_text(
        json.dumps(
            {
                "__meta__": {
                    "__schema__": "pp.pdk.element/1",
                    "kind": "device",
                    "wavelength": wavelength,
                },
                "polygons": {
                    "wg": {"vertices": [[0, 0], [10, 0], [10, 1], [0, 1]], "offsets": [0, 4]}
                },
                "ports": {
                    "o1": {
                        "center": [0.0, 0.5],
                        "width": port_width,
                        "orientation": 180.0,
                        "layer": "wg",
                        "port_type": "optical",
                    }
                },
            }
        )
    )


def test_element_name_may_carry_its_filetype(tmp_lib):
    """An extension picks between a device's two stored payloads; the ``.h5`` is the default."""
    pytest.importorskip("gdsfactory")
    folder = pdk.LIBRARY / tmp_lib
    # Distinct stems: elements are cached by cell name, so one stem can only be read once.
    for stem in ("dc_1550nm_bare", "dc_1550nm_ash5", "dc_1550nm_asjson"):
        _write_device(folder / (stem + ".h5"))  # port width 1.0
        _write_device_json(folder / (stem + ".json"), port_width=2.0)

    assert ppl.load_element(tmp_lib, "dc_1550nm_bare").ports["o1"].width == pytest.approx(1.0)
    assert ppl.load_element(tmp_lib, "dc_1550nm_ash5.h5").ports["o1"].width == pytest.approx(1.0)
    assert ppl.load_element(tmp_lib, "dc_1550nm_asjson.json").ports["o1"].width == pytest.approx(
        2.0
    )


def test_filetype_is_not_part_of_an_elements_identity(tmp_lib):
    """Spelling the same element three ways must not mint three cells."""
    pytest.importorskip("gdsfactory")
    _write_device(pdk.LIBRARY / tmp_lib / "dc_1550nm_onecell.h5")
    names = [
        ppl.load_element(tmp_lib, "dc_1550nm_onecell" + ext).name for ext in ("", ".h5", ".json")
    ]  # .json: no such file, but the same element
    assert len(set(names)) == 1


def test_json_only_element_loads_either_way(tmp_lib):
    pytest.importorskip("gdsfactory")
    _write_device_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_jsononly.json", port_width=2.0)
    assert ppl.load_element(tmp_lib, "dc_1550nm_jsononly").ports["o1"].width == pytest.approx(2.0)
    assert ppl.load_element(tmp_lib, "dc_1550nm_jsononly.json").ports["o1"].width == (
        pytest.approx(2.0)
    )


def test_missing_filetype_names_the_one_it_is_stored_as(tmp_lib):
    _write_device_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_nohdf.json", port_width=2.0)
    with pytest.raises(FileNotFoundError, match="stored as dc_1550nm_nohdf.json"):
        ppl.load_element(tmp_lib, "dc_1550nm_nohdf.h5")


def test_missing_element_lists_the_available_stems(tmp_lib):
    _write_device_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_present.json", port_width=2.0)
    with pytest.raises(FileNotFoundError, match=r"available: dc_1550nm_present\)"):
        ppl.load_element(tmp_lib, "dc_1550nm_absent")  # tech.json is not an element


def _write_grating_json(path):
    """A ``focusing_grating`` element as its readable ``.json`` copy (no h5py needed)."""
    path.write_text(
        json.dumps(
            {
                "__meta__": {
                    "__schema__": "pp.pdk.element/1",
                    "kind": "focusing_grating",
                    "wavelength": 1.55,
                },
                "teeth": [[0.3, 0.2], [0.35, 0.22], [0.4, 0.25]],
                "neff_slab": 2.0,
                "focus_distance": 10.0,
                "wg_width": 0.4,
                "NA": 0.12,
                "adiabat": 30.0,
                "support_width": 0.0,
                "layer_name": "wg",
            }
        )
    )


def test_renderer_options_reach_the_renderer(tmp_lib):
    pytest.importorskip("gdsfactory")
    _write_grating_json(pdk.LIBRARY / tmp_lib / "gc_1550nm_invdes_opts.json")
    plain = ppl.load_element(tmp_lib, "gc_1550nm_invdes_opts")
    biased = ppl.load_element(tmp_lib, "gc_1550nm_invdes_opts", bias_tooth=0.05)
    # Three teeth, each 0.05 um longer, lengthen the grating along its axis by 0.15 um.
    assert biased.dbbox().width() - plain.dbbox().width() == pytest.approx(0.15, abs=2e-3)


def test_renderer_options_are_part_of_the_cell_identity(tmp_lib):
    """Two biases must be two cells: the name cache would otherwise serve the first geometry."""
    pytest.importorskip("gdsfactory")
    _write_grating_json(pdk.LIBRARY / tmp_lib / "gc_1550nm_invdes_ident.json")
    names = {
        ppl.load_element(tmp_lib, "gc_1550nm_invdes_ident", **kw).name
        for kw in ({}, {"bias_gap": 0.02}, {"bias_gap": 0.04}, {"bias_tooth": 0.02})
    }
    assert len(names) == 4
    # ...and the same options still hit the cache rather than minting a second cell.
    again = ppl.load_element(tmp_lib, "gc_1550nm_invdes_ident", bias_gap=0.02)
    assert again.name in names and "bias_gap0p02" in again.name
    # One bias spelled two ways is one bias, so it names one cell.
    assert (
        ppl.load_element(tmp_lib, "gc_1550nm_invdes_ident", bias_gap=1).name
        == ppl.load_element(tmp_lib, "gc_1550nm_invdes_ident", bias_gap=1.0).name
    )


def test_element_rejects_a_renderer_default(tmp_lib):
    """The options are the process biases; a renderer's other defaults are the file's own style."""
    pytest.importorskip("gdsfactory")
    _write_grating_json(pdk.LIBRARY / tmp_lib / "gc_1550nm_invdes_frozen.json")
    for option in ({"width": 0.9}, {"layer": (10, 0)}, {"num_points": 8}):
        with pytest.raises(TypeError, match="takes no options"):
            ppl.load_element(tmp_lib, "gc_1550nm_invdes_frozen", **option)


def test_device_element_rejects_an_option_it_does_not_take(tmp_lib):
    """A grating's knob on a device must fail, not be quietly dropped."""
    pytest.importorskip("gdsfactory")
    _write_device_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_noopts.json", port_width=2.0)
    with pytest.raises(TypeError, match="takes no options bias_gap"):
        ppl.load_element(tmp_lib, "dc_1550nm_noopts", bias_gap=0.1)


def _write_coupler_json(path, width=0.7, pitch=1.35):
    """A two-arm ribbon coupler, numbered the way pp numbers a dc_* element.

    pp puts o1/o3 on the *lower* guide and o2/o4 on the upper -- the transposition
    ``couplers.coupler_element`` exists to undo.
    """
    polys, ports = [], {}
    x = np.linspace(-10.0, 10.0, 5)
    for y, west, east in ((-pitch / 2, "o1", "o3"), (pitch / 2, "o2", "o4")):
        top = np.column_stack([x, np.full(len(x), y + width / 2)])
        bottom = np.column_stack([x, np.full(len(x), y - width / 2)])
        polys.append(np.vstack([top, bottom[::-1]]))
        ports[west] = {"center": [x[0], y], "width": width, "orientation": 180.0, "layer": "wg"}
        ports[east] = {"center": [x[-1], y], "width": width, "orientation": 0.0, "layer": "wg"}
    verts = np.vstack(polys)
    path.write_text(
        json.dumps(
            {
                "__meta__": {
                    "__schema__": "pp.pdk.element/1",
                    "kind": "device",
                    "wavelength": 1.55,
                },
                "polygons": {
                    "wg": {
                        "vertices": verts.tolist(),
                        "offsets": np.cumsum([0] + [len(p) for p in polys]).tolist(),
                    }
                },
                "ports": ports,
            }
        )
    )


def test_device_options_reach_the_renderer(tmp_lib):
    pytest.importorskip("gdsfactory")
    _write_coupler_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_opts.json")
    plain = ppl.load_element(tmp_lib, "dc_1550nm_opts")
    biased = ppl.load_element(tmp_lib, "dc_1550nm_opts", bias_width=0.05)
    assert plain.ports["o1"].width == pytest.approx(0.70)
    assert biased.ports["o1"].width == pytest.approx(0.75)


def test_device_options_are_part_of_the_cell_identity(tmp_lib):
    pytest.importorskip("gdsfactory")
    _write_coupler_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_ident.json")
    names = {
        ppl.load_element(tmp_lib, "dc_1550nm_ident", **kw).name
        for kw in (
            {},
            {"bias_width": 0.05},
            {"bias_spacing": 0.05},
            {"bias_width": 0.05, "bias_spacing": 0.05},
        )
    }
    assert len(names) == 4
    assert any("bias_width0p05" in n and "bias_spacing0p05" in n for n in names)


def test_build_pdk_ignores_a_sidecar_json_beside_its_element(tmp_lib):
    """Some writers drop a raw parameter dump at <stem>.json next to the real <stem>.h5.
    That must not make the whole technology unbuildable -- but a stem with no .h5 still does."""
    pytest.importorskip("gdsfactory")
    folder = pdk.LIBRARY / tmp_lib
    _write_coupler_json(folder / "dc_1550nm_sidecar.json")  # stands in for the .h5 payload
    (folder / "dc_1550nm_sidecar.h5").write_bytes(b"")  # presence is what matters here
    (folder / "dc_1550nm_dump.json").write_text(json.dumps({"a": 0.55, "gap": 0.75}))

    with pytest.raises(ValueError, match="neither a component"):
        pdk.build_pdk(tmp_lib)  # the dump has no .h5: still loud

    (folder / "dc_1550nm_dump.h5").write_bytes(b"")
    assert "dc_1550nm_dump" in pdk.build_pdk(tmp_lib).cells  # a sidecar, registered by .h5


def test_coupler_element_matches_the_library_port_convention(tmp_lib):
    """pp numbers its east ports the other way round; an imported coupler must not cross arms."""
    pytest.importorskip("gdsfactory")
    from layout.devices import couplers

    _write_coupler_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_conv.json")
    raw = ppl.load_element(tmp_lib, "dc_1550nm_conv")
    assert raw.ports["o3"].center[1] < 0  # the file's own numbering: lower right

    c = couplers.coupler_element(tmp_lib, "dc_1550nm_conv")
    reference = couplers.directional_coupler(width=0.7, gap=0.65, length=40)
    for name in ("o1", "o2", "o3", "o4"):
        got, want = c.ports[name].center, reference.ports[name].center
        assert (got[0] > 0) == (want[0] > 0) and (got[1] > 0) == (want[1] > 0), name
    assert {"ll", "ul", "ur", "lr"} <= {p.name for p in c.ports}  # what the consumers index


def test_coupler_element_carries_the_bias_through(tmp_lib):
    pytest.importorskip("gdsfactory")
    from layout.devices import couplers

    _write_coupler_json(pdk.LIBRARY / tmp_lib / "dc_1550nm_carry.json")
    c = couplers.coupler_element(tmp_lib, "dc_1550nm_carry", bias_width=0.05)
    assert c.ports["o1"].width == pytest.approx(0.75)


def test_bad_schema_raises(tmp_lib, subtests):
    h5py = pytest.importorskip("h5py")
    for stem, schema, kind, match in (
        ("dc_1550nm_badschema", b"pp.pdk.element/999", b"device", "Wrong element schema"),
        ("dc_1550nm_badkind", b"pp.pdk.element/1", b"waveguide", "Unknown element kind"),
    ):
        with subtests.test(f"a file whose {match.split()[-1]} is unknown raises"):
            with h5py.File(pdk.LIBRARY / tmp_lib / (stem + ".h5"), "w") as f:
                meta = f.create_group("__meta__")
                meta["__schema__"] = schema
                meta["kind"] = kind
            with pytest.raises(ValueError, match=match):
                ppl.load_element(tmp_lib, stem)


def _tech_with_wavelengths(pdk_name, *names):
    """Rewrite a tmp technology so it declares only ``names`` (e.g. "1550nm")."""
    path = pdk.LIBRARY / pdk_name / "tech.json"
    tech = json.loads(path.read_text())
    tech.pop("wavelength", None)
    tech["wavelengths"] = {name: {} for name in names}
    path.write_text(json.dumps(tech))


def test_grating_wavelength_mismatch_raises(tmp_lib):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("gdsfactory")
    _tech_with_wavelengths(tmp_lib, "1550nm")
    path = pdk.LIBRARY / tmp_lib / "gc_1550nm_invdes.h5"
    with h5py.File(path, "w") as f:
        meta = f.create_group("__meta__")
        meta["__schema__"] = b"pp.pdk.element/1"
        meta["kind"] = b"focusing_grating"
        meta["wavelength"] = 0.78  # tech declares 1550nm only
        f["teeth"] = np.array([[0.3, 0.2]], dtype=float)
        f["neff_slab"] = 2.0
        f["focus_distance"] = 10.0
        f["wg_width"] = 0.4
        f["NA"] = 0.12
        f["adiabat"] = 30.0
        f["layer_name"] = b"wg"
    with pytest.raises(ValueError):
        ppl.load_element(tmp_lib, "gc_1550nm_invdes")


def test_element_wavelength_must_be_declared_by_the_technology(tmp_lib):
    pytest.importorskip("gdsfactory")
    _tech_with_wavelengths(tmp_lib, "1550nm")
    _write_device(pdk.LIBRARY / tmp_lib / "gc_780nm_analytic.h5", wavelength=0.78)
    with pytest.raises(ValueError, match="matches none"):
        ppl.load_element(tmp_lib, "gc_780nm_analytic")


def test_element_wavelength_accepts_a_declared_one(tmp_lib):
    pytest.importorskip("gdsfactory")
    _tech_with_wavelengths(tmp_lib, "780nm", "1550nm")
    _write_device(pdk.LIBRARY / tmp_lib / "gc_1550nm_analytic.h5", wavelength=1.55)
    assert ppl.load_element(tmp_lib, "gc_1550nm_analytic").ports["o1"].width == pytest.approx(1.0)


def test_technology_without_a_wavelengths_map_skips_the_check(tmp_lib):
    pytest.importorskip("gdsfactory")
    _write_device(pdk.LIBRARY / tmp_lib / "gc_400nm_analytic.h5", wavelength=0.4)
    assert ppl.load_element(tmp_lib, "gc_400nm_analytic") is not None
