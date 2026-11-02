"""
Tests for the PDK naming contract (``layout/pdk/README.md``) and its hold on the library.

The README is prose; :func:`layout.pdk.parse_element` is its executable form. These tests are
what stop a hand-written or mis-parameterized name from entering the library unnoticed.
"""

import json

import pytest

from layout import pdk


def test_parse_element_reads_every_token():
    parsed = pdk.parse_element("gc_1550nm_invdes_f250_bw100")
    assert parsed["type"] == "gc"
    assert parsed["wavelength"] == [1.55]
    assert parsed["technique"] == "invdes"
    assert parsed["min_feature"] == pytest.approx(0.25)
    assert parsed["bandwidth"] == pytest.approx(0.1)
    assert parsed["qualifiers"] == ()


def test_parse_element_handles_every_device_class():
    assert pdk.parse_element("mux_780+1550nm")["wavelength"] == [0.78, 1.55]
    assert pdk.parse_element("tf_1300nm_f200_TETM")["polarization"] == "TETM"
    assert pdk.parse_element("tf_1300+1550nm_coopt_f205_TE")["technique"] == "coopt"
    assert pdk.parse_element("dc_1550nm_5050_compact")["qualifiers"] == ("5050", "compact")
    assert pdk.parse_element("rot_1550nm_te0tm0")["qualifiers"] == ("te0tm0",)


def _committed_elements():
    """``(technology, stem)`` of every element in the committed library."""
    return sorted(
        (tech, path.stem)
        for tech in pdk.list_pdks()
        for path in (pdk.LIBRARY / tech).glob("*.json")
        if path.name != "tech.json"
    )


def _stem(header):
    """The stem ``photonicspipeline.misc.files.pdk_element`` writes for ``header``."""
    tokens = [header["type"], "+".join(str(round(w * 1000)) for w in header["wavelength"]) + "nm"]
    if "technique" in header:
        tokens.append(header["technique"])
    if "min_feature" in header:
        tokens.append(f"f{round(header['min_feature'] * 1000)}")
    if "polarization" in header:
        tokens.append(header["polarization"])
    if "bandwidth" in header:
        tokens.append(f"bw{round(header['bandwidth'] * 1000)}")
    return "_".join(tokens + header.get("qualifiers", []))


def test_every_committed_stem_regenerates_from_its_header():
    """A name that is not its header's is a hand-written or mis-filed element."""
    offenders = []
    for tech, stem in _committed_elements():
        header = json.loads((pdk.LIBRARY / tech / f"{stem}.json").read_text())
        if _stem(header) != stem:
            offenders.append(f"{tech}/{stem}: header spells {_stem(header)}")
    assert not offenders, f"elements whose header does not spell their name: {offenders}"


def test_committed_elements_all_follow_the_contract():
    offenders = []
    for tech, stem in _committed_elements():
        try:
            pdk.parse_element(stem)
        except ValueError:
            offenders.append(f"{tech}/{stem}")
    assert not offenders, f"off-contract element names: {offenders}"
