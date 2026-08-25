"""Tests for the PDK naming contract (``layout/pdk/README.md``) and its hold on the library.

The README is prose; :func:`layout.pdk.parse_element` is its executable form. These tests are
what stop a hand-written or mis-parameterized name from entering the library unnoticed.
"""

import pytest

from layout.components import pdk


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


@pytest.mark.parametrize("stem", [
    "gc_invdes_bw000_f200",              # the pre-contract name: no wavelength
    "grating_1550nm_invdes",             # unknown device type
    "gc_1550_invdes",                    # wavelength missing its unit
    "gc_1.55um_invdes",                  # wrong unit
    "tapered_fiber-feature=0.200",       # legacy campaign name
    "gc_1550nm_invdes_f200_TYPO",        # stray uppercase qualifier
    "gc_1550nm_f200_invdes",             # technique after the feature
    "tf_1300nm_TE_f200",                 # polarization before the feature
    "gc_1550nm_invdes_f200_te",          # mis-cased polarization
    "gc_1550nm_invdes_f200_bw100_bw200", # a slot spelled twice
    "gc_1550nm_invdes_f0",               # a zero token must be omitted
])
def test_parse_element_rejects_off_contract_names(stem):
    with pytest.raises(ValueError, match="naming contract"):
        pdk.parse_element(stem)


def _committed_elements():
    """``(technology, stem)`` of every element in the committed library."""
    return sorted({(tech, path.stem)
                   for tech in pdk.list_pdks() if tech != "tests"
                   for pattern in ("*.h5", "*.json")
                   for path in (pdk.LIBRARY / tech).glob(pattern)
                   if path.name != "tech.json"})


def test_committed_elements_all_follow_the_contract():
    offenders = []
    for tech, stem in _committed_elements():
        try:
            pdk.parse_element(stem)
        except ValueError:
            offenders.append("{}/{}".format(tech, stem))
    assert not offenders, "off-contract element names: {}".format(offenders)


def _stored_wavelength(tech, stem):
    """Design wavelength(s) an element records, or ``None`` when it records none.

    Most of the library is ``.json``-only, which ``pdk/README.md`` sanctions; the ``.h5``
    is read in preference where both exist.
    """
    import json

    import numpy as np

    folder = pdk.LIBRARY / tech
    if (folder / (stem + ".h5")).exists():
        h5py = pytest.importorskip("h5py")
        with h5py.File(folder / (stem + ".h5"), "r") as f:
            meta = f["__meta__"]
            if "wavelength" not in meta:
                return None
            return np.atleast_1d(np.asarray(meta["wavelength"][()], dtype=float)).ravel()
    meta = json.loads((folder / (stem + ".json")).read_text()).get("__meta__", {})
    if "wavelength" not in meta:
        return None
    return np.atleast_1d(np.asarray(meta["wavelength"], dtype=float)).ravel()


def test_committed_element_names_agree_with_their_metadata():
    """A name that disagrees with the file's own wavelength is a mis-filed element."""
    import numpy as np

    offenders = []
    for tech, stem in _committed_elements():
        stored = _stored_wavelength(tech, stem)
        if stored is None:
            continue
        named = pdk.parse_element(stem)["wavelength"]
        if len(stored) != len(named) or not np.allclose(sorted(stored), sorted(named), rtol=1e-3):
            offenders.append("{}/{}: name says {}, file says {}".format(
                tech, stem, named, list(stored)))
    assert not offenders, "elements whose name disagrees with their metadata: {}".format(offenders)
