"""The committed ``.json`` copies must render what their ``.h5`` originals do.

``_read_element`` prefers the ``.h5``, but ``.gitignore`` keeps it out of the repository, so
the ``.json`` copy is the only form a clone or a wheel carries. A copy left stale by a
regenerated ``.h5`` would therefore draw one geometry here and another everywhere else.
"""

import pytest

from layout import pdk
from layout.pdk import photonicspipeline as ppl
from layout.coupling import grating


_PAIRS = sorted(p for p in pdk.LIBRARY.rglob("*.h5") if p.with_suffix(".json").exists())


def _render(data, stem):
    """The dispatch :func:`layout.pdk.photonicspipeline.load_element` does, minus its cell cache."""
    meta = data.get("__meta__", {})
    if meta.get("kind") == "device":
        return pdk.render_device(data, element_name=stem)
    params = dict(data)
    params["wavelength"] = float(meta["wavelength"])
    return grating.render_focusing_grating(params)


def _fingerprint(c):
    """Per-layer polygon count and area, plus the bbox -- enough to catch any geometry change."""
    bb = c.dbbox()
    return (
        {str(layer): (len(polys), round(sum(abs(float(p.area())) for p in polys), 9))
         for layer, polys in c.get_polygons().items()},
        tuple(round(float(v), 9) for v in (bb.left, bb.bottom, bb.right, bb.top)),
    )


@pytest.mark.skipif(not _PAIRS, reason="no .h5 originals present; a clone carries only the copies")
def test_json_copies_match_their_h5(subtests):
    """layout.pdk committed elements"""
    for h5 in _PAIRS:
        with subtests.test(h5.stem):
            folder, stem = h5.parent, h5.stem
            from_h5 = _render(ppl._read_element(folder, stem, ".h5")[1], stem)
            from_json = _render(ppl._read_element(folder, stem, ".json")[1], stem)
            assert _fingerprint(from_h5) == _fingerprint(from_json)
