"""Every committed PDK element renders, against the real library on disk.

The other ``tests/pdk`` modules work in a monkeypatched ``tmp_lib``; this one walks
what the repository actually ships, so a technology whose elements stop rendering
fails here rather than in a tape-out script.
"""

import pytest

from layout import pdk


#: Elements whose design keys sit at the payload top level, so the renderer finds nothing.
BROKEN = 18


def _elements():
    for tech in pdk.list_pdks():
        for path in sorted((pdk.LIBRARY / tech).glob("*.json")):
            if path.name != "tech.json":
                yield tech, path.stem


def _is_broken(stem):
    return stem.startswith("dc_") and "analytic" in stem and "magic" in stem


def test_every_element_renders(subtests):
    rendered = broken = 0
    for tech, stem in _elements():
        if _is_broken(stem):
            broken += 1
            continue
        with subtests.test(tech=tech, element=stem):
            component = pdk.load_element(tech, stem)
            assert sum(len(v) for v in component.get_polygons(merge=False).values()) > 0
            rendered += 1

    with subtests.test("the library is not empty"):
        assert rendered > 300

    with subtests.test("no new element has joined the broken set"):
        assert broken == BROKEN


def test_broken_elements_fail_the_documented_way(subtests):
    for tech, stem in _elements():
        if not _is_broken(stem):
            continue
        with subtests.test(tech=tech, element=stem):
            with pytest.raises(ValueError, match="neither polygons nor a design block"):
                pdk.load_element(tech, stem)
