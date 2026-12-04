"""
Tests for layout.core.layers.
"""

import re

import pytest

from tests.helpers import load_module

_mod = load_module("layout/core/layers.py", "layout.core.layers")
Layers = _mod.Layers
layer = _mod.layer
generate_lyp = _mod.generate_lyp

# Every name, aliases included: a repeated GDS number joins the enum as an alias.
_LAYERS = {name: (int(m.layer), int(m.datatype)) for name, m in Layers.__members__.items()}


class TestLayers:
    """The Layers package class."""

    def test_layers(self, subtests):
        with subtests.test("every layer has purpose 0"):
            assert _LAYERS
            assert {name: lay for name, lay in _LAYERS.items() if lay[1] != 0} == {}

        with subtests.test("layer numbers are unique"):
            numbers = [lay[0] for lay in _LAYERS.values()]
            assert len(numbers) == len(set(numbers)), (
                f"Duplicate layer numbers: {[n for n in numbers if numbers.count(n) > 1]}"
            )


class TestModuleFunctions:
    """layout.core.layers module-level functions."""

    def test_layer(self, subtests):
        with subtests.test("a name, a member and a tuple resolve to one plain tuple of ints"):
            for spec in ("wg", Layers.wg, (10, 0), [10, 0]):
                resolved = layer(spec)
                assert type(resolved) is tuple and resolved == (10, 0), spec
                assert [type(v) for v in resolved] == [int, int], spec

        with subtests.test("an unknown name raises KeyError"):
            with pytest.raises(KeyError, match="not_a_layer"):
                layer("not_a_layer")

    def test_generate_lyp(self, subtests, tmp_path):
        out = tmp_path / "layer_properties.lyp"
        generate_lyp(out)

        with subtests.test("every layer gets exactly one view"):
            views = re.findall(r"<source>(\d+)/(\d+)@\d+</source>", out.read_text())
            assert sorted((int(n), int(d)) for n, d in views) == sorted(_LAYERS.values())


class TestGenericLayerAliases:
    """Our GDS numbers overlap gdsfactory's generic layer map, so a stock cross-section
    resolves onto one of our layers rather than a private one.  The aliases are pinned
    here so a newly added layer that lands on a live number fails a test instead of
    silently redirecting whatever the generic name draws."""

    def test_the_known_aliases_are_still_the_only_ones(self, subtests):
        import gdsfactory as gf

        from layout.core.layers import GENERIC_ALIASES

        expected = {
            "aligncheck": "DEEPTRENCH",
            "apolemapping": "VIAC",
            "apolemarker": "M1",
            "apolewindow": "VIA2",
            "dieetch": "GE",
            "globalmarker": "SLAB150",
            "heater": "NP",
            "label": "WG",
            "metal1": "N",
            "metal2": "P",
            "metaletch": "PP",
            "patternmarker": "SLAB90",
            "poleetchwindow": "WGN",
            "title": "UNDERCUT",
        }
        with subtests.test("the alias set has not drifted"):
            assert GENERIC_ALIASES == expected
        with subtests.test("each alias really resolves to one layer"):
            for ours, generic in GENERIC_ALIASES.items():
                assert gf.get_layer(generic) == gf.get_layer(gf.gpdk.PDK.layers[ours]), ours

    def test_the_generic_strip_lands_on_a_layer_we_use(self):
        """The hazard the aliases create: gdsfactory's default cross-section draws on
        ``label``, not on ``wg``, so a route that does not name a PDK cross-section is
        not merely the wrong width -- it is on the wrong mask level."""
        import gdsfactory as gf

        from layout.core.layers import Layers

        strip_layer = gf.get_layer(gf.get_cross_section("strip").sections[0].layer)
        assert strip_layer == gf.get_layer(Layers.label)
        assert strip_layer != gf.get_layer(Layers.wg)
