"""Tests for layout.core.layers."""


from tests.helpers import load_module

_mod = load_module("layout/core/layers.py", "layout.core.layers")
Layers = _mod.Layers
generate_lyp = _mod.generate_lyp

_LAYER_ATTRS = [
    attr for attr in vars(Layers)
    if not attr.startswith("_") and isinstance(getattr(Layers, attr), tuple)
]


class TestLayers:
    """The Layers package class."""

    def test_layers(self, subtests):
        with subtests.test("each layer is a 2-tuple of ints with purpose 0"):
            for name in _LAYER_ATTRS:
                layer = getattr(Layers, name)
                assert isinstance(layer, tuple) and len(layer) == 2, f"{name}: not a 2-tuple: {layer!r}"
                assert isinstance(layer[0], int) and isinstance(layer[1], int), f"{name}: not ints: {layer!r}"
                assert layer[1] == 0, f"{name}: purpose should be 0, got {layer[1]}"

        with subtests.test("layer numbers are unique"):
            numbers = [getattr(Layers, n)[0] for n in _LAYER_ATTRS]
            assert len(numbers) == len(set(numbers)), \
                f"Duplicate layer numbers: {[n for n in numbers if numbers.count(n) > 1]}"


class TestGenerateLyp:
    """layout.core.layers module-level functions."""

    def test_generate_lyp(self, subtests, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generate_lyp()
        out = tmp_path / "layer_properties.lyp"

        with subtests.test("creates lyp file"):
            assert out.exists()

        with subtests.test("file is non-empty xml"):
            content = out.read_text()
            assert content and ("<?xml" in content or "<layer-properties>" in content)


class TestGenericLayerAliases:
    """Our GDS numbers overlap gdsfactory's generic layer map, so a stock cross-section
    resolves onto one of our layers rather than a private one.  The aliases are pinned
    here so a newly added layer that lands on a live number fails a test instead of
    silently redirecting whatever the generic name draws."""

    def test_the_known_aliases_are_still_the_only_ones(self, subtests):
        import gdsfactory as gf
        from layout.core.layers import GENERIC_ALIASES

        expected = {
            "aligncheck": "DEEPTRENCH", "apolemarker": "M1", "apolewindow": "VIA2",
            "dieetch": "GE", "globalmarker": "SLAB150", "heater": "NP", "label": "WG",
            "metal1": "N", "metal2": "P", "metal_remove": "PP",
            "patternmarker": "SLAB90", "poleetchwindow": "WGN", "title": "UNDERCUT",
        }
        with subtests.test("the alias set has not drifted"):
            assert GENERIC_ALIASES == expected
        with subtests.test("each alias really resolves to one layer"):
            for ours, generic in GENERIC_ALIASES.items():
                assert gf.get_layer(generic) == gf.get_layer(
                    gf.gpdk.PDK.layers[ours]), ours

    def test_the_generic_strip_lands_on_a_layer_we_use(self):
        """The hazard the aliases create: gdsfactory's default cross-section draws on
        ``label``, not on ``wg``, so a route that does not name a PDK cross-section is
        not merely the wrong width -- it is on the wrong mask level."""
        import gdsfactory as gf
        from layout.core.layers import Layers

        strip_layer = gf.get_layer(gf.get_cross_section("strip").sections[0].layer)
        assert strip_layer == gf.get_layer(Layers.label)
        assert strip_layer != gf.get_layer(Layers.wg)
