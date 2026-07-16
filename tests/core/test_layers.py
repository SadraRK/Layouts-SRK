"""Tests for layout.core.layers."""

import pytest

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
