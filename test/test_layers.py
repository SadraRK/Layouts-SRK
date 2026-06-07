"""Tests for layout.core.layers."""

import importlib.util
import os
from pathlib import Path

import pytest
import gdsfactory as gf

gf.gpdk.PDK.activate()

_layers_path = Path(__file__).resolve().parent.parent / "layout" / "core" / "layers.py"
_spec = importlib.util.spec_from_file_location("layout.core.layers", _layers_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

Layers = _mod.Layers
generate_lyp = _mod.generate_lyp

# All class-level layer attributes
_LAYER_ATTRS = [
    attr for attr in vars(Layers)
    if not attr.startswith("_") and isinstance(getattr(Layers, attr), tuple)
]


class TestLayerFormat:
    def test_all_are_2_tuples(self):
        for name in _LAYER_ATTRS:
            layer = getattr(Layers, name)
            assert isinstance(layer, tuple) and len(layer) == 2, \
                f"{name}: expected 2-tuple, got {layer!r}"

    def test_all_elements_are_ints(self):
        for name in _LAYER_ATTRS:
            layer = getattr(Layers, name)
            assert isinstance(layer[0], int) and isinstance(layer[1], int), \
                f"{name}: elements must be int, got {layer!r}"

    def test_all_purposes_are_zero(self):
        for name in _LAYER_ATTRS:
            layer = getattr(Layers, name)
            assert layer[1] == 0, f"{name}: purpose should be 0, got {layer[1]}"


class TestLayerUniqueness:
    def test_layer_numbers_unique(self):
        numbers = [getattr(Layers, n)[0] for n in _LAYER_ATTRS]
        assert len(numbers) == len(set(numbers)), \
            f"Duplicate layer numbers: {[n for n in numbers if numbers.count(n) > 1]}"


class TestGenerateLyp:
    def test_creates_lyp_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generate_lyp()
        assert (tmp_path / "layer_properties.lyp").exists()

    def test_lyp_file_nonempty(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generate_lyp()
        assert (tmp_path / "layer_properties.lyp").stat().st_size > 0

    def test_lyp_file_is_xml(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generate_lyp()
        content = (tmp_path / "layer_properties.lyp").read_text()
        assert "<?xml" in content or "<layer-properties>" in content
