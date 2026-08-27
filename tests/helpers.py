"""Shared test helpers.

Centralizes the boilerplate that was duplicated across the test modules:
module loading by path, polygon counting, and the common component-contract
assertions ("returns a component with geometry", "has ports X/Y/Z", port
orientations).
"""

import importlib.util
from pathlib import Path

import gdsfactory as gf

_REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(rel_path, name):
    """Import a module from a path relative to the repo root.

    Several ``layout.core`` modules are loaded by absolute path (rather than a
    normal ``import``) for robustness against sys.path ordering and @gf.cell
    name collisions. This wraps the importlib boilerplate.

        text = load_module("layout/core/text.py", "layout.core.text").text
    """
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def poly_count(c):
    """Total number of polygons across all layers of a component."""
    return sum(len(v) for v in c.get_polygons().values())


def assert_valid_component(c, *, geometry=True):
    """Assert ``c`` is a gf.Component, optionally with at least one polygon."""
    assert isinstance(c, gf.Component), f"expected gf.Component, got {type(c)!r}"
    if geometry:
        assert poly_count(c) > 0, "component has no geometry"


def assert_has_ports(c, *names):
    """Assert the component exposes every named port."""
    for name in names:
        assert name in c.ports, f"missing port {name!r}"


def assert_orientations(c, mapping, tol=0.5):
    """Assert each named port's orientation (mod 360) matches the expected degrees."""
    for name, deg in mapping.items():
        actual = c.ports[name].orientation % 360
        assert abs(actual - deg) < tol, f"port {name!r}: orientation {actual} != {deg}"
