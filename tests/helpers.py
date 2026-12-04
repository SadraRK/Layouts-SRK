"""
Shared test helpers.

Centralizes boilerplate shared by the test modules:
module loading by path, polygon counting, drawn-region reads, and the common component-contract
assertions ("returns a component with geometry", "has ports X/Y/Z", port
orientations).
"""

import importlib.util
import re
from pathlib import Path

import gdsfactory as gf
from kfactory import kdb

from layout.core.layers import Layers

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


def drawn_region(c, layer):
    """Unmerged polygons ``c`` draws on ``layer``, flattened, virtual cells realized."""
    c.insert_vinsts()
    return kdb.Region(c.kdb_cell.begin_shapes_rec(gf.get_layer(layer)))


def merged_region(c, layer):
    """Merged polygons ``c`` draws on ``layer``."""
    return drawn_region(c, layer).merged()


def drawn_length(c, layer, width):
    """Centerline length of a uniform-width guide on ``layer``: its merged area over ``width``."""
    return merged_region(c, layer).area() * c.kcl.dbu**2 / width


def overlap_area(c, layer):
    """Area, in square microns, ``c`` draws more than once on ``layer``: zero unless two shapes stack."""
    region = drawn_region(c, layer)
    return (sum(p.area() for p in region.each()) - region.merged().area()) * c.kcl.dbu**2


def clip(region, x0, x1, y0, y1, dbu=1e-3):
    """``region`` inside the (x0, y0)-(x1, y1) window, in microns."""
    box = kdb.Box(*(int(round(v / dbu)) for v in (x0, y0, x1, y1)))
    return region & kdb.Region(box)


def column(region, x, dbu=1e-3):
    """Sorted ``(bottom, top)`` of the material a vertical line at ``x`` crosses."""
    col = region & kdb.Region(kdb.Box(round(x / dbu), -(10**9), round(x / dbu) + 1, 10**9))
    return sorted((p.bbox().bottom * dbu, p.bbox().top * dbu) for p in col.each())


def net_at(region, x, y, dbu=1e-3):
    """The merged piece of ``region`` covering the point ``(x, y)``, or None."""
    probe = kdb.Region(
        kdb.Box(round(x / dbu) - 1, round(y / dbu) - 1, round(x / dbu) + 1, round(y / dbu) + 1)
    )
    hits = [p for p in region.merged().each() if not (kdb.Region(p) & probe).is_empty()]
    return hits[0] if hits else None


def mid_gap_offsets(c, x):
    """Each optical guide's offset from the middle of the metal gap it runs in, at ``x``."""
    metal = column(merged_region(c, Layers.metal1), x)
    gaps = [(a[1], b[0]) for a, b in zip(metal, metal[1:])]
    out = []
    for lo, hi in column(merged_region(c, Layers.wg) + merged_region(c, Layers.ring), x):
        mid = (lo + hi) / 2
        host = [g for g in gaps if g[0] < mid < g[1]]
        if host:
            out.append(mid - sum(host[0]) / 2)
    return out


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


def assert_ports_clockwise(c):
    """Assert ``c`` numbers its ``o1``, ``o2``, ... ports clockwise from the lower left.

    The walk runs up the west face, east along the north face, down the east face and west
    along the south face, each port on the face it points out of. Gaps in the numbering
    are allowed.
    """
    numbered = sorted(
        (p for p in c.ports if re.fullmatch(r"o\d+", p.name)), key=lambda p: int(p.name[1:])
    )

    def step(p):
        x, y = p.center
        return [(2, -y), (1, x), (0, y), (3, -x)][round(p.orientation % 360 / 90) % 4]

    names = [p.name for p in numbered]
    walk = [p.name for p in sorted(numbered, key=step)]
    assert walk == names, f"clockwise from the lower left the ports read {walk}"
