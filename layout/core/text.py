"""
Custom geometric text font translated from old C++ code.

Uppercase and lowercase letters share the same glyph. The underscore prefix
_X renders X at half scale (subscript). Supports a-z, A-Z, 0-9, and common
punctuation/symbols. The @ # $ % characters are rendered as directional arrows
(left, right, up, down triangles).
"""

from __future__ import annotations

__all__ = ["text"]

import math

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.typings import Coordinate, LayerSpec
from kfactory import kdb
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

_WIDTH_RATIO = 0.8   # character width / height
_THICK_RATIO = _WIDTH_RATIO / 5   # stroke thickness / height


def _rect(x1: float, y1: float, x2: float, y2: float) -> Polygon:
    return Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


def _thicken(pts: list[tuple[float, float]], thick: float) -> Polygon:
    """Stroke a polyline to produce a filled polygon."""
    if len(pts) < 2:
        return Polygon()
    return LineString(pts).buffer(
        thick / 2, cap_style="flat", join_style="mitre", mitre_limit=10.0
    )


def _add_geom(component: Component, geom, x_off: float, y_off: float, layer_idx: int, dbu: float, x_scale :float=1, y_scale :float=1) -> None:
    """Add a Shapely geometry to a kfactory component, preserving interior holes."""
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
        for g in geom.geoms:
            _add_geom(component, g, x_off, y_off, layer_idx, dbu, x_scale=x_scale, y_scale=y_scale)
        return
    if not isinstance(geom, Polygon):
        return

    def to_ipts(coords):
        return [kdb.Point(round((x * x_scale + x_off) / dbu), round((y * y_scale + y_off) / dbu)) for x, y in coords]

    kpoly = kdb.Polygon(to_ipts(geom.exterior.coords[:-1]))
    for interior in geom.interiors:
        kpoly.insert_hole(to_ipts(interior.coords[:-1]))
    component.shapes(layer_idx).insert(kpoly)


def _char_polys(
    c: str, thick: float, height: float, width: float, cut: float | bool = True,
) -> list[Polygon]:
    """Return polygon point-lists for a single character at unit position."""
    bot = thick / 2
    mid = height / 2
    top = height - thick / 2
    left = thick / 2
    right = width - thick / 2
    chamfer = width / 6

    if cut is True:
        cut = thick

    geoms: list[Polygon] = []
    cu = c.upper()

    if cu == "A":
        p = [(left, 0), (left, top - chamfer), (left + chamfer, top), (right, top), (right, 0)]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(thick, mid - bot, width - thick, mid + bot))

    elif cu == "B":
        p = [
            (left, 0), (left, top),
            (right - 1.5 * chamfer, top), (right - 0.5 * chamfer, top - chamfer),
            (right - 0.5 * chamfer, mid), (right, mid),
            (right, bot), (thick+cut, bot),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(thick+cut, mid - bot, width - thick - 0.5 * chamfer, mid + bot))

    elif cu == "C":
        p = [
            (width, bot), (left + chamfer, bot), (left, bot + chamfer),
            (left, top - chamfer), (left + chamfer, top), (width, top),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "D":
        p = [
            (thick, bot), (right - chamfer, bot), (right, bot + chamfer),
            (right, top - chamfer), (right - chamfer, top), (left, top), (left, 0),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "E":
        p = [
            (width, bot), (left + chamfer, bot), (left, bot + chamfer),
            (left, top - chamfer), (left + chamfer, top), (width, top),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(thick, mid - bot, width - thick, mid + bot))

    elif cu == "F":
        p = [(left, 0), (left, top - chamfer), (left + chamfer, top), (width, top)]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(thick, mid - bot, width - thick, mid + bot))

    elif cu == "G":
        p = [
            (right - 1.5 * thick, mid), (right, mid), (right, bot),
            (left + chamfer, bot), (left, bot + chamfer),
            (left, top - chamfer), (left + chamfer, top), (width, top),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "H":
        geoms.append(_rect(0, 0, thick, height))
        geoms.append(_rect(width - thick, 0, width, height))
        geoms.append(_rect(thick, mid - bot, width - thick, mid + bot))

    elif cu == "I":
        geoms.append(_rect(0, height - thick, width, height))
        geoms.append(_rect(0, 0, width, thick))
        geoms.append(_rect(width / 2 - thick / 2, thick, width / 2 + thick / 2, height - thick))

    elif cu == "J":
        p = [
            (2 * thick, top), (right, top), (right, bot + chamfer),
            (right - chamfer, bot), (left, bot), (left, 2 * thick),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "K":
        geoms.append(_rect(0, 0, thick, height))
        geoms.append(_rect(thick, mid - bot, width - thick, mid + bot))
        geoms.append(_rect(width - thick, 0, width, mid + thick / 2))
        geoms.append(_rect(width - 2 * thick, mid + thick / 2, width - thick, height))

    elif cu == "L":
        p = [(left, height), (left, bot + chamfer), (left + chamfer, bot), (width, bot)]
        geoms.append(_thicken(p, thick))

    elif cu == "M":
        p = [(left, 0), (left, top), (right - chamfer, top), (right, top - chamfer), (right, 0)]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(width / 2 - thick / 2, thick, width / 2 + thick / 2, height - thick))

    elif cu == "N":
        p = [(left, 0), (left, top), (right - chamfer, top), (right, top - chamfer), (right, 0)]
        geoms.append(_thicken(p, thick))

    elif cu == "O":
        p = [
            (left, mid-thick), (left, top - chamfer), (left + chamfer, top),
            (right - chamfer, top), (right, top - chamfer),
            (right, bot + chamfer), (right - chamfer, bot),
            (left + chamfer, bot), (left, bot + chamfer), (left, mid-cut-thick),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "P":
        p = [
            (thick+cut, mid), (right - chamfer, mid), (right, mid + chamfer),
            (right, top - chamfer), (right - chamfer, top), (left, top), (left, 0),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "Q":
        p = [
            (width - thick - cut, 3 * thick / 2),
            (left + chamfer, 3 * thick / 2), (left, 3 * thick / 2 + chamfer),
            (left, top - chamfer), (left + chamfer, top),
            (right - chamfer, top), (right, top - chamfer), (right, thick),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(width - 2 * thick - cut, 0, width - thick - cut, thick))

    elif cu == "R":
        p = [
            (thick + cut, mid), (right, mid), (right, top - chamfer),
            (right - chamfer, top), (left, top), (left, 0),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(width - 2 * thick, 0, width - thick, mid - thick / 2))

    elif cu == "S":
        p = [
            (0, bot), (right - chamfer, bot), (right, bot + chamfer),
            (right, mid - chamfer), (right - chamfer, mid),
            (left + chamfer, mid), (left, mid + chamfer),
            (left, top - chamfer), (left + chamfer, top), (width, top),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "T":
        geoms.append(_rect(width / 2 - thick / 2, 0, width / 2 + thick / 2, height - thick))
        geoms.append(_rect(0, height - thick, width, height))

    elif cu == "U":
        p = [(right, height), (right, bot), (left + chamfer, bot), (left, bot + chamfer), (left, height)]
        geoms.append(_thicken(p, thick))

    elif cu == "V":
        p = [
            (right, height), (right, bot + width - 2 * thick),
            (left + thick, bot), (left, bot), (left, height),
        ]
        geoms.append(_thicken(p, thick))

    elif cu == "W":
        p = [(right, height), (right, bot + chamfer), (right - chamfer, bot), (left, bot), (left, height)]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(width / 2 - thick / 2, thick, width / 2 + thick / 2, height - thick))

    elif cu == "X":
        p1 = [
            (left, 0), (left, mid - width / 2 + thick / 2),
            (right, mid + width / 2 - thick / 2), (right, height),
        ]
        p2 = [
            (right, 0), (right, mid - width / 2 + thick / 2),
            (left, mid + width / 2 - thick / 2), (left, height),
        ]
        geoms.append(unary_union([_thicken(p1, thick), _thicken(p2, thick)]))

    elif cu == "Y":
        p1 = [(right, height), (right, bot + chamfer), (right - chamfer, bot), (thick, bot)]
        geoms.append(_thicken(p1, thick))
        p2 = [(left, height), (left, mid + chamfer), (left + chamfer, mid), (width - thick, mid)]
        geoms.append(_thicken(p2, thick))

    elif cu == "Z":
        p = [
            (width, bot), (left, bot),
            (left, mid - width / 2 + thick / 2),
            (right, mid + width / 2 - thick / 2),
            (right, top), (0, top),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "0":
        p = [
            (left, mid-thick), (left, top - chamfer), (left + chamfer, top),
            (right - chamfer, top), (right, top - chamfer),
            (right, bot + chamfer), (right - chamfer, bot),
            (left + chamfer, bot), (left, bot + chamfer), (left, mid-cut-thick),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(width / 2 - thick / 2, mid - thick / 2, width / 2 + thick / 2, mid + thick / 2))

    elif c == "1":
        geoms.append(_rect(width / 2 - thick / 2, thick, width / 2 + thick / 2, height))
        geoms.append(_rect(0.5 * thick, height - 2 * thick, width / 2 - thick / 2, height - thick))
        geoms.append(_rect(0, 0, width, thick))

    elif c == "2":
        p = [
            (width, bot), (left, bot), (left, mid - chamfer),
            (left + chamfer, mid), (right - chamfer, mid), (right, mid + chamfer),
            (right, top - chamfer), (right - chamfer, top), (0, top),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "3":
        p = [
            (0, bot), (right - chamfer, bot), (right, bot + chamfer),
            (right, top - chamfer), (right - chamfer, top), (0, top),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(thick, mid - bot, width - thick, mid + bot))

    elif c == "4":
        geoms.append(_rect(width - thick, 0, width, height))
        p2 = [(left, height), (left, mid + chamfer), (left + chamfer, mid), (width - thick, mid)]
        geoms.append(_thicken(p2, thick))

    elif c == "5":
        p = [
            (0, bot), (right - chamfer, bot), (right, bot + chamfer),
            (right, mid - chamfer), (right - chamfer, mid),
            (left, mid), (left, top), (width, top),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "6":
        p = [
            (thick + cut, mid), (right - chamfer, mid), (right, mid - chamfer),
            (right, bot + chamfer), (right - chamfer, bot),
            (left + chamfer, bot), (left, bot + chamfer),
            (left, top - chamfer), (left + chamfer, top), (width - thick, top),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "7":
        p = [
            (left + thick, 0),
            (left + thick, mid - width / 2 + thick / 2 + thick),
            (right, mid + width / 2 - thick / 2),
            (right, top), (0, top),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "8":
        p = [
            (left, mid-thick), (left, top - chamfer), (left + chamfer, top),
            (right - chamfer, top), (right, top - chamfer),
            (right, bot + chamfer), (right - chamfer, bot),
            (left + chamfer, bot), (left, bot + chamfer), (left, mid-thick),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(thick, mid - thick / 2, width - thick, mid + thick / 2))

    elif c == "9":
        p = [
            (width - thick - cut, mid), (left + chamfer, mid), (left, mid + chamfer),
            (left, top - chamfer), (left + chamfer, top),
            (right - chamfer, top), (right, top - chamfer),
            (right, bot + chamfer), (right - chamfer, bot), (thick, bot),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "+":
        geoms.append(_rect(0, mid - thick / 2, width, mid + thick / 2))
        geoms.append(_rect(width / 2 - thick / 2, mid - thick / 2 - 2 * thick, width / 2 + thick / 2, mid - thick / 2))
        geoms.append(_rect(width / 2 - thick / 2, mid + thick / 2, width / 2 + thick / 2, mid + thick / 2 + 2 * thick))

    elif c == "-":
        geoms.append(_rect(0, mid - thick / 2, width, mid + thick / 2))

    elif c == "=":
        geoms.append(_rect(0, mid - 3 * thick / 2, width, mid - thick / 2))
        geoms.append(_rect(0, mid + thick / 2, width, mid + 3 * thick / 2))

    elif c == "*":
        from shapely.affinity import rotate as _rot
        cx, cy = width / 2, mid
        angle = math.degrees(math.tau / 8)
        for base in [
            _rect(0, mid - thick / 2, width, mid + thick / 2),
            _rect(width / 2 - thick / 2, mid - thick / 2 - 2 * thick, width / 2 + thick / 2, mid - thick / 2),
            _rect(width / 2 - thick / 2, mid + thick / 2, width / 2 + thick / 2, mid + thick / 2 + 2 * thick),
        ]:
            geoms.append(_rot(base, angle, origin=(cx, cy)))

    elif c == "/":
        from shapely.affinity import rotate as _rot
        cx, cy = width / 2, mid
        angle = math.degrees(math.tau / 6)
        geoms.append(_rot(_rect(-thick, mid - thick / 2, width + thick, mid + thick / 2), angle, origin=(cx, cy)))

    elif c == "^":
        p = [
            (width / 2 - 1.5 * thick, height - 2.5 * thick),
            (width / 2, height - thick),
            (width / 2 + 1.5 * thick, height - 2.5 * thick),
        ]
        geoms.append(_thicken(p, thick))

    elif c == ".":
        geoms.append(_rect(width / 2 - thick / 2, 0, width / 2 + thick / 2, thick))

    elif c == ":":
        geoms.append(_rect(width / 2 - thick / 2, thick, width / 2 + thick / 2, 2 * thick))
        geoms.append(_rect(width / 2 - thick / 2, 4 * thick, width / 2 + thick / 2, 5 * thick))

    elif c == ";":
        geoms.append(Polygon([
            (width / 2 - thick / 2, 0), (width / 2 + thick / 2, thick),
            (width / 2 + thick / 2, 2 * thick), (width / 2 - thick / 2, 2 * thick),
        ]))
        geoms.append(_rect(width / 2 - thick / 2, 4 * thick, width / 2 + thick / 2, 5 * thick))

    elif c == ",":
        geoms.append(Polygon([
            (width / 2 - thick / 2, 0), (width / 2 + thick / 2, thick),
            (width / 2 + thick / 2, 2 * thick), (width / 2 - thick / 2, 2 * thick),
        ]))

    elif c == '"':
        for dx in (-thick, thick):
            geoms.append(Polygon([
                (width / 2 - thick / 2 + dx, height - 2 * thick),
                (width / 2 + thick / 2 + dx, height - 2 * thick),
                (width / 2 + thick / 2 + dx, height),
                (width / 2 - thick / 2 + dx, height),
            ]))

    elif c == "'":
        geoms.append(Polygon([
            (width / 2 - thick / 2, height - 2 * thick),
            (width / 2 + thick / 2, height - 2 * thick),
            (width / 2 + thick / 2, height),
            (width / 2 - thick / 2, height),
        ]))

    elif c == "[":
        p = [
            (left + 4 * chamfer, bot - thick / 2), (left + chamfer, bot - thick / 2),
            (left + chamfer, top + thick / 2), (left + 4 * chamfer, top + thick / 2),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "]":
        p = [
            (right - 4 * chamfer, bot - thick / 2), (right - chamfer, bot - thick / 2),
            (right - chamfer, top + thick / 2), (right - 4 * chamfer, top + thick / 2),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "(":
        p = [
            (left + 4 * chamfer, bot - thick / 2), (left + 2 * chamfer, bot - thick / 2),
            (left + chamfer, bot + chamfer - thick / 2), (left + chamfer, top - chamfer + thick / 2),
            (left + 2 * chamfer, top + thick / 2), (left + 4 * chamfer, top + thick / 2),
        ]
        geoms.append(_thicken(p, thick))

    elif c == ")":
        p = [
            (right - 4 * chamfer, bot - thick / 2), (right - 2 * chamfer, bot - thick / 2),
            (right - chamfer, bot + chamfer - thick / 2), (right - chamfer, top - chamfer + thick / 2),
            (right - 2 * chamfer, top + thick / 2), (right - 4 * chamfer, top + thick / 2),
        ]
        geoms.append(_thicken(p, thick))

    elif c == "@":
        # Left-pointing triangle arrow
        geoms.append(Polygon([(0, mid - width / 2), (width, mid), (0, mid + width / 2)]))

    elif c == "#":
        # Right-pointing triangle arrow
        geoms.append(Polygon([(width, mid + width / 2), (0, mid), (width, mid - width / 2)]))

    elif c == "$":
        # Upward-pointing triangle arrow
        geoms.append(Polygon([(width / 2, mid + width / 2), (0, mid - width / 2), (width, mid - width / 2)]))

    elif c == "%":
        # Downward-pointing triangle arrow
        geoms.append(Polygon([(width / 2, mid - width / 2), (width, mid + width / 2), (0, mid + width / 2)]))

    elif c == "`":
        # Filled rounded rectangle (O shape + inner fill)
        p = [
            (left, mid), (left, top - chamfer), (left + chamfer, top),
            (right - chamfer, top), (right, top - chamfer),
            (right, bot + chamfer), (right - chamfer, bot),
            (left + chamfer, bot), (left, bot + chamfer), (left, mid),
        ]
        geoms.append(_thicken(p, thick))
        geoms.append(_rect(left + 0.5 * thick, bot + 0.5 * thick, right - 0.5 * thick, top - 0.5 * thick))

    return [g for g in geoms if not g.is_empty]


@gf.cell
def text(
    text: str = "abcd",
    size: float = 10.0,
    position: Coordinate = (0, 0),
    justify: str = "left",
    layer: LayerSpec = "WG",
) -> Component:
    """Custom geometric text component matching the pGDS font.

    Uppercase and lowercase render identically. Use _X to render character X
    at half scale (subscript). Newlines are supported for multiline text.

    Args:
        text: string to render.
        size: character height in um.
        position: (x, y) anchor position.
        justify: horizontal alignment - "left", "center", or "right".
        layer: GDS layer for the text polygons.
    """
    height = float(size)
    width = _WIDTH_RATIO * height
    thick = _THICK_RATIO * height
    space = thick
    line_height = height + 2 * thick

    c = gf.Component()
    layer_idx = gf.get_layer(layer)
    dbu = c.kcl.dbu
    lines = text.split("\n")
    refs = []

    for line_idx, line in enumerate(lines):
        line_c = gf.Component()
        x = 0.0
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == " ":
                x += width + space
                i += 1
                continue
            # _X prefix: render X at half scale (subscript convention)
            scale = 1.0
            if ch == "_" and i + 1 < len(line):
                scale = 0.5
                i += 1
                ch = line[i]

            stretch = .6
            if ch not in "@#$%^&*_+-=~":
                geoms = _char_polys(ch, thick * scale, height * scale / stretch, width * scale)
                for geom in geoms:
                    _add_geom(line_c, geom, x, 0.0, layer_idx, dbu, y_scale=stretch)
            else:
                geoms = _char_polys(ch, thick * scale, height * scale, width * scale)
                for geom in geoms:
                    _add_geom(line_c, geom, x, 0.0, layer_idx, dbu)
            # geoms = _char_polys(ch, thick * scale, height * scale, width * scale / stretch)
            # for geom in geoms:
            #     _add_geom(line_c, geom, x, 0.0, layer_idx, dbu, x_scale=stretch)
            x += width * scale + space
            i += 1

        line_width = x - space if x > 0 else 0.0
        ref = c.add_ref(line_c)
        ref.move((0, -line_idx * line_height))
        refs.append((ref, line_width))

    justify = justify.lower()
    for ref, line_width in refs:
        if justify == "center":
            ref.move((-line_width / 2, 0))
        elif justify == "right":
            ref.move((-line_width, 0))

    c.move(position)
    c.flatten()
    return c
