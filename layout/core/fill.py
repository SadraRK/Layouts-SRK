"""
Planarization fill around the features of a finished layout.

:func:`fill` places rectangles or crosses on a lattice wherever they keep a set distance from
every feature, inside the shapes of an outline layer (or the cell's bounding box when it has none),
and returns the area density of the fill. It takes a ``gf.Component`` or a bare ``kdb.Cell``, so a
finished GDS is filled without importing it through gdsfactory::

    ly = kdb.Layout()
    ly.read("mask.gds")
    fill(ly.top_cell(), Layers.wg, keepout={Layers.wg: 5, Layers.metal1: 10})
    fill(ly.top_cell(), Layers.metal1, keepout={Layers.metal1: 20, Layers.wg: 10})
    ly.write("mask_fill.gds")

Each layer's fill lives in one child cell, ``FILL_<layer>_<datatype>``, which a later call on
that layer and cell replaces. Those names are reserved: shapes beneath them never count as
features, so layers may be filled in any order. Fill under a child cell is invisible to a fill of
its parent, so fill a layer once, on the top cell. Distances are in microns.
"""

import re
import warnings

from gdsfactory import logger
from kfactory import config, kdb

from layout.core.layers import Layers
from layout.core.layers import layer as resolve_layer

#: Vertex decimation of features before sizing, in microns; keepouts are padded by it.
SMOOTH = 0.1

#: Tile edge of the multithreaded TilingProcessor, in microns.
TILE = 500.0

#: Fill container cell names; KLayout appends ``$<n>`` to repeats in one layout.
FILL_NAME = r"FILL_\d+_\d+(\$\d+)?"


class _Tiles(kdb.TileOutputReceiver):
    """Copies of each tile's region by tile index, which KLayout frees once ``put`` returns."""

    def __init__(self):
        self.regions = []

    def put(self, ix, iy, tile, region, dbu, clip):
        self.regions.append(((ix, iy), region.dup()))


def _processor(frame, dbu, border):
    """A multithreaded TilingProcessor over ``frame``, with ``border`` in microns."""
    tp = kdb.TilingProcessor()
    tp.frame = frame
    tp.dbu = dbu
    tp.threads = config.n_threads
    tp.tile_size(TILE, TILE)
    tp.tile_border(border, border)
    return tp


def _lattices(tiling, w, h, gap):
    """``(size, row step, column step, origin)`` of each sublattice of ``tiling``, in dbu."""
    if tiling == "hatch":
        # The pitch rounds up, so no neighbors sit closer than gap.
        p = -(-(w + h) // 2) + gap
        if w == h:
            return [((w, h), (p, 0), (0, p), ((p - w) // 2, (p - h) // 2))]
        checker = ((2 * p, 0), (p, p))
        return [
            ((w, h), *checker, ((p - w) // 2, (p - h) // 2)),
            ((h, w), *checker, (p + (p - h) // 2, (p - w) // 2)),
        ]
    if tiling in ("grid", "brick"):
        px, py = w + gap, h + gap
        return [((w, h), (px, 0), (px // 2 if tiling == "brick" else 0, py), (0, 0))]
    raise ValueError(f"fill: tiling must be 'hatch', 'grid' or 'brick', not {tiling!r}")


def fill(
    cell,
    layer,
    keepout=5.0,
    size=(7.0, 1.0),
    gap=2.0,
    tiling="hatch",
    pattern="rect",
    angle=20.0,
    outline=Layers.outline,
):
    """Fill the empty area of ``cell`` with rectangles or crosses on ``layer``, in place.

    A unit is placed where its bounding box lies inside ``outline`` and at least the keepout from
    every feature, on a lattice anchored at the origin.

    Parameters
    ----------
    cell : gf.Component or kdb.Cell
        Unlocked cell that receives the fill container.
    layer : Layer
        Layer the fill is drawn on.
    keepout : float or dict
        Minimum distance from a feature to the fill, in microns. A dict maps each layer to its
        own distance, and features on unlisted layers are ignored; an entry for ``outline`` is
        instead a margin inside it. A float applies to every layer but the outline. Point-ended
        slivers thinner than :data:`SMOOTH` vanish in smoothing and are not kept out.
    size : tuple of float
        Rectangle width and height, in microns; for a cross, its span and arm width, in either
        order.
    gap : float
        Edge-to-edge spacing between the bounding boxes of neighboring units, in microns.
    tiling : str
        ``"hatch"`` alternates the unit's orientation in a checkerboard on a square pitch of the
        mean side plus ``gap``, so a square unit's hatch is ``"grid"`` offset by half a gap;
        ``"grid"`` repeats the unit unrotated; ``"brick"`` is ``"grid"`` with every other row
        shifted by half a pitch.
    pattern : str
        ``"rect"`` or ``"cross"``, a plus of two bars.
    angle : float
        Counterclockwise rotation of the lattice and its units about the origin, in degrees.
    outline : Layer or None
        Fill stays inside this layer's shapes; with ``None`` or no shapes on it, inside the
        bounding box of ``cell``.

    Returns
    -------
    float
        Fill area over the area of ``outline`` (or of the bounding box).

    Warns
    -----
    UserWarning
        When no fill is placed.
    """
    if pattern not in ("rect", "cross"):
        raise ValueError(f"fill: pattern must be 'rect' or 'cross', not {pattern!r}")
    if hasattr(cell, "insert_vinsts"):
        cell.insert_vinsts()
    cell = getattr(cell, "kdb_cell", cell)
    ly = cell.layout()

    def to_dbu(x):
        return round(x / ly.dbu)

    w, h = map(to_dbu, size if pattern == "rect" else (max(size), max(size)))
    lattices = _lattices(tiling, w, h, to_dbu(gap))
    l, d = resolve_layer(layer)
    target = ly.layer(l, d)
    name = f"FILL_{l}_{d}"
    fills = [c.cell_index() for c in ly.each_cell() if re.fullmatch(FILL_NAME, c.name)]

    outline = None if outline is None else resolve_layer(outline)
    outline_index = None if outline is None else ly.find_layer(*outline)
    if not isinstance(keepout, dict):
        infos = [ly.get_info(i) for i in ly.layer_indexes()]
        skip = {resolve_layer(Layers.outline), outline}
        keepout = {k: keepout for k in ((i.layer, i.datatype) for i in infos) if k not in skip}
    keepout = {resolve_layer(k): v for k, v in keepout.items()}
    margin = keepout.pop(outline, 0)

    # Off quarter turns, keepouts grow and the outline shrinks by the snapping of turned fill.
    snap = 0 if angle % 90 == 0 else 2
    tp = _processor(cell.dbbox(), ly.dbu, max([margin, *keepout.values()]) + SMOOTH + 1)
    terms = []
    for k, ko in keepout.items():
        index = ly.find_layer(*k)
        if index is None:
            continue
        shapes = cell.begin_shapes_rec(index)
        shapes.unselect_cells(fills)
        tp.input(f"l{len(terms)}", shapes)
        # Sizing ends at the apex of a convex tip sharper than a degree, so the tip gets its own.
        sized, n = to_dbu(ko + SMOOTH) + snap, len(terms)
        tips = f"l{n}.corners(-180.0, -179.0).sized({sized})"
        terms.append(f"l{n}.smoothed({to_dbu(SMOOTH)}, true).sized({sized}) + {tips}")
    bounds = kdb.Region()
    if outline_index is not None:
        bounds = kdb.Region(cell.begin_shapes_rec(outline_index))
    if not bounds.area():
        bounds = kdb.Region(cell.bbox())
    tp.input("outline", bounds)
    shrink = to_dbu(margin) + snap
    base = f"outline.sized({-shrink})" if shrink else "outline"
    exclude = f" - ({' + '.join(terms)})" if terms else ""
    allowed = _Tiles()
    tp.output("a", allowed)
    tp.queue(f"_output(a, (_tile & {base}){exclude}, true);")
    tp.execute("fill: allowed area")

    # The lattice is upright in a frame turned by -angle.
    rotate = kdb.ICplxTrans(1, -angle, False, 0, 0)
    tp = _processor(cell.bbox().transformed(rotate).to_dtype(ly.dbu), ly.dbu, max(size) + 1)
    joined = kdb.Region()
    for _, part in allowed.regions:
        joined.insert(part)
    tp.input("a", joined, rotate)
    # Tiles grow up and right by one unit less a dbu, so each lattice site lands in one tile.
    receivers = []
    script = ""
    for n, ((uw, uh), *_) in enumerate(lattices):
        receivers.append(_Tiles())
        tp.output(f"o{n}", receivers[-1])
        grown = f"_tile.minkowski_sum(Box.new(0, 0, {uw - 1}, {uh - 1}))"
        script += f"_output(o{n}, {grown} & a, false); "
    tp.queue(script)
    tp.execute("fill: lattice")

    children = [ly.cell(i) for i in cell.each_child_cell()]
    container = next((c for c in children if c.name.split("$")[0] == name), None)
    if container is None:
        container = ly.create_cell(name)
    for inst in [i for i in cell.each_inst() if i.cell_index == container.cell_index()]:
        inst.delete()
    cell.insert(kdb.CellInstArray(container.cell_index(), rotate.inverted()))
    container.prune_subcells()
    arm = to_dbu(min(size))
    filled = 0
    for ((uw, uh), row, column, origin), receiver in zip(lattices, receivers, strict=True):
        fc = ly.create_cell(f"{name}_{pattern}_{uw * ly.dbu:g}x{uh * ly.dbu:g}".replace(".", "p"))
        box = kdb.Box(0, 0, uw, uh)
        if pattern == "rect":
            fc.shapes(target).insert(box)
        else:
            lo = (box.right - arm) // 2
            bars = [kdb.Box(0, lo, box.right, lo + arm), kdb.Box(lo, 0, lo + arm, box.top)]
            fc.shapes(target).insert(kdb.Region(bars).merged())
        for _, part in sorted(receiver.regions, key=lambda r: r[0]):
            container.fill_region(
                part,
                fc.cell_index(),
                box,
                row_step=kdb.Vector(*row),
                column_step=kdb.Vector(*column),
                origin=kdb.Point(*origin),
            )
        units = sum(i.size() for i in container.each_inst() if i.cell_index == fc.cell_index())
        filled += units * kdb.Region(fc.shapes(target)).area()
        if not units:
            fc.delete()
    if not filled:
        warnings.warn(f"fill: no fill placed on {(l, d)} in {cell.name}", stacklevel=2)
    density = filled / bounds.area() if bounds.area() else 0.0
    logger.info("fill: {} on {} at {:.1%} density", cell.name, (l, d), density)
    return density
