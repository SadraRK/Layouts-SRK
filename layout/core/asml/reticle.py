"""
Assembling a DUV stepper reticle for the ASML300, and reading one back.

:meth:`Reticle.metadata` wraps one pattern so its name, layer and size travel
with the geometry; :meth:`Reticle.write_gds` lays those patterns out on the plate
together with the Code-39 barcode (:mod:`layout.core.asml.barcode`), the big
human-readable name, a ring around the crescent defect, and the nanolab's own
template GDS, as ``ASML_TOP/<name>`` beside ``ASML_TOP/<name>_fiducials``.

:meth:`Reticle.from_gds` reads that structure back, so a plate on disk is enough
to write the wafer job that prints it: every :class:`Patch` carries the name,
layer, size and reticle shift the stepper needs, plus the cell and its
orientation for :class:`.Wafer` to re-place.

Two coordinate frames are in play and differ by the stepper's 4x reduction: the
*pattern* frame is what prints on the wafer, the *reticle* frame is what the
mask shop writes. They are also rotated 90 degrees with respect to each other,
which is why the reticle-frame constants below cross the shape's two axes.

Sizes and positions are microns, as everywhere else in the package. The plot is
labeled in millimeters, which is what the ASML job speaks, and needs matplotlib.
"""

import itertools
import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import gdsfactory as gf
import kfactory as kf
import numpy as np

from layout.core.asml.barcode import asml_barcode
from layout.core.layers import Layers
from layout.core.layers import layer as resolve
from layout.core.text import text

#: The nanolab's plate template, drawn around every reticle this writes.
TEMPLATE = Path(__file__).parent / "2025_ucb_asml_template_external.gds"

#: Cell names a written reticle is read back by.
TOP_CELL = "ASML_TOP"
FIDUCIALS = "_fiducials"

#: The stepper's demagnification, from plate to wafer.
REDUCTION = 4.0

#: Largest field the stepper prints in one exposure, in microns.
ASML_SHAPE_PATTERN = (27400.0, 22000.0)

# The same field on the reticle plate, at reticle scale.
ASML_SHAPE_RETICLE = (ASML_SHAPE_PATTERN[0] * REDUCTION, ASML_SHAPE_PATTERN[1] * REDUCTION)

# Crescent-shaped defect on the plate; keep patterns clear of it.
CRESCENT_POSITION_PATTERN_TOPLEFT = (11.9e3, -2.5e3)
CRESCENT_POSITION_RETICLE = (
    -ASML_SHAPE_RETICLE[1] / 2 + CRESCENT_POSITION_PATTERN_TOPLEFT[0] * REDUCTION,
    +ASML_SHAPE_RETICLE[0] / 2 + CRESCENT_POSITION_PATTERN_TOPLEFT[1] * REDUCTION,
)

#: Largest image the blades open to, in microns. ``ASML_SHAPE_PATTERN`` states it as ``(y, x)``.
FIELD_SHAPE = ASML_SHAPE_PATTERN[::-1]

#: What :meth:`Reticle.metadata` draws around a patch, and what compiling drops again.
METADATA_LAYERS = (Layers.outline, (Layers.outline[0], 1))

#: Margin a patch declares around its geometry by default, in microns.
MARGIN = 100.0

#: Color per layer, so a plate and the wafer it prints read as the same picture.
LAYER_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)

_METADATA = re.compile(
    r"^(?P<name>.+?)__layer=(?P<layer>.+?)__width=(?P<width>\d+)__height=(?P<height>\d+)$"
)

# KLayout numbers cells whose name is already taken, which reading a mask twice makes it do.
_TAKEN = re.compile(r"\$\d+$")

#: The nanometer write grid; anything below it is a rounding artifact.
GRID = 1e-3


def _overlaps(one, at_one, other, at_other):
    """Whether images of size ``one`` at ``at_one`` and ``other`` at ``at_other`` overlap."""
    return all(
        min(at_one[i] + one[i] / 2, at_other[i] + other[i] / 2)
        - max(at_one[i] - one[i] / 2, at_other[i] - other[i] / 2)
        > GRID
        for i in (0, 1)
    )


def _outline(cell):
    """Box of ``cell``'s outline-layer shapes, in microns, or ``None`` when it draws none."""
    cell = getattr(cell, "kdb_cell", cell)
    layout = cell.layout()
    index = layout.find_layer(*METADATA_LAYERS[0])
    box = kf.kdb.Region(cell.begin_shapes_rec(index)).bbox() if index is not None else None
    return None if box is None or box.empty() else box.to_dtype(layout.dbu)


def _drawn(patch):
    """The plate area ``patch``'s geometry covers, empty when it draws nothing."""
    drawn = kf.kdb.DBox()
    if patch.cell is not None:
        layout = patch.cell.kcl.layout
        skip = {layout.find_layer(*one) for one in METADATA_LAYERS}
        for index in set(layout.layer_indexes()) - skip:
            drawn += patch.cell.dbbox(index)
    return drawn.transformed(kf.kdb.DCplxTrans(1.0, patch.angle, patch.mirror, *patch.shift))


def _printed(patch):
    """The plate area ``patch`` prints: its geometry within its image, else the image itself."""
    image = kf.kdb.DBox(*patch.size).moved(kf.kdb.DVector(*patch.shift))
    drawn = _drawn(patch)
    return image & drawn if image.overlaps(drawn) else image


def _finish(ax, colors, title):
    """Finish a plate or wafer plot: a swatch per layer, square axes, millimeters."""
    for name, color in colors.items():
        ax.plot([], [], "s", color=color, label=name)
    ax.legend(fontsize="x-small", loc="upper left", bbox_to_anchor=(1.01, 1), title="Layers")
    ax.set(xlabel="x (mm)", ylabel="y (mm)", title=title)
    ax.grid(True, color="0.9", linestyle=":")
    ax.set_axisbelow(True)
    ax.autoscale_view()
    ax.set_aspect("equal")
    return ax


@dataclass(frozen=True)
class Patch:
    """One pattern on a reticle, as :meth:`Reticle.metadata` named it."""

    name: str
    layer: str
    size: tuple  # declared (width, height) um, what the blades open to
    shift: tuple  # center in the pattern frame, um
    cell: kf.DKCell | None = None
    angle: float = 0.0  # orientation on the plate, degrees CCW
    mirror: bool = False


class Reticle:
    """The patches of one assembled ASML reticle.

    Iterating yields :class:`Patch`es; ``[]`` and ``in`` take a patch name.

    Parameters
    ----------
    name : str
        Plate name, which its barcode carries in Code 39.
    patches : iterable of Patch

    Attributes
    ----------
    field : tuple(float, float)
        Largest image the blades open to, in microns, which is the stepping grid a
        :class:`.Wafer` gives its job.
    """

    def __init__(self, name, patches):
        self.name = name
        self.field = FIELD_SHAPE
        self.patches = {}
        for patch in patches:
            if patch.name in self.patches:
                warnings.warn(
                    f"Reticle {name!r} holds two patches named {patch.name!r}; keeping the first."
                )
                continue
            self.patches[patch.name] = patch

        # A patch that draws nothing, such as a reserved area, is clipped to the exposure field.
        field = kf.kdb.DBox(*self.field)
        for key, patch in self.patches.items():
            image = kf.kdb.DBox(*patch.size).moved(kf.kdb.DVector(*patch.shift))
            if _drawn(patch).empty() and image.overlaps(field) and not image.inside(field):
                image &= field
                size, shift = (image.width(), image.height()), (image.center().x, image.center().y)
                self.patches[key] = replace(patch, size=size, shift=shift)

        # The geometry must fit the exposure field; a declared margin may overhang it.
        field = field.enlarged(GRID, GRID)
        outside = [patch.name for patch in self if not _printed(patch).inside(field)]
        if outside:
            raise ValueError(
                f"Reticle {name!r} places {', '.join(outside)} past the "
                f"{self.field} um exposure field, which the stepper cannot print."
            )

        # The blades open on the declared field, so overlapping fields print each other.
        crowded = [
            f"{one.name} over {other.name}"
            for one, other in itertools.combinations(self.patches.values(), 2)
            if _overlaps(one.size, one.shift, other.size, other.shift)
        ]
        if crowded:
            listed = ", ".join(crowded[:2]) + (", ..." if len(crowded) > 2 else "")
            warnings.warn(
                f"Reticle {name!r} declares {len(crowded)} overlapping field(s) "
                f"({listed}); the blades open over the neighbor, taking its margin "
                "and, past that, its geometry. Space the patterns by declared size."
            )

    @classmethod
    def from_gds(cls, filename, top=TOP_CELL):
        """Read a reticle written by :meth:`write_gds`.

        Parameters
        ----------
        filename : str or Path
            GDS holding the assembled plate.
        top : str
            Top cell. Below it sit the pattern cell and its ``_fiducials`` twin;
            the patches are the pattern cell's instances.
        """
        mask = gf.import_gds(filename, cellname=top)
        insts = {_TAKEN.sub("", inst.cell.name): inst for inst in mask.insts}
        patterns = [name for name in insts if not name.endswith(FIDUCIALS)]
        if len(patterns) != 1:
            raise ValueError(
                f"{Path(filename).name}: expected one pattern cell alongside "
                f"'<name>{FIDUCIALS}' under {top!r}, found {sorted(insts) or 'nothing'}."
            )

        pattern = insts[patterns[0]]
        read = (cls._read(inst, pattern.dcplx_trans) for inst in pattern.cell.insts)
        return cls(patterns[0], [patch for patch in read if patch is not None])

    @property
    def names(self):
        """Patch names, in assembly order."""
        return list(self.patches)

    def __getitem__(self, name):
        return self.patches[name]

    def __contains__(self, name):
        return name in self.patches

    def __iter__(self):
        return iter(self.patches.values())

    def __len__(self):
        return len(self.patches)

    def __str__(self):
        lines = [
            (
                f"Reticle {self.name!r}: {len(self)} patches on a "
                f"{self.field[0] / 1e3:.1f} x {self.field[1] / 1e3:.1f} mm field"
            )
        ]
        lines += [
            f"  {p.name:<20s} {p.layer:<16s}{p.size[0]:8.0f} x{p.size[1]:8.0f}"
            f"  at ({p.shift[0]:+8.0f},{p.shift[1]:+8.0f})"
            for p in self
        ]
        return "\n".join(lines)

    def plot(self, ax=None):
        """Draw the patches on the exposure field, in millimeters.

        The job's own view of the same plate, once a :class:`.Wafer` exists, is
        ``wafer.job.Plot.plot_reticles()``. The dashed rectangle is the exposure
        field, which is what the blades can open to.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; ``None`` opens a new figure.
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        _, ax = plt.subplots(figsize=(6, 6)) if ax is None else (ax.figure, ax)
        colors = self.colors()

        field = [f / 1e3 for f in self.field]
        ax.add_patch(
            Rectangle(
                (-field[0] / 2, -field[1] / 2), *field, fill=False, ls="--", ec="0.4", label="field"
            )
        )
        for patch in self:
            (x, y) = [c / 1e3 for c in patch.shift]
            (w, h) = [s / 1e3 for s in patch.size]
            ax.add_patch(
                Rectangle(
                    (x - w / 2, y - h / 2),
                    w,
                    h,
                    fc=colors[patch.layer],
                    alpha=0.6,
                    lw=1.2,
                    ec="0.2",
                )
            )
            ax.annotate(
                patch.name,
                (x, y),
                ha="center",
                va="center",
                fontsize=5,
                rotation=0 if w >= h else 90,
            )

        return _finish(ax, colors, f"reticle {self.name}")

    def colors(self, extra=()):
        """A color per layer, in the order the plate lays them down.

        :class:`.Wafer` draws with the same mapping, so a layer keeps its color
        from the plate to the wafer.

        Parameters
        ----------
        extra : iterable of str
            Layers the wafer exposes that the plate does not carry, appended after
            the plate's own.
        """
        names = dict.fromkeys([patch.layer for patch in self] + list(extra))
        return {name: LAYER_COLORS[i % len(LAYER_COLORS)] for i, name in enumerate(names)}

    @staticmethod
    def metadata(component, name, layer=Layers.wg, shrink=(0, 0), margin=MARGIN):
        """Extract a pattern's layers into a cell whose name carries its metadata.

        The returned cell holds the extracted geometry, its labels, an outline
        rectangle on ``(0, 0)`` and a ``(0, 1)`` label. The cell is named
        ``{name}__layer={layer}__width={w}__height={h}``, in microns, so a reticle
        assembled from these cells reads back through :meth:`from_gds`; the label gives
        the same fields one per line with the size in millimeters.

        Parameters
        ----------
        component : gdsfactory.Component OR (float, float)
            Component to add metadata to, or a size to stand in for one.
        name : str
            Patch name, the leading field of the cell name.
        layer : LayerSpec or list of LayerSpec
            Layer(s) to extract; the first names the patch's process step. Pass
            several as a list, which keeps the order written and leaves a bare
            ``(4, 0)`` reading as one layer.
        shrink : tuple(float, float)
            Amount to shrink the declared size by in x and y, in microns. That size is the
            box of ``component``'s ``(0, 0)`` outline when it draws one, else of its
            geometry. The blades open to what is declared, so this states a smaller image.
        margin : float or tuple(float, float)
            Room declared on every side of the geometry, in microns, one figure or one
            per axis. The blades land where the image says only to their own
            tolerance, so an image declared at the geometry's size can come back
            clipped. What will not fit the exposure field is given up. A margin may overlap a
            neighbor's pattern: it then shows what this stamp picks up from it.
        """
        if isinstance(component, (str, Path)):
            raise TypeError(
                "Reticle.metadata(component, name) takes the component to wrap "
                f"first; {str(component)!r} looks like its name."
            )

        if isinstance(layer, (set, frozenset)):
            warnings.warn(
                f"Reticle.metadata: {name!r} names its layers in a set, so which of "
                "them the cell name carries is decided by hash; pass a list to fix it."
            )
            layer = list(layer)
        layer = layer if isinstance(layer, list) else [layer]

        margin = (margin, margin) if np.isscalar(margin) else tuple(margin)
        if any(one < 0 for one in margin):
            raise ValueError(
                f"Patch {name!r} asks for a margin of {margin} um; a margin is "
                "what the blades keep off the geometry, so declare less with "
                "shrink=."
            )

        # The step name travels to the job, where it becomes a lithography layer.
        layer = [resolve(one) for one in layer]
        step = {tuple(one): one.name for one in Layers}.get(tuple(layer[0]))
        if step is None:
            step = str(layer[0])
            warnings.warn(
                f"Layer {layer[0]} of patch {name!r} has no name in Layers, so the "
                f"job will call its lithography step {step!r}."
            )

        real = hasattr(component, "bbox")
        if real:
            outline = _outline(component)
            bbox = outline or component.dbbox()
            drawn = (bbox.width(), bbox.height())
        else:
            outline = None
            drawn = tuple(component)

        covered = [drawn[i] - shrink[i] for i in (0, 1)]
        if any(one <= 0 for one in drawn):
            raise ValueError(
                f"Patch {name!r} wraps a component of {drawn} um, which is nothing to declare."
            )
        if any(one <= 0 for one in covered):
            raise ValueError(
                f"Patch {name!r} shrinks by {shrink} um, which leaves nothing of "
                f"its {drawn} um to declare."
            )

        # The plate lays its patterns out on a 500 um grid, before any margin.
        if not all(np.isclose(one, np.round(one / 500.0) * 500) for one in covered):
            warnings.warn(
                f"Patch {name!r} covers ({covered[0]}, {covered[1]}) um, which is not "
                "a multiple of 500 um and may not tile the reticle."
            )

        width, height = (
            min(round(covered[i] + 2 * margin[i]), round(FIELD_SHAPE[i])) for i in (0, 1)
        )
        if any(covered[i] > FIELD_SHAPE[i] for i in (0, 1)):
            warnings.warn(
                f"Patch {name!r} covers ({covered[0]}, {covered[1]}) um, past the "
                f"{FIELD_SHAPE} um the blades open to; the machine turns an oversized "
                "image away when the job is imported."
            )

        # The image is centered on the cell, so geometry drawn off center spends its margin.
        printed = component.extract(layers=layer) if real else None
        box = printed.dbbox() if real else None
        image = kf.kdb.DBox(-covered[0] / 2, -covered[1] / 2, covered[0] / 2, covered[1] / 2)
        sized = outline is not None or any(shrink)
        if sized and box is not None and not box.empty() and not box.inside(image.enlarged(GRID)):
            warnings.warn(
                f"Patch {name!r} draws {box} past the {covered[0]:g} x {covered[1]:g} um it "
                "declares about the cell's origin; the blades will cut what runs over."
            )
        if box is not None and not box.empty():
            off = [abs(box.center().x), abs(box.center().y)]
            if any(off[i] >= margin[i] > 0 for i in (0, 1)):
                warnings.warn(
                    f"Patch {name!r} draws ({off[0]:.0f}, {off[1]:.0f}) um off the center "
                    f"of the cell it is wrapped in, which is its whole {margin} um margin "
                    "on one side; center the geometry, or widen that axis."
                )

        # The name is the contract with from_gds; keep it parseable.
        if "\n" in name:
            raise ValueError(
                f"Patch {name!r} holds a line break, which splits the label from_gds reads."
            )
        string = f"{name}\nlayer={step}\nwidth={width}\nheight={height}"
        cell_name = string.replace(" ", "_").replace("\n", "__")
        try:
            c = gf.Component(cell_name)
        except ValueError:
            raise ValueError(
                f"Patch {name!r} at layer {step!r} and {width}x{height} um is already "
                "wrapped in this session; the cell name is the from_gds contract, so "
                "wrap each patch once."
            ) from None
        if "__layer=" in name:
            warnings.warn(
                f"Patch {name!r} carries the separator from_gds parses on, so it "
                "will read back under a different name and layer."
            )
        if " " in name:
            warnings.warn(
                f"Patch {name!r} is keyed by {name.replace(' ', '_')!r}, since a cell "
                "name carries no spaces."
            )

        if real:
            c.add_ref(printed)
            for lay in layer:
                for option in (1, 2):
                    for label in component.get_labels(layer=(lay[0], option)):
                        c.add_label(
                            text=label.string, position=(label.x, label.y), layer=(lay[0], option)
                        )

        label = f"{name}\nlayer={step}\nwidth={width / 1e3:.3f}\nheight={height / 1e3:.3f}"
        c.add_label(text=label, position=(0, 0), layer=METADATA_LAYERS[1])
        c.add_ref(
            gf.components.rectangle(size=(width, height), centered=True, layer=METADATA_LAYERS[0])
        )
        return c

    @staticmethod
    def write_gds(
        component,
        filename,
        name="ASML",
        compiled=False,
        rotate=False,
        ignore_layers=METADATA_LAYERS,
        top=TOP_CELL,
    ):
        """Write ``component`` to ``filename`` as a reticle, framed by the ASML fiducials.

        The fiducials -- Code-39 barcode, the name split across two lines of large
        text opposite it, a ring marking the crescent defect, and the nanolab's
        template GDS -- are drawn once at reticle scale.

        Each :meth:`metadata` patch's outline label gains ``x=`` and ``y=``, the center it
        is placed at on the plate, in millimeters.

        Parameters
        ----------
        component : gf.Component
            Pattern, drawn at wafer scale. Renamed in place to ``name``, with a
            ``"_compiled"`` suffix when ``compiled``.
        name : str
            Reticle name; barcoded, and split on its first ``-``/``_`` into the two
            lines of large text.
        compiled : bool
            Which of the two frames the file lands in. ``False`` is the design view:
            the pattern keeps its 1x size, every layer and every label, and the
            fiducials are shrunk 4x to sit around it. ``True`` is what the mask shop
            is sent: the pattern is flattened, stripped to purpose-0 geometry,
            remapped onto a single layer and blown up 4x to meet the fiducials.
        rotate : bool
            Put a quarter turn between pattern and fiducials, applied to whichever of
            the two is being rescaled. It turns the plate's own frame -- its barcode
            and fiducials -- away from the pattern, which :meth:`from_gds` reads
            without, so a turned plate cannot be stepped by :class:`.Wafer` and is for
            the mask shop only.
        ignore_layers : iterable of Layer
            Layers dropped before compiling, which by default is what
            :meth:`metadata` drew.
        top : str
            Name of the reticle's top cell, which :meth:`from_gds` reads back under
            the same name. One per process; a second reticle needs its own.
        """
        if isinstance(component, (str, Path)):
            raise TypeError(
                "Reticle.write_gds(component, filename) takes the component to "
                f"draw first; {str(component)!r} looks like the filename."
            )
        if not TEMPLATE.exists():
            raise FileNotFoundError(
                f"Reticle.write_gds: nanolab template GDS not found at {TEMPLATE}; *.gds files "
                "are git-ignored, so it must be placed there by hand (see the .gitignore "
                "exception)"
            )

        layer = Layers.aligncheck

        cell_name = name + ("_compiled" if compiled else "")
        if rotate:
            warnings.warn(
                "Reticle.write_gds: a rotated plate turns the fiducials away from the "
                "pattern, which from_gds does not read, so the shifts a Wafer job "
                "carries would be a quarter turn out. Step an unrotated plate."
            )

        # A collision on any of the three leaves kfactory renaming a half-built plate.
        for taken in (top, cell_name, cell_name + FIDUCIALS):
            if taken != component.name and gf.kcl.layout.has_cell(taken):
                raise ValueError(
                    f"Reticle.write_gds: a component named {taken!r} already exists, so this plate "
                    "cannot be built. Give it its own name= and top=, and pass that top= to "
                    "Reticle.from_gds to read it back."
                )

        # Each patch's outline label also gives the center it is placed at on the plate.
        labels = component.kcl.layout.find_layer(*METADATA_LAYERS[1])
        placed = set()
        if labels is not None:
            for inst in component.insts:
                x, y = inst.dcplx_trans.disp.x, inst.dcplx_trans.disp.y
                for label in inst.cell.kdb_cell.shapes(labels).each(kf.kdb.Shapes.STexts):
                    if "\nlayer=" not in label.text_string:
                        continue
                    if inst.cell.name in placed:
                        warnings.warn(
                            f"Reticle.write_gds: {inst.cell.name!r} is placed more than once, "
                            "so its outline label gives only its first position."
                        )
                        continue
                    placed.add(inst.cell.name)
                    base = label.text_string.split("\nx=")[0]
                    label.text_string = f"{base}\nx={x / 1e3:.3f}\ny={y / 1e3:.3f}"

        mask = gf.Component(top)
        component.name = cell_name
        mask.add_ref(component)

        # The pattern is drawn at wafer scale, so compiling takes it up to the plate's.
        if compiled:
            if rotate:
                mask.rotate(-90)
            mask.flatten(merge=False)
            mask.remove_layers(list(ignore_layers))
            mask.remove_layers([lay for lay in mask.layers if lay[1] != 0])
            for index in mask.kcl.layout.layer_indexes():
                shapes = mask.kdb_cell.shapes(index)
                for found in list(shapes.each(kf.kdb.Shapes.STexts)):
                    shapes.erase(found)
            mask.remap_layers(dict.fromkeys(mask.layers, layer))
            mask.transform(kf.kdb.DCplxTrans(REDUCTION, 0.0, False, 0.0, 0.0))

        fid = gf.Component(cell_name + FIDUCIALS)

        # Barcode corner, in reticle coordinates.
        RETICLE_X = 69000.0  # um
        RETICLE_Y = 53300.0  # um
        RETICLE_ROT = 270

        bar = fid.add_ref(asml_barcode(name, layer=layer))
        bar.rotate(RETICLE_ROT)
        bar.move((RETICLE_X, RETICLE_Y))

        # The name opposite the barcode, split on its first separator so nothing is dropped.
        big_text_x = RETICLE_X + (475 + 650) * REDUCTION
        big_text_y = RETICLE_Y - (4000 - 50) * REDUCTION
        big_text_h = 6800
        head, _, tail = name.replace("-", "_").partition("_")

        text1 = fid.add_ref(text(text=head, size=big_text_h, layer=layer, justify="center"))
        text1.rotate(RETICLE_ROT)
        text1.move((-big_text_x, big_text_y))

        text2 = fid.add_ref(text(text=tail, size=big_text_h, layer=layer, justify="center"))
        text2.rotate(RETICLE_ROT)
        text2.move((-big_text_x, -big_text_y))

        # A warning ring around the ASML defect.
        fid.add_ref(gf.components.ring(radius=495 * REDUCTION, width=40, layer=layer)).move(
            CRESCENT_POSITION_RETICLE
        )
        if not compiled:
            fid.add_label(
                "Crescent Defect",
                position=CRESCENT_POSITION_RETICLE,
                layer=(Layers.aligncheck[0], 1),
            )

        fid.add_ref(gf.import_gds(TEMPLATE))

        # Rotate and scale fiducials if not compiling, to match pattern dimensions.
        if not compiled:
            if rotate:
                fid.rotate(90)
            fid.transform(kf.kdb.DCplxTrans(1 / REDUCTION, 0.0, False, 0.0, 0.0))

        mask.add_ref(fid)
        mask.write_gds(filename)

    @staticmethod
    def _read(inst, parent):
        """One instance of a metadata cell as a :class:`Patch`, or ``None`` if it is not one.

        The metadata is read from both the cell name and the ``METADATA_LAYERS[1]`` label,
        and the label wins where they differ: a GDS writer may cut a long cell name short,
        even to one that still parses.
        """
        found = _METADATA.match(_TAKEN.sub("", inst.cell.name))
        named = found and (
            found["name"],
            found["layer"],
            float(found["width"]),
            float(found["height"]),
        )

        # A label size with a decimal point is in millimeters, a whole number in microns.
        index = inst.cell.kcl.layout.find_layer(*METADATA_LAYERS[1])
        texts = () if index is None else inst.cell.kdb_cell.shapes(index).each(kf.kdb.Shapes.STexts)
        lines = next(
            (t.text_string.split("\n") for t in texts if "\nlayer=" in t.text_string), None
        )
        labeled = None
        if lines is not None:
            fields = dict(line.split("=", 1) for line in lines[1:])
            size = [fields[key] for key in ("width", "height")]
            size = [float(one) * (1e3 if "." in one else 1) for one in size]
            labeled = (lines[0].replace(" ", "_"), fields["layer"].replace(" ", "_"), *size)

        rounded = [one and (*one[:2], *map(round, one[2:])) for one in (named, labeled)]
        if named and labeled and rounded[0] != rounded[1]:
            warnings.warn(
                f"Cell {inst.cell.name!r} names {named} but its label gives {labeled}; "
                "reading the label."
            )
        if not (labeled or named):
            warnings.warn(
                f"Cell {inst.cell.name!r} carries no patch metadata in its name or label; "
                "skipping it."
            )
            return None
        name, layer, width, height = labeled or named
        trans = parent * inst.dcplx_trans
        if trans.angle % 90 or trans.mag != 1:
            warnings.warn(
                f"Patch {name!r} sits at {trans.angle} deg and {trans.mag}x, "
                "which the stepper cannot reproduce."
            )
        if inst.na > 1 or inst.nb > 1:
            warnings.warn(
                f"Patch {name!r} is placed as a {inst.na} x {inst.nb} array; only its "
                "first element is read, so place each copy on the plate separately."
            )
        if not (width and height):
            warnings.warn(
                f"Patch {name!r} declares a {width:.0f} x {height:.0f} um image; "
                "the blades would shut on it."
            )

        drawn = inst.cell.dbbox()
        if not drawn.empty() and not (
            -width / 2 - GRID <= drawn.left
            and drawn.right <= width / 2 + GRID
            and -height / 2 - GRID <= drawn.bottom
            and drawn.top <= height / 2 + GRID
        ):
            warnings.warn(
                f"Patch {name!r} draws {drawn} but declares "
                f"{width:.0f} x {height:.0f} um about the origin, so the blades cut "
                "it -- which is what a shrink= asks for, and a mistake otherwise."
            )

        size = (height, width) if trans.angle % 180 == 90 else (width, height)
        return Patch(
            name=name,
            layer=layer,
            size=size,
            shift=(trans.disp.x, trans.disp.y),
            cell=inst.cell,
            angle=trans.angle,
            mirror=trans.mirror,
        )
