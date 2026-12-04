"""
Stepping a reticle's patches across a wafer, beside the ASML job that prints them.

:class:`Wafer` holds an ``ASML_JobCreator`` job and a GDS of the same exposures.
:meth:`Wafer.place` puts a named patch at a list of wafer positions, which both
distributes the job's image and references the patch into the rearranged GDS, so
the two cannot drift apart: the GDS is a picture of what the job asks the
stepper to print, to open next to the mask and check.

Positions are microns, as everywhere else in the package. The job file speaks
millimeters and addresses an exposure by the stepping-grid cell it falls in plus
an offset from that cell's center -- the machine's plan for when to move, not a
coordinate system anyone has to think in. Both are worked out at the boundary,
against a grid of one exposure field per cell; override it through
``wafer.job.Cell``, before placing anything, if the job must carry a die grid.

The GDS holds the wafer outline and its clearance on ``(0, 0)``, the zones where the
optical prealignment camera reads a mark on :data:`ZONE_LAYER`, and a subcell per
process layer holding one reference per exposure.

``ASML_JobCreator`` (https://github.com/demisjohn/ASML_JobCreator) ships no
packaging, so it is imported lazily and only by this module -- reading a reticle
and plotting it do not need it, but building a :class:`Wafer` does.
"""

import math
import warnings
from pathlib import Path

import gdsfactory as gf
import kfactory as kf
import numpy as np

from layout.core.asml.barcode import code39
from layout.core.asml.reticle import REDUCTION, _finish, _overlaps
from layout.core.layers import Layers

#: Characters an image name may use, from ``ASML_JobCreator.Image.set_ImageID``.
IMAGE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_%+"

#: Characters a layer name may use, from ``ASML_JobCreator.Layer.__init__``.
LAYER_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"

#: Longest name either of them accepts.
ID_LENGTH = 15

#: Layer of the prealignment zones, beside the wafer outline on ``(0, 0)``.
ZONE_LAYER = (Layers.outline[0], 2)

#: Half-width of the window around each wafer axis that the prealignment camera reads, in
#: degrees, and the side of a mark it reads, in microns; from ``Layer.set_PreAlignment``.
PREALIGN_WINDOW = 20.0
PREALIGN_MARK = 1640.0 / REDUCTION


class Wafer:
    """A reticle's patches stepped across a wafer, as an ASML job and a GDS of it.

    Parameters
    ----------
    reticle : Reticle
        Plate to step.
    diameter : float
        Wafer diameter, in microns. ``ASML_JobCreator`` keeps it in its module-level
        ``Defaults``, so setting it here sets it for every job in the process,
        built before or after. The flat length lives there too and is not
        scaled with it.
    edge_clearance : float
        How far off the wafer's edge and its flat the process keeps, in microns. The
        job's round and flat clearances, the dashed boundary :meth:`plot` draws,
        and the line :meth:`place` warns an exposure has hung over.
    name : str
        Name of the rearranged component and its top cell. Defaults to ``<reticle>_wafer``.
    energy, focus : float
        Dose and focus stamped on every exposure that does not override them;
        the ASML job owns their units.
    rotation : float
        Turn of the GDS about the wafer center, in degrees counterclockwise, to
        draw the wafer in another tool's frame. The job, :meth:`place` positions
        and :meth:`plot` stay in the stepper's frame. A multiple of 90 keeps each
        exposure a reference; any other angle flattens it onto the grid.
    geometry : bool
        Stamp each patch's geometry. ``False`` stamps only its outline on
        ``(0, 0)``, what it draws on datatype 1, and its text labels on every layer,
        for a light GDS that still carries every label a reader looks up.

    Attributes
    ----------
    component : gdsfactory.Component
        The rearrangement, grown by :meth:`place` as one subcell per layer --
        ``<name>_wg`` beside ``<name>_metal1`` -- so a viewer can hide a layer
        to see what the ones under it do.
    mark_zones : list of kfactory.kdb.DPolygon
        Where a prealignment mark can be centered with all of it readable by the optical
        prealignment camera, in microns and the stepper's frame: inside the
        clearance, past the camera's minimum radius and within :data:`PREALIGN_WINDOW` of
        a wafer axis. Drawn on :data:`ZONE_LAYER`.
    job : ASML_JobCreator.Job
        The job itself, for everything this class does not wrap -- alignment
        marks, strategies, the stepping grid, ``job.Plot``.
    reticle_id : str
        The plate's name as its Code-39 barcode carries it, which is what the
        operator's reticle reader returns and what the job asks for by name.
    """

    def __init__(
        self,
        reticle,
        diameter=100e3,
        edge_clearance=20e3,
        name=None,
        energy=20.0,
        focus=0.0,
        rotation=0.0,
        geometry=True,
    ):
        if edge_clearance >= diameter / 2:
            raise ValueError(
                f"An edge clearance of {edge_clearance:.0f} um leaves nothing of a "
                f"{diameter:.0f} um wafer to expose."
            )

        self.reticle = reticle
        self.name = name or f"{reticle.name}_wafer"
        self.diameter = diameter
        self.edge_clearance = edge_clearance
        self.energy = energy
        self.focus = focus
        self.rotation = rotation
        self.geometry = geometry

        # The barcode reader hands back what is printed on the plate, not the plate's name.
        self.reticle_id = code39(reticle.name)

        self.job = self._new_job()
        if self.job.get_LensReduction() != REDUCTION:
            raise ValueError(
                f"The job reduces by {self.job.get_LensReduction()}x but the masks are drawn "
                f"for {REDUCTION}x; ASML_JobCreator's Defaults.py is for another machine."
            )

        try:
            self.component = gf.Component(self.name)
        except ValueError as error:
            raise ValueError(
                f"A component named {self.name!r} already exists; pass "
                "name= to build a second wafer from the same reticle."
            ) from error

        self._turn = kf.kdb.DCplxTrans(1.0, rotation, False, 0.0, 0.0)
        for outline in self._outlines():
            self.component.add_polygon(outline.transformed(self._turn), Layers.outline)

        # A sector of the clearance about each axis, inset so a centered mark's corners stay in.
        dbu = self.component.kcl.dbu
        inner = 1e3 * self.job.defaults.AlignmentMark_PreAlignLocation_MinRadius
        zones = kf.kdb.Region()
        for axis in (0.0, 90.0, 180.0, 270.0):
            turn = np.radians(np.linspace(axis - PREALIGN_WINDOW, axis + PREALIGN_WINDOW, 81))
            arc = np.column_stack([np.cos(turn), np.sin(turn)])
            sector = np.vstack([diameter * arc, inner * arc[::-1]])
            zones.insert(kf.kdb.DPolygon([kf.kdb.DPoint(*p) for p in sector]).to_itype(dbu))
        zones &= kf.kdb.Region(self._outlines()[1].to_itype(dbu))
        zones = zones.sized(-round(PREALIGN_MARK / math.sqrt(2) / dbu))
        self.mark_zones = [zone.to_dtype(dbu) for zone in zones.each()]
        for zone in self.mark_zones:
            self.component.add_polygon(zone.transformed(self._turn), ZONE_LAYER)

        self._images = {}  # (patch name, layer) -> the job images exposing it
        self._layers = {}  # layer -> job layer
        self._groups = {}  # layer -> the subcell holding its exposures
        self._stamps = {}  # patch name -> the cell stamped for it
        self._placements = []  # (patch, position, layer, setting), in the order placed

    def __str__(self):
        counts = {}
        for patch, _, layer, _ in self._placements:
            counts[(layer, patch.name)] = counts.get((layer, patch.name), 0) + 1
        head = (
            f"Wafer {self.name!r}: {len(self._placements)} exposures from reticle "
            f"{self.reticle_id!r}, on {len(self._layers)} layers"
        )
        return "\n".join(
            [head] + [f"  {layer:<16s} {name:<20s} x{n}" for (layer, name), n in counts.items()]
        )

    @property
    def layers(self):
        """Layers exposed so far, in the order first placed on."""
        return list(self._layers)

    def place(self, name, positions, layer=None, energy=None, focus=None):
        """Expose the patch called ``name`` centered on every one of ``positions``.

        Warns about the two ways an exposure goes quietly wrong: a position
        that hangs off the wafer, and one that lands on an exposure already
        placed.

        Parameters
        ----------
        name : str
            Patch name as the reticle spells it. A name the reticle does not
            carry is warned about and skipped.
        positions : tuple(float, float) or iterable of them
            Where the patch's center lands on the wafer, in microns.
        layer : str, optional
            Process layer to expose on, and the job :meth:`export` writes it to.
            Defaults to the layer the patch was drawn on. Naming one explicitly
            puts a patch on a layer it was not drawn for -- an alignment marker
            belongs on every layer it has to line up.
        energy, focus : float
            Dose and focus for these exposures, defaulting to the wafer's own.
            The job carries them per image, not per exposure, so each distinct
            pair defines its own image -- one call per setting builds a
            focus-exposure matrix::

                for center, focus in zip(centers, focuses):
                    wafer.place("WG", center, focus=focus)
        """
        if name not in self.reticle:
            warnings.warn(
                f"Reticle {self.reticle.name!r} has no patch {name!r}; "
                f"it holds {', '.join(self.reticle.names)}."
            )
            return

        patch = self.reticle[name]
        if patch.cell is None and self.geometry:
            raise ValueError(
                f"Patch {name!r} carries no geometry to place; read the reticle "
                "from its GDS to get some, or build the wafer with geometry=False."
            )
        positions = list(positions)
        if len(positions) == 2 and np.isscalar(positions[0]):
            positions = [positions]

        layer = patch.layer if layer is None else layer

        # Everything on one layer goes in one subcell, so a viewer can switch it off.
        if layer not in self._groups:
            self._groups[layer] = gf.Component(f"{self.name}_{layer}")
            self.component.add_ref(self._groups[layer])
        group = self._groups[layer]
        stamp = self._stamp(patch)

        # Rounded to what the job file records, so arithmetic noise cannot split an image.
        setting = (
            round(self.energy if energy is None else energy, 6),
            round(self.focus if focus is None else focus, 6),
        )
        off_wafer, collided = [], []
        for position in positions:
            position = (float(position[0]), float(position[1]))
            if not self._on_wafer(position, patch.size):
                off_wafer.append(position)
            collided += [other.name for other in self._collides(patch, position, layer)]

            self._distribute(patch, position, layer, setting)
            reference = group.add_ref(stamp)
            reference.dcplx_trans = self._turn * kf.kdb.DCplxTrans(
                1.0, patch.angle, patch.mirror, *position
            )
            if reference.dcplx_trans.is_complex():
                reference.flatten()
            self._placements.append((patch, position, layer, setting))

        if off_wafer:
            warnings.warn(
                f"{len(off_wafer)} exposure(s) of {name!r} hang off the wafer "
                f"({off_wafer[:2]} um); the job still asks for them."
            )
        if collided:
            warnings.warn(
                f"{name!r} exposes over {', '.join(sorted(set(collided)))}; "
                "the blades open on the whole image, not just the drawn geometry."
            )

    def stamp(self, names, offset=0.0, **kwargs):
        """Step a group of patches over the wafer as they sit on the reticle, as often as fits.

        The stamp is the bounding box of the patches' images on the plate, grown by
        ``offset`` on every side; stamps tile the wafer on that pitch from one centered on
        the wafer, and only those whose patches lie wholly inside the clearance are placed. On a wafer with
        nothing placed yet, the job's stepping grid becomes the stamp, so each patch is one
        image however many stamps print it.

        Parameters
        ----------
        names : str or list of str
            Patches to stamp, as the reticle spells them.
        offset : float
            Room added to every side of the stamp, in microns; negative overlaps stamps.
        **kwargs
            Forwarded to :meth:`place` (``layer``, ``energy``, ``focus``).

        Returns
        -------
        numpy.ndarray
            ``(n, 2)`` stamp centers, in microns.
        """
        names = [names] if isinstance(names, str) else list(names)
        missing = [name for name in names if name not in self.reticle]
        if missing:
            raise ValueError(
                f"Reticle {self.reticle.name!r} has no patch {', '.join(missing)}; "
                f"it holds {', '.join(self.reticle.names)}."
            )

        patches = [self.reticle[name] for name in names]
        low = np.min([np.subtract(p.shift, np.divide(p.size, 2)) for p in patches], axis=0) - offset
        high = np.max([np.add(p.shift, np.divide(p.size, 2)) for p in patches], axis=0) + offset
        pitch, center = high - low, (high + low) / 2

        if not self._placements:
            self.job.Cell.set_CellSize(self._mm(pitch.tolist()))
            self.job.Cell.set_MatrixShift([0.0, 0.0])

        reach = np.ceil(self.diameter / 2 / pitch).astype(int)
        sites = np.array(
            [
                (i * pitch[0], j * pitch[1])
                for j in range(-reach[1], reach[1] + 1)
                for i in range(-reach[0], reach[0] + 1)
                if self._on_wafer((i * pitch[0], j * pitch[1]), pitch - 2 * offset)
            ]
        ).reshape(-1, 2)

        for patch in patches:
            self.place(patch.name, sites + (np.asarray(patch.shift) - center), **kwargs)
        return sites

    def plot(self, ax=None, layer=None):
        """Draw the wafer and every exposure placed on it.

        Drawn like the plate it came from, in the stepper's frame: the wafer filled,
        the clearance kept off its edge dashed over it, the prealignment zones
        hatched, each exposure filled in its layer's color
        and named inside. The fill is faded by the exposure's dose against
        the strongest on the same layer, so a layer exposed at one energy draws
        solid and a dose ladder fades down itself. Exposures that land on
        another on the same layer are boxed in red.

        ``wafer.job.Plot.plot_wafer()`` is the job's own view of the same thing, but it and
        ``get_ValidCells`` model the flat clearance as a chord on the shrunk circle, which
        sits further out than the clearance line drawn here.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; ``None`` opens a new figure.
        layer : str, optional
            Show one layer only, as :meth:`place` spells it (``"metal1"``).

        Raises
        ------
        ValueError
            If nothing is placed on ``layer``.
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon, Rectangle

        if layer is not None and layer not in self._layers:
            raise ValueError(
                f"Nothing is placed on layer {layer!r}; this wafer exposes "
                f"{', '.join(self._layers) or 'nothing yet'}."
            )

        _, ax = plt.subplots(figsize=(6, 6)) if ax is None else (ax.figure, ax)
        colors = self.reticle.colors(self._layers)

        def mm(polygon):
            return [(p.x / 1e3, p.y / 1e3) for p in polygon.each_point_hull()]

        wafer, clearance = self._outlines()
        ax.add_patch(Polygon(mm(wafer), fc="0.95", ec="0.6", lw=1.0, label="wafer"))
        ax.add_patch(Polygon(mm(clearance), fill=False, ls="--", ec="0.4", label="clearance"))
        for zone in self.mark_zones:
            ax.add_patch(Polygon(mm(zone), fill=False, hatch="////", ec="0.7", lw=0.5))

        # Alpha carries the dose against the strongest exposure on the same layer.
        strongest = {}
        for _, _, this, (energy, _) in self._placements:
            strongest[this] = max(strongest.get(this, 0.0), energy)

        # Edges after fills, thinning by layer, so coincident exposures stay legible.
        order = {name: i for i, name in enumerate(colors)}
        named = set()
        for fill in (True, False):
            for i, (patch, position, this, (energy, _)) in enumerate(self._placements):
                if layer and this != layer:
                    continue
                (x, y) = [p / 1e3 for p in position]
                (w, h) = [s / 1e3 for s in patch.size]
                corner = (x - w / 2, y - h / 2)
                if fill:
                    alpha = min(1.0, max(0.0, energy / strongest[this])) if strongest[this] else 1.0
                    ax.add_patch(Rectangle(corner, w, h, fc=colors[this], ec="none", alpha=alpha))
                    continue

                collided = self._collides(patch, position, this, skip=i)
                ax.add_patch(
                    Rectangle(
                        corner,
                        w,
                        h,
                        fill=False,
                        lw=max(0.4, 1.4 - 0.3 * order[this]),
                        ec="tab:red" if collided else "0.2",
                    )
                )
                if (x, y) not in named:
                    named.add((x, y))
                    ax.annotate(
                        patch.name,
                        (x, y),
                        ha="center",
                        va="center",
                        fontsize=5,
                        rotation=0 if w >= h else 90,
                    )

        swatches = colors if layer is None else {layer: colors[layer]}
        return _finish(ax, swatches, f"{self.name}{f' -- {layer}' if layer else ''}")

    def write_gds(self, filename):
        """Write the rearrangement to ``filename``."""
        self.component.write_gds(filename)

    def export(self, filename):
        """Write one ASML job per layer, for ``pas_recipe_import`` on the machine.

        Each layer is a separate lithography step, so each gets its own file. The
        multi-layer job they were split from is :attr:`job`, if one file is wanted
        instead. Every file is :attr:`job` with the other layers hidden, so the
        stepping grid, the alignment marks and everything else set on it carry into
        all of them. A layer added to the job directly gets a file of its own too.

        Parameters
        ----------
        filename : str or Path
            Base path, suffixed with the layer each file exposes: ``wafer.txt``
            becomes ``wafer_WG.txt`` beside ``wafer_METAL1.txt``.

        Returns
        -------
        list of Path
            The paths written.
        """
        filename = Path(filename)

        # The diameter lives on a shared Defaults, which another wafer may have moved.
        self.job.defaults.WFR_DIAMETER = self.diameter / 1e3

        layers, images = self.job.LayerList, self.job.ImageList
        if not self._placements:
            warnings.warn(
                f"Wafer {self.name!r} has nothing placed on it; there is no job to write."
            )

        # The job opens with a layer that exposes the alignment marks and prints nothing
        # itself, so every file keeps it, and keeps the images its marks name.
        marks = {mark.Image.ImageID for mark in self.job.Alignment.MarkList if mark.Image}
        written = []
        try:
            for layer in layers[1:]:
                mine = {image.ImageID for image in layer.ImageList} | marks
                self.job.LayerList = [layers[0], layer]
                self.job.ImageList = [image for image in images if image.ImageID in mine]

                path = filename.with_name(f"{filename.stem}_{layer.LayerID}{filename.suffix}")
                self.job.export(str(path), overwrite=True)
                written.append(path)
        finally:
            self.job.LayerList, self.job.ImageList = layers, images
        return written

    def _cell(self, position):
        """The stepping cell a wafer position exposes in, and its offset from that cell's center.

        In ASML's own arithmetic (``Cell.Wafer2Cell``) so that a position on a cell
        boundary lands in the same cell it would there.

        Parameters
        ----------
        position : (float, float)
            Wafer position, in microns.

        Returns
        -------
        index : tuple of int
            Column and row of the stepping cell.
        offset : tuple of float
            Offset of ``position`` from that cell's center, in microns.
        """
        pitch, matrix = self.job.Cell.get_CellSize(), self.job.Cell.get_MatrixShift()
        index = tuple(
            math.floor((position[i] / 1e3 - matrix[i] + pitch[i] / 2) / pitch[i]) for i in (0, 1)
        )
        center = tuple(1e3 * (matrix[i] + pitch[i] * index[i]) for i in (0, 1))
        return index, (position[0] - center[0], position[1] - center[1])

    def _on_wafer(self, position, size):
        """Whether an image of ``size`` centered on ``position`` stays inside the clearance."""
        radius = self.diameter / 2 - self.edge_clearance
        bottom = self.edge_clearance - self._flat()
        corners = [(position[i] - size[i] / 2, position[i] + size[i] / 2) for i in (0, 1)]
        return all(
            math.hypot(x, y) <= radius and y >= bottom for x in corners[0] for y in corners[1]
        )

    def _flat(self):
        """How far below the center the flat runs, in microns; the radius on a notched wafer."""
        radius = self.diameter / 2
        if self.job.defaults.WFR_NOTCH.upper() != "N":
            return radius
        return math.sqrt(max(radius**2 - (1e3 * self.job.defaults.WFR_FLAT_LENGTH / 2) ** 2, 0))

    def _outlines(self):
        """The wafer cut by its flat, and the area inside the clearance, in microns.

        Returns
        -------
        wafer, clearance : kfactory.kdb.DPolygon
            In the stepper's frame.
        """
        outlines = []
        for inset in (0.0, self.edge_clearance):
            radius, flat = self.diameter / 2 - inset, self._flat() - inset
            half = np.arccos(np.clip(flat / radius, -1, 1))
            turn = np.linspace(-np.pi / 2 + half, 3 * np.pi / 2 - half, 721)
            arc = radius * np.column_stack([np.cos(turn), np.sin(turn)])
            outlines.append(kf.kdb.DPolygon([kf.kdb.DPoint(*point) for point in arc]))
        return outlines

    def _stamp(self, patch):
        """The cell :meth:`place` references for ``patch``: its own, or its outline and labels.

        Without :attr:`geometry`, the stamp is the declared image on ``(0, 0)`` with the
        patch's datatype-1 shapes and its texts on every layer flattened into it, built
        once per patch.
        """
        if self.geometry:
            return patch.cell
        if patch.name not in self._stamps:
            stamp = gf.Component(f"{self.name}_{patch.name}_outline")
            size = patch.size[::-1] if patch.angle % 180 else patch.size
            stamp.add_polygon(kf.kdb.DPolygon(kf.kdb.DBox(*size)), Layers.outline)
            layout = stamp.kcl.layout
            for index in layout.layer_indexes() if patch.cell else ():
                shapes = patch.cell.kdb_cell.begin_shapes_rec(index)
                if layout.get_info(index).datatype != 1:
                    shapes.shape_flags = kf.kdb.Shapes.STexts
                stamp.kdb_cell.shapes(index).insert(shapes)
            self._stamps[patch.name] = stamp
        return self._stamps[patch.name]

    def _new_job(self):
        """An empty job carrying this wafer's machine settings and stepping grid."""
        job = self._jobcreator().Job()
        job.defaults.WFR_DIAMETER = self.diameter / 1e3
        job.Cell.set_RoundEdgeClearance(self.edge_clearance / 1e3)
        job.Cell.set_FlatEdgeClearance(self.edge_clearance / 1e3)
        job.Cell.set_CellSize(self._mm(self.reticle.field))
        job.set_comment(f"Reticle {self.reticle.name}", "Written by layout.core.asml", "")
        job.Layer()  # The job opens with an empty first layer, as ASML's own examples do.
        return job

    def _distribute(self, patch, position, layer, setting):
        """Expose ``patch`` at ``position`` on ``layer`` of the job, defining the image it needs.

        The job carries dose and focus per image, so a second setting needs a
        second image, as does a second exposure of one patch in one cell.

        Parameters
        ----------
        position : (float, float)
            Wafer position of the patch center, in microns.
        setting : (float, float)
            Dose and focus of the exposure.
        """
        if layer not in self._layers:
            taken = ["0"] + [one.LayerID for one in self.job.LayerList]
            self._layers[layer] = self.job.Layer(
                LayerID=self._identifier(layer, LAYER_CHARS, taken)
            )
        on = self._layers[layer]

        cell, shift = self._cell(position)
        made = self._images.setdefault((patch.name, layer), [])
        matching = [
            image
            for image in made
            if (on.EnergyList[on.ImageList.index(image)], on.FocusList[on.ImageList.index(image)])
            == setting
        ]
        image = next((image for image in matching if cell not in image.Cells), None)

        if image is None:
            identifier = self._identifier(
                patch.name, IMAGE_CHARS, [image.ImageID for image in self.job.ImageList]
            )
            if matching:
                warnings.warn(
                    f"Patch {patch.name!r} is exposed {len(matching) + 1} times close "
                    f"enough together on {layer!r} that the job needs a separate image "
                    f"for each; this one is {identifier!r}."
                )
            image = self.job.Image(
                identifier,
                self.reticle_id,
                sizeXY=self._mm(patch.size),
                shiftXY=self._mm(patch.shift),
            )
            on.expose_Image(image, Energy=setting[0], Focus=setting[1])
            made.append(image)

        image.distribute(cellCR=list(cell), shiftXY=self._mm(shift))

    def _collides(self, patch, position, layer, skip=None):
        """The patches already exposed on ``layer`` whose image overlaps ``patch`` at ``position``.

        Abutting does not count, and neither does an exposure on another layer:
        layers print one at a time, so only same-layer images can collide.

        Parameters
        ----------
        skip : int, optional
            Index of the placement being asked about, for a caller walking
            exposures that are already recorded.
        """
        return [
            other
            for i, (other, at, this, _) in enumerate(self._placements)
            if i != skip and this == layer and _overlaps(other.size, at, patch.size, position)
        ]

    @staticmethod
    def _mm(xy):
        """A pair of microns as the millimeters the ASML job takes."""
        return [xy[0] / 1e3, xy[1] / 1e3]

    @staticmethod
    def _identifier(name, allowed, taken=()):
        """``name`` as an ASML identifier: upper case, allowed characters only, short, unique.

        Parameters
        ----------
        allowed : str
            Characters kept; any other becomes ``_``.
        taken : iterable of str
            Identifiers already in use, which a numbered suffix avoids.
        """
        base = "".join(c if c in allowed else "_" for c in str(name).upper())[:ID_LENGTH]
        identifier, count = base, 0
        while identifier in taken:
            count += 1
            identifier = base[: ID_LENGTH - len(str(count)) - 1] + f"_{count}"
        if base != str(name).upper():
            warnings.warn(f"{name!r} is not an ASML identifier as it stands; using {identifier!r}.")
        return identifier

    @staticmethod
    def _jobcreator():
        """Import ``ASML_JobCreator``, or raise saying how to put it on the path."""
        try:
            import ASML_JobCreator
        except ImportError as error:
            if error.name != "ASML_JobCreator":
                raise
            ASML_JobCreator = None

        # Its repository root shares the package's name: an empty namespace package.
        if ASML_JobCreator is None or not hasattr(ASML_JobCreator, "Job"):
            checkout = Path(__file__).resolve().parents[4] / "ASML_JobCreator"
            here = f"    conda develop {checkout}\n" if checkout.is_dir() else ""
            raise ImportError(
                "'ASML_JobCreator' is required to build an ASML job but is not importable.\n"
                "It ships no packaging, so put the directory holding its ASML_JobCreator/\n"
                "package -- the repository root -- on the interpreter's path once, with a .pth\n"
                f"file in site-packages, PYTHONPATH, or:\n{here}"
                "Source: https://github.com/demisjohn/ASML_JobCreator"
            )
        return ASML_JobCreator
