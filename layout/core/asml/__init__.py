"""
Assembling a DUV stepper reticle for the ASML300.

`asml_metadata` wraps one pattern so its name, layer and size travel with the
geometry; `save_asml_mask` lays the patterns out on the reticle plate together
with the Code-39 barcode (`layout.core.asml.barcode`), the big human-readable
name, a ring around the crescent defect, and the nanolab's own template GDS.

Two coordinate frames are in play and differ by the stepper's 4x reduction: the
*pattern* frame is what prints on the wafer, the *reticle* frame is what the
mask shop writes. They are also rotated 90 degrees with respect to each other,
which is why the reticle-frame constants below cross the shape's two axes.
"""
import warnings
import numpy as np
from pathlib import Path

import gdsfactory as gf
import kfactory as kf

from layout.core.asml.barcode import asml_barcode
from layout.core.text import text
from layout.core.layers import Layers

template = Path(__file__).parent / "2025_ucb_asml_template_external.gds"

# Largest field the stepper prints in one exposure, um.
ASML_SHAPE_PATTERN = (27400., 22000.)
# The same field on the reticle plate, at 4x.
ASML_SHAPE_RETICLE = (ASML_SHAPE_PATTERN[0] * 4, ASML_SHAPE_PATTERN[1] * 4)

# Crescent-shaped defect on the plate; keep patterns clear of it.
CRESCENT_POSITION_PATTERN_TOPLEFT = (11.9e3, -2.5e3)
CRESCENT_POSITION_RETICLE = (
    -ASML_SHAPE_RETICLE[1] / 2 + CRESCENT_POSITION_PATTERN_TOPLEFT[0] * 4,
    +ASML_SHAPE_RETICLE[0] / 2 + CRESCENT_POSITION_PATTERN_TOPLEFT[1] * 4
)

# @gf.cell
def asml_metadata(component, name, layer=Layers.wg, shrink=(0,0)):
    """
    Extract one layer of a pattern into a cell whose *name* carries its metadata.

    The returned cell holds the extracted geometry, its labels, an outline
    rectangle on ``(0, 0)`` and a ``(0, 1)`` label, all named
    ``{name}__layer={layer}__width={w}__height={h}`` — so a reticle assembled
    from these cells is self-describing when read back in KLayout.

    Parameters
    ----------
    component : gdsfactory.Component or tuple(float, float)
        Component to add metadata to, or a tuple of (width, height) if no component is provided.
    name : str
        Name of the component.
    layer : LayerSpec OR set of LayerSpec
        Layer(s) to extract; the first is the one stamped into the name.
    shrink : tuple(float, float)
        Amount to shrink the bounding box by in the x and y directions (um).
    """
    # Parse layer.
    if isinstance(layer, set):
        layer = list(layer)
    else:
        layer = [layer]

    # Sizes off the 500 um step grid do not tile the reticle cleanly.
    real = True
    if hasattr(component, "bbox"):
        bbox = component.bbox()
        width = bbox.width()
        height = bbox.height()
        if not (np.isclose(width, np.round(width/500.)*500) and np.isclose(height, np.round(height/500.)*500)):
            warnings.warn(f"Component {component.name} has size ({width}, {height}) which is not an integer multiple of 500 um. This may cause issues with ASML mask generation.")
    else:
        width, height = component
        real = False

    width -= shrink[0]
    height -= shrink[1]

    # Create a new component with the metadata as its name.
    string = f"{name}\nlayer={layer[0]}\nwidth={int(width)}\nheight={int(height)}"
    c = gf.Component(string.replace(" ", "_").replace("\n", "__"))

    if real:
        c.add_ref(component.extract(layers=layer))

        for lay in layer:
            for option in [1,2]:
                label_layer = (lay[0], option)
                for label in component.get_labels(layer=label_layer):
                    c.add_label(
                        text=label.string,
                        position=(label.x, label.y),
                        layer=label_layer,
                    )

    c.add_label(
        text=string,
        position=(0, 0),
        layer=(0,1),
    )
    c.add_ref(
        gf.components.rectangle(
            size=(width, height),
            centered=True,
            layer=(0, 0),
        )
    )

    return c

def save_asml_mask(component, filename, name="ASML", compile=False, rotate=False, ignore_layers=[(0,0), (0,1)]):
    """
    Write *component* to *filename* as a reticle, framed by the ASML fiducials.

    The fiducials — Code-39 barcode, the name split across two lines of large
    text opposite it, a ring marking the crescent defect, and the nanolab's
    template GDS — are drawn once at reticle scale. ``compile`` then chooses
    which of the two frames the file lands in:

    ``compile=False``
        The design view. The pattern keeps its 1x size, every layer and every
        label; the fiducials are shrunk 4x to sit around it.
    ``compile=True``
        What the mask shop is sent. The pattern is flattened, stripped to
        purpose-0 geometry, remapped onto a single layer and blown up 4x to
        meet the fiducials.

    ``rotate`` puts a quarter turn between pattern and fiducials, applied to
    whichever of the two is being rescaled.

    Parameters
    ----------
    name : str
        Reticle name; barcoded, and split on its first ``-``/``_`` into the two
        lines of large text. Also renames *component* in place.
    ignore_layers : list of Layer
        Layers dropped before compiling — by default the outline and metadata
        label that :func:`asml_metadata` adds.
    """
    layer = (4,0)

    cell_name = name + ("_compiled" if compile else "")
    mask = gf.Component("ASML_TOP")
    component.name = cell_name
    mask.add_ref(component)

    # Scale real pattern by 4x if we're compiling
    if compile:
        if rotate:
            mask.rotate(-90)
        mask.flatten(merge=False)
        mask.remove_layers(ignore_layers)
        mask.remove_layers([lay for lay in mask.layers if lay[1] != 0])
        mask.labels = []
        mask.remap_layers({
            lay : layer for lay in mask.layers
        })
        mask.transform(kf.kdb.DCplxTrans(4.0, 0.0, False, 0.0, 0.0))

    fid = gf.Component(cell_name + "_fiducials")

    # Barcode corner, in reticle coordinates.
    RETICLE_X = 69000.0   # um
    RETICLE_Y = 53300.0   # um
    RETICLE_ROT = 270

    # Add barcode
    bar = fid.add_ref(asml_barcode(name, layer=layer))
    bar.rotate(RETICLE_ROT)
    bar.move((RETICLE_X, RETICLE_Y))

    # Add text opposite of the barcode.
    big_text_x = RETICLE_X + (475+650)*4
    big_text_y = RETICLE_Y - (4000-50)*4
    big_text_h = 6800

    # Split on the first separator, so no character is dropped.
    head, _, tail = name.replace("-", "_").partition("_")

    text1 = fid.add_ref(text(text=head, size=big_text_h, layer=layer, justify="center"))
    text1.rotate(RETICLE_ROT)
    text1.move((-big_text_x, big_text_y))

    text2 = fid.add_ref(text(text=tail, size=big_text_h, layer=layer, justify="center"))
    text2.rotate(RETICLE_ROT)
    text2.move((-big_text_x, -big_text_y))

    # Add a warning ring around the ASML defect
    fid.add_ref(gf.components.ring(radius=495*4, width=40, layer=(4,0))).move(CRESCENT_POSITION_RETICLE)
    if not compile:
        fid.add_label("Crescent Defect", position=(CRESCENT_POSITION_RETICLE[0], CRESCENT_POSITION_RETICLE[1]), layer=(4,1))

    # Add the pattern provided by the nanolab.
    if not template.exists():
        raise FileNotFoundError(
            f"save_asml_mask: nanolab template GDS not found at {template}; "
            "*.gds files are git-ignored, so it must be placed there by hand "
            "(see the .gitignore exception)"
        )
    fid.add_ref(gf.import_gds(template)).move((0, 0))

    # Rotate and scale fiducials if not compiling, to match pattern dimensions.
    if not compile:
        if rotate:
            fid.rotate(90)
        fid.transform(kf.kdb.DCplxTrans(.25, 0.0, False, 0.0, 0.0))

    mask.add_ref(fid)

    mask.write_gds(filename)