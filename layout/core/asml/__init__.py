"""
Making ASML masks.
"""
from pathlib import Path

import gdsfactory as gf
import kfactory as kf

from layout.core.asml.barcode import asml_barcode

template = Path(__file__).parent / "2025_ucb_asml_template_external.gds"

ASML_SHAPE_PATTERN = (27400., 22000.)
ASML_SHAPE_RETICLE = (ASML_SHAPE_PATTERN[0] * 4, ASML_SHAPE_PATTERN[1] * 4)

CRESCENT_POSITION_PATTERN_TOPLEFT = (11.9e3, -2.5e3)
CRESCENT_POSITION_RETICLE = (
    -ASML_SHAPE_RETICLE[1] / 2 + CRESCENT_POSITION_PATTERN_TOPLEFT[0] * 4,
    +ASML_SHAPE_RETICLE[0] / 2 + CRESCENT_POSITION_PATTERN_TOPLEFT[1] * 4
)

def save_asml_mask(component, filename, name="ASML", compile=False):
    """
    Save a component as an ASML mask GDS file.
    """
    layer = (4,0)

    cell_name = name + ("_compiled" if compile else "")
    mask = gf.Component(cell_name)
    mask.add_ref(component)

    # Scale real pattern by 4x if we're compiling
    if compile:
        mask.rotate(-90)
        mask.flatten(merge=False)
        mask.remap_layers({
            l : layer for l in mask.layers
        })
        mask.transform(kf.kdb.DCplxTrans(4.0, 0.0, False, 0.0, 0.0))

    fid = gf.Component(cell_name + "_fiducials")

    # Barcode shift.
    RETICLE_X = 69000.0   # um
    RETICLE_Y = 53300.0   # um
    RETICLE_ROT = 270

    # Add barcode
    bar = fid.add_ref(asml_barcode(name, layer=layer))
    bar.rotate(RETICLE_ROT)
    bar.move((RETICLE_X, RETICLE_Y))

    # Add text opposite of the barcode.
    big_text_x = RETICLE_X + 800*4
    big_text_y = RETICLE_Y - 4000*4
    big_text_h = 6000

    # Split on the first separator, so no character is dropped.
    head, _, tail = name.replace("-", "_").partition("_")

    text = fid.add_ref(gf.components.text(text=head, size=big_text_h, layer=layer, justify="center"))
    text.rotate(RETICLE_ROT)
    text.move((-big_text_x, big_text_y))

    text = fid.add_ref(gf.components.text(text=tail, size=big_text_h, layer=layer, justify="center"))
    text.rotate(RETICLE_ROT)
    text.move((-big_text_x, -big_text_y))

    # Add a warning ring around the ASML defect
    fid.add_ref(gf.components.ring(radius=700*4, width=10, layer=(4,0))).move(CRESCENT_POSITION_RETICLE)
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
        fid.rotate(90)
        fid.transform(kf.kdb.DCplxTrans(.25, 0.0, False, 0.0, 0.0))

    mask.add_ref(fid)

    mask.write_gds(filename)