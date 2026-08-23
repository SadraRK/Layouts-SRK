"""
ASML reticle Alpha-39 (Code 39) barcode generator for DUV lithography.

Translated from asml_barcode_gen_klayout.py (Tristan Rocheleau, 2023-02-15).
Dimensions match the ASML300 manual specification.
"""
from __future__ import annotations

import warnings

import gdsfactory as gf
from gdsfactory.typings import LayerSpec

from layout.core.text import text

# Barcode specs from ASML300 manual (micrometers)
WB = 450.0     # wide bar width
WS = 450.0     # wide space width
NB = 200.0     # narrow bar width
NS = 200.0     # narrow space width
H = 5000.0     # character height
W_QZ1 = 2000.0  # quiet zone 1 width
W_QZ2 = 8000.0  # quiet zone 2 width (leading)
SPACE = 200.0   # inter-character gap

_BARCODES: dict[str, list[str]] = {
    "a": ["wb", "ns", "nb", "ns", "nb", "ws", "nb", "ns", "wb"],
    "b": ["nb", "ns", "wb", "ns", "nb", "ws", "nb", "ns", "wb"],
    "c": ["wb", "ns", "wb", "ns", "nb", "ws", "nb", "ns", "nb"],
    "d": ["nb", "ns", "nb", "ns", "wb", "ws", "nb", "ns", "wb"],
    "e": ["wb", "ns", "nb", "ns", "wb", "ws", "nb", "ns", "nb"],
    "f": ["nb", "ns", "wb", "ns", "wb", "ws", "nb", "ns", "nb"],
    "g": ["nb", "ns", "nb", "ns", "nb", "ws", "wb", "ns", "wb"],
    "h": ["wb", "ns", "nb", "ns", "nb", "ws", "wb", "ns", "nb"],
    "i": ["nb", "ns", "wb", "ns", "nb", "ws", "wb", "ns", "nb"],
    "j": ["nb", "ns", "nb", "ns", "wb", "ws", "wb", "ns", "nb"],
    "k": ["wb", "ns", "nb", "ns", "nb", "ns", "nb", "ws", "wb"],
    "l": ["nb", "ns", "wb", "ns", "nb", "ns", "nb", "ws", "wb"],
    "m": ["wb", "ns", "wb", "ns", "nb", "ns", "nb", "ws", "nb"],
    "n": ["nb", "ns", "nb", "ns", "wb", "ns", "nb", "ws", "wb"],
    "o": ["wb", "ns", "nb", "ns", "wb", "ns", "nb", "ws", "nb"],
    "p": ["nb", "ns", "wb", "ns", "wb", "ns", "nb", "ws", "nb"],
    "q": ["nb", "ns", "nb", "ns", "nb", "ns", "wb", "ws", "wb"],
    "r": ["wb", "ns", "nb", "ns", "nb", "ns", "wb", "ws", "nb"],
    "s": ["nb", "ns", "wb", "ns", "nb", "ns", "wb", "ws", "nb"],
    "t": ["nb", "ns", "nb", "ns", "wb", "ns", "wb", "ws", "nb"],
    "u": ["wb", "ws", "nb", "ns", "nb", "ns", "nb", "ns", "wb"],
    "v": ["nb", "ws", "wb", "ns", "nb", "ns", "nb", "ns", "wb"],
    "w": ["wb", "ws", "wb", "ns", "nb", "ns", "nb", "ns", "nb"],
    "x": ["nb", "ws", "nb", "ns", "wb", "ns", "nb", "ns", "wb"],
    "y": ["wb", "ws", "nb", "ns", "wb", "ns", "nb", "ns", "nb"],
    "z": ["nb", "ws", "wb", "ns", "wb", "ns", "nb", "ns", "nb"],
    "1": ["wb", "ns", "nb", "ws", "nb", "ns", "nb", "ns", "wb"],
    "2": ["nb", "ns", "wb", "ws", "nb", "ns", "nb", "ns", "wb"],
    "3": ["wb", "ns", "wb", "ws", "nb", "ns", "nb", "ns", "nb"],
    "4": ["nb", "ns", "nb", "ws", "wb", "ns", "nb", "ns", "wb"],
    "5": ["wb", "ns", "nb", "ws", "wb", "ns", "nb", "ns", "nb"],
    "6": ["nb", "ns", "wb", "ws", "wb", "ns", "nb", "ns", "nb"],
    "7": ["nb", "ns", "nb", "ws", "nb", "ns", "wb", "ns", "wb"],
    "8": ["wb", "ns", "nb", "ws", "nb", "ns", "wb", "ns", "nb"],
    "9": ["nb", "ns", "wb", "ws", "nb", "ns", "wb", "ns", "nb"],
    "0": ["nb", "ns", "nb", "ws", "wb", "ns", "wb", "ns", "nb"],
    "-": ["nb", "ws", "nb", "ns", "nb", "ns", "wb", "ns", "wb"],
    ".": ["wb", "ws", "nb", "ns", "nb", "ns", "wb", "ns", "nb"],
    "$": ["nb", "ws", "nb", "ws", "nb", "ws", "nb", "ns", "nb"],
    "/": ["nb", "ws", "nb", "ws", "nb", "ns", "nb", "ws", "nb"],
    "+": ["nb", "ws", "nb", "ns", "nb", "ws", "nb", "ws", "nb"],
    "%": ["nb", "ns", "nb", "ws", "nb", "ws", "nb", "ws", "nb"],
    " ": ["nb", "ws", "wb", "ns", "nb", "ns", "wb", "ns", "nb"],
    "start": ["nb", "ws", "nb", "ns", "wb", "ns", "wb", "ns", "nb"],
}

_WIDTHS = {"wb": WB, "ws": WS, "nb": NB, "ns": NS}

@gf.cell
def asml_barcode(
    label: str = "barcode1",
    layer: LayerSpec = (1, 1),
) -> gf.Component:
    """ASML reticle Alpha-39 (Code 39) barcode.

    Bars are filled rectangles (chrome removed from mask). Includes a text
    label placed 700 um below the barcode bottom edge.

    Parameters
    ----------
    label : str
        Text to encode, at most 12 characters and case-insensitive. Supported:
        a-z, 0-9, ``- . $ / + %`` and space; anything else encodes as ``"."``.
    layer : LayerSpec
        GDS layer for the bars and the text label.
    """
    b = gf.Component()

    if len(label) > 12:
        raise ValueError("ASML barcode text must be at most 12 characters")

    wanted = label.lower()
    label = "".join(ch if ch in _BARCODES else "." for ch in wanted)
    if label != wanted:
        dropped = sorted({ch for ch in wanted if ch not in _BARCODES})
        warnings.warn(
            f"asml_barcode: {dropped} not in the Code 39 set; encoding {label!r} "
            f"instead of {wanted!r}")

    symbols = (
        [_BARCODES["start"]] +
        [_BARCODES[ch] for ch in label] +
        [_BARCODES["start"]]
    )

    x = W_QZ2
    for code in symbols:
        for element in code:
            w = _WIDTHS[element]
            if element in ("wb", "nb"):
                b.add_polygon(
                    [(x, -H / 2), (x + w, -H / 2), (x + w, H / 2), (x, H / 2)],
                    layer=layer,
                )
            x += w
        x += SPACE

    # Text label below barcode, matching original positioning
    text_size = 1000.0  # 1 mm tall
    code_spacing = 6 * NS + 3 * WS + SPACE
    text_x = W_QZ2 + code_spacing * 1.5
    text_y = -(H / 2 + 700.0 + text_size / 2)

    b.add_ref(text(text=label, size=text_size, layer=layer)).move((text_x, text_y))

    return b

