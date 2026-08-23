"""
Collaborator logos, vendored as ``.gds`` files beside this module.

One ``get_*`` wrapper per file (`get_cal`, `get_mj`, `get_alp`, `get_harq`,
`get_ionq`); each recolours the imported polygons onto a chosen ``layer`` and
optionally rescales the logo to a target ``width``. A multi-layer logo takes a
``{input_layer: output_layer}`` dict instead of a single layer.
"""
from pathlib import Path

import gdsfactory as gf
import numpy as np

from layout.core.layers import Layers

_LOGO_DIR = Path(__file__).parent


def _import_logo(filename, width=None, layer=Layers.wg):
    """Import a logo from a GDS file onto ``layer``, optionally rescaling it.

    Parameters
    ----------
    filename : str or pathlib.Path
        GDS file (in this directory) to import.
    width : float, optional
        If given, scale the logo to this total width (um) and center it on the
        origin; otherwise keep the original size and position.
    layer : LayerSpec, dict(LayerSpec, LayerSpec)
        Output layer for the placed polygons.
        If a dict, maps input layers to output layers;
        otherwise, all input layers are mapped to the given layer.

    Returns
    -------
    gdsfactory.Component
        Component holding the logo polygons on ``layer``.
    """
    c = gf.Component()

    logo = gf.import_gds(_LOGO_DIR / filename, cellname=None, rename_duplicated_cells=True)

    # Deal with centering
    all_polygons = [
        points
        for layer_points in logo.get_polygons_points(by="tuple", layers=None).values()
        for points in layer_points
    ]
    xs = np.concatenate([p[:, 0] for p in all_polygons])
    ys = np.concatenate([p[:, 1] for p in all_polygons])

    center = [(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2]

    if width is not None:
        scale = width / (xs.max() - xs.min())
    else:
        scale = 1.0

    if not isinstance(layer, dict):
        layer = {None: layer}

    for input_layer, output_layer in layer.items():
        if input_layer is None:
            layers = None
        elif isinstance(input_layer, list):
            layers = input_layer
        else:
            layers = [input_layer]

        polygons = [
            points
            for layer_points in logo.get_polygons_points(by="tuple", layers=layers).values()
            for points in layer_points
        ]

        polygons = [(p - center) * scale for p in polygons]

        for p in polygons:
            c.add_polygon(p, layer=output_layer)

    return c


@gf.cell
def get_cal(width=100, layer=Layers.metal1):
    """Cal (Berkeley) logo, from ``cal.gds``."""
    return _import_logo("cal.gds", layer=layer, width=width)

@gf.cell
def get_mj(width=None, layer=Layers.wg):
    """MJ group logo, from ``mj.gds``."""
    return _import_logo("mj.gds", layer=layer, width=width)

@gf.cell
def get_alp(width=None, layer=Layers.wg):
    """Alp group logo, from ``alp.gds``."""
    return _import_logo("alp.gds", layer=layer, width=width)

@gf.cell
def get_harq(width=None, layer=None):
    """HARQ logo, from ``harq.gds``; its two source layers default to metal and waveguide."""
    if layer is None:
        layer = {(1,0):Layers.metal1, (2,0):Layers.wg}
    return _import_logo("harq.gds", layer=layer, width=width)

@gf.cell
def get_ionq(width=None, layer=None):
    """IonQ logo, from ``ionq.gds``; only its ``(1, 0)`` polygons are drawn."""
    if layer is None:
        layer = Layers.wg
    layer = {(1,0):layer}
    return _import_logo("ionq.gds", layer=layer, width=width)
