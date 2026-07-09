from pathlib import Path

import gdsfactory as gf
import numpy as np

from layout.core.layers import Layers

_LOGO_DIR = Path(__file__).parent


def _import_logo(filename, width=None, layer=(0, 0), input_layer=None):
    """Import a logo from a GDS file onto ``layer``, optionally rescaling it.

    Parameters
    ----------
    filename : str or pathlib.Path
        GDS file (in this directory) to import.
    width : float, optional
        If given, scale the logo to this total width (um) and center it on the
        origin; otherwise keep the original size and position.
    layer : LayerSpec, optional
        Output layer for the placed polygons.
    input_layer : LayerSpec, optional
        Source layer to read from. If ``None``, reads all layers.

    Returns
    -------
    gdsfactory.Component
        Component holding the logo polygons on ``layer``.
    """
    c = gf.Component()

    logo = gf.import_gds(_LOGO_DIR / filename)

    layers = None if input_layer is None else [input_layer]
    polygons = [
        points
        for layer_points in logo.get_polygons_points(by="tuple", layers=layers).values()
        for points in layer_points
    ]

    if width is not None:
        xs = np.concatenate([p[:, 0] for p in polygons])
        ys = np.concatenate([p[:, 1] for p in polygons])
        center = [(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2]
        scale = width / (xs.max() - xs.min())
        polygons = [(p - center) * scale for p in polygons]

    for p in polygons:
        c.add_polygon(p, layer=layer)

    return c


@gf.cell
def get_cal(width=100, layer=Layers.gold1):
    return _import_logo("cal.gds", layer=layer, width=width)


@gf.cell
def get_mj(width=None, layer=Layers.wg):
    return _import_logo("mj.gds", layer=layer, width=width)
