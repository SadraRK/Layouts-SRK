"""
Shared infrastructure imported by every other ``layout`` subpackage.

Importing this package installs the port helper methods (``extend``, ``bend_*``,
``flipped``, ...) onto ``gf.Port`` -- see :mod:`layout.core.ports`. ``ROOT`` and ``GDS``
are the repository root and the tape-out mask directory beneath it, and
:func:`start_tapeout` opens every tape-out script and :func:`load_tapeout` imports
another script's mask from ``GDS``.
"""

import warnings
from pathlib import Path

import gdsfactory as gf
from kfactory import kdb

from layout.core.layers import Layers
from layout.core.ports import install as _install_port_methods

_install_port_methods()

#: Repository root -- the parent of the ``layout`` package.
ROOT = Path(__file__).resolve().parents[2]

#: Where tape-out masks are written and re-imported across scripts.
GDS = ROOT / "gds"


def start_tapeout(file):
    """Activate the generic PDK and return the tape-out name, the stem of ``file``."""
    gf.gpdk.PDK.activate()
    return Path(file).stem


def load_tapeout(name, shape=None):
    """Import a tape-out mask, or a labeled placeholder when it has not been written yet.

    Parameters
    ----------
    name : str or Path
        Mask name (``"2608_loss"``), file name (``"2608_loss.gds"``), or path. Names
        without a directory resolve in ``GDS``.
    shape : (float, float) or None
        Size of the centered ``Layers.outline`` rectangle drawn in the placeholder, in
        microns; ``None`` draws only the label.

    Returns
    -------
    gf.Component
        The imported mask -- geometry and hierarchy, without ports or kfactory metadata --
        its anonymous ``Unnamed_N`` cells prefixed with the mask name, or a placeholder
        carrying the mask name as a label at the origin.
    """
    path = Path(name)
    if path.suffix != ".gds":
        path = path.with_name(path.name + ".gds")
    if path.parent == Path("."):
        path = GDS / path
    if not path.exists():
        warnings.warn(f"{path} not found; drawing a placeholder.", stacklevel=2)
        c = gf.Component()
        c.add_label(path.stem, position=(0, 0), layer=Layers.label)
        if shape is not None:
            c.add_ref(gf.components.rectangle(size=shape, centered=True, layer=Layers.outline))
        return c

    # Geometry only: kfactory metadata from older versions names enclosures inconsistently.
    source = kdb.Layout()
    source.read(str(path))
    top = source.top_cell()
    c = gf.Component()
    c.kdb_cell.copy_tree(top)
    c.name = top.name

    # Prefix anonymous cells, else they collide with cells generated later and klayout refuses to write.
    prefix = path.stem.replace(".", "_")
    for i in c.called_cells():
        cell = c.kcl.layout.cell(i)
        if cell.name.startswith("Unnamed_"):
            cell.name = f"{prefix}_{cell.name}"
    return c
