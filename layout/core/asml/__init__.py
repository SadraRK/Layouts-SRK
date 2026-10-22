"""
ASML DUV stepper reticles: assembling one, reading it back, stepping it over a wafer.

:class:`~layout.core.asml.reticle.Reticle` is the named patches of one assembled plate,
built by :meth:`~layout.core.asml.reticle.Reticle.write_gds` or read back by
:meth:`~layout.core.asml.reticle.Reticle.from_gds`; sizes and positions are microns.
:class:`~layout.core.asml.wafer.Wafer` steps those patches across a wafer as an
``ASML_JobCreator`` job with a GDS of the same exposures beside it; positions are microns
too, converted to millimeters at the ASML job boundary.
"""

from layout.core.asml.barcode import asml_barcode, code39
from layout.core.asml.reticle import (
    ASML_SHAPE_PATTERN,
    FIDUCIALS,
    FIELD_SHAPE,
    MARGIN,
    REDUCTION,
    TOP_CELL,
    Patch,
    Reticle,
)
from layout.core.asml.wafer import Wafer

#: The classes, the barcode, and the constants that appear in a public signature or
#: state a fact about the machine. Everything else is reached through its own module.
__all__ = [
    "ASML_SHAPE_PATTERN",
    "FIDUCIALS",
    "FIELD_SHAPE",
    "MARGIN",
    "REDUCTION",
    "TOP_CELL",
    "Patch",
    "Reticle",
    "Wafer",
    "asml_barcode",
    "code39",
]
