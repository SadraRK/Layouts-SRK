"""
Machine-readable QR fiducials, drawn one :func:`pixel` per QR module.

A code stamps its own physical scale into its payload: :func:`get_coordinate_qrcode_data`
writes a ``d=??`` field, and :func:`qrcode` replaces the ``??`` with the matrix dimension
it settles on, iterating because a longer payload can bump the QR version. Together
with ``s=`` (the pixel pitch in microns) that lets a reader recover the drawn size of the
code from the code itself, and so calibrate a camera against the chip.

:func:`qrcode_array` tiles a chip with them, skipping any position whose bounding box
would land on existing geometry.
"""

import hashlib

import gdsfactory as gf
import numpy as np
import tqdm
from gdsfactory import logger
from gdsfactory.name import clean_name, get_name_short
from kfactory import kdb

from layout.core.layers import Layers
from layout.core.layers import layer as resolve_layer

# Serial number stamped into each payload as ``n=``; counts up over the process.
qr_counter = 0


@gf.cell
def pixel(size: int = 1, layer=Layers.wg, pixel_type: str = "square") -> gf.Component:
    """One QR module, centered on the origin.

    Parameters
    ----------
    size : float
        Module side, in microns.
    pixel_type : str
        ``"square"`` fills the module solid; ``"lines"`` strokes it with
        horizontal bars and ``"hatch"`` crosses those with vertical ones,
        keeping a large filled area off the etch layers.
    """
    c = gf.Component()

    if pixel_type == "square":
        a = size / 2
        c.add_polygon([(a, a), (a, -a), (-a, -a), (-a, a)], layer)
    elif pixel_type == "lines" or pixel_type == "hatch":
        line_width = size / 10.0
        spacing = size / 3.0 - line_width
        num_lines = int(size / (line_width + spacing))
        for i in range(num_lines):
            y = (i - (num_lines - 1) / 2.0) * (line_width + spacing)
            c.add_polygon(
                [
                    (-size / 2, y - line_width / 2),
                    (-size / 2, y + line_width / 2),
                    (size / 2, y + line_width / 2),
                    (size / 2, y - line_width / 2),
                ],
                layer,
            )
            if pixel_type == "hatch":
                c.add_polygon(
                    [
                        (y - line_width / 2, -size / 2),
                        (y + line_width / 2, -size / 2),
                        (y + line_width / 2, size / 2),
                        (y - line_width / 2, size / 2),
                    ],
                    layer,
                )
    else:
        raise ValueError(
            f"pixel: pixel_type must be 'square', 'lines' or 'hatch', got {pixel_type!r}"
        )

    return c


@gf.cell(set_name=False)
def qrcode(
    data: str = "mask01",
    scale: float = 5,
    layer=Layers.wg,
    pixel_type: str | None = None,
    protection_layer=None,
) -> gf.Component:
    """QR code encoding ``data`` (error-correction level H), one :func:`pixel` per module.

    Parameters
    ----------
    data : str
        String to encode. A ``"??"`` placeholder is replaced by the matrix
        dimension (see :func:`get_coordinate_qrcode_data`), so a reader can
        recover the physical scale from the payload.
    scale : float
        Pixel pitch, in microns.
    layer : LayerSpec
        Layer to draw the pixels on.
    pixel_type : str, optional
        ``"square"``, ``"lines"`` or ``"hatch"`` (see :func:`pixel`); ``None`` picks
        a default by ``layer``, falling back to ``"square"``.
    """
    import qrcode as qr

    pixel_type_default = {
        resolve_layer(name): kind
        for name, kind in [
            ("label", "hatch"),  # ebeam
            ("wg", "hatch"),  # ebeam
            ("metal1", "square"),
            ("metal2", "square"),
            ("poleelectrode", "square"),
        ]
    }
    if pixel_type is None:
        pixel_type = pixel_type_default.get(resolve_layer(layer), "square")

    pix = pixel(size=scale, layer=layer, pixel_type=pixel_type)

    # The "??" placeholder carries the matrix dimension inside the data.
    N = 0
    stamped = data
    for _ in range(3):
        q = qr.QRCode(border=0, error_correction=qr.constants.ERROR_CORRECT_H)
        q.add_data(stamped)
        matrix = q.get_matrix()
        if len(matrix) == N:
            break
        N = len(matrix)
        stamped = data.replace("??", f"{N:02d}")
    else:
        logger.warning("qrcode: data string length did not converge.")

    # A readable name, kept unique by a hash of the raw arguments clean_name may strip.
    key = f"qrcode_{data}_{scale}_{resolve_layer(layer)}_{pixel_type}_{protection_layer}"
    digest = hashlib.md5(key.encode()).hexdigest()[:8]
    c = gf.Component(get_name_short(f"{clean_name(key)}_{digest}"))
    N = float(len(matrix))
    M = float(len(matrix[0]))

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value:
                c.add_ref(pix).move(((i - N / 2 + 0.5) * scale, (j - M / 2 + 0.5) * scale))

    if protection_layer is not None:
        c.add_ref(
            gf.components.rectangle(
                size=(scale * (N + 4), scale * (M + 4)), centered=True, layer=protection_layer
            )
        )

    c.add_label(
        text=f"__qr__\n{stamped}",
        layer=(resolve_layer(layer)[0], 1),
        position=(0, 0),
    )

    return c


def get_coordinate_qrcode_data(
    scale: int = 5,
    pattern_name: str = "TODO",
):
    """Payload for one coordinate fiducial, one field per line.

    The fields are the pattern name, serial ``n=``, pitch ``s=``, dimension
    placeholder ``d=??`` and format ``v=``. Each call advances the module-level
    ``qr_counter``, so ``n=`` is unique within a build and a reader can index back
    into the GDS labels for the position.

    Parameters
    ----------
    scale : float
        Pixel pitch written as ``s=``, in microns.
    pattern_name : str
        First line of the payload.
    """
    version = 3

    delim = "\n"

    global qr_counter
    qr_counter += 1

    return f"{pattern_name}{delim}n={qr_counter}{delim}s={scale}{delim}d=??{delim}v={version}"


def add_coordinate_qrcode(
    component: gf.Component,
    coordinate: tuple[float, float] = (0, 0),
    pattern_name: str = "unnamed_pattern",
    **kwargs,
):
    """Add a QR code carrying the coordinate data to ``component``.

    Parameters
    ----------
    component : gf.Component
        Parent the QR code is referenced into.
    coordinate : (float, float)
        Where the QR code lands, in microns.
    pattern_name : str
        Encoded into the QR data.
    **kwargs
        Forwarded to :func:`qrcode` (``scale``, ``layer``, ``pixel_type``).
    """
    string = get_coordinate_qrcode_data(
        scale=kwargs.get("scale", 5),
        pattern_name=pattern_name,
    )

    component.add_ref(qrcode(data=string, **kwargs)).move(coordinate)


def qrcode_array(
    array_shape: tuple[int, int] | None = (5, 5),
    array_pitch: tuple[float, float] = (5e3, 5e3),
    array_offset: tuple[float, float] | None = None,
    pattern_name: str = "unnamed_pattern",
    component: gf.Component | None = None,
    avoid_layers=None,
    outline=False,
    **kwargs,
):
    """Array of QR codes, skipping any placement that overlaps ``component``'s geometry.

    Not a ``@gf.cell``: every call stamps fresh serials, so the cell is named by hand. The
    bottom-right site of an array at least two wide and two tall is left empty, so the array's
    orientation reads from above.

    Parameters
    ----------
    array_shape : tuple[int, int], optional
        (nx, ny) of the array; ``None`` with a ``component`` fills its extent at
        ``array_pitch``.
    array_pitch : tuple[float, float]
        (x, y) spacing, in microns.
    array_offset : tuple[float, float], optional
        Center of the array, in microns; defaults to ``component``'s bbox center, else the origin.
    pattern_name : str
        Encoded into the QR data.
    component : gf.Component, optional
        Existing geometry to avoid overlapping; required when ``array_shape`` is left
        as ``None``.
    avoid_layers : LayerSpecs, optional
        Layers of *component* a QR code may not overlap; ``None`` avoids all of them.
    outline : bool, optional
        If ``True``, only draw QRs on the edges of the array.
    **kwargs
        Forwarded to :func:`qrcode` (``scale``, ``layer``, ``pixel_type``).
    """
    name = get_name_short(clean_name(f"qrcode_array_{pattern_name}_{qr_counter}"))
    c = gf.Component(name)

    can_place_here = None

    if component is not None:
        if avoid_layers is None:
            layers = list(component.layers)
        else:
            # Compare through layer(), since either side may be a name, tuple or member.
            wanted = {resolve_layer(lay) for lay in avoid_layers}
            layers = [lay for lay in component.layers if resolve_layer(lay) in wanted]
        geometry = component.get_polygons(
            merge=False,
            layers=layers,
        )

        # Cover and center on the component; n positions span (n-1)*pitch, hence the +1.
        bb = component.dbbox()
        if array_shape is None:
            array_shape = (
                int(np.ceil((bb.right - bb.left) / array_pitch[0])) + 1,
                int(np.ceil((bb.top - bb.bottom) / array_pitch[1])) + 1,
            )
        if array_offset is None:
            array_offset = ((bb.left + bb.right) / 2, (bb.bottom + bb.top) / 2)

        # Get the size of a single QR code
        qr = qrcode(
            data=get_coordinate_qrcode_data(
                scale=kwargs.get("scale", 5),
                pattern_name=pattern_name,
            ),
            **kwargs,
        )

        qr_bbox = qr.dbbox()  # um, centered on origin
        dbu = component.kcl.dbu

        # Merge all geometry-to-avoid into a single region (database units).
        avoid_region = kdb.Region()
        for _layer, polys in geometry.items():
            for poly in polys:
                avoid_region.insert(poly)
        avoid_region.merge()

        def can_place_here(
            coordinate,
            avoid_region=avoid_region,
            qr_bbox=qr_bbox,
            dbu=dbu,
        ):
            box = kdb.Box(
                round((qr_bbox.left + coordinate[0]) / dbu),
                round((qr_bbox.bottom + coordinate[1]) / dbu),
                round((qr_bbox.right + coordinate[0]) / dbu),
                round((qr_bbox.top + coordinate[1]) / dbu),
            )
            # No overlap implies safe to place.
            return (avoid_region & kdb.Region(box)).is_empty()

    if array_shape is None:
        raise ValueError("qrcode_array: array_shape must be provided if component is not provided")
    if array_offset is None:
        array_offset = (0.0, 0.0)

    # Site offsets in pitch units, centered on the array, top row first.
    XX = np.arange(float(array_shape[0]))
    XX -= np.mean(XX)
    YY = np.arange(float(array_shape[1]))
    YY -= np.mean(YY)
    YY = np.flip(YY)

    if outline:
        if array_shape[0] <= 1 or array_shape[1] <= 1:
            raise ValueError("outline=True requires array_shape > 1")

        XXX = np.concatenate(
            [
                XX,
                np.full(YY[1:-1].shape, XX[0]),
                np.full(YY[1:-1].shape, XX[-1]),
                XX,
            ]
        )
        YYY = np.concatenate(
            [
                np.full(XX.shape, YY[0]),
                YY[1:-1],
                YY[1:-1],
                np.full(XX.shape, YY[-1]),
            ]
        )

        XX = XXX
        YY = YYY
    else:
        XXX, YYY = np.meshgrid(XX, YY)
        XX = XXX.flatten()
        YY = YYY.flatten()

    # Remove last QR code from the array to make the orientation easier to recognize from above.
    if not (array_shape[0] <= 1 or array_shape[1] <= 1):
        XX = XX[:-1]
        YY = YY[:-1]

    # Actually place the QRs.
    placed = 0
    for xx, yy in tqdm.tqdm(zip(XX, YY), total=len(XX), desc="Placing QR codes"):
        coordinate = (xx * array_pitch[0] + array_offset[0], yy * array_pitch[1] + array_offset[1])

        if can_place_here is None or can_place_here(coordinate):
            add_coordinate_qrcode(
                c,
                coordinate,
                pattern_name=pattern_name,
                **kwargs,
            )
            placed += 1

    extent = ((array_shape[0] - 1) * array_pitch[0], (array_shape[1] - 1) * array_pitch[1])
    logger.info("Placed {} QR codes on a {} grid spanning {} um", placed, array_shape, extent)

    return c
