import time
import base64

import gdsfactory as gf

import numpy as np
import tqdm
from kfactory import kdb

from layout.core.layers import Layers


@gf.cell
def pixel(size: int = 1, layer = Layers.wg, pixel_type: str = "square") -> gf.Component:
    c = gf.Component()

    if pixel_type == "square":
        a = size/2
        c.add_polygon([(a, a), (a, -a), (-a, -a), (-a, a)], layer)
    elif pixel_type == "lines":
        line_width = size/6.
        spacing = line_width
        num_lines = int(size / (line_width + spacing))
        for i in range(num_lines):
            y = (i - (num_lines-1)/2.) * (line_width + spacing)
            c.add_polygon(
                [
                    (-size / 2, y - line_width / 2),
                    (-size / 2, y + line_width / 2),
                    (size / 2, y + line_width / 2),
                    (size / 2, y - line_width / 2)],
                layer
            )

    return c



def qrcode(
    data: str = "mask01",
    psize: int = 1,
    layer=Layers.wg,
    pixel_type=None
) -> gf.Component:
    """Returns QRCode.

    Args:
        data: string to encode.
        psize: pixel size.
        layer: layer to use.
    """
    pixel_type_default = {
        Layers.label: "lines",
        Layers.wg: "lines",
        Layers.gold1: "square",
        Layers.gold2: "square",
        Layers.poleelectrode: "square",
    }

    if not layer in pixel_type_default:
        # raise ValueError(f"layer {layer} not in pixel_type_default {pixel_type_default.keys()}")
        # print(f"layer {layer} not in pixel_type_default {pixel_type_default.keys()}")
       pixel_type = "square"

    if pixel_type is None:
        pixel_type = pixel_type_default[layer]

    import qrcode as qr

    pix = pixel(size=psize, layer=layer, pixel_type=pixel_type)

    compressed_data = base64.urlsafe_b64encode(data.encode()).decode()

    q = qr.QRCode(border=0, error_correction=qr.constants.ERROR_CORRECT_H)
    q.add_data(compressed_data) #, optimize=0)
    matrix = q.get_matrix()
    N = len(matrix)
    # print(data)
    data = data.replace("??", f"{N:02d}")
    # print(data)

    q = qr.QRCode(border=0, error_correction=qr.constants.ERROR_CORRECT_H)
    q.add_data(data) #, optimize=0)
    matrix = q.get_matrix()

    name = "qr_" + data
    for c in ":*?<>|+=":
        name = name.replace(c, "_")

    c = gf.Component(name)
    N = float(len(matrix))
    M = float(len(matrix[0]))

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value:
                c.add_ref(pix).move(((i - N/2 + .5) * psize, (j - M/2 + .5) * psize))

    # c.flatten()
    c.add_label(
        text=f"__qr__\n{compressed_data}\n{data}",
        layer=(layer[0], 1),
        # anchor="sw",
        position=(0,0)
    )

    return c


def get_coordinate_qrcode_data(
    coordinate: tuple[float, float] = (0, 0),
    scale: int = 5,
    pattern_name: str = "TODO",
):
    version = 2

    delim = "\n"

    return (
        f"{pattern_name}{delim}"
        f"x={int(coordinate[0]):+09d}{delim}"
        f"y={int(coordinate[1]):+09d}{delim}"
        f"s={scale}{delim}"
        f"d=??{delim}"
        f"v={version}"
    )



def add_coordinate_qrcode(
    parent: gf.Component,
    coordinate: tuple[float, float] = (0, 0),
    scale: int = 5,
    pattern_name: str = "TODO",
    layer=Layers.label,
):
    coordinate = (int(coordinate[0]), int(coordinate[1]))

    string = get_coordinate_qrcode_data(
        coordinate=coordinate,
        scale=scale,
        pattern_name=pattern_name,
    )

    parent.add_ref(
        qrcode(
            data=string,
            psize=scale,
            layer=layer,
            pixel_type=None,
        )
    ).move(coordinate)

    # parent.add_label(
    #     text=f"__qr__{delim}{string}",
    #     layer=(layer[0], 1),
    #     # anchor="sw",
    #     position=(coordinate[0], coordinate[1])
    # )

    # parent.add_label(
    #     text=f"__qr__\nx={int(coordinate[0])}\ny={int(coordinate[1])}",
    #     layer=(layer[0], 2),
    #     anchor="sw",
    #     position=(coordinate[0], coordinate[1])
    # )


@gf.cell
def qrcode_array(
    array_shape: tuple[int, int] | None = (5, 5),
    array_pitch: tuple[float, float] = (5e3, 5e3),
    array_offset: tuple[float, float] = (0, 0),
    scale: int = 5,
    pattern_name: str = "unnamed_pattern",
    layer=Layers.label,
    component: gf.Component | None = None,
    avoid_layers=None,
):
    """
    Makes an array of QR codes with coordinates.
    The QR code data contains the pattern name, x and y coordinates, scale, and version.
    The QR codes are placed in a grid defined by array_shape, array_pitch, and array_offset.

    If array_shape is a gf.Component, then only place QR codes where there would be no
    overlaps with existing geometry in the component.
    """
    c = gf.Component() #"qr_" + pattern_name)

    can_place_here = None

    if component is not None:
        if avoid_layers is None:
            avoid_layers = component.layers

        layers = [l for l in component.layers if l in avoid_layers]
        geometry = component.get_polygons(
            merge=False,
            layers=layers,
        )

        if array_shape is None:
            # Size according to the extent of the component
            bb = component.dbbox()
            array_shape = (
                int(np.ceil((bb.right - bb.left) / array_pitch[0])),
                int(np.ceil((bb.top - bb.bottom) / array_pitch[1])),
            )

        # Get the size of a single QR code
        qr = qrcode(
            data=get_coordinate_qrcode_data(
                coordinate=(0, 0),
                scale=scale,
                pattern_name=pattern_name,
            ),
            psize=scale,
            layer=layer,
            pixel_type=None,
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
            # No overlap → safe to place.
            return (avoid_region & kdb.Region(box)).is_empty()


    if array_shape is None:
        raise ValueError("array_shape must be provided if component is not provided.")

    # Now actually place the QRs.
    XX = np.arange(float(array_shape[0]))
    XX -= np.mean(XX)
    YY = np.arange(float(array_shape[1]))
    YY -= np.mean(YY)

    XXX, YYY = np.meshgrid(XX, YY)
    XX = XXX.flatten()
    YY = YYY.flatten()

    for xx, yy in tqdm.tqdm(zip(XX, YY), total=len(XX), desc="Placing QR codes"):
        coordinate = (
            xx * array_pitch[0] + array_offset[0],
            yy * array_pitch[1] + array_offset[1]
        )

        if can_place_here is None or can_place_here(coordinate):
            add_coordinate_qrcode(
                c,
                coordinate,
                pattern_name=pattern_name,
                layer=layer,
                scale=scale,
            )

    return c

# def qrcode_array(
#     component: gf.Component,
#     array_pitch: tuple[float, float] = (5e3, 5e3),
#     array_offset: tuple[float, float] = (0, 0),
#     scale: int = 5,
#     pattern_name: str = "unnamed_pattern",
#     layer=Layers.label,
# ):
#     """

#     """