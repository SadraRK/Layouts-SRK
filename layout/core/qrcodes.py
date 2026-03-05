import gdsfactory as gf

import numpy as np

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

@gf.cell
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

    q = qr.QRCode(border=0, error_correction=qr.constants.ERROR_CORRECT_H)
    q.add_data(data) #, optimize=0)
    matrix = q.get_matrix()
    N = len(matrix)
    # print(data)
    data = data.replace("??", f"{N:02d}")
    # print(data)

    q = qr.QRCode(border=0, error_correction=qr.constants.ERROR_CORRECT_H)
    q.add_data(data) #, optimize=0)
    matrix = q.get_matrix()

    c = gf.Component()
    N = float(len(matrix))
    M = float(len(matrix[0]))

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value:
                ref = c << pix
                ref.center = ((i - N/2 + .5) * psize, (j - M/2 + .5) * psize)

                # print(ref)

    # c.add_ref(gf.components.rectangle(
    #     size=(N * psize, M * psize),
    #     centered=True,
    #     layer=Layers.label
    # ))

    c.flatten()
    c.add_label(
        text=f"__qr__\n{data}",
        layer=(layer[0], 1),
        # anchor="sw",
        position=(0,0)
    )
    return c

def add_coordinate_qrcode(
    parent: gf.Component,
    coordinate: tuple[float, float] = (0, 0),
    scale: int = 5,
    pattern_name: str = "TODO",
    layer=Layers.label,
):
    coordinate = (int(coordinate[0]), int(coordinate[1]))

    version = 1

    delim = "\n"

    string = f"{pattern_name}{delim}x={int(coordinate[0]):+09d}{delim}y={int(coordinate[1]):+09d}{delim}s={scale}{delim}d=??{delim}v={version}"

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


def qrcode_array(
    array_size: tuple[int, int] = (5, 5),
    array_pitch: tuple[float, float] = (5e3, 5e3),
    array_offset: tuple[float, float] = (0, 0),
    scale: int = 5,
    pattern_name: str = "unnamed_pattern",
    layer=Layers.label,
):
    c = gf.Component(name="qr_" + pattern_name)

    # for x in np.arange(-2.5, 3, 2):
    #     for y in np.arange(-1, 2, 2):
    XX = np.arange(float(array_size[0]))
    XX -= np.mean(XX)
    YY = np.arange(float(array_size[1]))
    YY -= np.mean(YY)

    for xx in XX:
        for yy in YY:
            X, Y = (
                xx * array_pitch[0] + array_offset[0],
                yy * array_pitch[1] + array_offset[1]
            )
            add_coordinate_qrcode(
                c,
                (X, Y),
                pattern_name=pattern_name,
                layer=layer,
                scale=scale,
            )

    return c