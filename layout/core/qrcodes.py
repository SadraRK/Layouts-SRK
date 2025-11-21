import gdsfactory as gf

from layout.core.layers import Layers

@gf.cell
def pixel(size: int = 1, layer = Layers.wg, pixel_type: str = "square") -> gf.Component:
    c = gf.Component()

    if pixel_type == "square":
        a = size/2
        c.add_polygon([(a, a), (a, -a), (-a, -a), (-a, a)], layer)
    elif pixel_type == "lines":
        line_width = 5./6.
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
        raise ValueError(f"layer {layer} not in pixel_type_default {pixel_type_default.keys()}")

    if pixel_type is None:
        pixel_type = pixel_type_default[layer]

    import qrcode

    pix = pixel(size=psize, layer=layer, pixel_type=pixel_type)

    q = qrcode.QRCode(border=0)
    q.add_data(data) #, optimize=0)
    matrix = q.get_matrix()
    c = gf.Component()
    N = float(len(matrix))
    M = float(len(matrix[0]))

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value:
                ref = c << pix
                ref.center = ((i - N/2 - .5) * psize, (j - M/2 - .5) * psize)

    c.flatten()
    return c

def add_coordinate_qrcode(
    parent: gf.Component,
    coordinate: tuple[float, float] = (0, 0),
    scale: int = 5,
    pattern_name: str = "TODO",
    layer=Layers.label,
):
    coordinate = (int(coordinate[0]), int(coordinate[1]))

    version = 0

    delim = "\n"

    string = f"{pattern_name}{delim}x={int(coordinate[0]):+08d}{delim}y={int(coordinate[1]):+08d}{delim}s={scale}{delim}v={version}"

    parent.add_ref(
        qrcode(
            data=string,
            psize=scale,
            layer=layer,
            pixel_type=None,
        )
    ).move(coordinate)

    parent.add_label(
        text=f"__qr__{delim}{string}",
        layer=(layer[0], 1),
        # anchor="sw",
        position=(coordinate[0], coordinate[1])
    )

    # parent.add_label(
    #     text=f"__qr__\nx={int(coordinate[0])}\ny={int(coordinate[1])}",
    #     layer=(layer[0], 2),
    #     anchor="sw",
    #     position=(coordinate[0], coordinate[1])
    # )