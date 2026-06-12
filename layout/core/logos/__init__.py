import gdsfactory as gf
import numpy as np

@gf.cell
def get_cal(width=100, layer=(0,0)):
    c = gf.Component()

    cal = gf.import_gds("cal.gds", alias="cal")
    polygons = cal.get_polygons(1)

    x_coords = [polygon[:,0] for polygon in polygons]
    original_width = np.max(x_coords) - np.min(x_coords)

    y_coords = [polygon[:, 1] for polygon in polygons]
    original_height = np.max(y_coords) - np.min(y_coords)

    # scaled_polygons = [
    #     polygon * (width / original_width) for polygon in polygons
    # ]

    for polygon in polygons:
        scale = width / original_width

        scaled = np.transpose([
            (polygon[:, 0] - np.min(x_coords) - original_width/2) * scale,
            (polygon[:, 1] - np.min(y_coords) - original_height/2) * scale,
        ])

        c.add_polygon(scaled, layer=layer)

    return c

@gf.cell
def get_mj(layer=(0,0)):
    c = gf.Component()

    cal = gf.import_gds("mj.gds", alias="mj")
    polygons = cal.get_polygons(0)

    for polygon in polygons:
        c.add_polygon(polygon, layer=layer)

    return c