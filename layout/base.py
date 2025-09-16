"""
Generic layer information. Chip layout. Alignment markers, etc.
"""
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

# TODO Mihir: translate following into gdsfactory.

# Baseline layer info


# # %%
# ls = LayerSet() # Create a blank LayerSet
# ls.add_layer(name = 'label', gds_layer = 1, gds_datatype = 0,
#              description = 'General label', color = 'Pink')
# ls.add_layer(name = 'globalmarker', gds_layer = 2, gds_datatype = 0,
#              description = 'Global marker', color = 'LightPink')
# ls.add_layer(name = 'patternmarker', gds_layer = 3, gds_datatype = 0,
#              description = 'EBL marker', color = 'HotPink')
# ls.add_layer(name = 'Aligncheck', gds_layer = 4, gds_datatype = 0,
#              description = 'alignment', color = 'DeepPink')
# ls.add_layer(name = 'dieetch', gds_layer = 5, gds_datatype = 0,
#              description = 'deep etch', color = 'PaleVioletRed')
# ls.add_layer(name = 'title', gds_layer = 6, gds_datatype = 0,
#              description = 'General label', color = 'MediumVioletRed')



# ls.add_layer(name = 'wg', gds_layer = 10, gds_datatype = 0,
#              description = 'LN wg', color = 'CadetBlue')
# ls.add_layer(name = 'wg_doubleetch', gds_layer = 11, gds_datatype = 0,
#              description = 'LN wg deepetched', color = 'SteelBlue')
# ls.add_layer(name = 'grating', gds_layer = 12, gds_datatype = 0,
#              description = 'bragg_grating', color = 'LightSteelBlue')
# ls.add_layer(name = 'ring', gds_layer = 13, gds_datatype = 0,
#              description = 'LN ring', color = 'LightBlue')
# ls.add_layer(name = 'via', gds_layer = 14, gds_datatype = 0,
#              description = 'hole', color = 'PowderBlue')
# ls.add_layer(name = 'mc', gds_layer = 15, gds_datatype = 0,
#              description = 'mode converter', color = 'LightSkyBlue')
# ls.add_layer(name = 'mc2', gds_layer = 16, gds_datatype = 0,
#              description = 'mode converter', color = 'SkyBlue')
# ls.add_layer(name = 'shield', gds_layer = 17, gds_datatype = 0,
#              description = 'mode converter', color = 'CornflowerBlue')



# ls.add_layer(name = 'gold1', gds_layer = 20, gds_datatype = 0,
#              description = 'Gold electrode', color = 'gold')
# ls.add_layer(name = 'gold2', gds_layer = 21, gds_datatype = 0,
#              description = '2nd Gold electrode', color = 'goldenrod')
# ls.add_layer(name = 'nicr', gds_layer = 22, gds_datatype = 0,
#              description = 'heater', color = (0.4,0.5,0.7))


# ls.add_layer(name = 'Polemarker', gds_layer = 31, gds_datatype = 0,
#              description = 'Poling marker', color = 'Cornsilk')
# ls.add_layer(name = 'Poleelectrode', gds_layer = 32, gds_datatype = 0,
#              description = 'Poling electrode', color = 'BlanchedAlmond')
# ls.add_layer(name = 'Polewindow', gds_layer = 33, gds_datatype = 0,
#              description = 'Windows for Poling electrode', color = 'Bisque')
# ls.add_layer(name = 'Poleetchwindow', gds_layer = 34, gds_datatype = 0,
#              description = 'Etching windows for Poling electrode', color = 'NavajoWhite')

# pu.write_lyp('my_layer_properties_file.lyp', layerset = ls)


def chip(shape, name=None):
    """
    Creates the chip outline and adds text label if name is given.

    Parameters
    ----------
    shape : (float, float)
        (width, height) of the chip in microns.
    name : str, optional
        Text label to add to the chip, by default None (no label).
    """
    pass

    # #%%
    # dev_name = 'YFAv7_250413_AsymAMPMPMDC_WG30cm_v2'

    # #EBL markers

    # marker_dice_x = chip_sizex/2-1000
    # marker_dice_y = chip_sizey/2-facet_length1/2

    # marker1_x = 17100
    # marker1_y = 1800


    # marker2_x = marker1_x - 200
    # marker2_y = marker1_y - 150

    # marker3_y = marker2_y - 150
    # marker4_y = marker3_y - 150
    # marker5_y = marker1_y + 150

    # marker3_x = marker2_x - 200
    # marker4_x = marker3_x - 150

    # D13.add_ref(marker_dice_array(marker_x = chip_sizex/2, marker_y = chip_sizey/2, layer = layer_wg))
    # D13.add_ref(marker_dice_array(marker_x = marker_dice_x, marker_y = marker_dice_y, layer = layer_wg))
    # D.add_ref(D13)

    # D12.add_ref(marker1_array(marker_x = marker1_x, marker_y = marker1_y,arm_length = 10, arm_width = 20, layer = layer_PM))
    # D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker1_y,arm_length = 5, arm_width = 10, layer = layer_PM))
    # D12.add_ref(marker1_array(marker_x = marker1_x, marker_y = marker3_y,arm_length = 50, arm_width = 5, layer = layer_PM))
    # D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker3_y,arm_length = 50, arm_width = 2, layer = layer_PM))

    # D12.add_ref(marker1_array(marker_x = marker3_x, marker_y = marker1_y,arm_length = 10, arm_width = 20, layer = layer_wg))
    # D12.add_ref(marker1_array(marker_x = marker4_x, marker_y = marker1_y,arm_length = 5, arm_width = 10, layer = layer_wg))
    # D12.add_ref(marker1_array(marker_x = marker3_x, marker_y = marker2_y,arm_length = 50, arm_width = 5, layer = layer_wg))
    # D12.add_ref(marker1_array(marker_x = marker4_x, marker_y = marker2_y,arm_length = 50, arm_width = 2, layer = layer_wg))
    # D12.add_ref(marker1_array(marker_x = (marker1_x+marker2_x)/2, marker_y = (marker1_y+marker3_y)/2,arm_length = 225, arm_width = 450, layer = layer_shield))
    # # D12.add_ref(marker1_array(marker_x = marker2_x, marker_y = marker4_y,arm_length = 20, arm_width = 3, layer = layer_PM))

    # D12.add_ref(calipermarker_array(marker_x = marker1_x, marker_y = marker2_y, arm_length = 50, arm_width=2, num_notches=7, layer1= layer_PM, layer2=layer_Aligncheck))
    # D12.add_ref(DLalignmarker_array(marker_x = marker2_x, marker_y = marker2_y, arm_length = 40, layer1= layer_PM, layer2=layer_Aligncheck))
    # D12.move([0,800])
    # D12.flatten()
    # D.add_ref(D12)

    # # device name
    # file_name = dev_name +'.gds'
    # label_dev = D.add_ref(pg.text(file_name, size = 200, justify = 'center', layer = layer_label))
    # label_dev.center = [0,chip_sizey*-0.15]