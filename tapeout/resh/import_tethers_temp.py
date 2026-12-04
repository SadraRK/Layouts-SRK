import klayout.db as kdb
import gdsfactory as gf

gds_file = "tapeout/resh/tether_variants_20260814.gds"

layout = kdb.Layout()
layout.read(gds_file)

# Layer 2, datatype 0
layer_index = layout.layer(2, 0)

# Find the cell containing your polygons
cell = layout.top_cell()

polygons = []

for shape in cell.shapes(layer_index).each():
    if shape.is_polygon():
        polygons.append(shape.polygon)

print(f"Found {len(polygons)} polygons on layer 2/0")

# ---------------------------------------------------------
# Select polygons 1, 2, 3
# ---------------------------------------------------------

gus1550_poly = polygons[0]
gus_sym1550_poly = polygons[1]
block1550_poly = polygons[2]
