import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gdsfactory as gf

from layout.core import GDS
from layout.core.routing import extend

gf.gpdk.PDK.activate()

# Allow duplicate names since we have a lot of repeated structures for testing
gf.config.allow_duplicate_cell_names = True

chip_width = 4700
ec_extent = 40
ec_width = 0.31
taper_length = 200


@gf.cell
def waveguide(width):
    c = gf.Component()

    p = gf.Port(
        name="o1", center=(-chip_width // 2 - ec_extent, 0), orientation=0, width=ec_width, layer=1
    )

    p = extend(p, distance=2 * ec_extent, add_to_component=c)
    p = extend(p, distance=taper_length, add_to_component=c, new_width=width)
    p = extend(p, distance=chip_width - 2 * (taper_length + ec_extent), add_to_component=c)
    p = extend(p, distance=taper_length, add_to_component=c, new_width=ec_width)
    p = extend(p, distance=2 * ec_extent, add_to_component=c)

    return c


pad_pitch = 150
pad_width = pad_pitch - 10
pad_window_inset = 20


@gf.cell
def pad():
    c = gf.Component()

    c.add_ref(
        gf.components.rectangle(centered=True, size=(pad_width, 2 * pad_width), layer=(10, 0))
    )
    c.add_ref(
        gf.components.rectangle(
            centered=True,
            size=(pad_width - pad_window_inset, 2 * pad_width - pad_window_inset),
            layer=(20, 0),
        )
    )

    return c


version = 1
name = __file__.split(os.sep)[-1].split(".")[0] + f".v{version}"
print(name)
gds = gf.Component("TOP")
fin = gf.Component("TOP2")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")


width_center = 4.3
I = np.arange(11.0)
I -= np.mean(I)
widths = 0.1 * I + width_center

offset = 2200
wg_gap = 25

for i, w in zip(I, widths):
    x = offset + i * wg_gap

    # Add waveguide
    c = waveguide(w)
    c_ref = fin.add_ref(c)
    c_ref.rotate(-90)
    c_ref.move((x, 0))

I2 = np.arange(12.0)
I2 -= np.mean(I2)
elec_width = 15
pad_base = 1600

elec_length = chip_width - 2 * 200 - 220
pady = -1800
elec_over = -1900

for ii, i in enumerate(I2):
    print(ii, i)
    # Make electrode path
    padx = pad_base - pad_pitch * ii / 2
    x = offset + i * wg_gap

    if ii % 2:
        path_end = (padx, pady)
        # Add pad
        p = pad()
        p_ref = fin.add_ref(p)
        p_ref.move(path_end)

        # Make path from tip of electrode to pad, routing above in an upside down U shape.
        # Make path and then thicken it to the desired width without using ports
        path_start = (x, -elec_over + 180)

        y_this = elec_over - 220 - i * wg_gap / 2.0

        path = [
            path_start,
            (x, y_this),
            (padx, y_this),
            path_end,
        ]

        fin.add_ref(gf.path.extrude(gf.Path(path), width=elec_width, layer=(10, 0)))
    else:
        fin.add_ref(
            gf.components.rectangle(
                size=(elec_width, elec_length + 40), centered=True, layer=(10, 0)
            )
        ).move((x, 40))

# Ground
fin.add_ref(gf.components.rectangle(size=(1250, 100), centered=True, layer=(10, 0))).move(
    (1900 - 205, 1900 + 250)
)

# Ground pad
for x in [3.5, 4, 4.5, 5, 5.5]:
    fin.add_ref(pad()).move((pad_base - pad_pitch * x, -pady + 150 + 110))


# fin.add_ref(
#     gf.components.rectangle(size=(chip_width, chip_width), centered=True, layer=(100,0))
# ).move((0, 0))

# fin.add_ref(
#     gf.components.rectangle(size=(chip_width, chip_width-300), centered=True, layer=(100,0))
# ).move((0, 0))


fref = gds.add_ref(fin)

fref.rotate(180)
fref.move((3100, 0))

# gf.kcl.dbu = 0.0001
gds.write_gds(fname_out)
