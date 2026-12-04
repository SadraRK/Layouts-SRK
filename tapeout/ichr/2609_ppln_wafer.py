import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import gdsfactory as gf
import numpy as np

from layout.core import GDS, start_tapeout
from layout.core.asml import Reticle, Wafer
from layout.core.markers import marker_square_array
from layout.core.layers import Layers
from layout.core.qrcodes import qrcode_array
from layout.nonlinear.ppln import ppln_electrode

# Steps the 2608_harq reticle over a wafer, one patch per site. Run 2608_harq_duv.py first.

name = start_tapeout(__file__)

try:
    raise
    reticle = Reticle.from_gds(os.path.join(GDS, "2608_harq_duv.gds"))
    print(reticle)

    wafer = Wafer(reticle, edge_clearance=15e3, name=name, energy=21.0, focus=-0.1)

    radius = wafer.diameter / 2 - wafer.edge_clearance

    patch = "Tapered"
except:
    print("Failed to load reticle")

X = [-10.5e3, 10.5e3]

Y = np.arange(30) * 2.2e3
Y -= np.mean(Y)


sqz_lambda1 = [1500, 1520, 1540, 1560, 1580]
sfg_deltalambda1 = [-10, 0, 10]
sfg_deltalambda2 = [-30, +10, +30]


# All devices are 2 um width, despite labeling {0.8, 1.5, 2} um, oops.
fin = gf.Component("PPLN")
s = 30
single_range = (-8e3 - 1500, 8e3 + 500)
dual_range1 = [(-8e3 - 1500 - 110, -500 - 110), (-500 + 110, 8e3 + 500 + 110)]
dual_range2 = [(-8e3 - 1500 - 110, -500 + 3e3 - 110), (-500 + 3e3 + 110, 8e3 + 500 + 110)]
YY = [
    # Single waveguides
    (
        dual_range1,
        -650,
        200,
    ),  # 780 + 1550 SQZ -> 519 SQZ 5 x sqz_lambda1 + 3 x sfg1_deltalambda (9mm, 9mm)
    (
        dual_range2,
        950,
        200,
    ),  # 780 + 1550 SQZ -> 519 SQZ 5 x sqz_lambda1 + 3 x sfg1_deltalambda (12mm, 6mm)
    (
        dual_range2,
        650 + 2 * s,
        -200,
        0,
    ),  # 1550 -> 780 -> 390 5 x sqz_lambda1 + 3 x sfg1_deltalambda (12mm, 6mm)
    (single_range, -950 + 2 * s, -200),  # Basic SQZ sqz_lambda1
    # DFG
    ((-9.5e3 + 100, 8.5e3 + 100), -350, 0),  # Basic SQZ sqz_lambda1
    # SQZ SFG
    ((-8.5e3, 8.5e3), -50, 0),  # SQZ       # 5 cases sqz_lambda1
    ((-8.5e3, 8.5e3), 200, 0),  # SFG       # 3 cases each time sfg2_deltalambda
]
ii = 0

for x in X:
    for j, y in enumerate(Y):
        try:
            wafer.place(patch, (x, y))
        except:
            pass

        for i, yy in enumerate(YY):
            lambda1 = sqz_lambda1[(j // 3) % 5]
            deltalambda1 = sfg_deltalambda1[(j % 3)]
            deltalambda2 = sfg_deltalambda2[(j % 3)]

            ppln = dict(
                width=2,
                cladding="SiO2",
                etch=0.3,
            )

            if i < 3:  # WG
                if i == 2:  # 390
                    ppln1 = dict(
                        **ppln,
                        lambda1=lambda1,
                    )
                    ppln2 = dict(
                        **ppln,
                        lambda1=lambda1 / 2 + deltalambda1,
                        lambda2=lambda1 / 2 + deltalambda1,
                        order=3,
                    )
                else:  # 519
                    ppln1 = dict(
                        **ppln,
                        lambda1=lambda1,
                    )
                    ppln2 = dict(
                        **ppln,
                        lambda1=lambda1,
                        lambda2=lambda1 / 2 + deltalambda1,
                    )

                fin.add_ref(
                    ppln_electrode(
                        range_x=yy[0][0],
                        pad_offset=(yy[2], -15),
                        name=str(ii) + "a",
                        label_text=ppln1,
                    )
                ).move((x, y + yy[1]))

                fin.add_ref(
                    ppln_electrode(
                        range_x=yy[0][1],
                        pad_offset=(yy[2], -15),
                        name=str(ii) + "b",
                        label_text=ppln2,
                    )
                ).move((x, y + yy[1]))
            else:
                ppln = dict(
                    **ppln,
                    lambda1=lambda1,
                )
                if i == 3:  # WG
                    pass
                if i == 4:  # DFG
                    pass
                if i == 5:  # SQZ
                    pass
                if i == 6:  # SHG
                    ppln = dict(
                        **ppln,
                        lambda2=lambda1 + deltalambda2,
                    )

                fin.add_ref(
                    ppln_electrode(
                        range_x=yy[0],
                        pad_offset=(yy[2], -15),
                        name=str(ii),
                        label_text=ppln,
                    )
                ).move((x, y + yy[1]))

            # fin.add_ref(
            #     ppln_electrode(
            #         range_x=(yy[0][0] - 500, yy[0][1] + 500),
            #         pad_offset=(yy[2], -15),
            #         name=str(ii) + "_b",
            #     )
            # ).move((x, y + yy[1]))

            ii += 1

# X = [-10.5e3, 10.5e3]
# Y = np.arange(30) * 2e3
# Y -= np.mean(Y)

# for x in X:
#     for y in Y:
#         wafer.place(patch, (x, y))

for x in [-40, 40]:
    for y in [-10, 10]:
        fin.add_label(f"({x}, {y})", (x * 1e3, y * 1e3), layer=(0, 1))

layer = Layers.poleelectrode

# fin.add_ref(
#     qrcode_array(
#         array_shape=(3, 15),
#         array_pitch=(21e3, 5e3),
#         scale=5,
#         layer=layer,
#         # pixel_type="hatch",
#         pattern_name=name,
#     )
# )

fin.add_ref(
    qrcode_array(
        array_shape=(3, 33),
        array_pitch=(21e3, 2e3),
        scale=5,
        layer=layer,
        # pixel_type="square",
        pattern_name=name,
    )
)

# Columns of 2 mm segments outside the QR array, sweeping the period repeatedly down each column.
period_ = [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5]
for side, x in [("L", -23.5e3), ("R", 21.5e3)]:
    for k, y in enumerate(np.arange(-32e3, 32e3 + 1, 300)):
        period = period_[k % len(period_)]
        fin.add_ref(
            ppln_electrode(
                period=period,
                range_x=(0, 2e3),
                name=f"{side}{k}",
                label_text=dict(period=period),
            )
        ).move((x, y))


fin.add_ref(
    marker_square_array(
        chip_shape=(42e3, 42e3),
        size=50,
        layer=layer,
    )
)


fin.add_ref(
    marker_square_array(
        chip_shape=(43e3, 43e3),
        size=100,
        layer=layer,
    )
)


fin.add_ref(
    marker_square_array(
        chip_shape=(44e3, 44e3),
        size=200,
        layer=layer,
    )
)

try:
    for job in wafer.export(os.path.join(GDS, f"{name}.txt")):
        print(f"wrote {os.path.basename(job)}")

    fin.add_ref(wafer)
except:
    pass


fin.write_gds(os.path.join(GDS, f"{name}_ppln.gds"), with_metadata=False)


# wafer.write_gds(os.path.join(GDS, f"{name}.gds"))

# Don't display plots


# reticle.plot()
# plt.savefig(os.path.join(GDS, f"{name}_reticle.png"), dpi=150, bbox_inches="tight")
# wafer.plot()
# plt.savefig(os.path.join(GDS, f"{name}_wafer.png"), dpi=150, bbox_inches="tight")
# # plt.show()
