import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import gdsfactory as gf
import numpy as np
import tqdm

from layout.core import GDS
from layout.core.layers import Layers
from layout.core.logos import get_alp
from layout.core.markers import calipermarker_array
from layout.core.qrcodes import qrcode_array
from layout.core.routing import connect
from layout.core.text import text
from layout.devices.coiled import coiled, width_profile
from layout.nonlinear.ppln import ppln_electrode

### Setup and fiducials

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)

gf.gpdk.PDK.activate()

fin = gf.Component(name)

fin.add_ref(gf.components.rectangle(size=(30e3, 20e3), centered=True, layer=(0, 0)))
fin.add_ref(gf.components.rectangle(size=(40e3, 30e3), centered=True, layer=(0, 0)))

y = 0

# Dice
fin.add_ref(
    calipermarker_array(
        (30e3, 16e3),
        layer1=Layers.wg,
        layer2=None,
        arm_length=100,
    )
).move((0, y))

# Align
fin.add_ref(
    calipermarker_array(
        (30e3 - 5e3, 15e3),
        layer1=Layers.wg,
        layer2=None,
        arm_length=75,
    )
).move((0, y))

# Coiled
base_period = 4.3846
period = 1
chirp = 0.01
chirped = (base_period * period * (1 + chirp / 2), base_period * period * (1 - chirp / 2))

# II = np.arange(31)
II = np.arange(31)
YY = II * 600.0
YY = YY - YY.mean()

L = 25e3

O = np.arange(6.)
O -= np.mean(O)
O *= 0.05

for i, s in enumerate([-1, 1]):
    for j, o in enumerate(O):
        if True:
            dev = ppln_electrode(
                period=None,
                range_x=(-L/2, L/2),
                name=f"gvm_{i}_{j}",
                label_text=dict(
                    name=name,
                    width=1.05 + o,
                    cladding="Air",
                    etch=0.4,
                    lambda1=2000,
                ),
            )
        else:
            dev = gf.components.rectangle(size=(L, 100), centered=True, layer=(0, 0))
            # x += 5e3

        fin.add_ref(dev).move((0, (YY[0] - 600 + (j)*300) * s))


for i, y in enumerate(YY[3:-3]):
    # wg = fin.add_ref(coiled(width=width_kiyoung, length=20e4, arm_length=28e3)).move(
    #     (0, y)
    # )
    # for p in ["o1", "o2"]:
    #     p2 = wg.ports[p].extend(500, new_width=3, add_to_component=fin)
    #     p2.extend(1e3, new_width=3, add_to_component=fin)

    # x = 4e3

    # selfref
    L = 4e3

    XX = np.arange(6.)
    XX -= XX.mean()
    XX *= (L + 100)

    for j, x in enumerate(XX):

        if True:
            dev = ppln_electrode(
                period=chirped,
                range_x=(-L/2, L/2),
                name=f"selfref_{i}_{j}",
                label_text=dict(
                    name=name,
                    # width=1.6,
                    cladding="Air",
                    etch=0.4,
                    period=chirped,
                    # lambda1=2.3,
                ),
            )
        else:
            dev = gf.components.rectangle(size=(L, 100), centered=True, layer=(0, 0))
            # x += 5e3

        fin.add_ref(dev).move((x, y))


    # Resonator
    L = 3.5e3
    
    XX = np.arange(6.)
    XX -= XX.mean()
    XX *= (L + 600)

    lambdas = [1520, 1550, 1580]

    for j, x in enumerate(XX):

        if True:
            dev = ppln_electrode(
                period=None,
                range_x=(-L/2, L/2),
                name=f"resonator_{i}_{j}",
                label_text=dict(
                    name=name,
                    width=1.6,
                    cladding="Air",
                    etch=0.4,
                    # period=chirped,
                    lambda1=lambdas[j//2],
                ),
            )
        else:
            dev = gf.components.rectangle(size=(L, 100), centered=True, layer=(0, 0))
            # x += 5e3

        fin.add_ref(dev).move((x+500, y+200-15+5*j))

    L = 25e3

    dev = ppln_electrode(
        period=None,
        range_x=(-L/2, L/2),
        name=f"chi2_chi3_{i}",
        label_text=dict(
            name=name,
            width=1.6,
            cladding="Air",
            etch=0.4,
            lambda1=1490,
        ),
    )
    fin.add_ref(dev).move((0, y+400))
    












BIAS = [0, 0.05, 0.1]
BIAS = [-0.1, 0, 0.1]

# Kiyoung width function
# w=1.0 (46 mm) - w=1.6 (100 mm) - w=1.7 (48 mm) - w=1.6 (10 mm) - w=1.6 PPLN (10 mm).
# 100 um tapers straddle each width change (x in mm, normalized over the coil).
widths_kiyoung = {}
for bias in BIAS:
    width_kiyoung = width_profile(
        [
            [0, 45.95, 46.05, 145.95, 146.05, 193.95, 194.05, 214],
            np.array([1.0, 1.0, 1.6, 1.6, 1.7, 1.7, 1.6, 1.6]) + bias,
        ]
    )
    bias_str = str(int(bias * 1000))
    widths_kiyoung[bias_str] = width_kiyoung

specs = []

for bias in BIAS:
    specs.append((1.6 + bias, 0, f"L\n{int(bias * 1000)} nm\n30 mm"))

for L in [200, 300]:
    for b, v in widths_kiyoung.items():
        specs.append((v, L, f"K\n{b} nm\n{L} mm"))

for bias in BIAS:
    specs.append((1.6 + bias, 0, f"L\n{int(bias * 1000)} nm\n30 mm"))

invdes = {
    # "300mW_20cm" : (
    #     [0.0, 5000.0, 10000.0, 15000.0, 20000.0, 25000.0, 30000.0, 35000.0, 40000.0, 45000.0, 50000.0, 55000.0, 60000.0, 65000.0, 70000.0, 75000.0, 80000.0, 85000.0, 90000.0, 95000.0, 100000.0, 105000.0, 110000.0, 115000.0, 120000.0, 125000.0, 130000.0, 135000.0, 140000.0, 145000.0, 150000.0, 155000.0, 160000.0, 165000.0, 170000.0, 175000.0, 180000.0, 185000.0, 190000.0, 195000.0],
    #     [0.6000, 0.6203, 0.8274, 0.9221, 0.9566, 0.9670, 0.9723, 0.9774, 0.9830, 0.9889, 0.9947, 0.9998, 1.0039, 1.0055, 1.0043, 1.0060, 1.0005, 0.9856, 0.9597, 0.9299, 0.9500, 0.8028, 0.9418, 1.4067, 1.5240, 1.5315, 1.5373, 1.6041, 1.6836, 1.6792, 1.5228, 1.7697, 1.7667, 1.7950, 1.7660, 1.8358, 1.6419, 1.5670, 1.4613, 1.5653]
    # ),
    # "300mW_25cm" : (
    #     [0.0, 6250.0, 12500.0, 18750.0, 25000.0, 31250.0, 37500.0, 43750.0, 50000.0, 56250.0, 62500.0, 68750.0, 75000.0, 81250.0, 87500.0, 93750.0, 100000.0, 106250.0, 112500.0, 118750.0, 125000.0, 131250.0, 137500.0, 143750.0, 150000.0, 156250.0, 162500.0, 168750.0, 175000.0, 181250.0, 187500.0, 193750.0, 200000.0, 206250.0, 212500.0, 218750.0, 225000.0, 231250.0, 237500.0, 243750.0],
    #     [1.5127, 1.4477, 1.3868, 1.3271, 1.2744, 1.2272, 1.1910, 1.1609, 1.1351, 1.1150, 1.1017, 1.0933, 1.0887, 1.0871, 1.0870, 1.0867, 1.0841, 1.0767, 1.0633, 1.0733, 1.2444, 1.4236, 1.5257, 1.5617, 1.5375, 1.5495, 1.6082, 1.6988, 1.7194, 1.5180, 1.8613, 1.8084, 1.7750, 1.8378, 1.6477, 1.5669, 1.4803, 1.5029, 1.5542, 1.3927]
    # )
    "300mW_19cm": (
        [
            0.0,
            4750.0,
            9500.0,
            14250.0,
            19000.0,
            23750.0,
            28500.0,
            33250.0,
            38000.0,
            42750.0,
            47500.0,
            52250.0,
            57000.0,
            61750.0,
            66500.0,
            71250.0,
            76000.0,
            80750.0,
            85500.0,
            90250.0,
            95000.0,
            99750.0,
            104500.0,
            109250.0,
            114000.0,
            118750.0,
            123500.0,
            128250.0,
            133000.0,
            137750.0,
            142500.0,
            147250.0,
            152000.0,
            156750.0,
            161500.0,
            166250.0,
            171000.0,
            175750.0,
            180500.0,
            185250.0,
        ],
        [
            0.6000,
            0.7569,
            0.8668,
            0.9201,
            0.9473,
            0.9621,
            0.9713,
            0.9775,
            0.9818,
            0.9848,
            0.9868,
            0.9881,
            0.9890,
            0.9898,
            0.9905,
            0.9905,
            0.9883,
            0.9805,
            0.9644,
            0.9418,
            0.9027,
            0.8478,
            0.8482,
            0.8432,
            0.7706,
            1.4485,
            1.5944,
            1.6131,
            1.6190,
            1.6805,
            1.7544,
            1.5351,
            1.8035,
            1.8480,
            1.7698,
            1.8811,
            1.6994,
            1.8112,
            1.5368,
            1.5954,
        ],
    ),
    "300mW_24cm": (
        [
            0.0,
            6000.0,
            12000.0,
            18000.0,
            24000.0,
            30000.0,
            36000.0,
            42000.0,
            48000.0,
            54000.0,
            60000.0,
            66000.0,
            72000.0,
            78000.0,
            84000.0,
            90000.0,
            96000.0,
            102000.0,
            108000.0,
            114000.0,
            120000.0,
            126000.0,
            132000.0,
            138000.0,
            144000.0,
            150000.0,
            156000.0,
            162000.0,
            168000.0,
            174000.0,
            180000.0,
            186000.0,
            192000.0,
            198000.0,
            204000.0,
            210000.0,
            216000.0,
            222000.0,
            228000.0,
            234000.0,
        ],
        [
            1.4465,
            1.3942,
            1.3466,
            1.3049,
            1.2680,
            1.2469,
            1.2402,
            1.2334,
            1.2262,
            1.2184,
            1.2099,
            1.2006,
            1.1908,
            1.1806,
            1.1704,
            1.1610,
            1.1532,
            1.1485,
            1.1496,
            1.1627,
            1.2004,
            1.2753,
            1.3691,
            1.4801,
            1.5883,
            1.6688,
            1.7286,
            1.7281,
            1.6302,
            1.5565,
            1.6861,
            1.9000,
            1.8920,
            1.8393,
            1.8107,
            1.8113,
            1.7789,
            1.8063,
            1.5210,
            1.4184,
        ],
    ),
    "300mW_29cm": (
        [
            0.0,
            7250.0,
            14500.0,
            21750.0,
            29000.0,
            36250.0,
            43500.0,
            50750.0,
            58000.0,
            65250.0,
            72500.0,
            79750.0,
            87000.0,
            94250.0,
            101500.0,
            108750.0,
            116000.0,
            123250.0,
            130500.0,
            137750.0,
            145000.0,
            152250.0,
            159500.0,
            166750.0,
            174000.0,
            181250.0,
            188500.0,
            195750.0,
            203000.0,
            210250.0,
            217500.0,
            224750.0,
            232000.0,
            239250.0,
            246500.0,
            253750.0,
            261000.0,
            268250.0,
            275500.0,
            282750.0,
        ],
        [
            1.5110,
            1.4621,
            1.4137,
            1.3654,
            1.3180,
            1.2711,
            1.2243,
            1.1778,
            1.1382,
            1.1110,
            1.0913,
            1.0793,
            1.0740,
            1.0725,
            1.0689,
            1.0603,
            1.0213,
            0.8925,
            0.8187,
            0.9550,
            1.0807,
            0.7182,
            1.0225,
            0.6095,
            0.9673,
            1.5887,
            1.9000,
            1.8358,
            1.8171,
            1.8000,
            1.7893,
            1.7836,
            1.5297,
            0.6000,
            0.6621,
            0.6361,
            0.6274,
            1.2933,
            1.6108,
            1.6048,
        ],
    ),
}
for i_name, (x, y) in invdes.items():
    # print(len(x), len(y))
    # print(x[1])
    # print(
    #     [0],
    #     np.array(x) + x[1]/2,
    #     [x[-1] + x[1]/2, x[-1] + x[1]/2 + 1e4]
    # )
    x = np.concatenate(
        [
            [
                0,
            ],
            np.array(x) + x[1] / 2,
            [x[-1] + x[1], x[-1] + x[1] + 1e4],
        ]
    )
    y = np.concatenate(
        [
            [
                y[0],
            ],
            np.array(y),
            [1.6, 1.6],
        ]
    )

    y = np.round(y, 2)

    # print(x, y)

    # print(len(x), len(y))
    for bias in [0, 0.05, 0.1]:
        width_invdes = width_profile(
            [
                x,
                y + bias,
            ]
        )

        L = int(x[-1] // 1e3)

        specs.append((width_invdes, L, f"I\n+{int(bias * 1000)} nm\n{L} mm"))


for bias in [0, 0.05, 0.1]:
    specs.append((1.6 + bias, 0, f"L\n{int(bias * 1000)} nm\n30 mm"))


I = list(range(2, 28))  # + [30,]

print(len(specs))
I = I[2:]
I = I[: len(specs)]


for j, (i, y0) in tqdm.tqdm(
    enumerate(zip(II[I], YY[I])), total=len(I), desc="Adding coiled devices"
):
    width, L, label = specs[j]

    y = y0

    for k in range(1 + (L == 0)):
        if k == 1:
            y += 50

        xx = 500
        if L > 0:
            wg = fin.add_ref(coiled(width=width, length=L * 1e3, arm_length=28e3 - xx)).move(
                (xx / 2, y)
            )
            routing_width = width(0)
        else:
            xx = 1000
            wg = fin.add_ref(
                gf.components.straight(
                    length=28e3 - xx,
                    width=width,
                    cross_section=gf.cross_section.strip(width=width, layer=Layers.wg),
                )
            ).move((-27e3 / 2 + xx / 2, y))
            routing_width = width

        for i, p in enumerate(["o1", "o2"]):
            p2 = wg.ports[p]
            if i == 0:
                p2 = p2.translated((-xx, y + 400 - p2.center[1]))

                connect(
                    wg.ports[p],
                    p2.flipped(),
                    method="circular",
                    add_to_component=fin,
                    taper_length=100,
                    routing_width=routing_width,
                )
            p2 = p2.extend(500, new_width=3, add_to_component=fin)
            p2.extend(1e3, new_width=3, add_to_component=fin)

    t = text(
        text=label,
        size=50,
        layer=(1, 0),
        justify="center",
    )

    for s in [1, -1]:
        fin.add_ref(t).move((s * 14.75e3, y0 + 250))


# Poling
if False:
    fin.add_ref(
        calipermarker_array(
            (30e3, 20e3),
            layer1=Layers.poleelectrode,
            layer2=Layers.polewindow,
        )
    )
    fin.add_ref(
        calipermarker_array(
            (10e3, 20e3),
            layer1=Layers.poleelectrode,
            layer2=Layers.polewindow,
        )
    )

    # Test electrodes
    W = 1.0 + 0.1 * np.arange(31)
    for j, (x, g) in enumerate(zip([-2.5e3, 0, 2.5e3], [5, 12.5, 20])):
        for i, (y, w) in enumerate(zip(YY, W)):
            y0 = 0.0

            fin.add_ref(
                ppln_electrode(
                    period=w,
                    electrode_gap=g,
                    range_x=2e3,
                    name=f"test_{i}_p={w:.1f}_g={g:.1f}",
                    label_text=dict(
                        name=f"test_{i}",
                        period=w,
                        electrode_gap=g,
                    ),
                )
            ).move((x - 11e3, y + 100))

    pattern_name = name

    for array_offset in [(15000, 0), (-15000, 0)]:
        fin.add_ref(
            qrcode_array(
                array_shape=(1, 10),
                array_pitch=(2000, 2000),
                array_offset=array_offset,
                pattern_name=pattern_name,
                layer=(32, 0),
            )
        )
    for array_offset in [(0, 10000), (0, -10000)]:
        fin.add_ref(
            qrcode_array(
                array_shape=(15, 1),
                array_pitch=(2000, 2000),
                array_offset=array_offset,
                pattern_name=pattern_name,
                layer=(32, 0),
            )
        )

    fin.add_ref(get_alp(width=3000, layer=(32, 0)))

try:
    loss = gf.import_gds(os.path.join(GDS, "2608_loss.gds"))
except RuntimeError:
    print("Could not find grating gdses. Continuing without it.")
else:
    y = 9e3
    x = 0
    loss2 = loss.copy()
    loss2.flatten()
    loss2.remap_layers({Layers.wg: Layers.label})
    fin.add_ref(loss).move((x + 1e3, y))
    fin.add_ref(loss2).move((x - 1e3, y))

    # y = 8e3
    # fin.add_ref(loss).move((x+1e3, y))
    # fin.add_ref(loss2).move((x-1e3, y))


try:
    footprint = gf.import_gds(os.path.join(GDS, "20260116_Inspired_v9_Sqz_array.gds"))
except RuntimeError:
    print("Could not find footprint gds/20260116_Inspired_v9_Sqz_array.gds. Continuing without it.")
else:
    footprint.remove_layers([l for l in footprint.layers if l[0] not in [2, 17]])
    fin.add_ref(footprint)


fin.write_gds(os.path.join(GDS, f"{name}.gds"), with_metadata=False)
