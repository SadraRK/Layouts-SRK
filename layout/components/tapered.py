import numpy as np
import gdsfactory as gf
import klayout.db as kdb

from functools import partial

from layout.components.gratings import grating

from layout.core.layers import Layers
from layout.core.logos import get_cal, get_ionq
from layout.core.text import text
from layout.core.routing import connect, bend_circular

@gf.cell
def tapered_fiber_linear(
    length=50,
    width1=.5,
    width2=.2,
    taper_length=None,
):
    c = gf.Component()

    if taper_length is None:
        taper_length = length

    taper = c.add_ref(
        gf.components.taper(length=taper_length, width1=width1, width2=width2, layer=Layers.wg)
    )
    p = taper.ports["o1"]
    q = taper.ports["o2"]

    if taper_length < length:
        dx = length - taper_length
        taper.move((dx, 0))
        p = taper.ports["o1"]
        q = taper.ports["o2"]
        p = p.extend(dx, add_to_component=c)

    c.add_ports(
        [p, q]
    )

    return c

@gf.cell
def tapered_fiber_straight(
    taper_spec=tapered_fiber_linear,
    tapered_fiber_length=5e3,
    tapered_fiber_angle=1.5,
):
    c = gf.Component()

    # =========================================================
    # LINEAR TAPER
    # =========================================================

    taper = c.add_ref(
        taper_spec()
    )

    # Put the wide end of the taper at x = 0
    taper.move(
        (-taper.ports["o1"].center[0], 0)
    )

    # =========================================================
    # STRAIGHT PORTS
    # =========================================================

    # Wide/input side
    p1 = taper.ports["o1"].extend(
        20,
        add_to_component=c,
        new_width=0.8,
    )

    # Narrow/tip side
    p2 = taper.ports["o2"]

    # =========================================================
    # FIBER TRIANGLE
    # =========================================================

    tapered_fiber_width = (
        tapered_fiber_length
        * np.tan(np.radians(tapered_fiber_angle))
    )

    tapered_fiber_extension = 5e3

    c.add_polygon(
        [
            (
                tapered_fiber_length,
                -tapered_fiber_width / 2,
            ),
            (
                tapered_fiber_length,
                -125,
            ),
            (
                tapered_fiber_length + tapered_fiber_extension,
                -125,
            ),
            (
                tapered_fiber_length + tapered_fiber_extension,
                125,
            ),
            (
                tapered_fiber_length,
                125,
            ),
            (
                tapered_fiber_length,
                tapered_fiber_width / 2,
            ),
            (0, 0),
        ],
        layer=(2, 0),
    )

    # =========================================================
    # ALIGNMENT TICKS
    # =========================================================

    for i in [-1, 1]:

        x1 = 0
        w = 15
        d1 = 0.25
        d2 = 5

        c.add_polygon(
            [
                (x1 + d1, i*w/2 + d2),
                (x1 + d1, i*w/2 - d2),
                (x1 - d1, i*w/2 - d2),
                (x1 - d1, i*w/2 + d2),
            ],
            layer=Layers.wg,
        )

    # =========================================================
    # PORTS
    # =========================================================

    c.add_ports(
        [p1, p2]
    )

    return c

tapered_fiber_1550_straight = partial(
    tapered_fiber_straight,
    taper_spec=partial(
        tapered_fiber_linear,
        width1=0.7,
        width2=0.2,
        length=50,
    ),
)

@gf.cell
def tapered_fiber_3d(
    taper_spec=tapered_fiber_linear,
):
    c = gf.Component()

    taper = c.add_ref(
        taper_spec()
    )
    taper.move((-taper.ports["o1"].center[0], 0))

    p1 = taper.ports["o1"]
    p1 = p1.extend(20, add_to_component=c)
    p2 = taper.ports["o2"]

    x1 = p1.center[0]
    x2 = p2.center[0] + 50
    w = 6.

    c.add_polygon(
        [
            (x1, -w/2),
            (x1, w/2),
            (x2, w/2),
            (x2, -w/2),
        ],
        layer=Layers.wg_doubleetch,
    )

    c.add_ports(
        [p1, p2]
    )

    return c

@gf.cell
def tapered_fiber_coupler(
    tapered_fiber_spec=tapered_fiber_3d,
    tapered_fiber_angle=1.5,
    tapered_fiber_length=5e3,
    bend_radius=40,
    bend_side=1,
    full_etch=True,
    label="1550",
    label2="test",
):
    c = gf.Component()

    # Fiber taper.
    taper = c.add_ref(
        tapered_fiber_spec()
    )

    # Output bend and taper
    radius = abs(bend_radius)
    angle = -bend_side*np.sign(bend_radius) * 30
    p = taper.ports["o2"].bend_by(
        angle,
        # bend=partial(bend_circular, radius=radius),
        radius=radius,
        add_to_component=c
    )
    p = p.extend(20, add_to_component=c, new_width=0.8)

    # Input taper
    q = taper.ports["o1"].extend(20, add_to_component=c, new_width=0.8)
    q2 = q.extend(10, add_to_component=c, new_width=0.8)

    c.add_ports(
        [p, q2]
    )

    # Triangle representation of the fiber.
    tapered_fiber_width = tapered_fiber_length * np.tan(np.radians(tapered_fiber_angle))
    tapered_fiber_extension = 5e3
    c.add_polygon(
        [
            (tapered_fiber_length, -tapered_fiber_width/2),
            (tapered_fiber_length, -125),
            (tapered_fiber_length+tapered_fiber_extension, -125),
            (tapered_fiber_length+tapered_fiber_extension, 125),
            (tapered_fiber_length, 125),
            (tapered_fiber_length, tapered_fiber_width/2),
            (0, 0),
        ],
        layer=(2,0),
    )

    # Ticks for aligning the tip of the fiber.
    for i in [-1, 1]:
        x1 = 0
        w = 15
        d1 = .25
        d2 = 5
        c.add_polygon(
            [
                (x1+d1, i*w/2+d2),
                (x1+d1, i*w/2-d2),
                (x1-d1, i*w/2-d2),
                (x1-d1, i*w/2+d2),
            ],
            layer=Layers.wg,
        )

    # Glue spots
    glue_spot_width = 200
    glue_spot_offset = 450 + taper.ports["o2"].center[0]

    X = [glue_spot_offset, glue_spot_offset+500]

    for x in X:
        for l in [Layers.wg_doubleetch, Layers.via]:
            c.add_ref(
                gf.components.circle(
                    radius=glue_spot_width/2,
                    layer=l,
                )
            ).move((x, 0))

    # Open oxide
    # x0 = taper.ports["o1"].center[0]
    x0 = q.center[0]
    open_length = 2e3
    open_width = open_length * np.tan(np.radians(tapered_fiber_angle*3))
    c.add_polygon(
        [
            (x0+open_length, 3-open_width/2),
            (x0, -3),
            (x0, 3),
            (x0+open_length, 3+open_width/2),
        ],
        layer=Layers.via,
    )

    # Logos
    x = taper.ports["o2"].center[0] / 2
    c.add_ref(get_cal(width=20, layer=Layers.wg)).move((x, 25))
    c.add_ref(get_ionq(width=16, layer=Layers.wg)).move((x, -25))

    # Text
    for x, layer, size in zip(
        [-20, glue_spot_offset+250],
        [Layers.wg, Layers.wg_doubleetch],
        [5, 20],
    ):
    # for x, layer, size in zip(
    #     [taper.ports["o1"].center[0]],
    #     [Layers.wg],
    #     [5],
    # ):
        for s, label_ in zip([1, -1], [label, label2]):
            c.add_ref(
                text(
                    text=label_,
                    layer=layer,
                    size=size,
                    justify="center",
                )
            ).move((x, (1*s - .5)*size + s*15))

    if full_etch:
        cc = gf.Component(c.name + "_full_etch")
        full_etch_shift = 250
        cc.add_ref(
            gf.components.rectangle(
                size=(open_length-full_etch_shift, 100),
                centered=True,
                layer=Layers.label,
            )
        ).move((full_etch_shift + (open_length-full_etch_shift)/2, 0))

        ccc = gf.boolean(
            cc,
            c,
            operation="not",
            layer=Layers.label,
            layer1=Layers.label,
            layer2=Layers.wg_doubleetch,
        )
        c.add_ref(ccc)
        c.remove_layers([Layers.wg_doubleetch])

    return c

@gf.cell
def edge_coupler(
    length=1e3,
    width=3,
    taper_length=100,
    taper_width=.8,
):
    c = gf.Component()

    p = gf.Port(
        name="o1",
        center=(-length/2, 0),
        width=width,
        orientation=0,
        layer=Layers.wg,
    )

    c.add_port("o1", port=p)

    p = p.extend(length, add_to_component=c)
    p = p.extend(taper_length, new_width=taper_width, add_to_component=c)

    c.add_port("o2", port=p)

    return c

@gf.cell
def gusset_tether(
    length=5,
    width=1,
    gusset_length=10,
    block_width=10,
    block_height=25,
    fan="up",                 # "up" or "both"
):
    c = gf.Component()

    if fan not in ["up", "both"]:
        raise ValueError("fan must be 'up' or 'both'")

    # -------------------------
    # Block
    # -------------------------
    c.add_polygon(
        [
            (0, -block_height / 2),
            (block_width, -block_height / 2),
            (block_width, block_height / 2),
            (0, block_height / 2),
        ],
        layer=Layers.wg,
    )

    # -------------------------
    # Gusset
    # -------------------------
    x0 = block_width
    x1 = block_width + gusset_length

    n = 50
    xs = np.linspace(x0, x1, n)

    if fan == "both":

        upper = []
        lower = []

        for x in xs:
            t = (x - x0) / gusset_length

            y = (
                width / 2
                + (block_height / 2 - width / 2)
                * (1 - t) ** 2
            )

            upper.append((x, y))
            lower.append((x, -y))

        c.add_polygon(
            upper + lower[::-1],
            layer=Layers.wg,
        )

    elif fan == "up":

        upper = []

        for x in xs:
            t = (x - x0) / gusset_length

            y = (
                width / 2
                + (block_height / 2 - width / 2)
                * (1 - t) ** 2
            )

            upper.append((x, y))

        lower = [
            (x, -width / 2)
            for x in xs[::-1]
        ]

        c.add_polygon(
            upper + lower,
            layer=Layers.wg,
        )

    # -------------------------
    # Narrow tether
    # -------------------------
    c.add_polygon(
        [
            (x1, -width / 2),
            (x1 + length, -width / 2),
            (x1 + length, width / 2),
            (x1, width / 2),
        ],
        layer=Layers.wg,
    )

    # -------------------------
    # Ports
    # -------------------------
    c.add_port(
        name="o1",
        center=(0, 0),
        width=block_height,
        orientation=180,
        layer=Layers.wg,
    )

    c.add_port(
        name="o2",
        center=(x1 + length, 0),
        width=width,
        orientation=0,
        layer=Layers.wg,
    )

    return c

tether_up = partial(
    gusset_tether,
    length=100,
    width=2,
    gusset_length=50,
    block_width=20,
    block_height=100,
    fan="up",
)

tether_both = partial(
    gusset_tether,
    length=100,
    width=2,
    gusset_length=50,
    block_width=20,
    block_height=100,
    fan="both",
)

@gf.cell
def tether(
    length=500,
    width=2,
    gusset_length=50,
    block_width=20,
    block_height=100,
    style="gus",
):
    """
    Tether variants.

    style:
        "gus"      : one-sided upward gusset + narrow tether
        "gus_sym"  : symmetric upper/lower gusset + narrow tether
        "curve"    : curved/fan transition only, no long tether
        "tbone"    : straight narrow tether with a wide end block
    """

    c = gf.Component()

    if style not in ["gus", "gus_sym", "curve", "tbone"]:
        raise ValueError(
            "style must be 'gus', 'gus_sym', 'curve', or 'tbone'"
        )

    # =========================================================
    # COMMON GEOMETRY
    # =========================================================

    x0 = block_width
    x1 = block_width + gusset_length

    n = 50
    xs = np.linspace(x0, x1, n)

    # =========================================================
    # GUSSET / FAN
    # =========================================================

    if style in ["gus", "gus_sym"]:

        upper = []
        lower = []

        for x in xs:
            t = (x - x0) / gusset_length

            y = (
                width / 2
                + (block_height / 2 - width / 2)
                * (1 - t) ** 2
            )

            upper.append((x, y))
            lower.append((x, -y))

        if style == "gus":

            # One fan upward
            lower = [
                (x, -width / 2)
                for x in xs[::-1]
            ]

            c.add_polygon(
                upper + lower,
                layer=Layers.wg,
            )

        elif style == "gus_sym":

            # Fans both upward and downward
            c.add_polygon(
                upper + lower[::-1],
                layer=Layers.wg,
            )

    # =========================================================
    # CURVE ONLY
    # =========================================================

    elif style == "curve":

        upper = []

        for x in xs:
            t = (x - x0) / gusset_length

            y = (
                width / 2
                + (block_height / 2 - width / 2)
                * (1 - t) ** 2
            )

            upper.append((x, y))

        lower = [
            (x, -width / 2)
            for x in xs[::-1]
        ]

        c.add_polygon(
            upper + lower,
            layer=Layers.wg,
        )

    # =========================================================
    # T-BONE
    # =========================================================

    elif style == "tbone":

        # Narrow tether
        # c.add_polygon(
        #     [
        #         (block_width, -width / 2),
        #         (block_width + length, -width / 2),
        #         (block_width + length, width / 2),
        #         (block_width, width / 2),
        #     ],
        #     layer=Layers.wg,
        # )

        # Wide end block
        c.add_polygon(
            [
                (block_width + length, -block_height / 2),
                (
                    block_width + length + block_width,
                    -block_height / 2,
                ),
                (
                    block_width + length + block_width,
                    block_height / 2,
                ),
                (
                    block_width + length,
                    block_height / 2,
                ),
            ],
            layer=Layers.wg,
        )

    # =========================================================
    # COMMON BLOCK
    # =========================================================

    if style in ["gus", "gus_sym", "curve"]:

        c.add_polygon(
            [
                (0, -block_height / 2),
                (block_width, -block_height / 2),
                (block_width, block_height / 2),
                (0, block_height / 2),
            ],
            layer=Layers.wg,
        )

    # =========================================================
    # NARROW TETHER
    # =========================================================

    if style in ["gus", "gus_sym"]:

        c.add_polygon(
            [
                (x1, -width / 2),
                (x1 + length, -width / 2),
                (x1 + length, width / 2),
                (x1, width / 2),
            ],
            layer=Layers.wg,
        )

    # =========================================================
    # PORTS
    # =========================================================

    # Wide attachment side
    c.add_port(
        name="o1",
        center=(0, 0),
        width=block_height,
        orientation=180,
        layer=Layers.wg,
    )

    # Output/tether side
    if style in ["gus", "gus_sym"]:

        c.add_port(
            name="o2",
            center=(x1 + length, 0),
            width=width,
            orientation=0,
            layer=Layers.wg,
        )

    elif style == "curve":

        c.add_port(
            name="o2",
            center=(x1, 0),
            width=width,
            orientation=0,
            layer=Layers.wg,
        )

    elif style == "tbone":

        c.add_port(
            name="o2",
            center=(block_width + length + block_width, 0),
            width=block_height,
            orientation=0,
            layer=Layers.wg,
        )

    return c

tether_gus = partial(
    tether,
    length=10,
    width=2,
    gusset_length=50,
    block_width=20,
    block_height=100,
    style="gus",
)

tether_gus_sym = partial(
    tether,
    length=10,
    width=2,
    gusset_length=50,
    block_width=20,
    block_height=100,
    style="gus_sym",
)

tether_curve = partial(
    tether,
    width=2,
    gusset_length=50,
    block_width=20,
    block_height=100,
    style="curve",
)

tether_tbone = partial(
    tether,
    length=10,
    width=2,
    block_width=20,
    block_height=100,
    style="tbone",
)

# ============================================================
# IMPORTED TETHER CELLS
# ============================================================

@gf.cell
@gf.cell
def gus1550():
    c = gf.Component()

    poly = _layer2_polygons[1]

    points = _polygon_to_gdsfactory(poly)

    c.add_polygon(
        points,
        layer=Layers.wg,
    )

    xmin = min(x for x, y in points)
    xmax = max(x for x, y in points)
    ymin = min(y for x, y in points)
    ymax = max(y for x, y in points)

    c.add_port(
        name="o1",
        center=(xmin, (ymin + ymax) / 2),
        width=100,
        orientation=180,
        layer=Layers.wg,
    )

    c.add_port(
        name="o2",
        center=(xmax, (ymin + ymax) / 2),
        width=100,
        orientation=0,
        layer=Layers.wg,
    )

    return c


def gus_sym1550():
    c = gf.Component()

    poly = _layer2_polygons[2]

    points = _polygon_to_gdsfactory(poly)

    c.add_polygon(
        points,
        layer=Layers.wg,
    )

    xmin = min(x for x, y in points)
    xmax = max(x for x, y in points)
    ymin = min(y for x, y in points)
    ymax = max(y for x, y in points)

    c.add_port(
        name="o1",
        center=(xmin, (ymin + ymax) / 2),
        width=100,
        orientation=180,
        layer=Layers.wg,
    )

    c.add_port(
        name="o2",
        center=(xmax, (ymin + ymax) / 2),
        width=100,
        orientation=0,
        layer=Layers.wg,
    )

    return c

def block1550():
    c = gf.Component()

    poly = _layer2_polygons[3]

    points = _polygon_to_gdsfactory(poly)

    c.add_polygon(
        points,
        layer=Layers.wg,
    )

    xmin = min(x for x, y in points)
    xmax = max(x for x, y in points)
    ymin = min(y for x, y in points)
    ymax = max(y for x, y in points)

    c.add_port(
        name="o1",
        center=(xmin, (ymin + ymax) / 2),
        width=100,
        orientation=180,
        layer=Layers.wg,
    )

    c.add_port(
        name="o2",
        center=(xmax, (ymin + ymax) / 2),
        width=100,
        orientation=0,
        layer=Layers.wg,
    )

    return c

@gf.cell
def tapered_fiber_test(
    tapered_fiber_spec,
    spacing_y=300,
):
    c = gf.Component()

    ports = []

    for s in [-1, 1]:
        dev = c.add_ref(
            tapered_fiber_spec()
        ).rotate(10*s).move((0, s*spacing_y/2))
        ports.append(dev.ports["o1"])

    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )

    c.flatten()

    return c

# 780 nm tapered fiber coupler
tapered_fiber_780 = partial(
    tapered_fiber_coupler,
    tapered_fiber_spec=partial(
        tapered_fiber_3d,
        taper_spec=partial(
            tapered_fiber_linear,
            width1=.5,
            width2=.2,
            length=20,
        )
    ),
)

# 1550 nm tapered fiber coupler
tapered_fiber_1550 = partial(
    tapered_fiber_coupler,
    tapered_fiber_spec=partial(
        tapered_fiber_3d,
        taper_spec=partial(
            tapered_fiber_linear,
            width1=.7,
            width2=.2,
            length=50,
        )
    ),
)

@gf.cell
def tapered_fiber_device(
    tapered_fiber_spec1=None,
    tapered_fiber_spec2=tapered_fiber_1550,
    edge_coupler_spec=edge_coupler,
    chip_length=21e3,
    tapered_fiber_angle=10,
    taper_same_side=False,
    device_spec=None,
    **kwargs,
):
    c = gf.Component()

    taper_position = chip_length/2 - 1.5e3
    base_position = chip_length/2 - 1.5e3

    if tapered_fiber_spec2 is not None:
        tf2 = c.add_ref(
            tapered_fiber_spec2(bend_side=+1, **kwargs)
        ).rotate(tapered_fiber_angle).move((taper_position, 75))

        p = tf2.ports["o1"].bend_west()
        tf2.move((0, -p.center[1]))
        p = tf2.ports["o1"].bend_west(add_to_component=c, radius=200)

        ec2 = c.add_ref(
            edge_coupler_spec()
        ).rotate(180).move((chip_length/2, -40))

        connect(
            ec2.ports["o2"],
            tf2.ports["o2"],
            method="intersection",
            add_to_component=c,
            radius=500,
            # bend_
        )

    if tapered_fiber_spec1 is not None:
        ec1y = 0
        tf1 = c.add_ref(
            tapered_fiber_spec1(bend_side=(1 if taper_same_side else -1), **kwargs)
        ).rotate(tapered_fiber_angle)

        q = tf1.ports["o1"].bend_west()
        tf1.move((0, -q.center[1]))

        if taper_same_side:
            if taper_same_side is True:
                taper_same_side = 300
            tf1.move((taper_position, taper_same_side))
        else:
            tf1.move((-taper_position-100, 100))

        q = tf1.ports["o1"].bend_west(add_to_component=c)

        if taper_same_side:
            ec1 = c.add_ref(
                edge_coupler_spec()
            ).rotate(180).move((chip_length/2, taper_same_side-40))
            connect(
                ec1.ports["o2"],
                tf1.ports["o2"],
                method="intersection",
                add_to_component=c,
                radius=500,
                # bend_
            )

    if not taper_same_side:
        ec1 = c.add_ref(
            edge_coupler_spec()
        )

        if tapered_fiber_spec1 is not None:
            qq = tf1.ports["o2"].bend_west(add_to_component=c, radius=150)
            ec1.move((-chip_length/2, qq.center[1]))
            connect(
                ec1.ports["o2"],
                qq,
                method="intersection",
                add_to_component=c,
                radius=150,
                # bend_
            )
        else:
            ec1.move((-chip_length/2, 0))



    kwargs_connect = dict(
        method="intersection",
        add_to_component=c,
        routing_width=2,
        bend_width=.8,
        radius=150,
        taper_length=50,
    )

    if device_spec is not None:
        device_postion = chip_length/2 - 1e3
        dev = c.add_ref(
            device_spec()
        )
        if taper_same_side:
            dev.move((
                -dev.ports["o1"].center[0]-device_postion,
                -dev.ports["o1"].center[1]+taper_same_side,
            ))

            connect(
                dev.ports["o1"],
                p,
                **kwargs_connect,
            )
            connect(
                dev.ports["o4"],
                q,
                **kwargs_connect,
            )
        else:
            dev.move((
                -dev.ports["o2"].center[0]-device_postion,
                -dev.ports["o2"].center[1],
            ))

            connect(
                dev.ports["o4"],
                p,
                **kwargs_connect,
            )

            connect(
                dev.ports["o2"],
                q,
                **kwargs_connect,
            )

        # Diagnostic ports
        if taper_same_side:
            ports = ["o2", "o3"]
        else:
            ports = ["o1", "o3"]
        yy = [-90, 400]
        for i, port in enumerate(ports):
            pp = dev.ports[port]
            if i == 0:
                y = pp.center[1]
            else:
                y = yy[taper_same_side != 0]

            j = -(2*i - 1)
            ec = c.add_ref(
                edge_coupler_spec()
            )
            ec.rotate(i*180)
            ec.move((-j * chip_length/2, y))

            if i == 1:
                pp = pp.copy(center=(pp.center[0]+300, y))
                connect(
                    dev.ports[port],
                    pp.flipped(),
                    method="circular",
                    add_to_component=c,
                    radius=150,
                    # bend_
                )

            connect(
                ec.ports["o2"],
                pp,
                method="intersection",
                add_to_component=c,
                radius=150,
                # bend_
            )



    if tapered_fiber_spec1 is None: # Simple case
        connect(
            ec1.ports["o2"],
            p,
            **kwargs_connect,
        )
    else:
        pass




    c.flatten()

    return c

@gf.cell
def tapered_fiber_inout(
    tapered_fiber_spec,
    edge_coupler_spec=edge_coupler,
    chip_length=5e3,
    tapered_fiber_angle=5,
    taper_same_side=False,
    device_spec=None,
    **kwargs,
):
    c = gf.Component()

    # taper_position = chip_length/2 - 1.5e3
    taper_position = 200

    ports = []

    for i in range(2):
        j = 2*i - 1
        ang = i*180

        tf = c.add_ref(
            tapered_fiber_spec(bend_side=+1, **kwargs)
        ).rotate(180+ang+tapered_fiber_angle).move((j*taper_position, -j*100))

        # Center connection
        ports.append(tf.ports["o1"])

        # Output edge coupler
        p = tf.ports["o2"].bend_towards(180+ang, add_to_component=c, radius=1000)

        ec = c.add_ref(
            edge_coupler_spec()
        ).rotate(ang).move((j*chip_length/2, p.center[1]))

        connect(
            p,
            ec.ports["o2"],
            add_to_component=c,
        )


    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )

    c.flatten()

    return c

@gf.cell
def tapered_fiber_imported_tethered_device(
    tapered_fiber_spec,
    tether_spec=gusset_tether,
    style="gus",
    tapered_fiber_angle=5,
    taper_position=200,
    **kwargs,
):
    c = gf.Component()

    ports = []

    for i in range(2):

        j = 2 * i - 1
        ang = i * 180

        # =====================================================
        # TAPERED FIBER
        # Same orientation/placement as tapered_fiber_inout
        # =====================================================

        tf = c.add_ref(
            tapered_fiber_spec(
                bend_side=+1,
                **kwargs,
            )
        ).rotate(
            180 + ang + tapered_fiber_angle
        ).move(
            (j * taper_position, -j * 100)
        )

        # =====================================================
        # CENTER CONNECTION
        # Same as tapered_fiber_inout
        # =====================================================

        ports.append(tf.ports["o1"])

        # =====================================================
        # SHORT BEND FROM TAPERED FIBER
        # =====================================================

        p = tf.ports["o2"]

        
        #for gus1550
        if style == "gus":
                    
            tether = c.add_ref(
                gus1550()
            )
            tether.rotate(ang+tapered_fiber_angle)

            tether.move(
                (
                    p.center[0] - tether.ports["o2"].center[0]-j*140,
                    p.center[1] - tether.ports["o2"].center[1]-j*2,
                )  
            )

        if style == "gus_sym":
                            
            tether = c.add_ref(
                    gus_sym1550()
            )
            tether.rotate(ang+tapered_fiber_angle)
        
            tether.move(
                (
                    p.center[0] - tether.ports["o2"].center[0]-j*140,
                    p.center[1] - tether.ports["o2"].center[1]+j*3,
                )
            )
        
        #for sym
        elif style == "tbone":
            tether = c.add_ref(
                block1550()
            )
            tether.rotate(ang+tapered_fiber_angle)
            tether.move(
                (
                    p.center[0] - tether.ports["o2"].center[0]-j*140,
                    p.center[1] - tether.ports["o2"].center[1]+j*3,
                ) 
            )
        elif style == "diy":
            tether = c.add_ref(
                gusset_tether()
            )
            tether.connect(
                "o2",
                tf.ports["o2"],
                allow_width_mismatch=True,
            )

    # =========================================================
    # CONNECT THE TWO TAPERED FIBERS
    # =========================================================

    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )

    c.flatten()

    return c

@gf.cell
def tapered_fiber_tethered_device(
    tapered_fiber_spec,
    tether_spec=gusset_tether,
    tapered_fiber_angle=5,
    taper_position=200,
    **kwargs,
):
    c = gf.Component()

    ports = []

    for i in range(2):

        j = 2 * i - 1
        ang = i * 180

        # =====================================================
        # TAPERED FIBER
        # Same orientation/placement as tapered_fiber_inout
        # =====================================================

        tf = c.add_ref(
            tapered_fiber_spec(
                bend_side=+1,
                **kwargs,
            )
        ).rotate(
            180 + ang + tapered_fiber_angle
        ).move(
            (j * taper_position, -j * 100)
        )

        # =====================================================
        # CENTER CONNECTION
        # Same as tapered_fiber_inout
        # =====================================================

        ports.append(tf.ports["o1"])

        # =====================================================
        # SHORT BEND FROM TAPERED FIBER
        # =====================================================

        p = tf.ports["o2"]

        # =====================================================
        # TETHER
        # =====================================================

        tether = c.add_ref(
            tether_spec()
        )

        # Keep the orientation that you like
        #tether.rotate(ang)
        rotation = p.orientation - tether.ports["o1"].orientation
        tether.rotate(rotation)

        # Attach tether DIRECTLY to p
        #
        # p = end of the bend
        # tether.o2 = narrow tether end
        #
        # No edge coupler.
        # No long routing section.
        # No chip-length dependence.
        tether.move(
            (
                p.center[0] - tether.ports["o2"].center[0],
                p.center[1] - tether.ports["o2"].center[1],
            ) 
        )

    # =========================================================
    # CONNECT THE TWO TAPERED FIBERS
    # =========================================================

    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )

    c.flatten()

    return c


# ============================================================
# IMPORT LAYER 2 POLYGONS FROM GDS
# ============================================================

GDS_FILE = "tapeout/resh/tether_variants_20260814.gds"

_k_layout = kdb.Layout()
_k_layout.read(GDS_FILE)

_k_dbu = _k_layout.dbu


def _get_layer2_polygons():
    """Return all polygons found on GDS layer 2/0 in database coordinates."""
    layer_index = _k_layout.layer(2, 0)

    polygons = []

    for cell in _k_layout.each_cell():
        shapes = cell.shapes(layer_index)

        for shape in shapes.each():
            if not shape.is_polygon():
                continue

            polygons.append(shape.polygon)

    return polygons

@gf.cell
def tapered_fiber_imported_tethered_device_straight_full(
    tapered_fiber_spec=tapered_fiber_1550_straight,
    tether_spec="gus",
    tapered_fiber_angle=5,
    taper_position=200,
    **kwargs,
):
    c = gf.Component()

    # =========================================================
    # SELECT IMPORTED TETHER
    # =========================================================

    if tether_spec == "gus":
        tether_cell = gus1550
    elif tether_spec == "sym":
        tether_cell = gus_sym1550
    elif tether_spec == "block":
        tether_cell = block1550
    else:
        raise ValueError(
            "tether_spec must be 'gus', 'sym', or 'block'"
        )

    # =========================================================
    # TWO STRAIGHT TAPERED FIBERS
    # =========================================================

    ports = []

    for i in range(2):

        j = 2 * i - 1
        ang = i * 180

        # -----------------------------------------------------
        # STRAIGHT TAPERED FIBER
        # -----------------------------------------------------

        tf = c.add_ref(
            tapered_fiber_spec(**kwargs)
        )

        tf.rotate(
            180 + ang + tapered_fiber_angle
        )

        tf.move(
            (
                j * taper_position,
                -j * 100,
            )
        )

        # Save input port for circular center connection
        ports.append(tf.ports["o1"])

        # -----------------------------------------------------
        # STRAIGHT TETHER CONNECTION
        # -----------------------------------------------------

        tether = c.add_ref(
            tether_cell()
        )

        tether.connect(
            "o1",
            tf.ports["o2"],
            allow_width_mismatch=True,
        )

    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )
    c.flatten()

    return c

@gf.cell
def tapered_fiber_imported_tethered_device_full(
    tapered_fiber_spec,
    tether_spec="gus",
    tapered_fiber_angle=5,
    taper_position=200,
    **kwargs,
):
    c = gf.Component()

    ports = []

    # =========================================================
    # SELECT IMPORTED TETHER
    # =========================================================

    if tether_spec == "gus":
        tether_cell = gus1550
    elif tether_spec == "sym":
        tether_cell = gus_sym1550
    elif tether_spec == "block":
        tether_cell = block1550
    else:
        raise ValueError(
            "tether_spec must be 'gus', 'sym', or 'block'"
        )

    # =========================================================
    # TWO LINEAR TAPERED FIBERS
    # =========================================================

    for i in range(2):

        j = 2 * i - 1
        ang = i * 180

        # -----------------------------------------------------
        # LINEAR TAPER ONLY
        # No bend_side
        # No bend_west
        # No bend_towards
        # -----------------------------------------------------

        tf = c.add_ref(
            tapered_fiber_spec(**kwargs)
        ).rotate(
            180 + ang + tapered_fiber_angle
        ).move(
            (j * taper_position, -j * 100)
        )

        # Fiber input ports for center connection
        ports.append(tf.ports["o1"])

        # -----------------------------------------------------
        # IMPORTED TETHER
        # -----------------------------------------------------

        tether = c.add_ref(
            tether_cell()
        )

        # Directly attach tether to the taper tip.
        # tether o1 = wide end / attachment end
        tether.connect(
            "o1",
            tf.ports["o2"],
            allow_width_mismatch=True,
        )

    # =========================================================
    # CONNECT THE TWO FIBER INPUT SIDES
    # =========================================================

    connect(
        ports[0],
        ports[1],
        method="circular",
        add_to_component=c,
    )

    # =========================================================
    # FLATTEN
    # =========================================================

    c.flatten()

    return c

_layer2_polygons = _get_layer2_polygons()


def _polygon_to_gdsfactory(poly):
    """Convert KLayout polygon from database units to µm coordinates."""
    return [
        (p.x * _k_dbu, p.y * _k_dbu)
        for p in poly.each_point_hull()
    ]

