import numpy as np
import gdsfactory as gf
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
    """
    Just the part that couples with the fiber.
    """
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
def tapered_fiber_3d(
    taper_spec=tapered_fiber_linear,
):
    """
    Part that couples to the fiber, plus the converter to the waveguide layer,
    in this case the 3D design.
    """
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
    full_etch=False,
    label="1550",
    label2="test",
):
    """
    Tapered fiber coupler plus mode converter,
    now with extra features like glue spots, alignment ticks, and logos.
    """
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
        layer=Layers.fiber,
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
def tapered_fiber_test(
    tapered_fiber_spec,
    spacing_y=300,
    tapered_fiber_angle=10,
):
    """
    Same-side, U-shaped tapered fiber coupler test.
    """
    c = gf.Component()

    ports = []

    for s in [-1, 1]:
        dev = c.add_ref(
            tapered_fiber_spec()
        ).rotate(tapered_fiber_angle*s).move((0, s*spacing_y/2))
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
    """
    Full device with tapered fiber couplers and long waveguide inbetween,
    potentially with a device like a mux or MZI in the middle for more
    complicated DFG or SQZ experiments.
    """
    c = gf.Component()

    taper_position = chip_length/2 - 1.5e3
    base_position = chip_length/2 - 1.5e3

    if tapered_fiber_spec2 is not None:
        tf2 = c.add_ref(
            tapered_fiber_spec2(bend_side=+1, **kwargs)
        ).rotate(tapered_fiber_angle).move((taper_position, 75))

        p = tf2.ports["o1"].bend_west()
        tf2.move((0, -p.center[1]))
        p = tf2.ports["o1"].bend_west(add_to_component=c, radius=500)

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
    **kwargs,
):
    """
    Different-side tapered fiber in/out coupler test, connected by an S-bend waveguide.
    """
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
