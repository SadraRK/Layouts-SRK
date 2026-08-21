import numpy as np
import gdsfactory as gf
from functools import partial

from layout.components.gratings import grating
from layout.core.layers import Layers
from layout.core.routing import connect

# @gf.cell
def sweep(
    device_spec,
    pitch=(500, 500),
    sweep={},
    label="",
) -> gf.Component:
    name = "sweep_" + label
    c = gf.Component(name) # + str(device_spec))

    x_sweep = None
    y_sweep = None

    if isinstance(sweep, dict):
        x_sweep = sweep
    else:
        try:
            if isinstance(sweep[0], dict):
                x_sweep = sweep[0]
            if isinstance(sweep[1], dict):
                y_sweep = sweep[1]
        except Exception:
            raise ValueError("sweep must be a dict or a tuple of dicts")

    if x_sweep is not None:
        if len(x_sweep.keys()) != 1:
            raise ValueError("x_sweep must be a dict with a single key")
        x_key = list(x_sweep.keys())[0]
        x_values = x_sweep[x_key]
    else:
        x_key = None
        x_values = [0]

    if y_sweep is not None:
        if len(y_sweep.keys()) != 1:
            raise ValueError("y_sweep must be a dict with a single key")
        y_key = list(y_sweep.keys())[0]
        y_values = y_sweep[y_key]
    else:
        y_key = None
        y_values = [0]

    k = 0

    x_positions = np.arange(len(x_values)) * float(pitch[0])
    x_positions -= np.mean(x_positions)
    y_positions = np.arange(len(y_values)) * float(pitch[1])
    y_positions -= np.mean(y_positions)

    for j, y in enumerate(y_values):
        for i, x in enumerate(x_values):
            kwargs = {}
            if x_key is not None:
                kwargs[x_key] = x
            if y_key is not None:
                kwargs[y_key] = y

            label_ = label
            label_ += f"\ndev={k}"
            k += 1
            if x_key is not None:
                label_ += f"\n{x_key}={x:.3f}"
            if y_key is not None:
                label_ += f"\n{y_key}={y:.3f}"

            kwargs["label"] = label_

            dev = c.add_ref(device_spec(**kwargs))
            dev.move((x_positions[i], y_positions[j]))

    return c

@gf.cell
def test_grating(
    device_spec=None,
    grating_spec=grating,
    ports=None, # ("o1", "o2")
    separation=(-50, 50),
    shape=None,
    shift_grating_x=0,
    label: str = "test_grating",
    bend_kwargs={},
    **kwargs,
):
    """Grating-to-grating test structure, optionally through *device_spec*.

    With ``reduce_etaloning`` a short tap coupler with radiating tapers is
    inserted so reflections do not etalon between the gratings.
    """
    c = gf.Component()
    sub = gf.Component(label + c.name)


    if device_spec is None:
        gra = grating_spec(**kwargs)
    else:
        gra = grating_spec()

    g1 = c.add_ref(gra).rotate(180)
    g2 = c.add_ref(gra).rotate(-90)

    c1 = np.array(g1.center)
    c2 = np.array(g2.center)

    d = None

    if device_spec is not None:
        d = c.add_ref(device_spec(**kwargs))

        if ports is None:
            if "o3" in d.ports:
                ports = ("o1", "o3")
            else:
                ports = ("o1", "o2")

        p1 = d.ports[ports[0]]
        p2 = d.ports[ports[1]]

        if shape is None:
            if p1.orientation == 180 and p2.orientation == 180:
                # Device is pointing towards the left so gratings all go on the left.
                g1.connect("o1", p2.extend(10), allow_width_mismatch=True)
                connect(g1.ports["o1"], p2, method="linear", add_to_component=c, **bend_kwargs)
                g2.move(np.array(g1.center) - c1 + np.array(separation))
                connect(g2.ports["o1"], p1, add_to_component=c, **bend_kwargs)

            elif (
                (p1.orientation == 90 and p2.orientation == 270) or
                (p2.orientation == 90 and p1.orientation == 270)
            ):
                # Ports are vertical.
                # Get bounding box of device to determine how far to move the second grating.
                padding = 8
                bbox = d.bbox()
                base = np.array((p1.x, bbox.p1.y))

                if bbox.width() < 500:
                    # Gratings start on the lower left and loop around the upper right.
                    base[1] -= padding
                    g1.move((base[0] - separation[0], base[1]))
                    g2.move((base[0], base[1] + separation[1]))

                    pright = p1.copy(orientation=90, center=(bbox.right+padding, bbox.center().y))
                    ptop = p1.copy(orientation=180, center=(bbox.center().x, bbox.top+padding))

                    connect(g1.ports["o1"], pright.flipped(), add_to_component=c, **bend_kwargs)
                    connect(pright, ptop.flipped(), add_to_component=c, **bend_kwargs)
                    if p2.orientation == 90:
                        connect(p1, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p2, ptop, add_to_component=c, **bend_kwargs)
                    else:
                        connect(p2, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p1, ptop, add_to_component=c, **bend_kwargs)
                else:
                    # Gratings stay entirely on the left side.
                    bend_kwargs.setdefault("radius", 50)
                    radius = bend_kwargs.get("radius", 50)
                    base[0] -= 3 * radius - shift_grating_x
                    base[1] += 2*padding
                    g1.move((base[0] - separation[0], base[1]))
                    g2.move((base[0], base[1] + separation[1]))

                    bend_kwargs.setdefault("method", "ata")

                    if p2.orientation == 90:
                        connect(p2, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p1, g1.ports["o1"], add_to_component=c, **bend_kwargs)
                    else:
                        connect(p1, g2.ports["o1"], add_to_component=c, **bend_kwargs)
                        connect(p2, g1.ports["o1"], add_to_component=c, **bend_kwargs)
        else:
            g1.move((-separation[0], 0))
            g2.move((0, separation[1]))

            pright = p1.copy(orientation=90, center=(shape[0], shape[1]/2))
            ptop = p1.copy(orientation=180, center=(shape[0]/2, shape[1]))

            # d.connect(ports[0], g1.ports["o1"].extend(10), allow_width_mismatch=True)

            d.move((g1.ports["o1"].x+40, 0))

            p1 = d.ports[ports[0]]
            p2 = d.ports[ports[1]]

            connect(g1.ports["o1"], p1, add_to_component=c, **bend_kwargs)
            connect(p2, pright.flipped(), add_to_component=c, **bend_kwargs)
            connect(pright, ptop.flipped(), add_to_component=c, **bend_kwargs)
            connect(ptop, g2.ports["o1"], add_to_component=c, **bend_kwargs)
    else:
        # Grating only case.
        g2.move(separation)
        connect(g1.ports["o1"], g2.ports["o1"], add_to_component=c, **bend_kwargs)

    # Label where the input grating is.
    if label is "test_grating":
        label = str(g1.name) + "\n" + (str(d.name) if d else "")

    c.add_label(
        label,
        np.array(g1.center) - c1,
        layer=(Layers.wg[0], 1),
    )

    ref = sub.add_ref(c)
    ref.move(-np.array(ref.center))

    return sub