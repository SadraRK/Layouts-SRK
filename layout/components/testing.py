"""Test-structure builders: parameter-sweep grids and grating-to-grating loopbacks."""

import numpy as np
import gdsfactory as gf

from layout.components.gratings import grating
from layout.core.layers import Layers
from layout.core.routing import connect


def sweep(
    device_spec,
    pitch=(500, 500),
    sweep={},
    label="",
) -> gf.Component:
    """A centred grid of ``device_spec`` placements, one per point of a one- or two-axis sweep.

    Not a ``@gf.cell``: the cell is named ``"sweep_" + label`` by hand.

    Parameters
    ----------
    device_spec : callable
        Called once per grid point with the swept parameter and a generated ``label`` naming
        the device index and its swept values -- so it has to accept ``label``.
    pitch : tuple of float
        Column and row spacing, um.
    sweep : dict OR tuple
        A single-key ``{parameter: values}`` dict sweeps along x; a pair ``(x, y)`` of them
        sweeps both axes.  An entry that is ``None``, empty or absent leaves that axis
        alone, so the default builds a single placement.
    """
    name = "sweep_" + label
    c = gf.Component(name)

    if isinstance(sweep, dict):
        sweep = (sweep,)
    try:
        axes = tuple(sweep)[:2]
    except TypeError as e:
        raise ValueError("sweep must be a dict or a tuple of dicts") from e
    axes += (None,) * (2 - len(axes))

    x_sweep, y_sweep = (a if isinstance(a, dict) and a else None for a in axes)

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
def grating_sweep(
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
    """Grating -> ``device_spec`` -> grating test structure, routed from the device's own ports.

    ``ports`` names the two device ports the gratings attach to -- ``("o1", "o3")`` when the
    device has an ``o3``, else ``("o1", "o2")`` -- and their orientations pick the shape:

    * both facing west: the device points left, so both gratings go on its left, ``separation``
      apart;
    * one north and one south, bounding box narrower than 500 um: both gratings sit below the
      device and one route loops around the right and over the top of the box to reach the
      north-facing port;
    * one north and one south, box 500 um or wider: both gratings stay clear off the left edge
      (three bend radii, plus ``shift_grating_x``) and the two ports route straight to them.

    Passing ``shape`` as ``(x, y)`` overrides all three: the device is moved 40 um clear of the
    first grating and the route turns at ``(x, y/2)`` and ``(x/2, y)`` on its way to the second.
    With no ``device_spec`` the two gratings are looped straight back to each other. ``label``
    is drawn beside the input grating; its default names the grating and device cells instead.

    *separation* is *added* to the output grating's offset from the input one -- the
    opposite sign to :func:`layout.components.gratings.grating_loopback`, which subtracts
    it, so ``separation=(0, 100)`` moves the output grating *up*.  Where the device ports
    are vertical ``dx`` displaces the input grating along ``-x`` instead.
    """
    bend_kwargs = dict(bend_kwargs)      # the branches below fill in defaults

    c = gf.Component()
    sub = gf.Component(label + c.name)


    if device_spec is None:
        gra = grating_spec(**kwargs)
    else:
        gra = grating_spec()

    g1 = c.add_ref(gra).rotate(180)
    g2 = c.add_ref(gra).rotate(-90)

    c1 = np.array(g1.center)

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
                    radius = bend_kwargs.setdefault("radius", 50)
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
    if label == "test_grating":
        label = str(g1.name) + "\n" + (str(d.name) if d else "")

    c.add_label(
        label,
        np.array(g1.center) - c1,
        layer=(Layers.wg[0], 1),
    )

    ref = sub.add_ref(c)
    ref.move(-np.array(ref.center))

    return sub
