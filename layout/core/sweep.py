"""
Centered grids of a device factory, one placement per point of a parameter sweep.
"""

import gdsfactory as gf
import numpy as np


def sweep(
    device_spec,
    pitch=(500, 500),
    sweep={},
    label="",
) -> gf.Component:
    """A centered grid of ``device_spec`` placements, one per point of a one- or two-axis sweep.

    Not a ``@gf.cell``: the cell is named ``"sweep_" + label`` by hand.

    Parameters
    ----------
    device_spec : callable
        Called once per grid point with the swept parameters and a generated ``label`` naming
        the device index and its swept values -- so it has to accept ``label``.
    pitch : tuple of float
        Column and row spacing, in microns.
    sweep : dict or tuple
        A single-key ``{parameter: values}`` dict sweeps along x; a pair ``(x, y)`` of them
        sweeps both axes. Only the first two entries are read, so a third axis is dropped
        without warning. An entry that is not a non-empty dict leaves that axis alone --
        ``None``, ``{}``, absent, or an item of any other iterable -- so the default and a
        bare string alike build one unswept placement.
    """
    name = "sweep_" + label
    try:
        c = gf.Component(name)
    except ValueError:
        raise ValueError(
            f"sweep: component with name {name} already exists. Pass a distinct label; "
            "the grid is placement-specific, so each call needs its own cell name."
        ) from None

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
                label_ += f"\n{x_key}={x:.3f}" if isinstance(x, float) else f"\n{x_key}={x}"
            if y_key is not None:
                label_ += f"\n{y_key}={y:.3f}" if isinstance(y, float) else f"\n{y_key}={y}"

            kwargs["label"] = label_

            dev = c.add_ref(device_spec(**kwargs))
            dev.move((x_positions[i], y_positions[j]))

    return c
