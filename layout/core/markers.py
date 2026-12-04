"""
Alignment, lithography-caliper, e-beam and dicing markers.

:func:`marker_cross`, :func:`marker_caliper` and :func:`marker_vernier` draw one marker at
the origin; each ``*_array``, :func:`marker_ebl` and :func:`marker_dicing` stamp markers at
the four chip corners ``(+-chip_shape / 2)``. ``arm_length`` is the center-to-tip length of a
cross arm. Every marker publishes ``center_down`` and ``center_up`` placement ports at its
center. Lengths are in microns.
"""

import gdsfactory as gf
import numpy as np

from layout.core.layers import Layers
from layout.core.text import text


def _place_at_corners(component, cell, chip_shape):
    """Reference ``cell`` into ``component`` at the four ``(+-chip_shape / 2)`` corners."""
    for x in [-1, 1]:
        for y in [-1, 1]:
            component.add_ref(cell).move((x * chip_shape[0] / 2, y * chip_shape[1] / 2))


def _add_center_ports(component, layer):
    """Add the ``center_down`` and ``center_up`` placement ports at the origin."""
    for name, orientation in (("center_down", -90), ("center_up", 90)):
        component.add_port(
            name=name,
            center=(0, 0),
            width=1,
            orientation=orientation,
            layer=layer,
            port_type="placement",
        )


@gf.cell
def marker_cross(arm_length=75, arm_width=0.5, layer=Layers.globalmarker, label=None):
    """Cross marker, with an optional label.

    Parameters
    ----------
    label : str, optional
        Drawn in the bottom right quadrant of the cross.
    """
    c = gf.Component()
    c.add_ref(gf.components.cross(length=2 * arm_length, width=arm_width, layer=layer))

    if label is not None:
        (c << text(label, size=10, layer=layer)).center = (20, -10)

    c.flatten()
    _add_center_ports(c, layer)
    return c


@gf.cell
def marker_cross_array(
    chip_shape=(9000, 6600), arm_length=75, arm_width=0.5, layer=Layers.globalmarker, label=None
):
    """Four :func:`marker_cross` copies at the chip corners."""
    c = gf.Component()
    _place_at_corners(
        c,
        marker_cross(arm_length=arm_length, arm_width=arm_width, layer=layer, label=label),
        chip_shape,
    )
    _add_center_ports(c, layer)
    return c


@gf.cell
def _marker_caliper_arm(
    angle=0, num_notches=10, notch_width=1, layer1=Layers.label, layer2=Layers.globalmarker
):
    """Lithography caliper arm: two notch rows that walk out of registration.

    Parameters
    ----------
    angle : float
        Rotation, in degrees.
    num_notches : int
        Notch pairs on each side of the middle pair.
    layer1, layer2 : Layer
        Inner and outer notch rows.
    """
    c = gf.Component()

    c << gf.components.litho_calipers(
        notch_size=[notch_width, notch_width * 5],
        notch_spacing=5,
        num_notches=num_notches,
        offset_per_notch=0.1,
        row_spacing=notch_width * 0.5,
        layer1=layer1,
        layer2=layer2,
    )

    c.rotate(angle)
    return c


@gf.cell
def marker_caliper(
    arm_length=150,
    arm_width=2,
    num_notches=None,
    layer1=Layers.label,
    layer2=Layers.globalmarker,
    center_square_size=3,
):
    """Caliper marker: four caliper arms around a cross with center squares.

    Parameters
    ----------
    num_notches : int, optional
        Notch pairs on each side of the middle pair; derived from the arm
        dimensions when left as ``None``.
    layer1, layer2 : Layer
        Inner and outer notch rows; ``layer2 = None`` drops the caliper arms.
    center_square_size : float
        Side of the two center squares, in microns.
    """
    c = gf.Component()

    if num_notches is None:
        num_notches = int(arm_length / arm_width / 4) - 1

    if layer2 is not None:
        for i in range(4):
            ang = -90 * i
            arm = c.add_ref(
                _marker_caliper_arm(
                    num_notches=num_notches, notch_width=arm_width, layer1=layer1, layer2=layer2
                )
            )
            arm.move((-arm.center[0], 0))
            arm.rotate(ang)
            arm.move((-arm_length * np.sin(i * np.pi / 2), -arm_length * np.cos(i * np.pi / 2)))

    # The cross, with two small squares meeting at its center.
    r = c << gf.components.rectangle(size=(arm_length - 5, arm_width), centered=True, layer=layer1)
    r.move([5 + (arm_length - 5) / 2, 0])
    r = c << gf.components.rectangle(size=(arm_length - 5, arm_width), centered=True, layer=layer1)
    r.move([-5 - (arm_length - 5) / 2, 0])
    r = c << gf.components.rectangle(size=(arm_width, arm_length - 5), centered=True, layer=layer1)
    r.move([0, 5 + (arm_length - 5) / 2])
    r = c << gf.components.rectangle(size=(arm_width, arm_length - 5), centered=True, layer=layer1)
    r.move([0, -5 - (arm_length - 5) / 2])

    # Two center squares, each growing about its own fixed center.
    square_offset = 1.5
    r = c << gf.components.rectangle(
        size=(center_square_size, center_square_size),
        centered=True,
        layer=layer1,
    )
    r.move([square_offset, square_offset])

    r = c << gf.components.rectangle(
        size=(center_square_size, center_square_size),
        centered=True,
        layer=layer1,
    )
    r.move([-square_offset, -square_offset])

    _add_center_ports(c, layer1)
    return c


@gf.cell
def marker_caliper_array(
    chip_shape=(4500, 3300),
    arm_length=150,
    arm_width=2,
    num_notches=None,
    layer1=Layers.label,
    layer2=Layers.globalmarker,
    center_square_size=3,
):
    """Four :func:`marker_caliper` copies at the chip corners."""
    c = gf.Component()
    _place_at_corners(
        c,
        marker_caliper(
            arm_length=arm_length,
            arm_width=arm_width,
            num_notches=num_notches,
            layer1=layer1,
            layer2=layer2,
            center_square_size=center_square_size,
        ),
        chip_shape,
    )
    _add_center_ports(c, layer1)
    return c


@gf.cell
def _marker_frame(arm_width=2, size=50, layer=Layers.globalmarker):
    """Hollow square frame of outer side ``size`` and border ``arm_width``."""
    D1 = gf.Component()
    D1 << gf.components.rectangle(size=(size, size), layer=layer)

    # Center the cutout inside D1 so the frame border is uniform on all sides.
    D2 = gf.Component()
    (
        D2
        << gf.components.rectangle(size=(size - 2 * arm_width, size - 2 * arm_width), layer=layer)
    ).move((arm_width, arm_width))

    return gf.boolean(A=D1, B=D2, operation="not", layer=layer)


@gf.cell
def marker_vernier(arm_length=150, layer1=Layers.label, layer2=Layers.globalmarker):
    """Box-in-box vernier marker.

    The two lithography steps are read against each other by eye.

    Parameters
    ----------
    arm_length : float
        Sets the whole marker's scale.
    layer1 : Layer
        The cross and a 2x2 grid of frame outlines.
    layer2 : Layer
        2x2 grids of solid squares at an inner and an outer pitch.
    """
    arm_width = arm_length / 30
    square_size = arm_length / 3

    D = gf.Component()
    D << gf.components.cross(length=arm_length * 2, width=arm_width, layer=layer1)

    device_list1 = []
    for _ in [1, 2, 3, 4]:
        D2 = gf.components.rectangle(size=(square_size, square_size), layer=layer2)
        device_list1.append(D2)
    G = gf.grid(
        device_list1,
        spacing=(arm_length / 2, arm_length / 2),
        shape=(2, 2),
        align_x="origin",
        align_y="origin",
    )

    (D << G).center = (0, 0)

    device_list2 = []
    for _ in [1, 2, 3, 4]:
        D3 = _marker_frame(arm_width=arm_width, size=square_size + 4 * arm_width, layer=layer1)
        device_list2.append(D3)
    G2 = gf.grid(
        device_list2,
        spacing=((arm_length) / 2 - arm_width * 4, (arm_length) / 2 - arm_width * 4),
        shape=(2, 2),
        align_x="center",
        align_y="center",
    )
    (D << G2).center = (0, 0)

    device_list1 = []
    a1 = 0.75
    for _ in [1, 2, 3, 4]:
        D4 = gf.components.shapes.rectangle(
            size=(square_size - a1 * arm_width, square_size - a1 * arm_width), layer=layer2
        )
        device_list1.append(D4)
    G3 = gf.grid(
        device_list1,
        spacing=(
            (arm_length - (square_size - a1 * arm_width)) * 2,
            (arm_length - (square_size - a1 * arm_width)) * 2,
        ),
        shape=(2, 2),
        align_x="center",
        align_y="center",
    )
    (D << G3).center = (0, 0)
    _add_center_ports(D, layer1)
    return D


@gf.cell
def marker_vernier_array(
    chip_shape=(9000, 6600), arm_length=150, layer1=Layers.label, layer2=Layers.globalmarker
):
    """Four :func:`marker_vernier` copies at the chip corners."""
    D = gf.Component()
    _place_at_corners(
        D, marker_vernier(arm_length=arm_length, layer1=layer1, layer2=layer2), chip_shape
    )
    _add_center_ports(D, layer1)
    return D


@gf.cell
def marker_square_array(chip_shape=(9000, 6600), size=1000, layer=Layers.wg):
    """Four centered squares at the chip corners."""
    c = gf.Component()
    _place_at_corners(
        c, gf.components.rectangle(size=(size, size), centered=True, layer=layer), chip_shape
    )
    _add_center_ports(c, layer)
    return c


@gf.cell
def marker_ebl(chip_shape=(40000, 8000), layer=Layers.wg):
    """E-beam alignment markers around the chip corners.

    Two crosses and two squares on ``layer`` sit 100 microns off each corner, around a
    400 micron square on ``Layers.shield`` centered on it.
    """
    c = gf.Component()
    w, h = chip_shape

    c.add_ref(
        marker_cross_array(chip_shape=(w - 200, h - 200), arm_length=50, arm_width=5, layer=layer)
    )
    c.add_ref(
        marker_cross_array(chip_shape=(w + 200, h - 200), arm_length=50, arm_width=10, layer=layer)
    )
    c.add_ref(marker_square_array(chip_shape=(w - 200, h + 200), size=15, layer=layer))
    c.add_ref(marker_square_array(chip_shape=(w + 200, h + 200), size=25, layer=layer))
    c.add_ref(marker_square_array(chip_shape=chip_shape, size=400, layer=Layers.shield))

    c.flatten()
    _add_center_ports(c, layer)
    return c


@gf.cell
def marker_dicing(chip_shape=(40000, 8000), facet_length=1000, layer=Layers.wg):
    """Dicing and outline marker crosses at the four chip corners.

    The default parameters are based on YFAv7_250413_AsymAMPMPMDC_WG30cm_v2.

    Parameters
    ----------
    chip_shape : (float, float)
        (x-length, y-length) of the chip, in microns.
    facet_length : float
        Facet length, in microns; the outline markers sit half of it past the chip
        edge in y, and a fixed 500 microns past it in x.
    """
    c = gf.Component()
    w, h = chip_shape

    c.add_ref(marker_cross_array(chip_shape=(w + 50, h), layer=layer, label="dice"))
    c.add_ref(marker_cross_array(chip_shape=(w + 1000, h + facet_length), layer=layer, label="out"))

    c.flatten()
    _add_center_ports(c, layer)
    return c
