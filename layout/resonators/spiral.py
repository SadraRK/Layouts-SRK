"""
Spiral ring resonator: two stacked spirals closed into one long loop.
"""

import gdsfactory as gf
from kfactory import kdb
from gdsfactory import logger

from layout.core.layers import Layers
from layout.core.routing import connect


@gf.cell
def spiral_ring(
    width_ring: float = 1.5,
    length_ring: float = 1000000,
    spiral_spacing: float = 10,
    length_contact_spiral: float = 50,
    n_loops: int = 10,
):
    r"""Closed ring made from two identical spirals, one stacked below the other.

    A spiral's drawn length is affine in the straight length it is asked for, so two
    trial spirals fix that line and *length_ring* is inverted through it.  The
    extensions and the two routes that close the loop are not counted, so the drawn
    round trip runs long; ``info["length"]`` is the drawn round trip, while
    ``info["actual_two_spiral_length"]`` and ``info["length_error"]`` report what the
    spirals alone came to.

    Parameters
    ----------
    width_ring : float
        Ring waveguide width, in microns.
    length_ring : float
        Desired combined length of the two spirals, in microns.
    spiral_spacing : float
        Spacing between adjacent turns, in microns.
    length_contact_spiral : float
        Vertical clearance left between the two spirals, in microns.
    n_loops : int
        Number of turns in each spiral.

    Returns
    -------
    gf.Component
        Placement port ``ring_coupler_center`` at the coupler face.
    """

    c = gf.Component()

    cs = gf.CrossSection(
        sections=[
            gf.Section(
                width=width_ring,
                offset=0,
                layer=Layers.wg,
                port_names=("o1", "o2"),
            ),
        ],
        radius=80,
    )

    # Two trial spirals calibrate the length model.
    trial_straight_1 = 100.0
    trial_straight_2 = 200.0

    trial_spiral_1 = gf.components.spiral(
        length=trial_straight_1,
        spacing=spiral_spacing,
        cross_section=cs,
        n_loops=n_loops,
    )

    trial_spiral_2 = gf.components.spiral(
        length=trial_straight_2,
        spacing=spiral_spacing,
        cross_section=cs,
        n_loops=n_loops,
    )

    # Actual optical path lengths of the trial spirals
    trial_total_1 = float(trial_spiral_1.info["length"])
    trial_total_2 = float(trial_spiral_2.info["length"])

    # Spiral length is affine in the straight length: total = slope * straight + intercept.
    slope = (
        trial_total_2 - trial_total_1
    ) / (
        trial_straight_2 - trial_straight_1
    )

    intercept = trial_total_1 - slope * trial_straight_1

    # Since there are two identical spirals
    target_spiral_length = length_ring / 2

    # Solve for the required straight-length input
    required_straight_length = (
        target_spiral_length - intercept
    ) / slope

    if required_straight_length <= 0:
        raise ValueError(
            f"Requested ring length {length_ring:.3f} um is too short "
            f"for n_loops={n_loops} and spacing={spiral_spacing} um."
        )

    # The spiral at the solved straight length.
    spiral = gf.components.spiral(
        length=required_straight_length,
        spacing=spiral_spacing,
        cross_section=cs,
        n_loops=n_loops,
    )

    actual_spiral_length = float(spiral.info["length"])
    actual_two_spiral_length = 2 * actual_spiral_length

    # Stack the two spirals.
    upper_ref = c << spiral
    lower_ref = c << spiral

    lower_ref.movey(
        upper_ref.ymin
        - length_contact_spiral
        - lower_ref.ymax
    )

    up1 = upper_ref.ports["o1"]
    up2 = upper_ref.ports["o2"]
    lo1 = lower_ref.ports["o1"]
    lo2 = lower_ref.ports["o2"]

    dx = abs(
        spiral.ports["o2"].center[0]
        - spiral.ports["o1"].center[0]
    )

    # Close the ring; these extensions are deliberately left out of length_ring.
    up1 = up1.extend(
        dx + spiral_spacing,
        add_to_component=c,
    )

    lo1 = lo1.extend(
        dx,
        add_to_component=c,
    )

    lo2 = lo2.extend(
        spiral_spacing,
        add_to_component=c,
    )

    connect(
        up2,
        lo1,
        method="ata",
        radius=100,
        add_to_component=c,
    )

    connect(
        up1,
        lo2,
        method="ata",
        radius=100,
        add_to_component=c,
    )

    # Placement port at the coupler face.
    ring_midpoint = (
        c.xmax,
        (up1.center[1] + lo2.center[1]) / 2,
    )

    c.add_port(
        name="ring_coupler_center",
        center=ring_midpoint,
        width=width_ring,
        orientation=180,
        layer=Layers.wg,
        port_type="placement",
    )

    # Length bookkeeping.
    region = kdb.Region(c.kdb_cell.begin_shapes_rec(gf.get_layer(Layers.wg))).merged()
    drawn_round_trip = region.area() * c.kcl.dbu ** 2 / width_ring

    c.info["length"] = float(drawn_round_trip)
    c.info["target_two_spiral_length"] = length_ring
    c.info["actual_two_spiral_length"] = actual_two_spiral_length
    c.info["single_spiral_length"] = actual_spiral_length
    c.info["straight_length_input"] = required_straight_length
    c.info["length_error"] = actual_two_spiral_length - length_ring

    logger.debug(
        "spiral_ring fit slope={:.6f} intercept={:.3f} straight_input={:.3f}",
        slope, intercept, required_straight_length)
    logger.debug(
        "spiral_ring target={:.3f} per_spiral={:.3f} actual={:.3f} error={:.3f}",
        length_ring, actual_spiral_length, actual_two_spiral_length,
        actual_two_spiral_length - length_ring)

    return c
