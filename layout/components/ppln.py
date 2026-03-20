"""
PPLN-specific electrodes/waveguides.
"""
import numpy as np

import gdsfactory as gf

from layout.core.layers import Layers

@gf.cell
def ppln_electrode_2layer(
    **kwargs
):
    """
    2-layer PPLN electrode design, with the second layer has a phase shift of pi
    relative to the first layer. Calls ppln_electrode twice with appropriate parameters
    to generate the two layers.
    """
    c = gf.Component()

    pad_offset_x = kwargs.get(
        "pad_offset_x",
         kwargs.get("pad_size", (100, 100))[0] / 2 + 10
    )

    kwargs.update({
        "pad_offset_x": pad_offset_x,
        "layer": Layers.poleelectrode,
    })
    c.add_ref(ppln_electrode(**kwargs))

    kwargs.update({
        "pad_offset_x": -pad_offset_x,
        "layer": Layers.poleelectrodetop,
        "electrode_phase": np.pi,
        "ppln_name": None
    })
    c.add_ref(ppln_electrode(**kwargs))

    return c


@gf.cell
def ppln_electrode(
    period=None,
    range_x=(0, 1e3),
    max_length=1e4,
    duty_cycle=0.3,
    pad_size=(100, 100),
    pad_offset=20,
    pad_offset_x=0,
    electrode_gap=12.5,
    electrode_tip_aspect=1,
    electrode_phase=0,
    outer_gap=64,
    layer=Layers.poleelectrode,
    window_layer=Layers.polewindow,
    ppln_name=""
) -> gf.Component:
    """
    Generates poling electrodes with the given parameters.

    Parameters
    ----------
    period: None OR float OR (float, float) OR (array_like, array_like)
        If `None`, defaults to 4 um.
        If `float`, the period is constant.
        If `(float, float)`, the period is linearly chirped from the first float
        to the second float across the range of x.
        If `(array_like, array_like)`, interpreted as `(x_values, period_values)`
        and the period is interpolated accordingly.
    range_x: (float, float)
        The range of x over which to generate the electrodes.
    max_length: float
        The maximum length of each electrode segment. Longer electrodes will be split
        into multiple segments to avoid poling issues.
    duty_cycle: float
        The duty cycle of the electrodes.
    pad_size: (float, float)
        The size of the pads.
    pad_offset: float
        The offset between the electrode and the pad.
    pad_offset_x: float
        Additional offset in x direction for the pad position.
    """
    cc = gf.Component()

    if ppln_name == "":
        ppln_name = cc.name

    # Parse some parameters.
    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    segment_length = total_length / num_segments
    pad_pad = 5
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)

    # To initialize, we need to know the first pin width.
    if period is None:
        period = 4
    if np.isscalar(period):
        data_period = period
    else:
        data_period = np.interp(range_x[0], period[0], period[1])

    # Then use this to calculate an x_shift if our PPLN electrodes are phase-shifted
    # (used for 2layer PPLN).
    x_shift = electrode_phase / (2 * np.pi) * data_period
    range_x = (range_x[0] + x_shift, range_x[1] + x_shift)

    # Initialize variables.
    x = range_x[0]
    segment_start = None
    c = gf.Component()
    i = 0
    pin_dictionary = {}

    while x < range_x[1]:
        # Figure out the local period and pin width.
        if np.isscalar(period):
            data_period = period
        else:
            data_period = np.interp(x, period[0], period[1])
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        # Create the geometry if it doesn't exist already.
        if pin_width not in pin_dictionary:
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, electrode_tip_aspect, layer)

        # Add the pin geometry at the correct location.
        d = c << pin_dictionary[pin_width]
        d.center = (x, 0)
        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = range_x[0]-pin_width/2

        # End conditions for the current segment
        if x - segment_start - pin_width > segment_length or x >= range_x[1]:
            # Collate variables for the current segment
            segment_end = x - data_period + pin_width/2
            segment_x = (segment_start + segment_end) / 2

            # Flatten the pins that have already been added.
            c.flatten()

            # Handle global electrode geometry that applies to the whole segment.
            for y in [-1, 1]:
                # Add connecting electrode that runs from the start pin to the end pin.
                c.add_ref(
                    gf.components.rectangle(
                        size=(segment_end - segment_start, pad_offset),
                        centered=True,
                        layer=layer
                    )
                ).move((segment_x, y * (pad_offset + outer_gap) / 2))

                # Add pads and window
                pad_position = (segment_x + pad_offset_x, y * (pad_size[1] + 2*pad_offset + outer_gap) / 2)
                c.add_ref(
                    gf.components.rectangle(size=pad_size, centered=True, layer=layer)
                ).move(pad_position)
                c.add_ref(
                    gf.components.rectangle(size=pad_size_window, centered=True, layer=window_layer)
                ).move(pad_position)

            # Label the current segment
            if num_segments == 1:
                current_name = cc.name
            else:
                current_name = f"{cc.name}_{i}"
            c.name = current_name
            if ppln_name is not None:
                c.add_label(
                    ppln_name,
                    position=(segment_x, 0),
                    layer=(layer[0], 1)
                )
                c.add_ref(
                    gf.components.text(
                        ppln_name,
                        size=20,
                        layer=(layer[0], 0),

                    )
                ).move((segment_x + 60 + pad_offset_x, -80))

            # Add the current segment to the main component.
            cc.add_ref(c)

            # Make a new component for the next segment.
            c = gf.Component()

            # Reset segment_start for the next segment
            segment_start = x - pin_width/2
            i += 1

    return cc


@gf.cell
def ppln_pins(
    pin_width : float = 1,
    electrode_gap : float = 12.5,
    outer_gap : float = 64,
    electrode_tip_aspect : float = 1,
    layer = Layers.poleelectrode,
) -> gf.Component:
    """
    Generate the geometry for a single pair of PPLN electrode pins with the given
    parameters. This is used as a building block in ppln_electrode.
    """
    c = gf.Component()

    # Calculate some values.
    pin_taper = electrode_tip_aspect * pin_width
    pin_length = (outer_gap - electrode_gap - pin_taper) / 2

    # Get the arm and arm tip polygons, centered at the origin.
    arm = gf.components.rectangle(
        size=(pin_width, pin_length),
        centered=True,
        layer=layer
    ).get_polygons()[0]
    arm_tip = gf.components.ellipse(
        radii=(pin_width/2, pin_taper/2),
        angle_resolution=5/electrode_tip_aspect,
        layer=layer
    ).get_polygons()[0]

    # Add above and below the waveguide.
    for y in [-1, 1]:
        c.add_polygon(arm + (0, y * (outer_gap - pin_length) / 2), layer=layer)
        c.add_polygon(arm_tip + (0, y * (electrode_gap + pin_taper) / 2), layer=layer)

    # Flatten to merge the arm and arm tip into a single polygon.
    c.flatten()

    return c