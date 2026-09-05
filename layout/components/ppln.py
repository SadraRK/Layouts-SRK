"""
PPLN-specific electrodes/waveguides.
"""
import numpy as np

import gdsfactory as gf
from gdsfactory import logger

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

    pad_offset_x = kwargs.pop(
        "pad_offset_x",
        kwargs.get("pad_size", (100, 100))[0] / 2 + 10
    )
    base_pad_offset_y = kwargs.get("pad_offset", (0, 0))[1]
    base_name = kwargs.get("name", "")

    kwargs.update({
        "pad_offset": (pad_offset_x, base_pad_offset_y),
        "layer": Layers.poleelectrode,
        "shift_label": False,
        "name": base_name + "_bot",
    })
    c.add_ref(ppln_electrode(**kwargs))

    kwargs.update({
        "pad_offset": (-pad_offset_x, base_pad_offset_y),
        "layer": Layers.poleelectrodetop,
        "electrode_phase": np.pi,
        "name": base_name + "_top",
    })
    c.add_ref(ppln_electrode(**kwargs))

    return c


# @gf.cell
def ppln_electrode(
    period=None,
    range_x=(0, 1e3),
    max_length=1e4,
    duty_cycle=0.3,
    pad_size=(100, 100),
    electrode_support_y=20,
    pad_offset=(0, 0),
    shift_label=True,
    electrode_gap=12.5,
    electrode_tip_aspect=1,
    electrode_phase=0,
    outer_gap=64,
    layer=Layers.poleelectrode,
    window_layer=Layers.polewindow,
    name="",
    label_text=None,
) -> gf.Component:
    """
    Generates poling electrodes with the given parameters.

    Parameters
    ----------
    period: None OR float OR (float, float) OR (array_like, array_like)
        If `None`, makes a box instead of a PPLN pattern. This box will later be filled in.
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
    electrode_support_y: float
        The offset between the electrode and the pad.
    pad_offset: (float, float)
        Additional offset in x and y direction for the pad position.
    """
    cell_name = "ppln_" + name.replace(" ", "_").replace("\n", "_")
    try:
        cc = gf.Component(name=cell_name)
    except ValueError:
        raise ValueError(
            f"ppln_electrode: component with name {cell_name} already exists. "
            "Please choose a different name for your PPLN electrode. "
            "Generally, try passing the index of the device in the name to ensure uniqueness."
        )

    # Parse some parameters.
    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    segment_length = total_length / num_segments

    logger.debug(
        "ppln_electrode name={} num_segments={} segment_length={:.4f} total_length={:.4f}",
        name, num_segments, segment_length, total_length)

    pad_pad = 2
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)

    def add_pads(c, segment_x, segment_width, apole=False):
        if apole:
            _layer = Layers.apoleelectrode
            _window_layer = Layers.apolewindow

            c.add_ref(
                gf.components.rectangle(
                    size=(segment_width, 100),
                    centered=True,
                    layer=Layers.apolemarker
                )
            ).move((segment_x, 0))
            c.add_label(
                (name + "\n" + (label_text or "")).strip(),
                position=(segment_x, 0),
                layer=(Layers.apolemarker[0], 1)
            )
        else:
            _layer = layer
            _window_layer = window_layer

        # Handle global electrode geometry that applies to the whole segment.
        for y in [-1, 1]:
            # Add connecting electrode that runs from the start pin to the end pin.
            c.add_ref(
                gf.components.rectangle(
                    size=(segment_width, electrode_support_y),
                    centered=True,
                    layer=_layer
                )
            ).move((segment_x, y * (electrode_support_y + outer_gap) / 2))

            # Add pads and window
            pad_position = (segment_x + pad_offset[0], y * (pad_size[1] + 2*electrode_support_y + outer_gap + 2*pad_offset[1]) / 2)
            c.add_ref(
                gf.components.rectangle(size=pad_size, centered=True, layer=_layer)
            ).move(pad_position)
            c.add_ref(
                gf.components.rectangle(size=pad_size_window, centered=True, layer=_window_layer)
            ).move(pad_position)


    # The case where we want to adaptively pole.
    if period is None:
        add_pads(
            cc,
            np.mean(range_x),
            np.abs(range_x[1] - range_x[0]),
            apole=True
        )

        return cc


    # To initialize, we need to know the first pin width.
    if np.isscalar(period):
        data_period = period
    else:
        if np.isscalar(period[0]):
            data_period = period[0]
        else:
            data_period = np.interp(range_x[0], period[0], period[1])

    # Then use this to calculate an x_shift if our PPLN electrodes are phase-shifted
    # (used for 2layer PPLN).
    x_shift = electrode_phase / (2 * np.pi) * data_period
    range_x = (range_x[0] + x_shift, range_x[1] + x_shift)

    # Initialize variables.
    x = range_x[0]
    segment_start = None
    c = gf.Component(cell_name + "_segment0")
    i = 0
    pin_dictionary = {}
    while x < range_x[1]:
        # Figure out the local period and pin width.
        if np.isscalar(period):
            data_period = period
        else:
            if np.isscalar(period[0]):
                data_period = period[0] + (period[1] - period[0]) * (x - range_x[0]) / (range_x[1] - range_x[0])
            else:
                data_period = np.interp(x, period[0], period[1])
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        # Create the geometry if it doesn't exist already.
        if pin_width not in pin_dictionary:
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, electrode_tip_aspect, layer)

        # Add the pin geometry at the correct location.
        # d = c << pin_dictionary[pin_width]
        # d.center = (np.round(x, 3), 0)  # Round position to nearest nm
        c.add_ref(pin_dictionary[pin_width]).move((np.round(x, 3), 0))
        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = range_x[0]-pin_width/2

        # End conditions for the current segment
        if x - segment_start - pin_width > segment_length or x >= range_x[1]:
            # Collate variables for the current segment (final position, segment center, etc).
            segment_end = x - data_period + pin_width/2
            segment_x = (segment_start + segment_end) / 2
            segment_width = segment_end - segment_start

            # Handle global electrode geometry that applies to the whole segment.
            add_pads(c, segment_x, segment_width)

            # Label the current segment
            if name is not None:
                if label_text is None:
                    label_text = name
                segment_text = (f"segment={i}" if num_segments > 1 else "")
                c.add_label(
                    (label_text + "\n" + segment_text).strip(),
                    position=(segment_x + pad_offset[0] * shift_label, 0),
                    layer=(layer[0], 1)
                )
                c.add_ref(
                    gf.components.text(
                        (name + "    " + segment_text).strip(),
                        size=20,
                        layer=(layer[0], 0),
                    )
                ).move((segment_x + 10 + pad_offset[0] + pad_size[0]/2, -80))

            # Add the current segment to the main component.
            cc.add_ref(c)

            # Make a new component for the next segment.
            i += 1
            c = gf.Component(cell_name + f"_segment{i}")
            segment_start = x - pin_width/2

    return cc

# @gf.cell
def ppln_electrode_metal(
    period=None,
    range_x=(0, 1e3),
    max_length=1e4,
    duty_cycle=0.3,
    pad_size=(100, 100),
    electrode_support_y=20,
    pad_offset=(200, 0),
    shift_label=True,
    electrode_gap=12.5,
    electrode_tip_aspect=1,
    electrode_phase=0,
    outer_gap=64,
    layer=Layers.poleelectrode,
    window_layer=Layers.polewindow,
    name="",
    label_text=None,
    # --- Added parameters for the central blocks ---
    center_rect_duty = 0.5,   # If None, defaults to pin_width
    center_rect_height=7.0,   # Adjust based on your electrode_gap (12.5)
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
    electrode_support_y: float
        The offset between the electrode and the pad.
    pad_offset: (float, float)
        Additional offset in x and y direction for the pad position.
    """
    cell_name = "ppln_" + name.replace(" ", "_").replace("\n", "_")
    cc = gf.Component(name=cell_name)

    # Parse some parameters.
    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    segment_length = total_length / num_segments
    pad_pad = 2
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)

    # To initialize, we need to know the first pin width.
    if period is None:
        period = 4
    if np.isscalar(period):
        data_period = period
    else:
        if np.isscalar(period[0]):
            data_period = period[0]
        else:
            data_period = np.interp(range_x[0], period[0], period[1])

    # Then use this to calculate an x_shift if our PPLN electrodes are phase-shifted
    # (used for 2layer PPLN).
    x_shift = electrode_phase / (2 * np.pi) * data_period
    range_x = (range_x[0] + x_shift, range_x[1] + x_shift)

    # Initialize variables.
    x = range_x[0]
    segment_start = None
    c = gf.Component(cell_name + "_segment0")
    i = 0
    pin_dictionary = {}

    # add central rectangles that limit poling region
    w = period*center_rect_duty
    c.add_ref(
        gf.components.rectangle(
            size=(w, center_rect_height),
            centered=True,
            layer=layer  # Placed on the same layer as requested
        )
    ).move((np.round(x, 3)-period/2, 0))

    while x < range_x[1]:
        # Figure out the local period and pin width.
        if np.isscalar(period):
            data_period = period
        else:
            if np.isscalar(period[0]):
                data_period = period[0] + (period[1] - period[0]) * (x - range_x[0]) / (range_x[1] - range_x[0])
            else:
                data_period = np.interp(x, period[0], period[1])
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        # Create the geometry if it doesn't exist already.
        if pin_width not in pin_dictionary:
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, electrode_tip_aspect, layer)

        # Add the pin geometry at the correct location.
        # d = c << pin_dictionary[pin_width]
        # d.center = (np.round(x, 3), 0)  # Round position to nearest nm
        c.add_ref(pin_dictionary[pin_width]).move((np.round(x, 3), 0))

        # add central rectangles that limit poling region
        # w = center_rect_width if center_rect_width is not None else pin_width
        c.add_ref(
            gf.components.rectangle(
                size=(w, center_rect_height),
                centered=True,
                layer=layer  # Placed on the same layer as requested
            )
        ).move((np.round(x, 3)+period/2, 0))
        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = range_x[0]-pin_width/2

        # End conditions for the current segment
        if x - segment_start - pin_width > segment_length or x >= range_x[1]:
            # Collate variables for the current segment (final position, segment center, etc).
            segment_end = x - data_period + pin_width/2
            segment_x = (segment_start + segment_end) / 2
            segment_width = segment_end - segment_start

            # Flatten the pins that have already been added.
            # c.flatten()

            # Handle global electrode geometry that applies to the whole segment.
            for y in [-1, 1]:
                # Add connecting electrode that runs from the start pin to the end pin.
                c.add_ref(
                    gf.components.rectangle(
                        size=(segment_end - segment_start, electrode_support_y),
                        centered=True,
                        layer=layer
                    )
                ).move((segment_x, y * (electrode_support_y + outer_gap) / 2))

                # Add pads and window
                pad_position = (segment_x + pad_offset[0], y * (pad_size[1] + 2*electrode_support_y + outer_gap + 2*pad_offset[1]) / 2)
                c.add_ref(
                    gf.components.rectangle(size=pad_size, centered=True, layer=layer)
                ).move(pad_position)
                c.add_ref(
                    gf.components.rectangle(size=pad_size_window, centered=True, layer=window_layer)
                ).move(pad_position)

            # Label the current segment
            if name is not None:
                if label_text is None:
                    label_text = name
                segment_text = (f"segment={i}" if num_segments > 1 else "")
                c.add_label(
                    (label_text + "\n" + segment_text).strip(),
                    position=(segment_x + pad_offset[0] * shift_label, 0),
                    layer=(layer[0], 1)
                )
                c.add_ref(
                    gf.components.text(
                        (name + "    " + segment_text).strip(),
                        size=20,
                        layer=(layer[0], 0),
                    )
                ).move((segment_x + 10 + pad_offset[0] + pad_size[0]/2, -80))

            # Add the current segment to the main component.
            cc.add_ref(c)

            # Make a new component for the next segment.
            i += 1
            c = gf.Component(name + f"_segment{i}")
            segment_start = x - pin_width/2

    return cc

def pad_electrode_metal(
    period=None,
    range_x=(0, 1e3),
    max_length=1e4,
    duty_cycle=0.3,
    pad_size=(100, 100),
    electrode_support_y=45,
    pad_offset=(200, 0),
    shift_label=True,
    electrode_gap=8,
    electrode_tip_aspect=1,
    electrode_phase=0,
    outer_gap=12.5,
    layer=Layers.poleelectrode,
    window_layer=Layers.polewindow,
    name="",
    label_text=None,
    # --- Added parameters for the central blocks ---
    center_rect_duty = 0.5,   # If None, defaults to pin_width
    center_rect_height=7.0,   # Adjust based on your electrode_gap (12.5)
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
    electrode_support_y: float
        The offset between the electrode and the pad.
    pad_offset: (float, float)
        Additional offset in x and y direction for the pad position.
    """
    cell_name = "ppln_" + name.replace(" ", "_").replace("\n", "_")
    cc = gf.Component(name=cell_name)

    # Parse some parameters.
    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    segment_length = total_length / num_segments
    pad_pad = 2
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)

    # To initialize, we need to know the first pin width.
    if period is None:
        period = 4
    if np.isscalar(period):
        data_period = period
    else:
        if np.isscalar(period[0]):
            data_period = period[0]
        else:
            data_period = np.interp(range_x[0], period[0], period[1])

    # Then use this to calculate an x_shift if our PPLN electrodes are phase-shifted
    # (used for 2layer PPLN).
    x_shift = electrode_phase / (2 * np.pi) * data_period
    range_x = (range_x[0] + x_shift, range_x[1] + x_shift)

    # Initialize variables.
    x = range_x[0]
    segment_start = None
    c = gf.Component(cell_name + "_segment0")
    i = 0
    pin_dictionary = {}

    # add central rectangles that limit poling region
    w = period*center_rect_duty
    c.add_ref(
        gf.components.rectangle(
            size=(w, center_rect_height),
            centered=True,
            layer=layer  # Placed on the same layer as requested
        )
    ).move((np.round(x, 3)-period/2, 0))

    while x < range_x[1]:
        # Figure out the local period and pin width.
        if np.isscalar(period):
            data_period = period
        else:
            if np.isscalar(period[0]):
                data_period = period[0] + (period[1] - period[0]) * (x - range_x[0]) / (range_x[1] - range_x[0])
            else:
                data_period = np.interp(x, period[0], period[1])
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        # Create the geometry if it doesn't exist already.
        if pin_width not in pin_dictionary:
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, electrode_tip_aspect, layer)

        # Add the pin geometry at the correct location.
        # d = c << pin_dictionary[pin_width]
        # d.center = (np.round(x, 3), 0)  # Round position to nearest nm
        # c.add_ref(pin_dictionary[pin_width]).move((np.round(x, 3), 0))

        # add central rectangles that limit poling region
        # w = center_rect_width if center_rect_width is not None else pin_width
        c.add_ref(
            gf.components.rectangle(
                size=(w, center_rect_height),
                centered=True,
                layer=layer  # Placed on the same layer as requested
            )
        ).move((np.round(x, 3)+period/2, 0))
        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = range_x[0]-pin_width/2

        # End conditions for the current segment
        if x - segment_start - pin_width > segment_length or x >= range_x[1]:
            # Collate variables for the current segment (final position, segment center, etc).
            segment_end = x - data_period + pin_width/2
            segment_x = (segment_start + segment_end) / 2
            segment_width = segment_end - segment_start

            # Flatten the pins that have already been added.
            # c.flatten()

            # Handle global electrode geometry that applies to the whole segment.
            for y in [-1, 1]:
                # Add connecting electrode that runs from the start pin to the end pin.
                c.add_ref(
                    gf.components.rectangle(
                        size=(segment_end - segment_start, electrode_support_y),
                        centered=True,
                        layer=layer
                    )
                ).move((segment_x, y * (electrode_support_y + outer_gap) / 2))

                # Add pads and window
                pad_position = (segment_x + pad_offset[0], y * (pad_size[1] + 2*electrode_support_y + outer_gap + 2*pad_offset[1]) / 2)
                c.add_ref(
                    gf.components.rectangle(size=pad_size, centered=True, layer=layer)
                ).move(pad_position)
                c.add_ref(
                    gf.components.rectangle(size=pad_size_window, centered=True, layer=window_layer)
                ).move(pad_position)

            # Label the current segment
            if name is not None:
                if label_text is None:
                    label_text = name
                segment_text = (f"segment={i}" if num_segments > 1 else "")
                c.add_label(
                    (label_text + "\n" + segment_text).strip(),
                    position=(segment_x + pad_offset[0] * shift_label, 0),
                    layer=(layer[0], 1)
                )
                c.add_ref(
                    gf.components.text(
                        (name + "    " + segment_text).strip(),
                        size=20,
                        layer=(layer[0], 0),
                    )
                ).move((segment_x + 10 + pad_offset[0] + pad_size[0]/2, -80))

            # Add the current segment to the main component.
            cc.add_ref(c)

            # Make a new component for the next segment.
            i += 1
            c = gf.Component(name + f"_segment{i}")
            segment_start = x - pin_width/2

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
    c = gf.Component(
        name=f"pins_{pin_width:.2f}_{electrode_gap:.2f}_{outer_gap:.2f}_{electrode_tip_aspect:.2f}"
    )

    # Calculate some values.
    pin_taper = electrode_tip_aspect * pin_width
    pin_length = (outer_gap - electrode_gap - pin_taper) / 2

    # Get the arm and arm tip polygons, centered at the origin.
    arm = gf.components.rectangle(
        size=(pin_width, pin_length),
        centered=True,
        layer=layer
    )
    arm_tip = gf.components.ellipse(
        radii=(pin_width/2, pin_taper/2),
        angle_resolution=5/electrode_tip_aspect,
        layer=layer
    )

    # Add above and below the waveguide.
    # for y in [-1, 1]:
    #     c.add_polygon(arm + (0, y * (outer_gap - pin_length) / 2), layer=layer)
    #     c.add_polygon(arm_tip + (0, y * (electrode_gap + pin_taper) / 2), layer=layer)
    for y in [-1, 1]:
        c.add_ref(arm).move((0, y * (outer_gap - pin_length) / 2))
        c.add_ref(arm_tip).move((0, y * (electrode_gap + pin_taper) / 2))

    # Flatten to merge the arm and arm tip into a single polygon.
    c.flatten()

    return c