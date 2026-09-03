"""
Periodic-poling electrodes for PPLN.

`ppln_pins` draws one opposing pin pair, `ppln_electrode` lays a train of them along a
range of x at a constant, chirped or interpolated period (or an adaptive-poling box),
and `ppln_electrode_2layer` stacks two such trains half a period apart.
"""
import numpy as np

import gdsfactory as gf
from gdsfactory import logger

from layout.core.layers import Layers
from layout.core.text import text

pad_size_default = (150, 75)
pad_offset_default = (0, -15)

def ppln_electrode_2layer(
    **kwargs
):
    r"""Two-layer poling electrode: `ppln_electrode` drawn twice, the top layer shifted
    by half a period.

    ``**kwargs`` pass through to `ppln_electrode`; ``layer``, ``pad_offset``,
    ``electrode_phase`` and ``name`` are set here. The top layer's ``electrode_phase=pi``
    puts its pins midway between the bottom layer's, so the two masks interleave into one
    pin train at half the pitch, and ``pad_offset_x`` pushes their pads to opposite sides
    of the poling region.

    Not a ``@gf.cell``, for the same reasons as `ppln_electrode`: *name* must be unique
    per call, and the ``_bot``/``_top`` halves raise on a repeat.
    """
    c = gf.Component()

    pad_offset_x = kwargs.pop(
        "pad_offset_x",
        kwargs.get("pad_size", pad_size_default)[0] / 2 + 10
    )
    base_pad_offset_y = kwargs.get("pad_offset", pad_offset_default)[1]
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


def _local_period(period, x, range_x):
    """Poling period at *x*, for a scalar, endpoint-chirped or sampled *period*."""
    if np.isscalar(period):
        return period
    if np.isscalar(period[0]):
        return period[0] + (period[1] - period[0]) * (x - range_x[0]) / (range_x[1] - range_x[0])
    return np.interp(x, period[0], period[1])


# @gf.cell
def ppln_electrode(
    period=None,
    range_x=(0, 1e3),
    max_length=20e3,
    duty_cycle=0.3,
    pad_size=pad_size_default,
    electrode_support_y=20,
    pad_offset=pad_offset_default,
    shift_label=True,
    electrode_gap=12.5,
    electrode_tip_aspect=15,
    electrode_phase=0,
    center_rect_duty=0.5,
    center_rect_height=0,
    outer_gap=64,
    layer=Layers.poleelectrode,
    window_layer=Layers.polewindow,
    name="",
    label_text=None,
) -> gf.Component:
    r"""Generates poling electrodes with the given parameters.

    Deliberately not a ``@gf.cell``, because *period* may be an array pair and the
    segment cells are named explicitly: *name* must therefore be unique per call, and a
    repeat raises. *name* is also drawn as `text` geometry on ``layer`` beside each
    segment's pads, so a component's bounding box grows with the length of its name.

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
        Height of the rail connecting a segment's pins to its pad.
    pad_offset: (float, float)
        Additional offset in x and y direction for the pad position.
    shift_label: bool
        Moves the segment's text label along with the pad.
    electrode_gap, outer_gap, electrode_tip_aspect: float
        Pin geometry; see `ppln_pins`.
    electrode_phase: float
        Shifts the whole pin train by ``electrode_phase / (2 pi)`` of a period.
    center_rect_duty, center_rect_height: float
        Experimental rectangles down the middle of the poling window, confining the
        poled region. Their width follows the period at the start of *range_x*;
        ``center_rect_height=0`` omits them.
    label_text: str OR dict OR None
        Text for the GDS label; a dict is rendered one ``key=value`` per line. None
        falls back to *name*.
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

    # Parse label_text - we want to be able to input a dictionary as well as a string.
    if label_text is None or isinstance(label_text, str):
        pass
    elif isinstance(label_text, dict):
        label_text = "".join([f"{k}={v}\n" for k, v in label_text.items()])
    else:
        raise ValueError("label_text must be a dictionary, string or None.")

    # Parse some other parameters.
    if np.isscalar(range_x):
        range_x = (0, range_x)
    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    segment_length = total_length / num_segments

    logger.debug(
        "ppln_electrode name={} num_segments={} segment_length={:.4f} total_length={:.4f}",
        name, num_segments, segment_length, total_length)

    pad_pad = 2
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)


    def add_pads(c, segment_x, segment_width, apole=False, label_text=None):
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
            apole=True,
            label_text=label_text
        )

        return cc


    # To initialize, we need to know the first pin width.
    data_period = _local_period(period, range_x[0], range_x)
    if data_period <= 0:
        raise ValueError(
            f"ppln_electrode: period={period} is {data_period:g} um at x={range_x[0]:g} um; "
            "the pin train needs a positive poling period")

    # Then use this to calculate an x_shift if our PPLN electrodes are phase-shifted
    # (used for 2layer PPLN).
    x_shift = electrode_phase / (2 * np.pi) * data_period
    range_x = (range_x[0] + x_shift, range_x[1] + x_shift)
    first_period = data_period

    # Initialize variables.
    x = range_x[0]
    segment_start = None
    c = gf.Component(cell_name + "_segment0")
    i = 0
    pin_dictionary = {}

    # Experimental: Add central rectangles that limit poling region
    if center_rect_height > 0:
        w = data_period*center_rect_duty
        center_limiter = gf.components.rectangle(
            size=(w, center_rect_height),
            centered=True,
            layer=layer  # Placed on the same layer as requested
        )
        c.add_ref(center_limiter).move((np.round(x, 3)-data_period/2, 0))
    else:
        center_limiter = None

    while x < range_x[1]:
        # Figure out the local period and pin width.
        data_period = _local_period(period, x, range_x)
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        # Create the geometry if it doesn't exist already.
        if pin_width not in pin_dictionary:
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, electrode_tip_aspect, layer)

        # Add the pin geometry at the correct location.
        # The phase rides the local period, so a chirped train stays interleaved.
        x_pin = x + electrode_phase / (2 * np.pi) * (data_period - first_period)
        c.add_ref(pin_dictionary[pin_width]).move((np.round(x_pin, 3), 0))
        # add central rectangles that limit poling region
        if center_limiter is not None:
           c.add_ref(center_limiter).move((np.round(x_pin, 3)+data_period/2, 0))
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
            add_pads(c, segment_x, segment_width, label_text=label_text)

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
                    text(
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

@gf.cell
def ppln_pins(
    pin_width : float = 1,
    electrode_gap : float = 12.5,
    outer_gap : float = 64,
    electrode_tip_aspect : float = 1,
    layer = Layers.poleelectrode,
) -> gf.Component:
    r"""One opposing pair of PPLN electrode pins, the building block of `ppln_electrode`.

    Parameters
    ----------
    pin_width: float
        Width of each pin's straight arm.
    electrode_gap: float
        Clear gap left between the two pin tips.
    outer_gap: float
        Tip-to-tip span of the whole pair, i.e. the gap between the two rails.
    electrode_tip_aspect: float
        Length of the elliptical tip, in units of *pin_width*.
    """
    c = gf.Component(
        name=f"pins_{pin_width:.2f}_{electrode_gap:.2f}_{outer_gap:.2f}_{electrode_tip_aspect:.2f}"
    )

    # Calculate some values.
    pin_taper = electrode_tip_aspect * pin_width
    pin_length = (outer_gap - electrode_gap - pin_taper) / 2
    if pin_length <= 0:
        raise ValueError(
            f"ppln_pins: a {pin_taper:g} um tip fills the {outer_gap - electrode_gap:g} um "
            f"between electrode_gap={electrode_gap:g} and outer_gap={outer_gap:g} um, "
            "leaving no arm; widen outer_gap or lower electrode_tip_aspect"
        )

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