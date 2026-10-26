"""
Periodic-poling electrodes for PPLN.

:func:`ppln_pins` draws one opposing pin pair, :func:`ppln_electrode` lays a train of them
along a range of x at a constant, chirped or interpolated period (or an adaptive-poling
box), and :func:`ppln_electrode_2layer` stacks two such trains half a period apart.
"""

import gdsfactory as gf
import numpy as np
from gdsfactory import logger

from layout.core.layers import Layers
from layout.core.text import text

pad_size_default = (150, 75)
pad_offset_default = (0, -15)


def ppln_electrode_2layer(pad_offset_x=None, **kwargs):
    r"""Two-layer poling electrode: :func:`ppln_electrode` drawn twice, half a period apart.

    The top layer's ``electrode_phase`` of :math:`\pi` puts its pins midway between the
    bottom layer's, so the two masks interleave into one pin train at half the pitch.
    Not a ``@gf.cell``, for the same reasons as :func:`ppln_electrode`: *name* must be
    unique per call, and the ``_bot``/``_top`` halves raise on a repeat.

    Parameters
    ----------
    pad_offset_x : float, optional
        Offset, in microns, pushing the two layers' pads to opposite sides of the segment
        center so they sit side by side; defaults to half the pad width plus 10 microns.
    **kwargs
        Passed to :func:`ppln_electrode`; ``layer``, ``pad_offset``, ``shift_label`` and
        ``name`` are set here for both layers, and ``electrode_phase`` for the top one.
    """
    c = gf.Component()

    if pad_offset_x is None:
        pad_offset_x = kwargs.get("pad_size", pad_size_default)[0] / 2 + 10
    base_pad_offset_y = kwargs.get("pad_offset", pad_offset_default)[1]
    base_name = kwargs.get("name", "")

    kwargs.update(
        {
            "pad_offset": (pad_offset_x, base_pad_offset_y),
            "layer": Layers.poleelectrode,
            "shift_label": False,
            "name": base_name + "_bot",
        }
    )
    c.add_ref(ppln_electrode(**kwargs))

    kwargs.update(
        {
            "pad_offset": (-pad_offset_x, base_pad_offset_y),
            "layer": Layers.poleelectrodetop,
            "electrode_phase": np.pi,
            "name": base_name + "_top",
        }
    )
    c.add_ref(ppln_electrode(**kwargs))

    return c


def _local_period(period, x, range_x):
    """Poling period at *x*, for a scalar, endpoint-chirped or sampled *period*."""
    if np.isscalar(period):
        return period
    if np.isscalar(period[0]):
        return period[0] + (period[1] - period[0]) * (x - range_x[0]) / (range_x[1] - range_x[0])
    return np.interp(x, period[0], period[1])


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
    r"""Train of :func:`ppln_pins` along *range_x*, or an adaptive-poling box.

    Deliberately not a ``@gf.cell``, because *period* may be an array pair and the
    segment cells are named explicitly from *name*.

    Parameters
    ----------
    period : None or float or (float, float) or (array_like, array_like)
        Poling period, in microns. ``None`` draws an adaptive-poling box to be filled
        in later, instead of a pin train. A single float holds the period constant; a
        pair of floats chirps it linearly across *range_x*; a pair of arrays,
        ``(x_values, period_values)``, interpolates it at each x.
    range_x : (float, float)
        Extent of x, in microns, over which to generate the electrodes.
    max_length : float
        Longest an electrode segment may run, in microns, before it splits into more
        to avoid poling issues.
    duty_cycle : float
        Fraction of each local period the pin occupies; the pin width is ``duty_cycle``
        times the period, rounded to 0.01 microns.
    pad_size : (float, float)
        Pad width and height, in microns.
    electrode_support_y : float
        Height, in microns, of the rail connecting a segment's pins to its pad.
    pad_offset : (float, float)
        Pad placement, in microns: x offsets both pads alike, y moves each one outward
        from the poling axis, so it opens the pad separation by twice its value. A pad
        must stay on its rail, so a positive y, or an x that carries a pad past the end of
        its segment's rail, raises.
    shift_label : bool
        Moves the segment's text label along with the pad.
    electrode_gap, electrode_tip_aspect : float
        Pin geometry; see :func:`ppln_pins`.
    electrode_phase : float
        Phase, in radians, by which the whole pin train shifts; :math:`2\pi` is one
        period.
    center_rect_duty, center_rect_height : float
        Experimental rectangles down the middle of the poling window, confining the
        poled region; height in microns, width the period at the start of *range_x*
        times *center_rect_duty*. ``center_rect_height=0`` omits them.
    outer_gap : float
        Pin geometry; see :func:`ppln_pins`.
    layer : LayerSpec
        GDS layer for the electrodes.
    window_layer : LayerSpec
        GDS layer for the poling windows.
    name : str
        Cell-name suffix, unique per call -- a repeat raises.  It is also drawn as
        :func:`~layout.core.text.text` geometry on ``layer`` beside each segment's pads,
        so the bounding box grows with its length.
    label_text : str or dict, optional
        Text for the GDS label; a dict is rendered one ``key=value`` per line. None
        falls back to *name*.
    """
    if pad_offset[1] > 0:
        raise ValueError(
            f"ppln_electrode: pad_offset[1]={pad_offset[1]:g} lifts each pad {pad_offset[1]:g} um "
            "off its rail; it must be 0 or negative"
        )
    cell_name = "ppln_" + name.replace(" ", "_").replace("\n", "_")
    try:
        cc = gf.Component(name=cell_name)
    except ValueError:
        raise ValueError(
            f"ppln_electrode: component with name {cell_name} already exists. "
            "Please choose a different name for your PPLN electrode. "
            "Generally, try passing the index of the device in the name to ensure uniqueness."
        ) from None

    # Parse label_text: a dict is accepted as well as a string.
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
        name,
        num_segments,
        segment_length,
        total_length,
    )

    pad_pad = 2
    pad_size_window = (pad_size[0] - 2 * pad_pad, pad_size[1] - 2 * pad_pad)

    def add_pads(c, segment_x, segment_width, apole=False, label_text=None):
        if apole:
            _layer = Layers.apoleelectrode
            _window_layer = Layers.apolewindow

            c.add_ref(
                gf.components.rectangle(
                    size=(segment_width, 100), centered=True, layer=Layers.apolemarker
                )
            ).move((segment_x, 0))
            c.add_label(
                (name + "\n" + (label_text or "")).strip(),
                position=(segment_x, 0),
                layer=(Layers.apolemarker[0], 1),
            )
        else:
            _layer = layer
            _window_layer = window_layer

        # A pad reaches its rail only while their x spans meet.
        if 2 * abs(pad_offset[0]) - pad_size[0] > segment_width:
            raise ValueError(
                f"ppln_electrode: a {segment_width:g} um segment leaves its pads off the rail at "
                f"pad_offset[0]={pad_offset[0]:g} with {pad_size[0]:g} um pads; the segment must "
                f"be at least {2 * abs(pad_offset[0]) - pad_size[0]:g} um long"
            )

        # Handle global electrode geometry that applies to the whole segment.
        for y in [-1, 1]:
            # Add connecting electrode that runs from the start pin to the end pin.
            c.add_ref(
                gf.components.rectangle(
                    size=(segment_width, electrode_support_y), centered=True, layer=_layer
                )
            ).move((segment_x, y * (electrode_support_y + outer_gap) / 2))

            # Add pads and window
            pad_position = (
                segment_x + pad_offset[0],
                y * (pad_size[1] + 2 * electrode_support_y + outer_gap + 2 * pad_offset[1]) / 2,
            )
            c.add_ref(gf.components.rectangle(size=pad_size, centered=True, layer=_layer)).move(
                pad_position
            )
            c.add_ref(
                gf.components.rectangle(size=pad_size_window, centered=True, layer=_window_layer)
            ).move(pad_position)

    # The case where we want to adaptively pole.
    if period is None:
        add_pads(
            cc, np.mean(range_x), np.abs(range_x[1] - range_x[0]), apole=True, label_text=label_text
        )

        return cc

    # To initialize, we need to know the first pin width.
    data_period = _local_period(period, range_x[0], range_x)
    if data_period <= 0:
        raise ValueError(
            f"ppln_electrode: period={period} is {data_period:g} um at x={range_x[0]:g} um; "
            "the pin train needs a positive poling period"
        )

    # x_shift for phase-shifted PPLN electrodes (2layer PPLN).
    x_shift = electrode_phase / (2 * np.pi) * data_period
    period_range = range_x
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
        w = data_period * center_rect_duty
        center_limiter = gf.components.rectangle(
            size=(w, center_rect_height),
            centered=True,
            layer=layer,  # Placed on the same layer as requested
        )
        c.add_ref(center_limiter).move((np.round(x, 3) - data_period / 2, 0))
    else:
        center_limiter = None

    while x < range_x[1]:
        # Local period and pin width, read unshifted so both layers see one chirp.
        data_period = _local_period(period, x - x_shift, period_range)
        pin_width = np.round(duty_cycle * data_period, 2)  # Round to the nearest .01 um = 10 nm

        # Create the geometry if it doesn't exist already.
        if pin_width not in pin_dictionary:
            pin_dictionary[pin_width] = ppln_pins(
                pin_width, electrode_gap, outer_gap, electrode_tip_aspect, layer
            )

        # Add the pin geometry, its phase riding the local period.
        x_pin = x + electrode_phase / (2 * np.pi) * (data_period - first_period)
        c.add_ref(pin_dictionary[pin_width]).move((np.round(x_pin, 3), 0))
        # add central rectangles that limit poling region
        if center_limiter is not None:
            c.add_ref(center_limiter).move((np.round(x_pin, 3) + data_period / 2, 0))
        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = x_pin - pin_width / 2

        # End conditions for the current segment
        if x - segment_start - pin_width > segment_length or x >= range_x[1]:
            # Collate variables for the current segment (final position, segment center, etc).
            segment_end = x_pin + pin_width / 2
            segment_x = (segment_start + segment_end) / 2
            segment_width = segment_end - segment_start

            # Handle global electrode geometry that applies to the whole segment.
            add_pads(c, segment_x, segment_width, label_text=label_text)

            # Label the current segment
            if label_text is None:
                label_text = name
            segment_text = f"segment={i}" if num_segments > 1 else ""
            c.add_label(
                (label_text + "\n" + segment_text).strip(),
                position=(segment_x + pad_offset[0] * shift_label, 0),
                layer=(layer[0], 1),
            )
            c.add_ref(
                text(
                    (name + "    " + segment_text).strip(),
                    size=20,
                    layer=(layer[0], 0),
                )
            ).move((segment_x + 10 + pad_offset[0] + pad_size[0] / 2, -80))

            # Add the current segment to the main component.
            cc.add_ref(c)

            # Make a new component for the next segment.
            i += 1
            if x < range_x[1]:
                c = gf.Component(cell_name + f"_segment{i}")
            segment_start = None

    return cc


@gf.cell
def ppln_pins(
    pin_width: float = 1,
    electrode_gap: float = 12.5,
    outer_gap: float = 64,
    electrode_tip_aspect: float = 1,
    layer=Layers.poleelectrode,
) -> gf.Component:
    r"""One opposing pair of PPLN electrode pins, the building block of :func:`ppln_electrode`.

    Parameters
    ----------
    pin_width : float
        Width of each pin's straight arm, in microns.
    electrode_gap : float
        Clear gap left between the two pin tips, in microns.
    outer_gap : float
        Rail-to-rail span of the whole pair, in microns: the two pins, elliptical tips
        included, plus the *electrode_gap* between them.
    electrode_tip_aspect : float
        Height of the ellipse that rounds each tip, in units of *pin_width*; half of it
        shows past the arm.
    """
    c = gf.Component(
        name=f"pins_{pin_width:.2f}_{electrode_gap:.2f}_{outer_gap:.2f}_{electrode_tip_aspect:.2f}"
    )

    # Calculate some values.
    pin_taper = electrode_tip_aspect * pin_width
    pin_length = (outer_gap - electrode_gap - pin_taper) / 2
    if pin_length <= 0:
        raise ValueError(
            f"ppln_pins: two {pin_taper / 2:g} um tips fill the {outer_gap - electrode_gap:g} um "
            f"between electrode_gap={electrode_gap:g} and outer_gap={outer_gap:g} um, "
            "leaving no arm; widen outer_gap or lower electrode_tip_aspect"
        )

    # Get the arm and arm tip polygons, centered at the origin.
    arm = gf.components.rectangle(size=(pin_width, pin_length), centered=True, layer=layer)
    arm_tip = gf.components.ellipse(
        radii=(pin_width / 2, pin_taper / 2), angle_resolution=5 / electrode_tip_aspect, layer=layer
    )

    # Add above and below the waveguide.
    for y in [-1, 1]:
        c.add_ref(arm).move((0, y * (outer_gap - pin_length) / 2))
        c.add_ref(arm_tip).move((0, y * (electrode_gap + pin_taper) / 2))

    # Flatten to merge the arm and arm tip into a single polygon.
    c.flatten()

    return c
