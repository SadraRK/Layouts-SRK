import numpy as np
from functools import partial

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from layout.core.paths import GDS

import gdsfactory as gf

name = __file__.split(os.sep)[-1].split(".")[0]
print(name)


c = gf.Component("FIN")
fname = name
fname_out = os.path.join(GDS, fname + ".gds")


@gf.cell
def ppln_electrode(
    period=None,
    range_x=(0, 10e3),
    max_length=1e3,
    duty_cycle=0.5,
    pad_size=(100, 100),
    pad_offset=20,
    pad_offset_x=0,
    electrode_gap=5,
    outer_gap=20,
    layer=(32, 0),
    window_layer=(33, 0),
    name="unnamed_ppln"
):
    c = gf.Component()

    if period is None:
        period = 4

    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    print(num_segments)
    segment_length = total_length / num_segments

    pad_pad = 5
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)

    pin_dictionary = {}

    x = range_x[0]
    segment_start = None
    i = 0

    while x < range_x[1]:
        if np.isscalar(period):
            data_period = period
        else:
            data_period = np.interp(x, period[0], period[1])
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        if pin_width not in pin_dictionary:
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, layer)

        c.add_ref(pin_dictionary[pin_width]).move((x, 0))

        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = -pin_width/2

        if x - segment_start > segment_length or x >= range_x[1]:
            segment_end = x - data_period + pin_width/2
            segment_x = (segment_start + segment_end) / 2

            for y in [-1, 1]:
                # Add connecting electrode segment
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
                current_name = name
            else:
                current_name = f"{name}_{i}"
            c.add_label(
                current_name,
                position=(segment_x, 0),
                layer=(layer[0], 1)
            )

            # Reset segment_start for the next segment
            segment_start = x - pin_width/2
            i += 1

    c.flatten()
    return c

@gf.cell
def ppln_pins(pin_width, electrode_gap, outer_gap, layer=(32, 0)):
    c = gf.Component()

    pin_length = (outer_gap - electrode_gap - pin_width) / 2

    for y in [-1, 1]:
        c.add_ref(
            gf.components.rectangle(
                size=(pin_width, pin_length),
                centered=True,
                layer=layer
            )
        ).move((0, y * (outer_gap - pin_length) / 2))
        c.add_ref(
            gf.components.circle(
                radius=pin_width/2,
                layer=layer
            )
        ).move((0, y * (electrode_gap + pin_width) / 2))

    return c

c.add_ref(ppln_electrode())

c.write_gds(fname_out, tolerance=1e-10)