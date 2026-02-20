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
    c = gf.Component()

    kwargs.update({
        "pad_offset_x": 60,
        "layer": Layers.poleelectrode,
        # "ppln_name"
    })
    c.add_ref(ppln_electrode(**kwargs))

    print(kwargs)

    kwargs.update({
        "pad_offset_x": -60,
        "layer": Layers.poleelectrodetop,
        # "window_layer": Layers.polewindow,
        "electrode_phase": np.pi,
        "ppln_name": None
    })

    print(kwargs)

    c.add_ref(ppln_electrode(**kwargs))

    return c


@gf.cell
def ppln_electrode(
    period=None,
    range_x=(0, 1e3),
    max_length=1e3,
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

    # print(ppln_name)
    cc = gf.Component()

    if ppln_name == "":
        ppln_name = cc.name

    if period is None:
        period = 4

    total_length = np.abs(range_x[1] - range_x[0])
    num_segments = int(np.ceil(total_length / max_length))
    segment_length = total_length / num_segments

    pad_pad = 5
    pad_size_window = (pad_size[0] - 2*pad_pad, pad_size[1] - 2*pad_pad)

    pin_dictionary = {}


    if np.isscalar(period):
        data_period = period
    else:
        data_period = np.interp(x, period[0], period[1])

    x_shift = electrode_phase / (2 * np.pi) * data_period

    range_x = (range_x[0] + x_shift, range_x[1] + x_shift)

    x = range_x[0]
    segment_start = None
    c = gf.Component()
    i = 0

    while x < range_x[1]:
        if np.isscalar(period):
            data_period = period
        else:
            data_period = np.interp(x, period[0], period[1])
        pin_width = np.round(duty_cycle * data_period, 2)    # Round to the nearest .01 um = 10 nm

        if pin_width not in pin_dictionary:
            # print(pin_width)
            pin_dictionary[pin_width] = ppln_pins(pin_width, electrode_gap, outer_gap, electrode_tip_aspect, layer) # .flatten()

        d = c << pin_dictionary[pin_width]
        d.center = (x, 0)

        x += data_period

        # initialize segment_start
        if segment_start is None:
            segment_start = range_x[0]-pin_width/2

        if x - segment_start - pin_width > segment_length or x >= range_x[1]:
            segment_end = x - data_period + pin_width/2
            segment_x = (segment_start + segment_end) / 2


            c.flatten()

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

            cc.add_ref(c)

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
    c = gf.Component(
        # name=f"ppln_pin_w={pin_width}"
    )

    pin_taper = electrode_tip_aspect * pin_width
    pin_length = (outer_gap - electrode_gap - pin_taper) / 2

    arm = gf.components.rectangle(
        size=(pin_width, pin_length),
        centered=True,
        layer=layer
    ).get_polygons()[0]
    # arm_tip = gf.components.circle(
    #     radius=pin_width/2,
    #     angle_resolution=10,
    #     layer=layer
    # ).get_polygons()[0]
    arm_tip = gf.components.ellipse(
        radii=(pin_width/2, pin_taper/2),
        angle_resolution=5/electrode_tip_aspect,
        layer=layer
    ).get_polygons()[0]

    for y in [-1, 1]:
        c.add_polygon(arm + (0, y * (outer_gap - pin_length) / 2), layer=layer)
        c.add_polygon(arm_tip + (0, y * (electrode_gap + pin_taper) / 2), layer=layer)

    c.flatten()

    return c