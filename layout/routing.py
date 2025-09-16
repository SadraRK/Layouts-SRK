"""
"""
import numpy as np
from functools import partial

import gdsfactory as gf
from gdsfactory.port import Port
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

def extend(
    port: Port,
    distance: float = 10,
    add_to_component: "gf.Component | None" = None
) -> Port:
    dv = distance * np.array([np.cos(np.deg2rad(port.orientation)), np.sin(np.deg2rad(port.orientation))])
    new_port = port.copy()
    new_port.center = port.center + dv

    if add_to_component is not None:
        add_to_component.add_ref(gf.routing.route_quad(port, new_port, layer=new_port.layer))

    return new_port

def bend_towards(
    port: Port,
    orientation: float = 0,
    bend=partial(gf.components.bend_euler, radius=200),
    direction_override: int = 0,
    add_to_component: "gf.Component | None" = None,
) -> "Port | gf.Component":
    # print(port.name, port.orientation, "->", orientation)
    dv1_perp = np.array([np.sin(np.deg2rad(port.orientation)), np.cos(np.deg2rad(port.orientation))])
    if direction_override:
        direction = direction_override
    else:
        dv2 = np.array([np.cos(np.deg2rad(orientation)), np.sin(np.deg2rad(orientation))])
        direction = -1 if (np.sum(dv1_perp * dv2) > 0) else 1

    if np.mod(orientation, 360) == np.mod(port.orientation, 360):
        return port

    if np.isscalar(bend):
        # Calculate the new position of the port after bending
        bend_center = port.center + direction * bend * dv1_perp
        new_position = bend_center + direction * bend * np.flip(dv2)

        new_port = port.copy()
        new_port.center = new_position
        new_port.orientation = orientation
    else:
        angle = np.mod(180 + port.orientation - orientation, 360) - 180

        # if direction != np.sign(angle):
        #     angle = -angle

        extruded = gf.get_component(bend, angle=angle, width=port.width, layer=port.layer)

        extruded.ports

        if add_to_component is None:
            add_to_component = gf.Component()
            add_to_component.add_port(port)

        if add_to_component is not None:
            # print(angle, bend, add_to_component)
            b = add_to_component.add_ref(
                gf.get_component(bend, angle=angle, width=port.width, layer=port.layer)
            )
            b.connect("o2", port)
            new_port = b.ports["o1"].copy()
            new_port.name = port.name
            # new_port.center = b.ports["o2"].center

            # add_to_component.add_ref(gf.components.rectangle(
            #     size=(50,50),
            #     centered=True,
            #     layer=100
            # )).move(port.center)
            # add_to_component.add_ref(gf.components.rectangle(
            #     size=(50,50),
            #     centered=True,
            #     layer=101
            # )).move(new_port.center)

            intersection = get_intersection(port, new_port)
            # if intersection is not None:
            #     add_to_component.add_ref(gf.components.rectangle(
            #         size=(50,50),
            #         centered=True,
            #         layer=102
            #     )).move(intersection)

    return new_port

def bend_west(port: Port, **kwargs) -> Port:
    return bend_towards(port, orientation=180, **kwargs)

def bend_east(port: Port, **kwargs) -> Port:
    return bend_towards(port, orientation=0, **kwargs)

def bend_north(port: Port, **kwargs) -> Port:
    return bend_towards(port, orientation=90, **kwargs)

def bend_south(port: Port, **kwargs) -> Port:
    return bend_towards(port, orientation=-90, **kwargs)

def bend_by(port: Port, angle: float = 90, **kwargs) -> Port:
    return bend_towards(port, orientation=port.orientation + angle, **kwargs)

smoothing = gf.path.smooth

def get_intersection(
    port1 : Port,
    port2 : Port,
):
    """
    Returns the point at which two ports' center lines intersect.

    Doesn't use linalg package to avoid dependency issues.
    """
    x1, y1 = port1.center
    x2, y2 = port2.center
    theta1 = np.deg2rad(port1.orientation)
    theta2 = np.deg2rad(port2.orientation)

    # Line 1: (x1, y1) + t1 * (cos(theta1), sin(theta1))
    # Line 2: (x2, y2) + t2 * (cos(theta2), sin(theta2))

    A = np.array([
        [np.cos(theta1), -np.cos(theta2)],
        [np.sin(theta1), -np.sin(theta2)]
    ])
    b = np.array([x2 - x1, y2 - y1])

    if np.abs(np.linalg.det(A)) < 1e-6:
        return None

    t = np.linalg.solve(A, b)
    t1 = t[0]
    intersection_point = port1.center + t1 * np.array([np.cos(theta1), np.sin(theta1)])

    return intersection_point

def get_vector(port: Port) -> np.ndarray:
    return np.array([np.cos(np.deg2rad(port.orientation)), np.sin(np.deg2rad(port.orientation))])

def route0(
    component : gf.Component,
    port1 : Port,
    port2 : Port,
    taper_length : float = 100,
    **kwargs,
):
    port12 = bend_towards(port1, orientation=180+port2.orientation, **kwargs) # , add_to_component=component
    bend_intersection = get_intersection(port1, port12)
    L_bend = np.sum(get_vector(port1) * (bend_intersection - port1.center))

    if L_bend < 0:
        raise ValueError("Cannot bend backwards! Something went wrong.")

    intersection = get_intersection(port1, port2)

    if intersection is None:
        print("FAIL!")
        return None

    L1 = np.sum(get_vector(port1) * (intersection - port1.center))
    L2 = np.sum(get_vector(port2) * (intersection - port2.center))


    if min(L1, L2) < L_bend:
        print(port1.name, port2.name, L1, L2, L_bend)
        component.add_ref(gf.components.rectangle(
            size=(50,50),
            centered=True,
            layer=200
        )).move(intersection)
        port12 = bend_towards(port1, orientation=180+port2.orientation, add_to_component=component, **kwargs) #
        return
        # raise ValueError(f"Cannot bend backwards! Something went wrong. {(L1, L2,
        # L_bend)}")

    port1_bend =  port1.copy()
    port1_bend.center = port1.center + (L1 - L_bend) * get_vector(port1)
    port1_bend0 = port1_bend.copy()
    port2_bend = port2.copy()
    port2_bend.center = port2.center + (L2 - L_bend) * get_vector(port2)

    if port1.width != port2.width:
        if max(L1, L2) < taper_length + L_bend:
            raise ValueError(f"Cannot taper! Not enough length. {(L1, L2, taper_length)}")

        taper = gf.components.taper(
            length=taper_length,
            width1=min(port1.width, port2.width),
            width2=max(port1.width, port2.width),
            layer=port1.layer
        )
        t1 = component.add_ref(taper)

        # if min(L1, L2) > taper_length + L_bend:
        #     # If we have a choice, choose smaller side to taper
        #     port = port1 if port1.width < port2.width else port2
        #     new_width = max(port1.width, port2.width)
        # else:
        #     # Otherwise, we must taper the longer length.
        #     port = port1 if L1 > L2 else port2
        #     new_width = port1.width if L1 <= L2 else port2.width

        if min(L1, L2) > taper_length + L_bend:
            # If we have a choice, choose thinner side to taper
            if port1.width < port2.width:
                t1.connect("o1", port1)
                port1 = t1.ports["o2"].copy()
                port1_bend.width = port1.width
            else:
                t1.connect("o1", port2)
                port2 = t1.ports["o2"].copy()
                port2_bend.width = port2.width

            # new_width = max(port1.width, port2.width)
        else:
            # Otherwise, we must taper the longer length.
            # port = port1 if L1 > L2 else port2
            # new_width = port1.width if L1 <= L2 else port2.width

            if L1 > L2:
                if port1.width > port2.width:
                    t1.connect("o1", port1_bend.rotate(180))
                    port1_bend = t1.ports["o2"].copy()
                    port1_bend0.width = port2.width
                else:
                    t1.connect("o1", port1)
                    port1 = t1.ports["o2"].copy()
            else:
                if port2.width > port1.width:
                    t1.connect("o1", port2)
                    port2 = t1.ports["o2"].copy()
                else:
                    t1.connect("o2", port2_bend.rotate(180))
                    port2_bend = t1.ports["o1"].copy()
                    port1_bend0.width = port2.width

    # port_bend_start = port1.copy()
    # port_bend_start.center = port1.center + (L1 - L_bend) * get_vector(port1)

    # port_bend_end = bend_towards(port_bend_start, orientation=180+port2.orientation, add_to_component=component, **kwargs)

    # component.add_ref(gf.routing.route_quad(port1, port_bend_start, layer=port1.layer))
    # component.add_ref(gf.routing.route_quad(port_bend_end, port2, layer=port2.layer))

    # port_bend_end =
    bend_towards(port1_bend0, orientation=180+port2.orientation, add_to_component=component, **kwargs)

    component.add_ref(gf.routing.route_quad(port1, port1_bend, layer=port1.layer))
    component.add_ref(gf.routing.route_quad(port2_bend, port2, layer=port2.layer))



def route(
    port1 : Port,
    port2 : Port,
    smoothing=smoothing,
):
    # c = gf.Component()
    # if port1.width != port2.width:
    #     raise RuntimeError("TODO: taper")
    # if port1.layer != port2.layer:
    #     raise RuntimeError("TODO: layer")

    R = 100

    dv1 = (R*1.5) * np.array([np.cos(np.deg2rad(port1.orientation)), np.sin(np.deg2rad(port1.orientation))])
    dv2 = (R*1.5) * np.array([np.cos(np.deg2rad(port2.orientation)), np.sin(np.deg2rad(port2.orientation))])

    points=[
        port1.center,
        port1.center + dv1,
        port2.center + dv2,
        port2.center,
    ],
    # path = gf.Path(points)
    path = smoothing(
        points=[
            port1.center,
            port1.center + dv1,
            port2.center + dv2,
            port2.center,
        ],
        radius=R,
    )

    cross_section = None

    if cross_section is None:
        return gf.path.extrude(path, width=port1.width, layer=port1.layer)
    else:
        return gf.path.extrude(path, cross_section=cross_section)
