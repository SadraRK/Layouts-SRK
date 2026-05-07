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
    new_width: float = None,
    add_to_component: "gf.Component | None" = None,
    cross_section: CrossSectionSpec = None,
    pathlength_list: list = None,
) -> Port:
    """
    Extends a port in the direction of its orientation by a specified distance, optionally changing its width.
    """
    dv = distance * np.array([np.cos(np.deg2rad(port.orientation)), np.sin(np.deg2rad(port.orientation))])
    # new_port = port.copy()
    # new_port.center = port.center + dv
    if new_width is None:
        new_width = port.width
    #     # new_port.width = new_width
    #     new_port.set_width(new_width)
    #     new_port.

    new_port = Port(
        name=port.name,
        center=port.center + dv,
        width=new_width,
        orientation=port.orientation,
        layer=port.layer,
    )

    if add_to_component is not None:
        # old_port_rotated = port.copy()
        new_port_rotated = new_port.copy()
        # new_port_rotated.rotate(180)
        # old_port_rotated.rotate(180)
        if cross_section is None:
            gf.routing.route_quad(add_to_component, port, new_port_rotated, layer=new_port.layer)
        else:
            # cross_section.
            path = gf.path.Path([port.center, new_port.center])
            extruded = gf.path.extrude(path, cross_section=cross_section)
            r = add_to_component.add_ref(extruded)
            r.connect("o1", port)
            # add_to_component.add_ref(gf.routing.route_quad(port, new_port_rotated, cross_section=cross_section))

    if pathlength_list is not None:
        pathlength_list.append(distance)

    return new_port

def bend_towards(
    port: Port,
    orientation: float = 0,
    bend=partial(gf.components.bend_euler_all_angle, radius=200),
    direction_override: int = 0,
    add_to_component: "gf.Component | None" = None,
    cross_section: CrossSectionSpec = None,
    pathlength_list: list = None,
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
        raise ValueError("bend must be a component function")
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

        if cross_section is None:
            extruded = gf.get_component(bend, angle=angle, width=port.width, layer=port.layer)
        else:
            extruded = gf.get_component(bend, angle=angle, cross_section=cross_section)

        # extruded.get_polygons()
        # print(extruded.get_polygons().keys())

        # distance = extruded.get_polygons()[1]/2 - port.width
        distance = 0

        if add_to_component is None:
            add_to_component = gf.Component()
            # add_to_component.add_port(
            #     port.
            # )

        if add_to_component is not None:
            # print(angle, bend, add_to_component)
            b = add_to_component.add_ref_off_grid(
                extruded
                # gf.get_component(bend, angle=angle, width=port.width, layer=port.layer)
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

            # intersection = get_intersection(port, new_port)
            # if intersection is not None:
            #     add_to_component.add_ref(gf.components.rectangle(
            #         size=(50,50),
            #         centered=True,
            #         layer=102
            #     )).move(intersection)

        if pathlength_list is not None:
            pathlength_list.append(distance)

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
    routing_width=None,   # Choose larger
    pathlength_list: list = None,
    **kwargs,
):
    distance = 0

    # dport = get_vector(port2) - get_vector(port1)
    dport = np.array(port2.center) - np.array(port1.center)
    dport /= np.linalg.norm(dport)

    colinear = (
        np.abs(dport.dot(get_vector(port1))) > 0.99 and
        np.abs(dport.dot(get_vector(port2))) > 0.99
    )

    # print("ROUTE0")
    # print(port1)
    # print(port2)
    if (
        np.isclose(np.mod(port1.orientation, 360), np.mod(180+port2.orientation, 360))
        and colinear
    ):

        distance = np.linalg.norm(np.array(port2.center) - np.array(port1.center))

        if routing_width is not None:
            if routing_width != port1.width:
                port1 = extend(
                    port1,
                    distance=taper_length,
                    new_width=routing_width,
                    add_to_component=component
                )
            if routing_width != port2.width:
                port2 = extend(
                    port2,
                    distance=taper_length,
                    new_width=routing_width,
                    add_to_component=component
                )

    # if port1.width == port2.width and routing_width is not None:
    #     if L1 > 2*taper_length + L_bend:
    #         port1 = extend(port1, distance=taper_length, new_width=routing_width, add_to_component=component)
    #         port1_bend = extend(port1_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)
        # component.add_ref(gf.routing.route_quad(port1, port2, layer=port1.layer))
        gf.routing.route_quad(component, port1, port2, layer=port1.layer)


        if pathlength_list is not None:
            pathlength_list.append(distance)

        return
    if np.isclose(port1.orientation, port2.orientation):
        raise NotImplementedError("NotImplemented")

    # if routing_width is not None:
    #     if routing_width != port1.width:
    #         port1 = extend(
    #             port1,
    #             distance=taper_length,
    #             new_width=routing_width,
    #             add_to_component=component
    #         )
    #     if routing_width != port2.width:
    #         port2 = extend(
    #             port1,
    #             distance=taper_length,
    #             new_width=routing_width,
    #             add_to_component=component
    #         )

    kwargs.pop("add_to_component", None)
    port12 = bend_towards(port1, orientation=180+port2.orientation, **kwargs) # , add_to_component=component
    # print(port1.orientation, 180+port2.orientation)
    bend_intersection = get_intersection(port1, port12)
    # print(bend_intersection)

    if bend_intersection is None:
        return


    L_bend = np.sum(get_vector(port1) * (bend_intersection - port1.center))

    if L_bend < 0:
        raise ValueError("Cannot bend backwards! Something went wrong.")

    intersection = get_intersection(port1, port2)

    if intersection is None:
        raise RuntimeError("TODO")

    L1 = np.sum(get_vector(port1) * (intersection - port1.center))
    L2 = np.sum(get_vector(port2) * (intersection - port2.center))


    if min(L1, L2) < L_bend:
        # print(port1.name, port2.name, L1, L2, L_bend)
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
            width1=min(port1.width, port2.width),   # o1 is the small end
            width2=max(port1.width, port2.width),   # o2 is the large end
            layer=port1.layer
        )
        t1 = component.add_ref(taper)

        if min(L1, L2) > taper_length + L_bend:
            # If we have a choice, taper the thinner side at the beginning.
            if port1.width < port2.width:
                t1.connect("o1", port1)
                port1 = t1.ports["o2"].copy()   # The new beginning port is the end of the taper.
                port1_bend0.width = port1_bend.width = port2_bend.width = port1.width
            else:
                t1.connect("o1", port2)
                port2 = t1.ports["o2"].copy()   # The new beginning port is the end of the taper.
                port1_bend0.width = port1_bend.width = port2_bend.width = port2.width
        else:
            # Otherwise, we must taper the longer length. We put the taper at the bend.
            if L1 > L2:
                # Tapering L1
                if port1.width > port2.width:
                    # Connect the small end to the bend.
                    t1.connect("o1", port1_bend.rotate(180))
                    port1_bend = t1.ports["o2"].copy()
                    port1_bend0.width = port2.width # Bend is small
                else:
                    # Connect the small end to the start.
                    t1.connect("o1", port1)
                    port1 = t1.ports["o2"].copy()
                    port1_bend0.width = port1_bend.width = port2_bend.width = port2.width  # Bend is large
            else:
                if port2.width > port1.width:
                    # Connect the small end to the bend.
                    t1.connect("o1", port2_bend.rotate(180))
                    port2_bend = t1.ports["o2"].copy()
                    port1_bend0.width = port1_bend.width = port2_bend.width = port1.width  # Bend is small
                else:
                    # Connect the small end to the start.
                    t1.connect("o1", port2)
                    port2 = t1.ports["o2"].copy()
                    port1_bend0.width = port1_bend.width = port2_bend.width = port2.width  # Bend is large

    bend_distance = []

    bend_towards(
        port1_bend0,
        orientation=180+port2.orientation,
        add_to_component=component,
        pathlength_list=bend_distance,
        **kwargs
    )
    distance += bend_distance[0]
    distance += (L1 + L2 - 2*L_bend)

    # print(distance, L1, L2)

    # print("DISTANCE", distance)

    if pathlength_list is not None:
        pathlength_list.append(distance)

    if port1.width == port2.width and routing_width is not None:
        if L1 > 2*taper_length + L_bend:
            port1 = extend(port1, distance=taper_length, new_width=routing_width, add_to_component=component)
            port1_bend = extend(port1_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)
        if L2 > 2*taper_length + L_bend:
            port2 = extend(port2, distance=taper_length, new_width=routing_width, add_to_component=component)
            port2_bend = extend(port2_bend, distance=-taper_length, new_width=routing_width, add_to_component=component)

    # component.add_ref(gf.routing.route_quad(port1, port1_bend, layer=port1.layer))
    # component.add_ref(gf.routing.route_quad(port2_bend, port2, layer=port2.layer))
    gf.routing.route_quad(component, port1, port1_bend, layer=port1.layer)
    gf.routing.route_quad(component, port2_bend, port2, layer=port2.layer)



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

    # points=[
    #     port1.center,
    #     port1.center + dv1,
    #     port2.center + dv2,
    #     port2.center,
    # ],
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
