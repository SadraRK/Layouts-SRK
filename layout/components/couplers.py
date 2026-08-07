"""
MMIs, Y-junctions, directional couplers, X-crossings, edge couplers, mode transformers, etc.
"""
import numpy as np
from functools import partial

import gdsfactory as gf
# from gdsfactory.typings import CrossSectionSpec # Ran add it, maybe can be deleted (Not sure if you define your cross)

from layout.core.layers import Layers
from layout.core.ports import Port
from layout.core.routing import connect

# Port helpers (bend_*, …) are methods on every gf.Port; see layout.core.ports.

@gf.cell
def crossing(
    layer=Layers.wg,
    width=2,
    base_width=.8,
    length=14,
    taper_length=4,
    base_length=50,
):
    x = np.array([-base_length/2, -length/2-taper_length, -length/2, length/2, length/2+taper_length, base_length/2])
    y = np.array([base_width/2, base_width/2, width/2, width/2, base_width/2, base_width/2])

    x = np.concatenate((x, -x))
    y = np.concatenate((y, -y))

    c = gf.Component()

    c.add_polygon(
        list(zip(x, y)),
        layer=layer
    )
    c.add_polygon(
        list(zip(y, x)),
        layer=layer
    )

    for i in range(4):
        port = c.add_port(
            name=f"o{i+1}",
            center=(np.cos(i*np.pi/2)*base_length/2, np.sin(i*np.pi/2)*base_length/2),
            width=base_width,
            orientation=i*90,
            layer=layer
        )
        # Each port terminates a straight-through waveguide spanning the
        # crossing (o1-o3, o2-o4), so it reports that full length.
        port.info["pathlength"] = float(base_length)

    return c

@gf.cell
def crossing_bent(
    crossing=crossing,
):
    c = gf.Component()
    cross = c.add_ref_off_grid(crossing()).drotate(45)

    # All four fan-out bends turn 45 deg at the same radius, so they share
    # one arc length; measure it once off the first bend.
    p1 = cross.ports["o1"].bend_north(add_to_component=c)
    p2 = cross.ports["o2"].bend_north(add_to_component=c)
    p3 = cross.ports["o3"].bend_south(add_to_component=c)
    p4 = cross.ports["o4"].bend_south(add_to_component=c)

    base = cross.ports["o1"]
    dlength = p1.pathlength - base.pathlength

    # Each chained port accumulated the crossing waveguide plus its own bend;
    # the partner port across the crossing adds one more (equal) bend.
    for name, port in [("o1", p1), ("o2", p2), ("o3", p3), ("o4", p4)]:
        c.add_port(name, port=port.copy(pathlength=base.pathlength + 2*dlength))

    return c

# Legacy name — the tapeout scripts import this; remove once they migrate.
crossing_tapered = crossing_bent

@gf.cell
def y_junction(
    layer=Layers.wg,
    width=2,
    base_width=2,
    taper_length=4,
):
    """Placeholder: draws a stock gdsfactory ``coupler`` (not a Y-junction).

    The parameters are currently ignored and no ports are exposed.
    """
    c = gf.Component()
    coupler = gf.components.coupler(
        gap=1,
        length=58.5,
    )
    c.add_ref(coupler)

    return c

@gf.cell
def directional_coupler(
    layer=Layers.wg,
    width=.8,
    gap=1,
    length=58.5,
    radius=100,
    bend_angle=10,
):
    c = gf.Component()

    # Each waveguide (upper o2-o3, lower o1-o4) is drawn from the coupler
    # center outward as two port chains: a straight of length/2, then a
    # circular fan-out arc.  Chain ports carry exact orientations
    # (±bend_angle; the old extruded-path ports were ~0.07 deg off) and
    # accumulate their pathlength as they draw.
    bend = partial(gf.components.bend_circular_all_angle, radius=radius)

    for sign, name_east, name_west in [(+1, "o3", "o2"), (-1, "o4", "o1")]:
        start = Port((0, sign * (gap + width) / 2), 0, width=width, layer=layer)
        east = (start
            .extend(length/2, add_to_component=c)
            .bend_by(sign * bend_angle, bend=bend, add_to_component=c))
        west = (start.flipped()
            .extend(length/2, add_to_component=c)
            .bend_by(-sign * bend_angle, bend=bend, add_to_component=c))

        # Every port reports its full waveguide — both halves of its chain —
        # the same arm length for all four (half the total drawn waveguide).
        total = east.pathlength + west.pathlength
        c.add_port(name_east, port=east.copy(pathlength=total))
        c.add_port(name_west, port=west.copy(pathlength=total))

    # Corner aliases for the o-numbered ports.
    for alias, name in [("ur", "o3"), ("ul", "o2"), ("lr", "o4"), ("ll", "o1")]:
        c.add_port(alias, port=c.ports[name])

    return c

@gf.cell
def directional_coupler_straight(
    directional_coupler_spec=directional_coupler,
    dy=None,
    angle_out=0,
) -> gf.Component:
    c = gf.Component()
    cross = c.add_ref(directional_coupler_spec())

    lr = cross.ports["lr"]
    ll = cross.ports["ll"]
    ur = cross.ports["ur"]
    ul = cross.ports["ul"]

    if dy is None:
        # Coupler-arm pathlength each fan-out chain starts from; subtracted
        # back out below to isolate the bends drawn on each side.
        start = {name: cross.ports[name].pathlength
                 for name in ("lr", "ll", "ur", "ul")}

        lr = lr.bend_by(angle_out, add_to_component=c)
        ll = ll.bend_by(-angle_out, add_to_component=c)
        ur = ur.bend_by(-angle_out, add_to_component=c)
        ul = ul.bend_by(angle_out, add_to_component=c)

        lr = lr.bend_east(add_to_component=c)
        ll = ll.bend_west(add_to_component=c)
        ur = ur.bend_east(add_to_component=c)
        ul = ul.bend_west(add_to_component=c)

        # A port's waveguide also includes the bends drawn at its partner
        # across the coupler (lr-ll share the lower waveguide, ur-ul the
        # upper); each port already holds coupler arm + this side's bends.
        partner = {"lr": "ll", "ll": "lr", "ur": "ul", "ul": "ur"}
        bent = {"lr": lr, "ll": ll, "ur": ur, "ul": ul}
        for name, port in bent.items():
            other = partner[name]
            c.add_port(name, port=port.copy(
                pathlength=port.pathlength
                + bent[other].pathlength - start[other]))

        return c

    else:
        raise NotImplementedError(
            "directional_coupler_straight: dy= (fan-out to a target port "
            "separation) is not implemented; use angle_out= instead")
    

@gf.cell
def mzi_coupler_4port(
    layer=Layers.wg,
    coupler_spec=directional_coupler,
    arm_length: float = 200.0,
    delta_length: float = 0.0,
    # cross_section: CrossSectionSpec = "strip",
) -> gf.Component:
    """Four-port Mach-Zehnder coupler.

    Ports:
        o1: upper-left external port
        o2: lower-left external port
        o3: lower-right external port
        o4: upper-right external port

    The upper path can be used as the bus waveguide.
    The lower path can be connected to a resonator.
    """
    c = gf.Component()

    dc1 = c.add_ref(coupler_spec())
    dc2 = c.add_ref(coupler_spec())

    # Put the second directional coupler on the right.
    dc2.dmove((arm_length, 0))

    connect(dc1.ports["o4"], dc2.ports["o1"], method="ata", add_to_component=c)
    connect(dc1.ports["o3"], dc2.ports["o2"], method="ata", add_to_component=c)
     
    # p = dc1.ports["o4"]

    # p = p.extend(100, add_to_component=c)
    # p = p.bend_south(add_to_component=c)

    # External ports.
    c.add_port("o1", port=dc1.ports["o1"])
    c.add_port("o2", port=dc1.ports["o2"])
    c.add_port("o3", port=dc2.ports["o3"])
    c.add_port("o4", port=dc2.ports["o4"])

    return c

if __name__ == "__main__":
    gf.gpdk.PDK.activate()

    c = mzi_coupler_4port()

    print(c.ports)      # Check ports
    # print(c.references) # Check hierarchy

    c.show()
