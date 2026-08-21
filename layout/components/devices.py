"""Rebuild a frozen photonicspipeline device layout, optionally litho-biased.

A waveguide device is stored as CSR polygons plus ports. Each waveguide is drawn as a
*ribbon* -- one edge out, the other edge back -- so its centreline and half-width come back
exactly, and a litho bias becomes arithmetic on those rather than an approximate polygon
offset. ``bias_width`` and ``bias_spacing`` carry the meanings
:func:`layout.components.couplers.directional_coupler` gives them:

* ``bias_width`` fattens every guide about its own centreline, so the centre-to-centre pitch
  is held and the gap closes by the same amount -- an under-etch.
* ``bias_spacing`` moves the arms apart, holding the drawn width.

Net: ``width = w + bias_width``, ``gap = g + bias_spacing - bias_width``,
``pitch = p + bias_spacing``, the same algebra as the parametric coupler.

Not every device is a ribbon (a tapered fiber coupler stores a ``profile`` instead, and its
ports do not sit on the polygon boundary at all). Rather than bias those approximately, the
extractor validates what it recovers against the file's own ports and raises when they
disagree -- the ``layout.components.pdk`` contract is that a renderer which cannot reproduce
committed geometry exactly must not restyle it.
"""

import numpy as np
import gdsfactory as gf
from gdsfactory import logger

from layout.core import layers

#: A port centre has to land this close (um) to the outline to cut it.
_CAP_TOL = 1e-6

#: How far a recovered width may sit from the one the file declares. pp rounds a stored port
#: width to about a nanometre, while a mis-paired pair of edges is out by the whole pitch --
#: so this only has to separate those two, not measure anything.
_WIDTH_TOL = 5e-3


def _dedupe(poly):
    """Drop consecutive and closing duplicate vertices; pp writes them at segment joins."""
    keep = [0] + [i for i in range(1, len(poly)) if not np.allclose(poly[i], poly[i - 1])]
    poly = poly[keep]
    if len(poly) > 1 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    return poly


def _cut(poly, centre):
    """Where a port centre cuts an outline: vertex ``i``, or ``i + 0.5`` for the edge after it.

    The end of an arm is wherever a port sits, not the halfway point of the vertex list: pp
    writes some caps as a vertex at the port centre and others as a bare edge whose midpoint
    is the centre, and one file uses both conventions at opposite ends. ``None`` when the
    centre lies on neither.
    """
    mids = (poly + np.roll(poly, -1, axis=0)) / 2
    at_vertex = np.hypot(*(poly - centre).T)
    at_edge = np.hypot(*(mids - centre).T)
    i, j = int(at_vertex.argmin()), int(at_edge.argmin())
    if at_vertex[i] <= _CAP_TOL and at_vertex[i] <= at_edge[j]:
        return float(i)
    if at_edge[j] <= _CAP_TOL:
        return j + 0.5
    return None


def _split_arm(poly, ports, element_name, index):
    """One ribbon polygon -> ``(centres, halves, [names at one end, names at the other])``.

    ``halves`` is the stored half-*vector*, not a recomputed path normal: pp offsets its
    ribbons vertically even around the arcs, and one file offsets them along the port angle
    instead. Biasing along whatever the writer used is what keeps zero bias a no-op.
    """
    where = "arm {} of {!r}".format(index, element_name) if element_name else "arm {}".format(index)
    poly = _dedupe(poly)
    # Keyed by cut, not by port name: a pp coupler files its corner aliases (ll/ul/ur/lr) as
    # ports of their own, and two names at one centre are still one end of one waveguide.
    ends = {}
    for name, port in ports.items():
        cut = _cut(poly, np.asarray(port["center"], dtype=float).ravel())
        if cut is not None:
            ends.setdefault(cut, []).append(name)
    if len(ends) != 2:
        raise ValueError(
            "Cannot resolve {} into a waveguide: {} points of its outline sit on a stored port "
            "centre, expected 2. Only ribbon-drawn devices can be biased.".format(
                where, len(ends)))

    # Walking the outline from one cut round to the other gives one edge, and the rest of the
    # way round gives the other backwards. A cut on a vertex is the apex of an end face and
    # belongs to neither edge, which the strict comparisons drop; a cut on a bare edge falls
    # between two vertices and so drops nothing.
    (cut_a, names_a), (cut_b, names_b) = sorted(ends.items())
    step = (np.arange(len(poly)) - cut_a) % len(poly)
    span = (cut_b - cut_a) % len(poly)
    walk = np.argsort(step)
    along = step[walk]
    edge_a = poly[walk[(along > 0) & (along < span)]]
    edge_b = poly[walk[along > span]][::-1]
    if len(edge_a) != len(edge_b) or not len(edge_a):
        raise ValueError(
            "Cannot resolve {} into a waveguide: its two edges have {} and {} points, so they "
            "do not pair.".format(where, len(edge_a), len(edge_b)))

    centres = (edge_a + edge_b) / 2
    halves = (edge_a - edge_b) / 2
    widths = 2 * np.hypot(*halves.T)
    if not np.all(widths > 0):
        raise ValueError("Cannot resolve {} into a waveguide: it has a zero-width point.".format(where))
    if np.any(np.sum(halves[:-1] * halves[1:], axis=1) <= 0):
        raise ValueError(
            "Cannot resolve {} into a waveguide: its offset flips sign, so the two edges are "
            "mis-paired.".format(where))

    # Validate against the file, never against the polygon: any even vertex list rebuilds
    # exactly from any split, so a round-trip proves nothing. The ports are the ground truth.
    named = [names_a, names_b]
    for end, names in zip((0, -1), named):
        stored = float(ports[names[0]]["width"])
        if abs(widths[end] - stored) > _WIDTH_TOL:
            raise ValueError(
                "Cannot resolve {} into a waveguide: it is {:.4f} um wide at port {!r}, which "
                "the file declares {:.4f} um wide.".format(where, widths[end], names[0], stored))
    return centres, halves, named


#: Design-block keys this library draws from. The rest of the block describes the *simulation*
#: (``Dn``, ``bar``/``cross``, ``L_c_xsec``, ``margin``) or a cross-section variant layout does
#: not draw (``theta_deg``, ``trench``); they are carried in ``component.info``, not drawn.
_DESIGN_KEYS = {"a": "width", "gap": "gap", "L_c": "length", "R": "radius"}


def render_design(design, bias_width=0, bias_spacing=0, element_name=""):
    """Draw a parametric device from its stored ``design`` block.

    pp's newer device elements carry design *parameters* instead of polygons. The block is the
    authoritative cross-section -- ``a`` and ``gap`` are full precision there, while the file's
    port widths are rounded -- so this builds the coupler from it with
    :func:`layout.components.couplers.directional_coupler`, which already means the same thing
    by ``bias_width``/``bias_spacing``.

    This is a layout-native build from pp's designed cross-section, **not** a copy of the
    geometry pp drew: the fan-out to the ports is this library's, because the element records
    no bend shape. Where the two must be identical -- a tape-out of the simulated device --
    the element has to carry its polygons, as the older ones do.
    """
    from layout.components import couplers      # lazy: keeps this module import-light

    missing = sorted({"a", "gap"} - set(design))
    if missing:
        raise ValueError(
            "Design block of {!r} is missing {}; a coupler needs at least its width and "
            "gap.".format(element_name or "this element", ", ".join(missing)))
    settings = {arg: float(design[key]) for key, arg in _DESIGN_KEYS.items() if key in design}
    # A drawn width has to sit on an even number of database units, and the design block is
    # full precision (a = 0.5468...). Snap the width and the pitch, then take the gap from
    # them, so the guide centres land on the grid too and the pitch stays exactly a + gap.
    grid = 2 * gf.kcl.dbu
    width, gap = settings["width"], settings["gap"]
    settings["width"] = round(width / grid) * grid
    settings["gap"] = round((width + gap) / grid) * grid - settings["width"]
    logger.debug("rendered design {!r} from {}: width {:.6f}->{:.6f}, gap {:.6f}->{:.6f}",
                 element_name, sorted(settings), width, settings["width"], gap, settings["gap"])
    inner = couplers.directional_coupler(
        bias_width=bias_width, bias_spacing=bias_spacing, **settings)
    # Wrap it: `directional_coupler` is a @gf.cell, so the cell it returns is locked and the
    # loader could not rename it to the element's cache key.
    component = gf.Component()
    reference = component.add_ref(inner)
    for port in reference.ports:
        component.add_port(port.name, port=port)
    return component


#: A segmented block names its per-segment length array; a coupler block names its one length.
_SEGMENT_KEY = "L"


def render_segments(design, bias_width=0, bias_spacing=0, element_name=""):
    """Draw a two-rail device whose cross-section varies segment by segment.

    The counterpart to :func:`render_design` for devices that are not one coupling length:
    an adiabatic coupler or mode-evolution taper stores ``a`` (mean or first rail width),
    ``b`` (the width asymmetry), a ``gap`` or ``spacing``, and a per-segment length array
    ``L``. Any of the cross-section knobs may be a scalar (held) or an array (walked).

    Unlike :func:`render_design` this needs no bend shape: the propagation axis is straight
    and every turn the device makes is already in the swept ``gap``/``spacing``. So the rebuild
    reproduces the designed geometry rather than substituting this library's fan-out, and the
    only difference from the stored polygons is the outline sampling.
    """
    lengths = np.atleast_1d(np.asarray(design[_SEGMENT_KEY], dtype=float)).ravel()
    if not lengths.size or not np.all(lengths > 0):
        raise ValueError(
            "Segmented design of {!r} needs a positive per-segment length array.".format(
                element_name or "this element"))
    n = lengths.size

    def field(key, default=None):
        if key not in design:
            if default is None:
                raise ValueError(
                    "Segmented design of {!r} is missing {!r}.".format(
                        element_name or "this element", key))
            value = default
        else:
            value = design[key]
        return np.broadcast_to(np.asarray(value, dtype=float).ravel(), (n,)).astype(float)

    a, b = field("a"), field("b", 0.0)
    if bool(np.all(field("differential_asymmetry", 0.0))):
        first, second = a - b / 2, a + b / 2
    else:
        first, second = a, a + b
    first = first + bias_width
    second = second + bias_width

    if "gap" in design:
        pitch = (first + second) / 2 + field("gap") - bias_width
    elif "spacing" in design:
        pitch = field("spacing")
    else:
        raise ValueError(
            "Segmented design of {!r} needs a gap or a spacing.".format(
                element_name or "this element"))
    pitch = pitch + bias_spacing

    offset = field("oy", 0.0)
    if bool(np.all(field("centered", 1.0))):
        centre_1, centre_2 = offset - pitch / 2, offset + pitch / 2
    else:
        centre_1, centre_2 = offset, offset + pitch

    # Sample the outline at segment centres and stop there, which is pp's ``crop_ends``: a
    # segment states its cross-section at its middle, so the half-segment beyond the first and
    # last centres is not geometry the device claims. Centre on the origin to match ``origin=0.5``.
    # The result is a ribbon -- one edge out, the other back -- which is what a bias is arithmetic on.
    edges = np.concatenate(([0.0], np.cumsum(lengths)))
    x = 0.5 * (edges[:-1] + edges[1:])
    x = x - 0.5 * (x[0] + x[-1])

    component = gf.Component()
    gds_layer = layers.layer(str(design.get("layer_name", "wg")))
    rails = ((first, centre_1, "o1", "o3"),
             (second, centre_2, "o2", "o4"))
    for width, centre, west, east in rails:
        upper = np.column_stack((x, centre + width / 2))
        lower = np.column_stack((x[::-1], (centre - width / 2)[::-1]))
        component.add_polygon(np.vstack((upper, lower)), layer=gds_layer)
        for name, index, orientation in ((west, 0, 180.0), (east, -1, 0.0)):
            component.add_port(name, center=(float(x[index]), float(centre[index])),
                               width=float(width[index]), orientation=orientation,
                               layer=gds_layer, port_type="optical")

    logger.debug("rendered segmented design {!r}: {} segments, {:.3f} um long",
                 element_name, n, float(x[-1] - x[0]))
    return component


def _arms(data, element_name):
    """Every ribbon in the payload, as ``(layer name, centres, halves, end port names)``."""
    ports = data.get("ports", {})
    if not ports:
        raise ValueError(
            "Cannot bias {!r}: it declares no ports, and a waveguide's ends are what anchor "
            "its centreline.".format(element_name))
    out = []
    for layer_name, group in data.get("polygons", {}).items():
        verts = np.asarray(group["vertices"], dtype=float).reshape(-1, 2)
        offsets = np.asarray(group["offsets"]).astype(int).ravel()
        for i in range(len(offsets) - 1):
            poly = verts[offsets[i]:offsets[i + 1]]
            if len(poly):
                out.append((layer_name,) + _split_arm(poly, ports, element_name, len(out)))
    return out


def _sides(arms):
    """``+/-1`` per arm: which way it moves when the arms are pushed apart.

    Measured along each arm's own offset direction against the mean of the arm centres, so it
    is independent of polygon winding and of the device being symmetric.
    """
    middles = np.array([centres.mean(axis=0) for _, centres, _, _ in arms])
    axis = middles.mean(axis=0)
    sides = []
    for (_, centres, halves, _), middle in zip(arms, middles):
        unit = halves.mean(axis=0)
        unit = unit / np.hypot(*unit)
        sides.append(np.sign(np.dot(middle - axis, unit)) or 1.0)
    return sides


def _add_polygons(data, component):
    """Add the stored polygons verbatim -- the unbiased path."""
    for layer_name, group in data.get("polygons", {}).items():
        verts = np.asarray(group["vertices"], dtype=float).reshape(-1, 2)
        offsets = np.asarray(group["offsets"]).astype(int).ravel()
        gds_layer = layers.layer(layer_name)
        for i in range(len(offsets) - 1):
            poly = verts[offsets[i]:offsets[i + 1]]
            if len(poly):
                component.add_polygon(poly, layer=gds_layer)
    return component


def _add_ports(data, component, moved=None, bias_width=0.0):
    """Add the stored ports, each one an arm carried at that arm's biased centre and width.

    ``moved`` maps those port names to their biased centres, so every name at an end -- a
    corner alias as much as the numbered port it duplicates -- travels with the arm. A port
    on no ribbon at all (an electrical pad, say) is not a waveguide end and passes through
    untouched.
    """
    moved = moved or {}
    for name, port in data.get("ports", {}).items():
        on_arm = name in moved
        component.add_port(
            name,
            center=tuple(moved[name] if on_arm
                         else np.asarray(port["center"], dtype=float).ravel()),
            width=float(port["width"]) + (bias_width if on_arm else 0.0),
            orientation=float(port["orientation"]),
            layer=layers.layer(str(port.get("layer", "wg"))),
            port_type=str(port.get("port_type", "optical")),
        )
        if "pathlength" in port:
            component.ports[name].info["pathlength"] = float(port["pathlength"])
    return component


def render_device(data, bias_width=0, bias_spacing=0, element_name=""):
    """
    Build a stored device element as a ``gf.Component``, optionally litho-biased.

    Parameters
    ----------
    data : dict
        Stored ``device`` element payload (``polygons``, ``ports``).
    bias_width : float
        Added to every drawn waveguide width -- an under-etch. Holds the centre-to-centre
        pitch, so a coupler's gap closes by the same amount.
    bias_spacing : float
        Added to the centre-to-centre pitch: each arm moves ``bias_spacing / 2`` away from
        the others, holding the drawn width. A one-arm device has nothing to separate, so a
        non-zero value there is an error rather than a silent no-op.
    element_name : str
        Named in errors, so a mis-drawn file identifies itself.

    Returns
    -------
    gf.Component
    """
    if not data.get("polygons"):
        # No frozen geometry: either a parametric element, or a file with nothing in it at
        # all -- which used to load as ports and no polygons, silently drawing nothing.
        design = data.get("design")
        if not design:
            raise ValueError(
                "Element {!r} carries neither polygons nor a design block, so there is nothing "
                "to draw.".format(element_name or "this element"))
        # A per-segment length array means a walked cross-section, not one coupling length.
        renderer = (render_segments if np.asarray(design.get(_SEGMENT_KEY)).size > 1
                    else render_design)
        return renderer(design, bias_width, bias_spacing, element_name)

    c = gf.Component()
    if not (bias_width or bias_spacing):
        # Verbatim, not a reconstruction: committed geometry must not shift because a
        # rebuild rounds differently. Also the only path a non-ribbon device can take.
        logger.debug("loaded device {!r} verbatim: {} layers, {} ports", element_name,
                     len(data.get("polygons", {})), len(data.get("ports", {})))
        return _add_ports(data, _add_polygons(data, c))

    arms = _arms(data, element_name)
    if bias_spacing and len(arms) < 2:
        raise ValueError(
            "bias_spacing={} needs two or more waveguides to separate; {!r} draws {}.".format(
                bias_spacing, element_name or "this element", len(arms)))

    sides = _sides(arms) if bias_spacing else [0.0] * len(arms)
    moved = {}
    for (layer_name, centres, halves, ends), side in zip(arms, sides):
        widths = 2 * np.hypot(*halves.T)
        if np.any(widths + bias_width <= 0):
            raise ValueError(
                "bias_width={} narrows {!r} to {:.4f} um; the waveguide would invert.".format(
                    bias_width, element_name or "this element", (widths + bias_width).min()))
        unit = halves.mean(axis=0)
        centres = centres + unit / np.hypot(*unit) * side * bias_spacing / 2
        halves = halves * ((widths + bias_width) / widths)[:, None]
        c.add_polygon(np.vstack([centres + halves, (centres - halves)[::-1]]),
                      layer=layers.layer(layer_name))
        for end, names in zip((0, -1), ends):
            moved.update(dict.fromkeys(names, centres[end]))

    logger.debug("rendered device {!r}: {} arms, bias_width={} bias_spacing={}",
                 element_name, len(arms), bias_width, bias_spacing)
    return _add_ports(data, c, moved, bias_width)
