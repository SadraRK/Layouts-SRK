"""
The group's GDS layer map and helpers built on it.

:class:`Layers` names every process layer as a ``(gdslayer, gdspurpose)`` pair and joins the
generic PDK's layer map at import time; a member whose GDS number a generic layer already
carries joins as an alias of it, so the generic name is what ``gf.get_layer_name`` reports.
:func:`layer` resolves a name, member or tuple to a plain tuple, and :func:`generate_lyp`
writes a KLayout ``.lyp`` file of layer colors and names.
"""

import gdsfactory as gf
from aenum import extend_enum
from gdsfactory.technology.layer_map import LayerMap
from gdsfactory.technology.layer_views import LayerView, LayerViews
from gdsfactory.typings import Layer


class Layers(LayerMap):
    """The group's process layers, as ``(gdslayer, gdspurpose)`` pairs.

    Six families, by leading GDS number: chip outline, labels and alignment
    markers (0-9); waveguide-etch features (10-19); metal and heater
    electrodes (20-29); poling electrodes and their windows (31-39); the
    adaptive-poling set (40-49); and packaging features (50-59). Every
    member has purpose 0; non-zero purposes on the same number carry text
    labels.

    Resolve a name, member or tuple to a plain tuple with :func:`layer`.
    """

    # Chip outlines, labels, and markers.
    outline: Layer = (0, 0)
    label: Layer = (1, 0)  # Fast e-beam layer
    globalmarker: Layer = (2, 0)  # Pre-written markers
    patternmarker: Layer = (3, 0)
    aligncheck: Layer = (4, 0)
    dieetch: Layer = (5, 0)
    title: Layer = (6, 0)

    # Waveguide related.
    wg: Layer = (10, 0)  # Slow e-beam layer
    wg_doubleetch: Layer = (11, 0)  # Double-etched region
    grating: Layer = (12, 0)
    ring: Layer = (13, 0)
    via: Layer = (14, 0)  # Oxide etch
    mc: Layer = (15, 0)
    mc2: Layer = (16, 0)
    shield: Layer = (17, 0)

    # Metal related.
    metal1: Layer = (20, 0)
    metal2: Layer = (21, 0)
    heater: Layer = (22, 0)
    metaletch: Layer = (23, 0)

    # Poling related.
    polemarker: Layer = (31, 0)
    poleelectrode: Layer = (32, 0)
    polewindow: Layer = (33, 0)
    poleetchwindow: Layer = (34, 0)
    poleelectrodetop: Layer = (35, 0)

    # Adaptive poling variants.
    apolemapping: Layer = (40, 0)
    apolemarker: Layer = (41, 0)
    apoleelectrode: Layer = (42, 0)
    apolewindow: Layer = (43, 0)

    # Packaging-related.
    packaging: Layer = (50, 0)
    fiber: Layer = (51, 0)


#: Generic-PDK layer names that share a GDS number with one of ours, so resolve to the same
#: layer: drawing with a stock gdsfactory cross-section lands on the mapped layer here.
GENERIC_ALIASES: dict = {}

# PDK activation prunes kcl layers the PDK does not own, so join the generic layer map.
_generic_by_number = {(_m.layer, _m.datatype): _m.name for _m in gf.gpdk.PDK.layers}
for _member in Layers:
    _shared = _generic_by_number.get((_member.layer, _member.datatype))
    if _shared is not None and _shared != _member.name:
        GENERIC_ALIASES[_member.name] = _shared
    if _member.name not in gf.gpdk.PDK.layers.__members__:
        extend_enum(gf.gpdk.PDK.layers, _member.name, _member.layer, _member.datatype)


def layer(name):
    """Resolve a semantic layer name to its ``(gdslayer, gdspurpose)`` tuple.

    Parameters
    ----------
    name : str or Layers or tuple of int
        A ``Layers`` attribute name (e.g. ``"wg"``), a member, or an explicit
        ``(layer, purpose)`` tuple or list, which is passed through as a tuple.

    Returns
    -------
    tuple of int

    Raises
    ------
    KeyError
        If ``name`` names no attribute of :class:`Layers`.
    AttributeError
        If it names one that is not a layer, such as an inherited ``Enum`` method.
    """
    # Always a tuple, never the member: a member's int is a klayout layer *index*.
    if isinstance(name, Layers):
        return (int(name.layer), int(name.datatype))
    if isinstance(name, (tuple, list)):
        return tuple(name)
    try:
        member = getattr(Layers, name)
    except (AttributeError, TypeError):
        raise KeyError(f"Unknown layer name {name!r}; not an attribute of Layers.") from None
    return (int(member.layer), int(member.datatype))


#: KLayout view of each :class:`Layers` member, as ``(color, description)``, in file order.
_LAYER_VIEWS = {
    "outline": ("White", "Chip outline"),
    "label": ("Pink", "General label"),
    "globalmarker": ("LightPink", "Global marker"),
    "patternmarker": ("HotPink", "EBL marker"),
    "aligncheck": ("DeepPink", "alignment"),
    "dieetch": ("PaleVioletRed", "deep etch"),
    "title": ("MediumVioletRed", "General label"),
    "wg": ("CadetBlue", "LN wg"),
    "wg_doubleetch": ("SteelBlue", "LN wg deepetched"),
    "grating": ("LightSteelBlue", "bragg_grating"),
    "ring": ("LightBlue", "LN ring"),
    "via": ("PowderBlue", "hole"),
    "mc": ("LightSkyBlue", "mode converter"),
    "mc2": ("SkyBlue", "mode converter"),
    "shield": ("CornflowerBlue", "shield"),
    "metal1": ("gold", "Gold electrode"),
    "metal2": ("goldenrod", "2nd Gold electrode"),
    "heater": ("#667FCC", "heater"),
    "metaletch": ("khaki", "Gold removal"),
    "polemarker": ("Cornsilk", "polemarker"),
    "poleelectrode": ("BlanchedAlmond", "Poling electrode"),
    "polewindow": ("Bisque", "Windows for Poling electrode"),
    "poleetchwindow": ("NavajoWhite", "Etching windows for Poling electrode"),
    "poleelectrodetop": ("Wheat", "Top poling electrode (2-layer)"),
    "apolemapping": ("LemonChiffon", "Adaptive-poling mapping area"),
    "apolemarker": ("Moccasin", "Adaptive-poling marker"),
    "apoleelectrode": ("PeachPuff", "Adaptive-poling electrode"),
    "apolewindow": ("PapayaWhip", "Windows for adaptive-poling electrode"),
    "packaging": ("Silver", "Packaging"),
    "fiber": ("DarkGray", "Fiber"),
}


def generate_lyp(filename="layer_properties.lyp"):
    """Write a KLayout .lyp file of layer colors and names (File > Load Layer Properties).

    Raises
    ------
    KeyError
        If a :class:`Layers` member has no entry in ``_LAYER_VIEWS``, or an entry names no
        member.
    """
    missing = set(Layers.__members__) ^ set(_LAYER_VIEWS)
    if missing:
        raise KeyError(f"_LAYER_VIEWS and Layers disagree on {sorted(missing)}.")
    layer_views = LayerViews()
    for name, (color, description) in _LAYER_VIEWS.items():
        lay = getattr(Layers, name)
        layer_views.add_layer_view(
            name=name,
            layer=lay,
            layer_view=LayerView(
                layer=lay, color=color, visible=True, name=name, description=description
            ),
        )
    layer_views.to_lyp(filename)
