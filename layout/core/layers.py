"""
Layer information
"""
from gdsfactory.typings import Layer
from gdsfactory.technology.layer_views import LayerViews, LayerView

class Layers(object): #(LayerMap):
    """
    Defines all the layers from our processes

    Each layer is defined as (gdslayer, gdspurpose)

    TODO: For now the layer only has numbers, later I
    will add in the color and descriptions
    """
    label:          Layer = (1, 0)
    globalmarker:   Layer = (2, 0)
    patternmarker:  Layer = (3, 0)
    aligncheck:     Layer = (4, 0)
    dieetch:        Layer = (5, 0)
    title:          Layer = (6, 0)

    wg:             Layer = (10, 0)
    wg_doubleetch:  Layer = (11, 0)
    grating:        Layer = (12, 0)
    ring:           Layer = (13, 0)
    via:            Layer = (14, 0)
    mc:             Layer = (15, 0)
    mc2:            Layer = (16, 0)
    shield:         Layer = (17, 0)

    gold1:          Layer = (20, 0)
    gold2:          Layer = (21, 0)
    nicr:           Layer = (22, 0)
    goldremove:     Layer = (23, 0)

    polemarker:     Layer = (31, 0)
    poleelectrode:  Layer = (32, 0)
    polewindow:     Layer = (33, 0)
    poleetchwindow: Layer = (34, 0)

    poleelectrodetop:  Layer = (35, 0)

    apolemarker:    Layer = (41, 0)
    apoleelectrode: Layer = (42, 0)
    apolewindow:    Layer = (43, 0)


def layer(name):
    """
    Resolve a semantic layer name to its ``(gdslayer, gdspurpose)`` tuple.

    This is the single source of truth for layer numbers (used by ``layout.pdk``
    instead of duplicating numbers in tech files). A ``(int, int)`` tuple is
    passed through unchanged, so callers may also supply an explicit layer.

    Parameters
    ----------
    name : str OR tuple of int
        A ``Layers`` attribute name (e.g. ``"wg"``) or a ``(layer, purpose)`` tuple.

    Returns
    -------
    tuple of int

    Raises
    ------
    KeyError
        If ``name`` is not an attribute of :class:`Layers`.
    """
    if isinstance(name, tuple):
        return name
    try:
        return getattr(Layers, name)
    except AttributeError:
        raise KeyError("Unknown layer name {!r}; not an attribute of Layers.".format(name))


def generate_lyp(filename="layer_properties.lyp"):
    """
    Generates a KLayout .lyp file with layer colors and names

    This file can be loaded in KLayout through File > Load Layer Properties

    All the file does is sets layer colors and layer names, so the GDS in KLayout looks
    fancier
    """
    layer_views = LayerViews()

    def add_layer(lv, n, l, c, d):
        """
        Helper function to add a LayerView to a LayerViews object

        Parameters
        ----------
        lv : LayerViews
            LayerViews object to add a LayerView layer to
        n : str
            Name of the layer
        l : Layer
            Layer object defined as (gdslayer, gdspurpose)
        c : str
            Color of the layer
        d : str
            Description of the layer
        """
        lv.add_layer_view(
            name=n,
            layer=l,
            layer_view=LayerView(
                layer=l,
                color=c,
                visible=True,
                name=n,
                description=d
            )
        )

    # Label layers
    add_layer(layer_views, "label", Layers.label, "Pink", "General label")
    add_layer(layer_views, "globalmarker", Layers.globalmarker, "LightPink", "Global marker")
    add_layer(layer_views, "patternmarker", Layers.patternmarker, "HotPink", "EBL marker")
    add_layer(layer_views, "aligncheck", Layers.aligncheck, "DeepPink", "alignment")
    add_layer(layer_views, "dieetch", Layers.dieetch, "PaleVioletRed", "deep etch")
    add_layer(layer_views, "title", Layers.title, "MediumVioletRed", "General label")
    # WG layers
    add_layer(layer_views, "wg", Layers.wg, "CadetBlue", "LN wg")
    add_layer(layer_views, "wg_doubleetch", Layers.wg_doubleetch, "SteelBlue", "LN wg deepetched")
    add_layer(layer_views, "grating", Layers.grating, "LightSteelBlue", "bragg_grating")
    add_layer(layer_views, "ring", Layers.ring, "LightBlue", "LN ring")
    add_layer(layer_views, "via", Layers.via, "PowderBlue", "hole")
    add_layer(layer_views, "mc", Layers.mc, "LightSkyBlue", "mode converter")
    add_layer(layer_views, "mc2", Layers.mc2, "SkyBlue", "mode converter")
    add_layer(layer_views, "shield", Layers.shield, "CornflowerBlue", "shield")
    # Metal layers
    add_layer(layer_views, "gold1", Layers.gold1, "gold", "Gold electrode")
    add_layer(layer_views, "gold2", Layers.gold2, "goldenrod", "2nd Gold electrode")
    add_layer(layer_views, "nicr", Layers.nicr, "#667FCC", "heater")
    add_layer(layer_views, "goldremove", Layers.goldremove, "khaki", "Gold removal")
    # Poling Layers
    add_layer(layer_views, "polemarker", Layers.polemarker, "Cornsilk", "polemarker")
    add_layer(layer_views, "poleelectrode", Layers.poleelectrode, "BlanchedAlmond", "Poling electrode")
    add_layer(layer_views, "polewindow", Layers.polewindow, "Bisque", "Windows for Poling electrode")
    add_layer(layer_views, "poleetchwindow", Layers.poleetchwindow, "NavajoWhite", "Etching windows for Poling electrode")
    add_layer(layer_views, "poleelectrodetop", Layers.poleelectrodetop, "Wheat", "Top poling electrode (2-layer)")
    add_layer(layer_views, "apolemarker", Layers.apolemarker, "Moccasin", "Adaptive-poling marker")
    add_layer(layer_views, "apoleelectrode", Layers.apoleelectrode, "PeachPuff", "Adaptive-poling electrode")
    add_layer(layer_views, "apolewindow", Layers.apolewindow, "PapayaWhip", "Windows for adaptive-poling electrode")

    layer_views.to_lyp(filename)
