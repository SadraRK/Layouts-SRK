"""Load photonicspipeline PDK elements (.h5) into gdsfactory components.

Reads the element files written by ``photonicspipeline`` (``Device.save`` /
``FocusingGrating.save``) and rebuilds them as gdsfactory components: device
layouts from stored CSR polygons + ports, focusing gratings from stored
parameters via :func:`layout.components.gratings.render_focusing_grating`. Files
are read with :func:`slmsuite.misc.files.load_h5`; the shared ``__schema__`` tag
is the contract between ``layout`` and ``photonicspipeline``.
"""

import numpy as np
import gdsfactory as gf
from gdsfactory import logger
from slmsuite.misc.files import load_h5

from layout.core import layers
from layout.components import gratings

_ELEMENT_SCHEMA = "pp.pdk.element/1"


def _load_device(data):
    """Build a gf.Component from a stored device element (CSR polygons + ports)."""
    c = gf.Component()

    n_polygons = 0
    n_vertices = 0
    for layer_name, group in data.get("polygons", {}).items():
        verts = np.asarray(group["vertices"], dtype=float).reshape(-1, 2)
        offsets = np.asarray(group["offsets"]).astype(int).ravel()
        gds_layer = layers.layer(layer_name)
        for i in range(len(offsets) - 1):
            poly = verts[offsets[i]:offsets[i + 1]]
            if len(poly):
                c.add_polygon(poly, layer=gds_layer)
                n_polygons += 1
        n_vertices += verts.shape[0]

    for name, p in data.get("ports", {}).items():
        c.add_port(
            name,
            center=tuple(np.asarray(p["center"], dtype=float).ravel()),
            width=float(p["width"]),
            orientation=float(p["orientation"]),
            layer=layers.layer(str(p.get("layer", "wg"))),
            port_type=str(p.get("port_type", "optical")),
        )
        if "pathlength" in p:
            c.ports[name].info["pathlength"] = float(p["pathlength"])

    logger.debug("loaded device: {} layers, {} polygons, {} vertices, {} ports",
                 len(data.get("polygons", {})), n_polygons, n_vertices, len(data.get("ports", {})))
    return c


def _check_wavelength(meta, pdk_name, rtol=1e-3):
    """Error if an element's optimization wavelength disagrees with the tech's."""
    from layout import pdk
    if "wavelength" not in meta:
        return
    tech_wl = pdk.load_tech(pdk_name).get("wavelength")
    if tech_wl is None:
        return
    if not np.isclose(float(meta["wavelength"]), float(tech_wl), rtol=rtol):
        raise ValueError(
            "Element wavelength {} != technology {!r} wavelength {}; it was designed at a "
            "different wavelength.".format(meta["wavelength"], pdk_name, tech_wl)
        )


def load_element(pdk_name, element_name):
    """
    Load a photonicspipeline PDK element into a gdsfactory component.

    Parameters
    ----------
    pdk_name : str
        Technology folder name.
    element_name : str
        File stem (without ``.h5``).

    Returns
    -------
    gf.Component
        Cached by ``<pdk>_<element>`` cell name, so library files must not change in-process.
    """
    from layout import pdk

    # One named cell per element, so N placements reference it instead of copying it.
    cell_name = "{}_{}".format(pdk_name.replace("/", "_"), element_name)
    try:
        return gf.Component(base=gf.kcl[cell_name].base)   # kcl yields a KCell; re-wrap it
    except (KeyError, ValueError):
        pass

    path = pdk.LIBRARY / pdk_name / (element_name + ".h5")
    logger.debug("reading pdk element h5 path={}", path)
    if not path.exists():
        available = sorted(p.stem for p in path.parent.glob("*.h5")) if path.parent.is_dir() else []
        raise FileNotFoundError("No PDK element {!r} in {} (available: {}).".format(
            element_name, path.parent, ", ".join(available) or "none"))

    data = load_h5(path)
    meta = data.get("__meta__", {})
    if meta.get("__schema__") != _ELEMENT_SCHEMA:
        raise ValueError(
            "Wrong element schema: expected {!r}, got {!r}.".format(_ELEMENT_SCHEMA, meta.get("__schema__"))
        )
    pdk._ensure_active_pdk()

    kind = meta.get("kind")
    logger.debug("resolved pdk element {}/{} kind={} keys={}",
                 pdk_name, element_name, kind, sorted(data.keys()))
    if kind == "device":
        component = _load_device(data)
    elif kind == "focusing_grating":
        _check_wavelength(meta, pdk_name)
        params = dict(data)
        params["wavelength"] = float(meta["wavelength"])
        component = gratings.render_focusing_grating(params)
    else:
        raise ValueError(
            "Unknown element kind {!r} in {} (known: device, focusing_grating).".format(kind, path))

    component.name = cell_name
    return component
