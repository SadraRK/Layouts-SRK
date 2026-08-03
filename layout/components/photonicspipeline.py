"""Load photonicspipeline PDK elements (.h5) into gdsfactory components.

Reads the element files written by ``photonicspipeline`` (``Device.save`` /
``FocusingGrating.save``) and rebuilds them as gdsfactory components: device
layouts from stored CSR polygons + ports, focusing gratings from stored
parameters via :func:`layout.components.gratings.render_focusing_grating`. Files
are read with :func:`slmsuite.misc.files.load_h5`; the shared ``__schema__`` tag
is the contract between ``layout`` and ``photonicspipeline``.
"""

import json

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
    """Error if an element's design wavelength is none of the ones its technology declares.

    A stack spans wavelengths, so the test is membership in ``tech.json``'s ``wavelengths``
    map rather than equality. A multi-wavelength device need only match one of them -- it may
    legitimately reach beyond the band the stack was characterized at -- so what this catches
    is an element filed under an entirely unrelated stack.
    """
    from layout import pdk

    if "wavelength" not in meta:
        return
    declared = pdk.load_tech(pdk_name).get("wavelengths")
    if not declared:
        return
    tech_wl = [float(part) / 1000 for name in declared for part in name.rstrip("nm").split("+")]
    element_wl = np.atleast_1d(np.asarray(meta["wavelength"], dtype=float)).ravel()
    if not any(np.isclose(wl, tech_wl, rtol=rtol).any() for wl in element_wl):
        raise ValueError(
            "Element wavelength {} matches none the technology {!r} declares ({}); it was "
            "designed for a different stack.".format(
                list(element_wl), pdk_name, ", ".join(sorted(declared)))
        )


def _read_element(folder, element_name):
    """Read an element payload from ``<name>.h5`` (preferred) or its ``<name>.json`` copy."""
    h5, js = folder / (element_name + ".h5"), folder / (element_name + ".json")
    if h5.exists():
        return h5, dict(load_h5(h5))
    if js.exists():
        return js, json.loads(js.read_text())
    stems = sorted({p.stem for p in folder.glob("*.h5")}
                   | {p.stem for p in folder.glob("*.json") if p.name != "tech.json"}
                   ) if folder.is_dir() else []
    raise FileNotFoundError("No PDK element {!r} in {} (available: {}).".format(
        element_name, folder, ", ".join(stems) or "none"))


def load_element(pdk_name, element_name):
    """
    Load a photonicspipeline PDK element into a gdsfactory component.

    Reads the ``.h5`` element, or its ``.json`` copy when no ``.h5`` is present.

    Parameters
    ----------
    pdk_name : str
        Technology folder name.
    element_name : str
        File stem (without extension).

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

    path, data = _read_element(pdk.LIBRARY / pdk_name, element_name)
    logger.debug("reading pdk element path={}", path)
    meta = data.get("__meta__", {})
    if meta.get("__schema__") != _ELEMENT_SCHEMA:
        raise ValueError(
            "Wrong element schema: expected {!r}, got {!r}.".format(_ELEMENT_SCHEMA, meta.get("__schema__"))
        )
    pdk._ensure_active_pdk()

    kind = meta.get("kind")
    logger.debug("resolved pdk element {}/{} kind={} keys={}",
                 pdk_name, element_name, kind, sorted(data.keys()))
    pdk.parse_element(element_name)      # the naming contract, on the funnel every element passes
    _check_wavelength(meta, pdk_name)
    if kind == "device":
        component = _load_device(data)
    elif kind == "focusing_grating":
        params = dict(data)
        params["wavelength"] = float(meta["wavelength"])
        component = gratings.render_focusing_grating(params)
    else:
        raise ValueError(
            "Unknown element kind {!r} in {} (known: device, focusing_grating).".format(kind, path))

    component.name = cell_name
    return component
