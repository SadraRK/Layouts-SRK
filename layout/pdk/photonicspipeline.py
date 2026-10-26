"""
Load photonicspipeline PDK elements (.h5) into gdsfactory components.

:func:`load_element` reads the element files ``photonicspipeline`` writes
(``Device.save`` / ``FocusingGrating.save``, via :func:`slmsuite.misc.files.load_h5`)
and rebuilds them as ``gf.Component``: device layouts through
:func:`layout.pdk.render_device`, focusing gratings through
:func:`layout.coupling.grating.render_focusing_grating`. The shared ``__schema__`` tag
is the contract between ``layout`` and ``photonicspipeline``.
"""

import json
import numbers

import gdsfactory as gf
import numpy as np
from gdsfactory import logger
from slmsuite.misc.files import load_h5

from layout import pdk
from layout.coupling import grating

_ELEMENT_SCHEMA = "pp.pdk.element/1"
_ELEMENT_SUFFIXES = (".h5", ".json")

#: The process biases each kind of element may be loaded with.
_KNOBS = {"device": ("bias_width", "bias_spacing"), "focusing_grating": ("bias_tooth", "bias_gap")}

#: Element kind by (technology, stem), so the knobs can be checked before the cell cache.
_KIND = {}


def _element_kind(pdk_name, element_name, suffix):
    """The ``kind`` an element is tagged with, read once per element."""
    key = (pdk_name, element_name)
    if key not in _KIND:
        _, data = _read_element(pdk.LIBRARY / pdk_name, element_name, suffix)
        _KIND[key] = data.get("__meta__", {}).get("kind")
    return _KIND[key]


def _check_wavelength(meta, pdk_name, rtol=1e-3):
    """Raise ``ValueError`` if an element's design wavelength is none its technology declares.

    A stack spans wavelengths, so the test is membership in ``tech.json``'s ``wavelengths``
    map rather than equality. A multi-wavelength device need only match one of them -- it may
    legitimately reach beyond the band the stack was characterized at -- so what this catches
    is an element filed under an entirely unrelated stack.
    """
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
                list(element_wl), pdk_name, ", ".join(sorted(declared))
            )
        )


def _split_element(element_name):
    """``"gc_1550nm_invdes_f200[.h5|.json]"`` -> ``(stem, suffix or None)``."""
    for suffix in _ELEMENT_SUFFIXES:
        if element_name.endswith(suffix):
            return element_name[: -len(suffix)], suffix
    return element_name, None


def _read_element(folder, stem, suffix=None):
    """Read an element payload from ``<stem>.h5`` (preferred) or its ``<stem>.json`` copy."""
    for candidate in (suffix,) if suffix else _ELEMENT_SUFFIXES:
        path = folder / (stem + candidate)
        if path.exists():
            return path, dict(load_h5(path)) if candidate == ".h5" else json.loads(path.read_text())

    if not folder.is_dir():
        raise FileNotFoundError(f"No PDK technology folder {folder}.")
    stored = [s for s in _ELEMENT_SUFFIXES if (folder / (stem + s)).exists()]
    if suffix and stored:  # exists, just not in the filetype that was asked for
        raise FileNotFoundError(
            "No PDK element {!r} in {}; it is stored as {}.".format(
                stem + suffix, folder, ", ".join(stem + s for s in stored)
            )
        )
    stems = sorted(
        {p.stem for s in _ELEMENT_SUFFIXES for p in folder.glob("*" + s) if p.name != "tech.json"}
    )
    raise FileNotFoundError(
        "No PDK element {!r} in {} (available: {}).".format(
            stem, folder, ", ".join(stems) or "none"
        )
    )


def _check_knobs(kwargs, accepted, stem):
    """Raise ``TypeError`` naming any option in ``kwargs`` outside ``accepted``.

    A mis-spelled bias must fail rather than be silently dropped -- the geometry would look
    plausible and be wrong.
    """
    unknown = sorted(set(kwargs) - set(accepted))
    if unknown:
        raise TypeError(
            "Element {!r} takes no options {}; it accepts {}.".format(
                stem, ", ".join(unknown), ", ".join(accepted)
            )
        )


def _render(renderer, params, kwargs, stem, kind, **fixed):
    """Call an element renderer with the biases its ``kind`` of element takes."""
    _check_knobs(kwargs, _KNOBS[kind], stem)
    return renderer(params, **kwargs, **fixed)


def _cache_suffix(kwargs):
    """Name-safe spelling of renderer overrides: two biases must be two cells, not one reused.

    A zero (or ``None``) option is the renderer's own default, so it names the plain cell
    rather than a second copy of it -- ``mux_rep`` and the sweep helpers pass every
    bias on every call, and an unbiased placement should not mint ``..._bias_width0``.
    """
    return "".join(
        f"_{k}{repr(float(v)) if isinstance(v, numbers.Real) else v}".replace("-", "m")
        .replace("+", "p")
        .replace(".", "p")
        for k, v in sorted(kwargs.items())
        if v
    )


def load_element(pdk_name, element_name, **kwargs):
    """Load a photonicspipeline PDK element into a gdsfactory component.

    Reads the ``.h5`` element, or its ``.json`` copy when no ``.h5`` is present.

    Parameters
    ----------
    pdk_name : str
        Technology folder name.
    element_name : str
        File stem, optionally with a ``.h5``/``.json`` extension to pick which of the two
        a device stored as both is read from. The extension is not part of the element's
        identity: either spelling yields the same cell.
    **kwargs
        Renderer options -- ``bias_tooth``/``bias_gap`` for a focusing grating (see
        :func:`layout.coupling.grating.render_focusing_grating`), ``bias_width``/
        ``bias_spacing`` for a device (see :func:`layout.pdk.render_device`).
        They *are* part of the identity: each distinct set gets its own cell. Any option
        this kind of element does not take is an error, whatever its value; a zero one is
        the renderer's own default and so names the unbiased cell rather than a copy of it.

    Returns
    -------
    gf.Component
        Cached by ``<pdk>_<element>[_<options>]`` cell name, so library files must not
        change in-process.
    """
    # The extension only chooses a file; naming the same element two ways must not mint two cells.
    element_name, suffix = _split_element(element_name)
    pdk_name = pdk_name.strip("/")
    # Ahead of the cache: a zero-valued option leaves no trace in the cell name, so checking
    # after it would answer or reject the same call by whether the plain cell was built already.
    kind = _element_kind(pdk_name, element_name, suffix)
    if kind not in _KNOBS:
        raise ValueError(
            "Unknown element kind {!r} in {}/{} (known: {}).".format(
                kind, pdk_name, element_name, ", ".join(sorted(_KNOBS))
            )
        )
    _check_knobs(kwargs, _KNOBS[kind], element_name)
    # One named cell per element *and option set*, so N placements reference one cell.
    cell_name = "{}_{}{}".format(pdk_name.replace("/", "_"), element_name, _cache_suffix(kwargs))
    try:
        return gf.Component(base=gf.kcl[cell_name].base)  # kcl yields a KCell; re-wrap it
    except (KeyError, ValueError):
        pass

    path, data = _read_element(pdk.LIBRARY / pdk_name, element_name, suffix)
    logger.debug("reading pdk element path={}", path)
    meta = data.get("__meta__", {})
    if meta.get("__schema__") != _ELEMENT_SCHEMA:
        raise ValueError(
            "Wrong element schema: expected {!r}, got {!r}.".format(
                _ELEMENT_SCHEMA, meta.get("__schema__")
            )
        )
    pdk._ensure_active_pdk()

    logger.debug(
        "resolved pdk element {}/{} kind={} keys={}",
        pdk_name,
        element_name,
        kind,
        sorted(data.keys()),
    )
    pdk.parse_element(element_name)  # the naming contract, on the funnel every element passes
    _check_wavelength(meta, pdk_name)
    if kind == "device":
        component = _render(
            pdk.render_device, data, kwargs, element_name, kind, element_name=element_name
        )
    else:
        params = dict(data)
        params["wavelength"] = float(meta["wavelength"])
        component = _render(grating.render_focusing_grating, params, kwargs, element_name, kind)

    component.name = cell_name
    return component
