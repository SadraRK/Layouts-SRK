"""layout.pdk -- a file-based process design kit.

Holds *unambiguous, frozen* PDK elements, keyed by fabrication-stack technology
folders under this package. A dir is a PDK iff it holds a ``tech.json``, and those
dirs may nest, so a stack reads as a path (e.g.
``layout/pdk/ln600/etch300/cladSiO2/``, named ``"ln600/etch300/cladSiO2"``). Files
are flat inside the leaf: ``tech.json``, ``<name>.json`` (a frozen layout component,
or a readable copy of an element), ``<name>.h5`` (a pp element). ``pdk/README.md``
is the naming contract.

* **layout-native components** -- a ``@gf.cell`` factory (optionally customized
  with ``functools.partial``) frozen to JSON with *every* parameter resolved, so
  a later edit to a default cannot silently change committed geometry;
  component-valued params are frozen recursively (:func:`save` / :func:`load_factory`).
  Leaves are encoded losslessly -- gdsfactory's ``clean_value_json`` is not used, as it
  rounds floats to 3 digits.
* **photonicspipeline elements** -- device layouts / focusing gratings designed in
  ``photonicspipeline`` and written as ``.h5`` (:func:`load_element`). Writers must
  store every parameter the renderer reads, for the same reason: a renderer default
  that is not in the file will silently restyle committed geometry when it changes.

:func:`load_component` builds either kind, dispatching on the file's ``__schema__``.

Files are the source of truth; :func:`build_pdk` / :func:`activate` optionally
assemble a real ``gf.Pdk``. Technology metadata is a plain dict (:func:`load_tech`);
layer names resolve through :func:`layout.core.layers.layer`. This module imports
without gdsfactory -- only building a component pulls it in (lazily).
"""

import json
import inspect
import importlib
import functools
import re
import sys
import warnings
from pathlib import Path

import numpy as np


def _logger():
    from gdsfactory import logger  # lazy: this module must import without gdsfactory
    return logger

# Technology folders sit directly under this package (a dir is a PDK iff it has a tech.json).
LIBRARY = Path(__file__).parent

_TECH_SCHEMA = "layout.pdk.tech/1"
_COMPONENT_SCHEMA = "layout.pdk.component/1"

__all__ = [
    "save", "load_component", "load_factory", "load_element", "parse_element",
    "load_tech", "list_pdks", "build_pdk", "activate", "build_layer_stack",
]

#: Element stem grammar; ``README.md`` is the prose contract and this is its executable form.
#: Writers generate stems with ``photonicspipeline.misc.files.pdk_element`` -- never by hand.
_ELEMENT_STEM = re.compile(
    r"(?P<type>gc|tf|dc|mux|rot|taper)"
    r"_(?P<wavelength>\d+(?:\+\d+)*)nm"
    r"(?:_(?P<technique>invdes|analytic|coopt|magic))?"
    r"(?:_f(?P<feature>\d+))?"
    r"(?:_(?P<polarization>TETM|TE|TM))?"
    r"(?:_bw(?P<bandwidth>\d+))?"
    r"(?P<qualifiers>(?:_[a-z0-9]+)*)"
)

#: A qualifier that spells a slot token is a mis-ordered or mis-cased name, not a variant.
_SLOT_WORD = re.compile(r"invdes|analytic|coopt|magic|te|tm|tetm|f\d+|bw\d+")


def parse_element(stem):
    """The tokens of a PDK element stem, or raise if it breaks the naming contract.

    The executable form of ``pdk/README.md``: it is what makes a mis-named file fail
    loudly instead of loading as though it were fine.

    Parameters
    ----------
    stem : str
        Element file stem, e.g. ``"gc_1550nm_invdes_f250_bw100"``.

    Returns
    -------
    dict
        ``type``, ``wavelength`` (list, microns), ``technique``, ``min_feature`` and
        ``bandwidth`` (microns or ``None``), ``polarization``, and ``qualifiers``.
    """
    contract = (
        "see layout/pdk/README.md and generate names with "
        "photonicspipeline.misc.files.pdk_element")
    match = _ELEMENT_STEM.fullmatch(stem)
    if match is None:
        raise ValueError(
            "Element name {!r} breaks the PDK naming contract "
            "<type>_<wavelength>nm[_<technique>][_f<nm>][_<pol>][_bw<nm>][_<qualifier>...]; "
            "{}.".format(stem, contract))
    parts = match.groupdict()
    qualifiers = tuple(q for q in parts["qualifiers"].split("_") if q)
    misplaced = [q for q in qualifiers if _SLOT_WORD.fullmatch(q)]
    if misplaced:
        raise ValueError(
            "Element name {!r} breaks the PDK naming contract: {} in the qualifier slot, so the "
            "tokens are out of order or mis-cased; {}.".format(stem, misplaced, contract))
    for slot in ("feature", "bandwidth"):
        if parts[slot] is not None and int(parts[slot]) == 0:
            raise ValueError(
                "Element name {!r} breaks the PDK naming contract: a zero {} carries no "
                "information and must be omitted; {}.".format(stem, slot, contract))
    nm = lambda value: None if value is None else int(value) / 1000
    return {
        "type": parts["type"],
        "wavelength": [int(w) / 1000 for w in parts["wavelength"].split("+")],
        "technique": parts["technique"],
        "min_feature": nm(parts["feature"]),
        "polarization": parts["polarization"],
        "bandwidth": nm(parts["bandwidth"]),
        "qualifiers": qualifiers,
    }


def _check_schema(got, expected):
    """Raise unless a file's ``__schema__`` tag is the one this loader expects."""
    if got != expected:
        raise ValueError("Wrong PDK schema: expected {!r}, got {!r}.".format(expected, got))


# Technology discovery.

def list_pdks():
    """Sorted technology names: ``/``-joined paths of every subtree holding a ``tech.json``.

    Technologies may nest, so a stack can be browsed as
    ``ln600/etch300/cladSiO2``; the joined path is the name everywhere else.
    """
    if not LIBRARY.is_dir():
        return []
    return sorted(p.parent.relative_to(LIBRARY).as_posix() for p in LIBRARY.rglob("tech.json"))


def load_tech(pdk_name):
    """Read a technology's ``tech.json`` as a plain dict."""
    path = LIBRARY / pdk_name / "tech.json"
    if not path.exists():
        raise FileNotFoundError(
            "No PDK technology {!r} in {} (available: {}).".format(
                pdk_name, LIBRARY, ", ".join(list_pdks()) or "none"
            )
        )
    data = json.loads(path.read_text())
    if "gdsfactory" in sys.modules:  # keep bare tech reads gdsfactory-free
        _logger().debug("resolved tech pdk={} path={} keys={}",
                        pdk_name, path, sorted(data.keys()))
    _check_schema(data.get("__schema__", ""), _TECH_SCHEMA)
    return data


# Freezing and resolving layout components.

def _encode(value):
    """Losslessly encode a parameter value; a factory/partial becomes a nested spec."""
    if isinstance(value, functools.partial) or (
        callable(value) and hasattr(value, "__name__") and not isinstance(value, type)
    ):
        return _freeze(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, int) and hasattr(value, "layer") and hasattr(value, "datatype"):
        return [int(value.layer), int(value.datatype)]   # a LayerEnum: its int is a kcl index,
                                                         # stale the moment a PDK activates

    if value is None or isinstance(value, str):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, np.ndarray):
        return [_encode(v) for v in value.tolist()]
    if isinstance(value, (tuple, list)):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    raise TypeError(
        "Cannot losslessly freeze {!r} ({}); pass a JSON value, tuple, dict, or a component "
        "spec (a name or functools.partial), not a built object.".format(value, type(value).__name__)
    )


def _freeze(spec):
    """A function or ``functools.partial`` -> ``{function, module, settings}``, all params filled."""
    overrides, func = {}, spec
    while isinstance(func, functools.partial):
        pinned = dict(zip(inspect.signature(func.func).parameters, func.args))
        for key, value in {**pinned, **func.keywords}.items():
            overrides.setdefault(key, value)                 # outer partial wins over inner
        func = func.func
    if not (callable(func) and hasattr(func, "__name__")):
        raise TypeError("A PDK spec must be a function or functools.partial of one, got {!r}.".format(spec))

    settings = {}
    for name, param in inspect.signature(func).parameters.items():
        if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
            continue
        if name in overrides:
            settings[name] = _encode(overrides[name])
        elif param.default is not param.empty:
            settings[name] = _encode(param.default)
        else:
            raise ValueError(
                "Cannot freeze {}.{}: '{}' has no default and was not provided.".format(
                    func.__module__, func.__name__, name
                )
            )
    for key, value in overrides.items():                     # extras passed via **kwargs
        settings.setdefault(key, _encode(value))
    return {"function": func.__name__, "module": func.__module__, "settings": settings}


def _decode(value):
    """Inverse of :func:`_encode`; JSON arrays -> tuples (gdsfactory layer/size params want tuples)."""
    if isinstance(value, dict):
        if "function" in value and "module" in value:
            return _resolve(value)
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return tuple(_decode(v) for v in value)
    return value


def _resolve(spec):
    """A ``{function, module, settings}`` dict -> callable/partial (import-based)."""
    func = getattr(importlib.import_module(spec["module"]), spec["function"])
    settings = {k: _decode(v) for k, v in spec.get("settings", {}).items()}
    return functools.partial(func, **settings) if settings else func


def _ensure_active_pdk():
    """gdsfactory needs an active PDK to resolve layers; activate the generic one if none."""
    from gdsfactory import pdk as gpdk
    if getattr(gpdk, "_ACTIVE_PDK", None) is None:
        import gdsfactory as gf
        gf.gpdk.PDK.activate()


def save(pdk_name, component_name, spec, *, overwrite=False):
    """Freeze a ``@gf.cell`` factory (or a ``functools.partial`` of one) to ``<tech>/<name>.json``."""
    tech = LIBRARY / pdk_name
    if not tech.is_dir():
        raise FileNotFoundError("No PDK technology {!r} in {}.".format(pdk_name, LIBRARY))
    path = tech / (component_name + ".json")
    if path.exists() and not overwrite:
        raise FileExistsError("{} exists; pass overwrite=True to replace it.".format(path))
    with open(path, "w") as f:
        json.dump({"__schema__": _COMPONENT_SCHEMA, **_freeze(spec)}, f, indent=2, sort_keys=True)
        f.write("\n")
    _logger().info("saved pdk component {}/{} to {}", pdk_name, component_name, path)
    return path


def load_factory(pdk_name, component_name):
    """Resolve a saved spec to a ``functools.partial`` factory (or bare function)."""
    path = LIBRARY / pdk_name / (component_name + ".json")
    if not path.exists():
        raise FileNotFoundError("No PDK component {!r} in {}.".format(component_name, path.parent))
    data = json.loads(path.read_text())
    _logger().debug("resolved component spec pdk={} component={} path={} function={}",
                    pdk_name, component_name, path, data.get("function"))
    _check_schema(data.get("__schema__", ""), _COMPONENT_SCHEMA)
    return _resolve(data)


def load_component(pdk_name, name, **kwargs):
    """Build any library cell -- frozen component or pp element -- as a ``gf.Component``.

    The one loader that does not ask the caller which kind a name is: a ``<name>.json``
    holding a frozen factory spec is built through :func:`load_factory`, and anything
    ``photonicspipeline`` wrote (``<name>.h5``, or its ``.json`` copy) through
    :func:`load_element`. Dispatch is on the file's ``__schema__`` -- the same test
    :func:`build_pdk` uses to register cells -- so how a cell was authored stays a detail
    of the library, not of every call site that places it.

    ``name`` may carry a ``.h5``/``.json`` extension; see :func:`load_element`. ``kwargs``
    reach whatever builds the cell -- the frozen factory, or the element's renderer
    (``load_component(tech, "gc_1550nm_invdes_f250", bias_gap=0.1)``) -- and override the
    stored settings for that call only; the file is untouched.
    """
    from layout.components.photonicspipeline import _split_element

    stem, suffix = _split_element(name)
    if suffix != ".h5":                              # a frozen spec is only ever a .json
        path = LIBRARY / pdk_name.strip("/") / (stem + ".json")
        if path.exists():
            data = json.loads(path.read_text())
            if isinstance(data, dict) and data.get("__schema__") == _COMPONENT_SCHEMA:
                _ensure_active_pdk()
                return load_factory(pdk_name, stem)(**kwargs)
    return load_element(pdk_name, name, **kwargs)


# Photonicspipeline elements (lazy: needs gdsfactory).

def load_element(pdk_name, element_name, **kwargs):
    """Load a photonicspipeline PDK element (``.h5``) into a ``gf.Component``.

    See :func:`layout.components.photonicspipeline.load_element`.
    """
    from layout.components.photonicspipeline import load_element as _load
    return _load(pdk_name, element_name, **kwargs)


# Optional gf.Pdk assembly (lazy: needs gdsfactory).

def build_layer_stack(stack):
    """Build a gdsfactory ``LayerStack`` from a tech's physical ``stack`` knobs (LN film + SiO2 clad)."""
    if not stack:
        return None
    from gdsfactory.technology import LayerStack, LayerLevel
    from gdsfactory.technology.layer_stack import LogicalLayer
    from layout.core.layers import layer as _layer

    wg = LogicalLayer(layer=_layer("wg"))
    return LayerStack(layers={
        "film": LayerLevel(layer=wg, thickness=float(stack.get("film_thickness", 0.6)), zmin=0.0,
                           material=stack.get("film_material", "LN"),
                           sidewall_angle=float(stack.get("sidewall_angle", 0.0))),
        "clad": LayerLevel(layer=wg, thickness=float(stack.get("cladding_thickness", 2.0)), zmin=0.0,
                           material=stack.get("cladding_material", "SiO2"), mesh_order=10),
    })


def build_pdk(pdk_name):
    """Assemble an (optional) gdsfactory ``Pdk`` from a technology folder."""
    import gdsfactory as gf
    from layout.core.layers import layer as _layer

    tech = load_tech(pdk_name)
    # One cross-section per design wavelength: the single-mode width is wavelength-dependent and a
    # stack spans wavelengths. A stack with a single design also binds the plain "strip".
    designs = {"strip_" + name: entry["design"]
               for name, entry in sorted(tech.get("wavelengths", {}).items())
               if "design" in entry}
    if tech.get("design"):
        designs["strip"] = tech["design"]

    cross_sections = {}
    for name, design in designs.items():
        # Required, not .get(): a missing key would silently leave the generic strip in place.
        try:
            width, radius = design["single_mode_width"]["wg"], design["bend_radius"]["min"]
        except KeyError as e:
            raise KeyError(
                "PDK {!r}: tech.json design section is missing {!r}; single_mode_width.wg "
                "and bend_radius.min are both required.".format(pdk_name, e.args[0])) from None
        cross_sections[name] = functools.partial(
            gf.cross_section.strip, width=float(width), radius=float(radius),
            layer=_layer("wg"))
    if len(cross_sections) == 1:
        cross_sections.setdefault("strip", *cross_sections.values())
    if "strip" not in cross_sections:
        # else routing that never names a wavelength silently gets the generic 0.5 um / R=10 um strip.
        warnings.warn(
            "PDK {!r} binds no plain 'strip': it declares {} design wavelengths, so route with an "
            "explicit cross-section ({}) or gdsfactory's generic strip -- 0.5 um wide, R=10 um, "
            "unfabricable here -- is what you get.".format(
                pdk_name, len(cross_sections), ", ".join(sorted(cross_sections)) or "none"))
    _logger().debug("resolved cross_sections for pdk={}: {}", pdk_name, sorted(cross_sections))

    # Register frozen components and pp elements as cells. A *.json is a frozen component,
    # a *.h5 (or its *.json copy) is a pp element; only a component sharing an element's stem clashes.
    from layout.components.photonicspipeline import _ELEMENT_SCHEMA
    folder = LIBRARY / pdk_name
    cells, component_stems = {}, set()
    for path in folder.glob("*.json"):
        if path.name == "tech.json":
            continue
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            data = {}                        # falls through to the schema error, naming the file
        if data.get("__schema__", "") == _COMPONENT_SCHEMA:
            cells[path.stem] = functools.partial(load_component, pdk_name, path.stem)
            component_stems.add(path.stem)
        elif data.get("__meta__", {}).get("__schema__") == _ELEMENT_SCHEMA:
            cells.setdefault(path.stem, functools.partial(load_element, pdk_name, path.stem))
        elif (folder / (path.stem + ".h5")).exists():
            # An unschema'd .json beside its own .h5 is a sidecar the designer dropped there
            # (some writers dump raw design parameters), not a broken element -- the .h5 is
            # the element and is registered below. Only a stem with no .h5 to fall back on
            # is genuinely unreadable, and that still raises.
            _logger().debug("ignoring sidecar {} (the .h5 is the element)", path.name)
        else:
            raise ValueError("PDK {!r}: {!r}.json is neither a component ({!r}) nor an element ({!r}).".format(
                pdk_name, path.stem, _COMPONENT_SCHEMA, _ELEMENT_SCHEMA))
    for path in folder.glob("*.h5"):
        if path.stem in component_stems:
            raise ValueError("PDK {!r}: {!r} is both a component and an element.".format(pdk_name, path.stem))
        cells[path.stem] = functools.partial(load_element, pdk_name, path.stem)
    n_components = len(component_stems)
    n_elements = len(cells) - n_components
    _logger().debug("resolved pdk cells for {}: {}", pdk_name, sorted(cells))
    _logger().info("built pdk {!r}: {} components, {} elements, {} cross-sections from {}",
                   pdk_name, n_components, n_elements, len(cross_sections), folder)

    return gf.Pdk(
        name=pdk_name.replace("/", "_"),                  # a nested tech name is a path, not a cell name
        base_pdks=[gf.gpdk.get_generic_pdk()],
        layer_stack=build_layer_stack(tech.get("stack")),
        cross_sections=cross_sections,
        cells=cells,
    )


def activate(pdk_name):
    """Build a technology's ``gf.Pdk`` and activate it. Returns the Pdk."""
    pdk = build_pdk(pdk_name)
    pdk.activate()
    _logger().info("activated pdk {!r} ({} cells)", pdk_name, len(pdk.cells))
    return pdk
