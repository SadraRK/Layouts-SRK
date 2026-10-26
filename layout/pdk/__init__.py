"""
layout.pdk -- a file-based process design kit, and the renderer for its elements.

A dir under this package is a PDK iff it holds a ``tech.json``, and technologies may
nest, so a fabrication stack reads as a path, e.g. ``ln600/etch300/cladSiO2``.
:func:`list_pdks` lists every technology on disk. A leaf's elements are named per the
contract in ``pdk/README.md`` (:func:`parse_element` is its executable check) and come
in two kinds: a frozen layout-native component (``<name>.json`` only), or a
photonicspipeline device or grating (``<name>.h5``, with a ``.json`` fallback).
:func:`load_component` builds either kind as a ``gf.Component``, dispatching on the
file's ``__schema__``; :func:`load_element` builds a photonicspipeline element
directly. :func:`build_pdk` and :func:`activate` optionally assemble a technology into
a real ``gf.Pdk``, and :func:`render_device` (with :func:`render_design`/
:func:`render_segments`) does the drawing, including an optional litho bias -- see
``pdk/README.md`` for that algebra.
"""

import functools
import importlib
import inspect
import json
import re
import warnings
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory import logger
from gdsfactory.technology import LayerLevel, LayerStack
from gdsfactory.technology.layer_stack import LogicalLayer

from layout.core import layers

# Technology folders sit directly under this package (a dir is a PDK iff it has a tech.json).
LIBRARY = Path(__file__).parent

_TECH_SCHEMA = "layout.pdk.tech/1"
_COMPONENT_SCHEMA = "layout.pdk.component/1"

__all__ = [
    "activate",
    "build_layer_stack",
    "build_pdk",
    "list_pdks",
    "load_component",
    "load_element",
    "load_factory",
    "load_tech",
    "parse_element",
    "save",
]

#: Element stem grammar; generate stems with ``photonicspipeline.misc.files.pdk_element``.
_ELEMENT_STEM = re.compile(
    r"(?P<type>gc|tf|dc|mux|rot|taper)"
    r"_(?P<wavelength>\d+(?:\+\d+)*)nm"
    r"(?:_(?P<technique>invdes|analytic|coopt|magic))?"
    r"(?:_f(?P<feature>\d+))?"
    r"(?:_(?P<polarization>TETM|TE|TM))?"
    r"(?:_bw(?P<bandwidth>\d+))?"
    r"(?P<qualifiers>(?:_[a-z0-9]+)*)"
)

#: A qualifier that spells a slot token: a mis-ordered or mis-cased name that nothing rejects.
_SLOT_WORD = re.compile(r"invdes|analytic|coopt|magic|te|tm|tetm|f\d+|bw\d+")


def parse_element(stem):
    """The tokens of a PDK element stem, or raise if it breaks the naming contract.

    The executable form of ``pdk/README.md``: an unknown ``type``, a wavelength not in
    nanometers, a zero ``f``/``bw`` or a trailing token that is not lowercase alphanumeric
    fails loudly instead of loading as though it were fine. A slot word in the wrong slot
    or the wrong case is not caught -- the ``te`` of ``"gc_1550nm_te"`` reads as a qualifier.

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
        "see layout/pdk/README.md and generate names with photonicspipeline.misc.files.pdk_element"
    )
    match = _ELEMENT_STEM.fullmatch(stem)
    if match is None:
        raise ValueError(
            f"Element name {stem!r} breaks the PDK naming contract "
            "<type>_<wavelength>nm[_<technique>][_f<nm>][_<pol>][_bw<nm>][_<qualifier>...]; "
            f"{contract}."
        )
    parts = match.groupdict()
    qualifiers = tuple(q for q in parts["qualifiers"].split("_") if q)

    for slot in ("feature", "bandwidth"):
        if parts[slot] is not None and int(parts[slot]) == 0:
            raise ValueError(
                f"Element name {stem!r} breaks the PDK naming contract: a zero {slot} carries no "
                f"information and must be omitted; {contract}."
            )

    def um(value):  # the stem spells nm
        return None if value is None else int(value) / 1000

    return {
        "type": parts["type"],
        "wavelength": [int(w) / 1000 for w in parts["wavelength"].split("+")],
        "technique": parts["technique"],
        "min_feature": um(parts["feature"]),
        "polarization": parts["polarization"],
        "bandwidth": um(parts["bandwidth"]),
        "qualifiers": qualifiers,
    }


def _check_schema(got, expected):
    """Raise unless a file's ``__schema__`` tag is the one this loader expects."""
    if got != expected:
        raise ValueError(f"Wrong PDK schema: expected {expected!r}, got {got!r}.")


# Technology discovery.


def list_pdks():
    """Sorted technology names: ``/``-joined paths of every subtree holding a ``tech.json``.

    Technologies may nest, so a stack browses as ``ln600/etch300/cladSiO2``. The ``tests``
    fixture technology is left out, though it still loads by name.
    """
    if not LIBRARY.is_dir():
        return []
    return sorted(
        p.parent.relative_to(LIBRARY).as_posix()
        for p in LIBRARY.rglob("tech.json")
        if p.parent != LIBRARY / "tests"
    )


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
    logger.debug("resolved tech pdk={} path={} keys={}", pdk_name, path, sorted(data.keys()))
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
        return [
            int(value.layer),
            int(value.datatype),
        ]  # a LayerEnum: its int is a kcl index, stale the moment a PDK activates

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
        f"Cannot losslessly freeze {value!r} ({type(value).__name__}); pass a JSON value, tuple, dict, or a component "
        "spec (a name or functools.partial), not a built object."
    )


def _freeze(spec):
    """A function or ``functools.partial`` -> ``{function, module, settings}``, all params filled."""
    overrides, func = {}, spec
    while isinstance(func, functools.partial):
        pinned = dict(zip(inspect.signature(func.func).parameters, func.args))
        for key, value in {**pinned, **func.keywords}.items():
            overrides.setdefault(key, value)  # outer partial wins over inner
        func = func.func
    if not (callable(func) and hasattr(func, "__name__")):
        raise TypeError(f"A PDK spec must be a function or functools.partial of one, got {spec!r}.")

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
                f"Cannot freeze {func.__module__}.{func.__name__}: '{name}' has no default and was not provided."
            )
    for key, value in overrides.items():  # extras passed via **kwargs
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
    """Gdsfactory needs an active PDK to resolve layers; activate the generic one if none."""
    if getattr(gf.pdk, "_ACTIVE_PDK", None) is None:
        gf.gpdk.PDK.activate()


def save(pdk_name, component_name, spec, *, overwrite=False):
    """Freeze a ``@gf.cell`` factory (or a ``functools.partial`` of one) to ``<tech>/<name>.json``."""
    tech = LIBRARY / pdk_name
    if not tech.is_dir():
        raise FileNotFoundError(f"No PDK technology {pdk_name!r} in {LIBRARY}.")
    path = tech / (component_name + ".json")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it.")
    with open(path, "w") as f:
        json.dump({"__schema__": _COMPONENT_SCHEMA, **_freeze(spec)}, f, indent=2, sort_keys=True)
        f.write("\n")
    logger.info("saved pdk component {}/{} to {}", pdk_name, component_name, path)
    return path


def load_factory(pdk_name, component_name):
    """Resolve a saved spec to a ``functools.partial`` factory (or bare function)."""
    path = LIBRARY / pdk_name / (component_name + ".json")
    if not path.exists():
        raise FileNotFoundError(f"No PDK component {component_name!r} in {path.parent}.")
    data = json.loads(path.read_text())
    logger.debug(
        "resolved component spec pdk={} component={} path={} function={}",
        pdk_name,
        component_name,
        path,
        data.get("function"),
    )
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

    Parameters
    ----------
    pdk_name : str
        Technology folder name.
    name : str
        Element or component stem, optionally with a ``.h5``/``.json`` extension; see
        :func:`load_element`.
    **kwargs
        Reach whatever builds the cell -- the frozen factory, or the element's renderer
        (``load_component(tech, "gc_1550nm_invdes_f250", bias_gap=0.1)``) -- and override
        the stored settings for that call only. The file itself is untouched.

    Returns
    -------
    gf.Component
    """
    from layout.pdk.photonicspipeline import _split_element

    stem, suffix = _split_element(name)
    if suffix != ".h5":  # a frozen spec is only ever a .json
        path = LIBRARY / pdk_name.strip("/") / (stem + ".json")
        if path.exists():
            data = json.loads(path.read_text())
            if isinstance(data, dict) and data.get("__schema__") == _COMPONENT_SCHEMA:
                _ensure_active_pdk()
                return load_factory(pdk_name, stem)(**kwargs)
    return load_element(pdk_name, name, **kwargs)


# Photonicspipeline elements (lazy: needs gdsfactory).


def load_element(pdk_name, element_name, **kwargs):
    """Load a photonicspipeline PDK element (``.h5`` or ``.json``) into a ``gf.Component``.

    See Also
    --------
    :func:`layout.pdk.photonicspipeline.load_element`
    """
    from layout.pdk.photonicspipeline import load_element as _load

    return _load(pdk_name, element_name, **kwargs)


# Optional gf.Pdk assembly (lazy: needs gdsfactory).


def build_layer_stack(stack):
    """Build a gdsfactory ``LayerStack`` from a tech's physical stack.

    In gdsfactory's generic-stack convention: the film's ``core`` under ``wg``, drawn at its top
    width, over the wafer-wide ``slab`` a partial etch leaves, the buried-oxide ``box`` beneath,
    and the ``clad`` reaching ``cladding_thickness`` above the film. Empty levels are left out.

    Parameters
    ----------
    stack : dict
        The ``stack`` section of ``tech.json``: ``film_thickness``, ``etch_depth``,
        ``box_thickness`` and ``cladding_thickness`` in microns, ``sidewall_angle`` in
        degrees, ``film_material`` and ``cladding_material``.

    Returns
    -------
    LayerStack or None
        ``None`` when ``stack`` is empty.

    Raises
    ------
    KeyError
        If a knob is missing.
    """
    if not stack:
        return None
    h, e = float(stack["film_thickness"]), float(stack["etch_depth"])
    box, clad = float(stack["box_thickness"]), float(stack["cladding_thickness"])
    wafer = LogicalLayer(layer=tuple(gf.gpdk.LAYER.WAFER))
    levels = {
        "core": LayerLevel(
            layer=LogicalLayer(layer=layers.layer("wg")),
            thickness=h,
            zmin=0.0,
            material=stack["film_material"],
            mesh_order=2,
            sidewall_angle=float(stack["sidewall_angle"]),
            width_to_z=1.0,
        ),
        "slab": LayerLevel(
            layer=wafer, thickness=h - e, zmin=0.0, material=stack["film_material"], mesh_order=3
        ),
        "box": LayerLevel(layer=wafer, thickness=box, zmin=-box, material="SiO2", mesh_order=9),
        "clad": LayerLevel(
            layer=wafer,
            thickness=h + clad if clad else 0.0,
            zmin=0.0,
            material=stack["cladding_material"],
            mesh_order=10,
        ),
    }
    return LayerStack(layers={name: lv for name, lv in levels.items() if lv.thickness > 0})


def _generic_strip_layer() -> str:
    """Name our layer map gives the layer gdsfactory's generic ``strip`` draws on."""
    from layout.core.layers import GENERIC_ALIASES

    return {generic: ours for ours, generic in GENERIC_ALIASES.items()}.get("WG", "WG")


def build_pdk(pdk_name):
    """Assemble an (optional) gdsfactory ``Pdk`` from a technology folder."""
    tech = load_tech(pdk_name)
    # One cross-section per design wavelength; a single design also binds plain "strip".
    designs = {
        "strip_" + name: entry["design"]
        for name, entry in sorted(tech.get("wavelengths", {}).items())
        if "design" in entry
    }
    if tech.get("design"):
        designs["strip"] = tech["design"]

    cross_sections = {}
    for name, design in designs.items():
        # Required, not .get(): a missing key would silently leave the generic strip in place.
        try:
            width, radius = design["single_mode_width"]["wg"], design["bend_radius"]["min"]
        except KeyError as e:
            raise KeyError(
                f"PDK {pdk_name!r}: tech.json design section is missing {e.args[0]!r}; single_mode_width.wg "
                "and bend_radius.min are both required."
            ) from None
        cross_sections[name] = functools.partial(
            gf.cross_section.strip,
            width=float(width),
            radius=float(radius),
            layer=layers.layer("wg"),
        )
    if len(cross_sections) == 1:
        cross_sections.setdefault("strip", *cross_sections.values())
    if "strip" not in cross_sections:
        warnings.warn(
            "PDK {!r} binds no plain 'strip': it declares {} design wavelengths, so route with an "
            "explicit cross-section ({}) or gdsfactory's generic strip -- 0.5 um wide, R=10 um, "
            "on {} rather than wg, unfabricable here -- is what you get.".format(
                pdk_name,
                len(cross_sections),
                ", ".join(sorted(cross_sections)) or "none",
                _generic_strip_layer(),
            )
        )
    logger.debug("resolved cross_sections for pdk={}: {}", pdk_name, sorted(cross_sections))

    # Register frozen components and pp elements as cells.
    from layout.pdk.photonicspipeline import _ELEMENT_SCHEMA

    folder = LIBRARY / pdk_name
    cells, component_stems = {}, set()
    for path in folder.glob("*.json"):
        if path.name == "tech.json":
            continue
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            data = {}  # falls through to the schema error, naming the file
        if data.get("__schema__", "") == _COMPONENT_SCHEMA:
            cells[path.stem] = functools.partial(load_component, pdk_name, path.stem)
            component_stems.add(path.stem)
        elif data.get("__meta__", {}).get("__schema__") == _ELEMENT_SCHEMA:
            cells.setdefault(path.stem, functools.partial(load_element, pdk_name, path.stem))
        elif (folder / (path.stem + ".h5")).exists():
            # An unschema'd .json beside its own .h5 is a sidecar; the .h5 is the element.
            logger.debug("ignoring sidecar {} (the .h5 is the element)", path.name)
        else:
            raise ValueError(
                f"PDK {pdk_name!r}: {path.stem!r}.json is neither a component ({_COMPONENT_SCHEMA!r}) nor an element ({_ELEMENT_SCHEMA!r})."
            )
    for path in folder.glob("*.h5"):
        if path.stem in component_stems:
            raise ValueError(f"PDK {pdk_name!r}: {path.stem!r} is both a component and an element.")
        cells[path.stem] = functools.partial(load_element, pdk_name, path.stem)
    n_components = len(component_stems)
    n_elements = len(cells) - n_components
    logger.debug("resolved pdk cells for {}: {}", pdk_name, sorted(cells))
    logger.info(
        "built pdk {!r}: {} components, {} elements, {} cross-sections from {}",
        pdk_name,
        n_components,
        n_elements,
        len(cross_sections),
        folder,
    )

    return gf.Pdk(
        name=pdk_name.replace("/", "_"),  # a nested tech name is a path, not a cell name
        base_pdks=[gf.gpdk.get_generic_pdk()],
        layer_stack=build_layer_stack(tech.get("stack")),
        cross_sections=cross_sections,
        cells=cells,
    )


def activate(pdk_name):
    """Build a technology's ``gf.Pdk``, activate it, and return it."""
    pdk = build_pdk(pdk_name)
    pdk.activate()
    logger.info("activated pdk {!r} ({} cells)", pdk_name, len(pdk.cells))
    return pdk


#: A port center has to land this close to the outline to cut it, in microns.
_CAP_TOL = 1e-6

#: How far a recovered width may sit from the one the file declares, in microns.
_WIDTH_TOL = 5e-3


def _dedupe(poly):
    """Drop consecutive and closing duplicate vertices; pp writes them at segment joins."""
    keep = [0] + [i for i in range(1, len(poly)) if not np.allclose(poly[i], poly[i - 1])]
    poly = poly[keep]
    if len(poly) > 1 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    return poly


def _cut(poly, center):
    """Where a port center cuts an outline: vertex ``i``, or ``i + 0.5`` for the edge after it.

    The end of an arm is wherever a port sits, not the halfway point of the vertex list: pp
    writes some caps as a vertex at the port center and others as a bare edge whose midpoint
    is the center, and one file uses both conventions at opposite ends. ``None`` when the
    center lies on neither.
    """
    mids = (poly + np.roll(poly, -1, axis=0)) / 2
    at_vertex = np.hypot(*(poly - center).T)
    at_edge = np.hypot(*(mids - center).T)
    i, j = int(at_vertex.argmin()), int(at_edge.argmin())
    if at_vertex[i] <= _CAP_TOL and at_vertex[i] <= at_edge[j]:
        return float(i)
    if at_edge[j] <= _CAP_TOL:
        return j + 0.5
    return None


def _split_arm(poly, ports, element_name, index):
    """One ribbon polygon -> ``(centers, halves, [names at one end, names at the other])``.

    ``halves`` is the stored half-*vector*, not a recomputed path normal: pp offsets its
    ribbons vertically even around the arcs, and one file offsets them along the port angle
    instead. Biasing along whatever the writer used is what keeps zero bias a no-op.
    """
    where = f"arm {index} of {element_name!r}" if element_name else f"arm {index}"
    poly = _dedupe(poly)
    # Keyed by cut, not by port name: two names at one center are still one end of one waveguide.
    ends = {}
    for name, port in ports.items():
        cut = _cut(poly, np.asarray(port["center"], dtype=float).ravel())
        if cut is not None:
            ends.setdefault(cut, []).append(name)
    if len(ends) != 2:
        raise ValueError(
            f"Cannot resolve {where} into a waveguide: {len(ends)} points of its outline sit on a stored port "
            "center, expected 2. Only ribbon-drawn devices can be biased."
        )

    # Walking the outline between the two cuts gives one edge; the rest gives the other backwards.
    (cut_a, names_a), (cut_b, names_b) = sorted(ends.items())
    step = (np.arange(len(poly)) - cut_a) % len(poly)
    span = (cut_b - cut_a) % len(poly)
    walk = np.argsort(step)
    along = step[walk]
    edge_a = poly[walk[(along > 0) & (along < span)]]
    edge_b = poly[walk[along > span]][::-1]
    if len(edge_a) != len(edge_b) or not len(edge_a):
        raise ValueError(
            f"Cannot resolve {where} into a waveguide: its two edges have {len(edge_a)} and {len(edge_b)} points, so they "
            "do not pair."
        )

    centers = (edge_a + edge_b) / 2
    halves = (edge_a - edge_b) / 2
    widths = 2 * np.hypot(*halves.T)
    if not np.all(widths > 0):
        raise ValueError(f"Cannot resolve {where} into a waveguide: it has a zero-width point.")
    if np.any(np.sum(halves[:-1] * halves[1:], axis=1) <= 0):
        raise ValueError(
            f"Cannot resolve {where} into a waveguide: its offset flips sign, so the two edges are "
            "mis-paired."
        )

    # Validate against the file, never the polygon: the stored ports are the ground truth.
    named = [names_a, names_b]
    for end, names in zip((0, -1), named):
        stored = float(ports[names[0]]["width"])
        if abs(widths[end] - stored) > _WIDTH_TOL:
            raise ValueError(
                f"Cannot resolve {where} into a waveguide: it is {widths[end]:.4f} um wide at port {names[0]!r}, which "
                f"the file declares {stored:.4f} um wide."
            )
    return centers, halves, named


#: Design-block keys this library draws. The rest is simulation setup (``Dn``, ``bar``/``cross``,
#: ``L_c_xsec``, ``margin``) or an undrawn cross-section variant (``theta_deg``, ``trench``).
_DESIGN_KEYS = {"a": "width", "gap": "gap", "L_c": "length", "R": "radius"}


def render_design(design, bias_width=0, bias_spacing=0, element_name=""):
    """Draw a parametric device from its stored ``design`` block.

    pp's newer device elements carry design *parameters* instead of polygons. The block is the
    authoritative cross-section -- ``a`` and ``gap`` are full precision there, while the file's
    port widths are rounded -- so this builds the coupler from it with
    :func:`layout.devices.couplers.directional_coupler`.

    This is a layout-native build from pp's designed cross-section, **not** a copy of the
    geometry pp drew: the fan-out to the ports is this library's, because the element records
    no bend shape. Where the two must be identical -- a tape-out of the simulated device --
    the element has to carry its polygons, as the older ones do.

    Parameters
    ----------
    design : dict
        Stored design block; needs at least ``a`` (width) and ``gap``.
    bias_width, bias_spacing : float
        Same convention as :func:`render_device`.
    element_name : str
        Named in errors, so a mis-drawn file identifies itself.

    Returns
    -------
    gf.Component
        Ports ``o1``-``o4`` plus the ``ll``/``ul``/``ur``/``lr`` corner aliases, from
        :func:`layout.devices.couplers.directional_coupler`.
    """
    from layout.devices import couplers  # lazy: couplers imports this module back

    _ensure_active_pdk()
    missing = sorted({"a", "gap"} - set(design))
    if missing:
        raise ValueError(
            "Design block of {!r} is missing {}; a coupler needs at least its width and "
            "gap.".format(element_name or "this element", ", ".join(missing))
        )
    settings = {arg: float(design[key]) for key, arg in _DESIGN_KEYS.items() if key in design}
    # Snap the width and the pitch to an even database-unit grid, then take the gap from them.
    grid = 2 * gf.kcl.dbu
    width, gap = settings["width"], settings["gap"]
    settings["width"] = round(width / grid) * grid
    settings["gap"] = round((width + gap) / grid) * grid - settings["width"]
    logger.debug(
        "rendered design {!r} from {}: width {:.6f}->{:.6f}, gap {:.6f}->{:.6f}",
        element_name,
        sorted(settings),
        width,
        settings["width"],
        gap,
        settings["gap"],
    )
    inner = couplers.directional_coupler(
        bias_width=bias_width, bias_spacing=bias_spacing, **settings
    )
    # Wrap it: the loader cannot rename `directional_coupler`'s locked @gf.cell.
    component = gf.Component()
    reference = component.add_ref(inner)
    for port in reference.ports:
        component.add_port(port.name, port=port)
    return component


#: A segmented block names its per-segment length array; a coupler block names its one length.
_SEGMENT_KEY = "L"


def render_segments(design, bias_width=0, bias_spacing=0, element_name=""):
    """Draw a two-rail device whose cross-section varies segment by segment.

    The counterpart to :func:`render_design` for devices that are not one coupling length.
    Unlike :func:`render_design` this needs no bend shape: the propagation axis is straight
    and every turn the device makes is already in the swept ``gap``/``spacing``. So the rebuild
    reproduces the designed geometry rather than substituting this library's fan-out, and the
    only difference from the stored polygons is the outline sampling.

    Parameters
    ----------
    design : dict
        Per-segment cross-section: ``a`` (mean or first rail width), ``b`` (the width
        asymmetry), a ``gap`` or ``spacing``, and a per-segment length array ``L``. Any
        knob may be a scalar (held along the device) or an array (walked).
    bias_width, bias_spacing : float
        Same convention as :func:`render_device`.
    element_name : str
        Named in errors, so a mis-drawn file identifies itself.

    Returns
    -------
    gf.Component
        Ports ``o1``/``o4`` at the first rail's ends, ``o2``/``o3`` at the second's, aliased
        ``ll``/``lr``/``ul``/``ur``, each carrying its rail's drawn ``pathlength``.
    """
    _ensure_active_pdk()
    lengths = np.atleast_1d(np.asarray(design[_SEGMENT_KEY], dtype=float)).ravel()
    if not lengths.size or not np.all(lengths > 0):
        raise ValueError(
            "Segmented design of {!r} needs a positive per-segment length array.".format(
                element_name or "this element"
            )
        )
    n = lengths.size

    def field(key, default=None):
        if key not in design:
            if default is None:
                raise ValueError(
                    "Segmented design of {!r} is missing {!r}.".format(
                        element_name or "this element", key
                    )
                )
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
                element_name or "this element"
            )
        )
    pitch = pitch + bias_spacing

    offset = field("oy", 0.0)
    if bool(np.all(field("centered", 1.0))):
        center_1, center_2 = offset - pitch / 2, offset + pitch / 2
    else:
        center_1, center_2 = offset, offset + pitch

    # Sample the outline at segment centers (pp's ``crop_ends``), giving a biasable ribbon.
    edges = np.concatenate(([0.0], np.cumsum(lengths)))
    x = 0.5 * (edges[:-1] + edges[1:])
    x = x - 0.5 * (x[0] + x[-1])

    component = gf.Component()
    gds_layer = layers.layer(str(design.get("layer_name", "wg")))
    rails = ((first, center_1, "o1", "o4"), (second, center_2, "o2", "o3"))
    for width, center, west, east in rails:
        upper = np.column_stack((x, center + width / 2))
        lower = np.column_stack((x[::-1], (center - width / 2)[::-1]))
        component.add_polygon(np.vstack((upper, lower)), layer=gds_layer)
        for name, index, orientation in ((west, 0, 180.0), (east, -1, 0.0)):
            component.add_port(
                name,
                center=(float(x[index]), float(center[index])),
                width=float(width[index]),
                orientation=orientation,
                layer=gds_layer,
                port_type="optical",
            )

    logger.debug(
        "rendered segmented design {!r}: {} segments, {:.3f} um long",
        element_name,
        n,
        float(x[-1] - x[0]),
    )
    return _add_corner_ports(component)


def _arms(data, element_name):
    """Every ribbon in the payload, as ``(layer name, centers, halves, end port names)``."""
    ports = data.get("ports", {})
    if not ports:
        raise ValueError(
            f"Cannot bias {element_name!r}: it declares no ports, and a waveguide's ends are what anchor "
            "its centerline."
        )
    out = []
    for layer_name, group in data.get("polygons", {}).items():
        verts = np.asarray(group["vertices"], dtype=float).reshape(-1, 2)
        offsets = np.asarray(group["offsets"]).astype(int).ravel()
        for i in range(len(offsets) - 1):
            poly = verts[offsets[i] : offsets[i + 1]]
            if len(poly):
                out.append((layer_name,) + _split_arm(poly, ports, element_name, len(out)))
    return out


def _sides(arms):
    """Per arm, the multiple of ``bias_spacing / 2`` it moves along its own offset direction.

    Arms are ranked across the device, so every center-to-center pitch grows by the bias
    (``+/-1`` for two arms), independent of polygon winding and of the device being symmetric.
    """
    units = [u / np.hypot(*u) for u in (halves.mean(axis=0) for _, _, halves, _ in arms)]
    across = units[0]
    rank = np.argsort(
        np.argsort([np.dot(centers.mean(axis=0), across) for _, centers, _, _ in arms])
    )
    return [
        (2 * r - (len(arms) - 1)) * np.sign(np.dot(unit, across)) for r, unit in zip(rank, units)
    ]


def _add_polygons(data, component):
    """Add the stored polygons verbatim -- the unbiased path."""
    for layer_name, group in data.get("polygons", {}).items():
        verts = np.asarray(group["vertices"], dtype=float).reshape(-1, 2)
        offsets = np.asarray(group["offsets"]).astype(int).ravel()
        gds_layer = layers.layer(layer_name)
        for i in range(len(offsets) - 1):
            poly = verts[offsets[i] : offsets[i + 1]]
            if len(poly):
                component.add_polygon(poly, layer=gds_layer)
    return component


#: Corner of a 2x2 device -> the numbered port there, counterclockwise from the lower left.
_CORNERS = {"ll": "o1", "ul": "o2", "ur": "o3", "lr": "o4"}


def _corner_names(ports):
    """Stored name -> library name for a 2x2 grid of numbered optical ports, else empty.

    Stored elements number their east ports either way round, so a 2x2 device is renumbered
    by where each port sits. Only a grid whose west ports face west and east ports face east
    is a 2x2 in this sense.
    """
    numbered = {
        name: port
        for name, port in ports.items()
        if name[:1] == "o" and name[1:].isdigit() and port.get("port_type", "optical") == "optical"
    }
    if len(numbered) != 4:
        return {}
    centers = {
        name: np.asarray(port["center"], dtype=float).ravel() for name, port in numbered.items()
    }
    middle = np.mean(list(centers.values()), axis=0)
    corners = {
        ("u" if y > middle[1] else "l") + ("r" if x > middle[0] else "l"): name
        for name, (x, y) in centers.items()
    }
    if len(corners) != 4 or any(
        float(numbered[name]["orientation"]) % 360 != (0 if corner[1] == "r" else 180)
        for corner, name in corners.items()
    ):
        return {}
    return {name: _CORNERS[corner] for corner, name in corners.items()}


def _add_corner_ports(component):
    """Alias a 2x2 device's numbered ports by corner and set each one's guide ``pathlength``.

    A guide's drawn length is half its ribbon's perimeter, less the caps at its two ends.
    """
    ports = {corner: component.ports[name] for corner, name in _CORNERS.items()}
    length = {}
    for row in "lu":
        west, east = ports[row + "l"], ports[row + "r"]
        guide = gf.kdb.Region(component.kdb_cell.begin_shapes_rec(west.layer)).interacting(
            gf.kdb.Region(gf.kdb.Box(2).moved(west.trans.disp))
        )
        if guide.count() != 1:
            raise ValueError(f"Port {west.name!r} ends {guide.count()} drawn guides, not one.")
        length[row] = (guide.perimeter() * component.kcl.dbu - west.width - east.width) / 2
    for corner, port in ports.items():
        port.info["pathlength"] = length[corner[0]]
        component.add_ports([port.copy(name=corner)])
    return component


def _add_ports(data, component, moved=None, bias_width=0.0):
    """Add the stored ports, each one an arm carried at that arm's biased center and width.

    A port on no ribbon at all (an electrical pad, say) is not a waveguide end and passes
    through untouched. A 2x2 device is published as
    :func:`layout.devices.couplers.directional_coupler` is: ``o1``-``o4`` counterclockwise
    from the lower left, aliased ``ll``/``ul``/``ur``/``lr``.

    Parameters
    ----------
    moved : dict, optional
        Port name to biased center, so every name at an end -- a corner alias as much as
        the numbered port it duplicates -- travels with the arm.
    bias_width : float
        Added to the width of every port in ``moved``, in microns.
    """
    moved = moved or {}
    stored = data.get("ports", {})
    renamed = _corner_names(stored)
    for name, port in stored.items():
        if renamed and name in _CORNERS:
            continue
        on_arm = name in moved
        component.add_port(
            renamed.get(name, name),
            center=tuple(
                moved[name] if on_arm else np.asarray(port["center"], dtype=float).ravel()
            ),
            width=float(port["width"]) + (bias_width if on_arm else 0.0),
            orientation=float(port["orientation"]),
            layer=layers.layer(str(port.get("layer", "wg"))),
            port_type=str(port.get("port_type", "optical")),
        )
        if "pathlength" in port:
            component.ports[renamed.get(name, name)].info["pathlength"] = float(port["pathlength"])
    return _add_corner_ports(component) if renamed else component


def render_device(data, bias_width=0, bias_spacing=0, element_name=""):
    """Build a stored device element as a ``gf.Component``, optionally litho-biased.

    Parameters
    ----------
    data : dict
        Stored ``device`` element payload (``polygons``, ``ports``).
    bias_width : float
        Added to every drawn waveguide width, in microns -- an under-etch. Holds the
        center-to-center pitch, so a coupler's gap closes by the same amount.
    bias_spacing : float
        Added to every center-to-center pitch, in microns, holding the drawn width; the two
        arms of a coupler each move ``bias_spacing / 2``. A one-arm device has nothing to
        separate, so a non-zero value there is an error rather than a silent no-op.
    element_name : str
        Named in errors, so a mis-drawn file identifies itself.

    Returns
    -------
    gf.Component
        A polygon-stored device carries the file's own ports, each at its (possibly
        biased) center and width, except that a 2x2 is renumbered ``o1``-``o4`` with corner
        aliases (:func:`_add_ports`); a design-parameter device carries whatever its
        renderer publishes instead (:func:`render_design`, :func:`render_segments`).
    """
    _ensure_active_pdk()
    if not data.get("polygons"):
        # No frozen geometry: either a parametric element, or a file with nothing in it.
        design = data.get("design")
        if not design:
            raise ValueError(
                "Element {!r} carries neither polygons nor a design block, so there is nothing "
                "to draw.".format(element_name or "this element")
            )
        # A per-segment length array means a walked cross-section, not one coupling length.
        renderer = (
            render_segments if np.asarray(design.get(_SEGMENT_KEY)).size > 1 else render_design
        )
        return renderer(design, bias_width, bias_spacing, element_name)

    c = gf.Component()
    if not (bias_width or bias_spacing):
        # Verbatim, not a reconstruction: committed geometry must not shift on a rebuild.
        logger.debug(
            "loaded device {!r} verbatim: {} layers, {} ports",
            element_name,
            len(data.get("polygons", {})),
            len(data.get("ports", {})),
        )
        return _add_ports(data, _add_polygons(data, c))

    arms = _arms(data, element_name)
    if bias_spacing and len(arms) < 2:
        raise ValueError(
            "bias_spacing={} needs two or more waveguides to separate; {!r} draws {}.".format(
                bias_spacing, element_name or "this element", len(arms)
            )
        )

    sides = _sides(arms) if bias_spacing else [0.0] * len(arms)
    moved = {}
    for (layer_name, centers, halves, ends), side in zip(arms, sides):
        widths = 2 * np.hypot(*halves.T)
        if np.any(widths + bias_width <= 0):
            raise ValueError(
                "bias_width={} narrows {!r} to {:.4f} um; the waveguide would invert.".format(
                    bias_width, element_name or "this element", (widths + bias_width).min()
                )
            )
        unit = halves.mean(axis=0)
        centers = centers + unit / np.hypot(*unit) * side * bias_spacing / 2
        halves = halves * ((widths + bias_width) / widths)[:, None]
        c.add_polygon(
            np.vstack([centers + halves, (centers - halves)[::-1]]), layer=layers.layer(layer_name)
        )
        for end, names in zip((0, -1), ends):
            moved.update(dict.fromkeys(names, centers[end]))

    logger.debug(
        "rendered device {!r}: {} arms, bias_width={} bias_spacing={}",
        element_name,
        len(arms),
        bias_width,
        bias_spacing,
    )
    return _add_ports(data, c, moved, bias_width)
