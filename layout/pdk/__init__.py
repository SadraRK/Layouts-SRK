"""
layout.pdk -- a file-based process design kit, and the renderer for its elements.

A dir under this package is a PDK iff it holds a ``tech.json``, and technologies may
nest, so a fabrication stack reads as a path, e.g. ``ln600/etch300/cladSiO2``.
:func:`list_pdks` lists every technology on disk. An element is one ``<stem>.json`` in
schema ``layout.pdk.element/2``, named per the contract in ``pdk/README.md``
(:func:`parse_element` is its executable check). :func:`load_element` returns a validated
payload and :func:`load_component` builds it as a ``gf.Component``, optionally litho-biased.
:func:`validate_element` and :func:`validate_tech` run the readers' checks on a payload in
memory, for a writer. :func:`build_pdk` and :func:`activate` optionally assemble a technology
into a real ``gf.Pdk``.
"""

import functools
import json
import numbers
import re
import warnings
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory import logger
from gdsfactory.technology import LayerLevel, LayerStack
from gdsfactory.technology.layer_stack import LogicalLayer

from layout.core import layers

# Root of the technology tree; a dir at any depth is a PDK iff it holds a tech.json.
LIBRARY = Path(__file__).parent

_TECH_SCHEMA = "layout.pdk.tech/2"
_ELEMENT_SCHEMA = "layout.pdk.element/2"

__all__ = [
    "activate",
    "build_layer_stack",
    "build_pdk",
    "list_pdks",
    "load_component",
    "load_tech",
    "parse_element",
    "load_element",
    "validate_element",
    "validate_tech",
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

#: A qualifier that spells a slot token: a mis-ordered or mis-cased name.
_SLOT_WORD = re.compile(r"invdes|analytic|coopt|magic|te|tm|tetm|f\d+|bw\d+")

#: Top-level element keys, in file order, and the ones every element carries.
_ELEMENT_KEYS = (
    "schema",
    "type",
    "wavelength",
    "technique",
    "min_feature",
    "polarization",
    "bandwidth",
    "qualifiers",
    "description",
    "design",
    "performance",
    "provenance",
    "notes",
    "geometry",
)
_REQUIRED = ("schema", "type", "wavelength", "description", "geometry")

#: The process biases each element type may be loaded with: a grating's, or a ribbon device's.
_KNOBS = {
    "gc": ("bias_tooth", "bias_gap", "width", "adiabat"),
    **dict.fromkeys(("tf", "mux", "rot", "taper"), ("bias_width", "bias_spacing")),
    "dc": ("bias_width", "bias_spacing", "crop"),
}

_GRATING_KEYS = {
    "layer",
    "wg_width",
    "neff_slab",
    "focus_distance",
    "NA",
    "adiabat",
    "support_width",
    "support_inset",
    "follow_taper",
    "teeth",
}
_STACK_KEYS = {
    "film_material",
    "film_thickness",
    "etch_depth",
    "sidewall_angle",
    "cladding_material",
    "cladding_thickness",
    "box_thickness",
}
_WAVELENGTH_KEYS = {"width", "radius", "neff_slab", "source", "note"}

#: Corner of a 2x2 device -> the numbered port there, clockwise from the lower left.
_CORNERS = {"ll": "o1", "ul": "o2", "ur": "o3", "lr": "o4"}

#: The 2 nm grid every port width sits on, in microns.
_PORT_GRID = 0.002


def parse_element(stem):
    """The tokens of a PDK element stem, or raise if it breaks the naming contract.

    The executable form of ``pdk/README.md``: an unknown ``type``, a wavelength not in
    nanometers, a zero ``f``/``bw``, a trailing token that is not lowercase alphanumeric, or
    a qualifier spelling a slot token (``te``, ``magic``, ``f200``) fails loudly instead of
    loading as though it were fine.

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
    misplaced = [q for q in qualifiers if _SLOT_WORD.fullmatch(q)]
    if misplaced:
        raise ValueError(
            f"Element name {stem!r} breaks the PDK naming contract: qualifier {misplaced[0]!r} "
            f"spells a slot token, so it is in the wrong slot or the wrong case; {contract}."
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
    """Raise unless a file's ``schema`` tag is the one this loader expects."""
    if got != expected:
        raise ValueError(f"Wrong PDK schema: expected {expected!r}, got {got!r}.")


# Technology discovery.


def list_pdks():
    """Sorted technology names: ``/``-joined paths of every subtree holding a ``tech.json``.

    Technologies may nest, so a stack browses as ``ln600/etch300/cladSiO2``.
    """
    return sorted(p.parent.relative_to(LIBRARY).as_posix() for p in LIBRARY.rglob("tech.json"))


def load_tech(pdk_name):
    """Read a technology's ``tech.json`` (schema ``layout.pdk.tech/2``) as a validated dict.

    Raises
    ------
    FileNotFoundError
        If ``pdk_name`` holds no ``tech.json``.
    ValueError
        As :func:`validate_tech`.
    """
    path = LIBRARY / pdk_name / "tech.json"
    if not path.exists():
        raise FileNotFoundError(
            "No PDK technology {!r} in {} (available: {}).".format(
                pdk_name, LIBRARY, ", ".join(list_pdks()) or "none"
            )
        )
    data = json.loads(path.read_text())
    logger.debug("resolved tech pdk={} path={} keys={}", pdk_name, path, sorted(data.keys()))
    validate_tech(data, pdk_name)
    return data


def validate_tech(data, pdk_name):
    """Raise ``ValueError`` unless ``data`` is a ``layout.pdk.tech/2`` payload.

    Checks the schema and that every key is one ``pdk/README.md``'s ``tech.json`` section
    names.

    Parameters
    ----------
    data : dict
        The parsed ``tech.json``.
    pdk_name : str
        Technology named in errors.
    """
    _check_schema(data.get("schema", ""), _TECH_SCHEMA)
    stack, wavelengths = data.get("stack", {}), data.get("wavelengths", {})
    if not isinstance(stack, dict) or not isinstance(wavelengths, dict):
        raise ValueError(f"PDK {pdk_name!r}: tech.json's stack and wavelengths must be objects.")
    problems = [f"key {k!r}" for k in sorted(set(data) - {"schema", "stack", "wavelengths"})]
    problems += [f"stack key {k!r}" for k in sorted(set(stack) ^ _STACK_KEYS)]
    problems += [
        f"wavelengths entry {name!r}"
        for name, entry in wavelengths.items()
        if not re.fullmatch(r"\d+(?:\+\d+)*nm", name)
        or not isinstance(entry, dict)
        or set(entry) - _WAVELENGTH_KEYS
    ]
    if problems:
        raise ValueError(
            f"PDK {pdk_name!r}: tech.json has a stray or missing {', '.join(problems)}."
        )


# Elements.


def load_element(pdk_name, name):
    """An element's payload, checked by :func:`validate_element`.

    Parameters
    ----------
    pdk_name : str
        Technology folder name, or an absolute path to one.
    name : str
        Element stem, without a suffix.

    Returns
    -------
    dict
        The ``layout.pdk.element/2`` payload.
    """
    folder = LIBRARY / pdk_name
    path = folder / f"{name}.json"
    if not path.is_file():
        if not folder.is_dir():
            raise FileNotFoundError(f"No PDK technology folder {folder}.")
        stems = sorted(p.stem for p in folder.glob("*.json") if p.name != "tech.json")
        raise FileNotFoundError(
            "No PDK element {!r} in {} (available: {}).".format(
                name, folder, ", ".join(stems) or "none"
            )
        )
    data = json.loads(path.read_text())
    logger.debug("reading pdk element path={}", path)
    validate_element(data, pdk_name, name)
    return data


def validate_element(data, pdk_name, name):
    """Raise ``ValueError`` unless ``data`` is a ``layout.pdk.element/2`` payload named ``name``.

    Checks the schema, the closed key set, every header token against :func:`parse_element`
    of ``name``, the geometry and that its kind is the one the type takes, the port numbering,
    and that the element's wavelength is one its technology declares (skipped when
    ``tech.json`` declares none).

    Parameters
    ----------
    data : dict
        The parsed element file.
    pdk_name : str
        Technology folder name, or an absolute path to one, holding a ``tech.json``.
    name : str
        Element stem, without a suffix.
    """
    _check_schema(data.get("schema"), _ELEMENT_SCHEMA)
    unknown = sorted(set(data) - set(_ELEMENT_KEYS))
    missing = [key for key in _REQUIRED if key not in data]
    if unknown or missing:
        problems = ([f"has unknown keys {unknown}"] if unknown else []) + (
            [f"lacks {missing}"] if missing else []
        )
        raise ValueError(f"Element {name!r} {' and '.join(problems)}.")
    for key, token in parse_element(name).items():
        stored = tuple(data.get(key, ())) if key == "qualifiers" else data.get(key)
        if stored != token:
            raise ValueError(
                f"Element {name!r}: the header says {key}={stored!r} but the stem says {token!r}."
            )
    if not isinstance(data["geometry"], dict) or len(data["geometry"]) != 1:
        raise ValueError(f"Element {name!r}: geometry must hold exactly one kind.")
    kind, body = next(iter(data["geometry"].items()))
    if kind not in ("ribbons", "focusing_grating"):
        raise ValueError(f"Element {name!r}: unknown geometry kind {kind!r}.")
    if kind != ("focusing_grating" if data["type"] == "gc" else "ribbons"):
        raise ValueError(f"Element {name!r}: type {data['type']!r} takes no {kind!r} geometry.")
    if kind == "ribbons":
        _check_ribbons(body, name)
    elif set(body) != _GRATING_KEYS or len(data["wavelength"]) != 1:
        raise ValueError(
            f"Element {name!r}: a focusing grating has one wavelength and exactly the keys "
            f"{sorted(_GRATING_KEYS)}."
        )
    _check_wavelength(data["wavelength"], pdk_name)


def _check_ribbons(ribbons, name):
    """Raise unless every ribbon is one west-to-east guide, numbered from the lower left."""
    if not isinstance(ribbons, list) or not ribbons:
        raise ValueError(f"Element {name!r}: ribbons must be a non-empty list.")
    west, east = [], []
    for i, ribbon in enumerate(ribbons):
        ribbon = ribbon if isinstance(ribbon, dict) else {}
        xyw = np.asarray(ribbon.get("xyw", ()), dtype=float)
        if set(ribbon) != {"layer", "ports", "xyw"} or xyw.ndim != 2 or xyw.shape[1] != 3:
            raise ValueError(
                f"Element {name!r}: ribbon {i} is not a layer, two ports and [x, y, w] rows."
            )
        if not np.isfinite(xyw).all():
            raise ValueError(f"Element {name!r}: ribbon {i} holds a non-finite number.")
        x = xyw[:, 0]
        if len(xyw) < 2 or np.any(np.diff(x) < 0) or x[-1] <= x[0] or np.any(xyw[:, 2] <= 0):
            raise ValueError(
                f"Element {name!r}: ribbon {i} is not one guide sampled west to east with both "
                "edges at one x -- its x must advance without decreasing and its w must be "
                "positive."
            )
        west.append(xyw[0, 1])
        east.append(xyw[-1, 1])
    order = np.argsort(west, kind="stable")
    if any(np.any(np.diff(np.asarray(ends)[order]) <= 0) for ends in (west, east)):
        raise ValueError(
            f"Element {name!r}: ribbons with west-end y {west} and east-end y {east} change "
            "order across the device; ribbons are numbered by y at both ends."
        )
    n = len(ribbons)
    for ribbon, rank in zip(ribbons, np.argsort(order)):
        expected = [f"o{rank + 1}", f"o{2 * n - rank}"]
        if ribbon["ports"] != expected:
            raise ValueError(
                f"Element {name!r}: ribbon ports {ribbon['ports']} should be {expected}; ports "
                "run o1, o2, ... clockwise from the lower left."
            )


def _check_wavelength(wavelength, pdk_name):
    """Raise ``ValueError`` if an element's design wavelength is none its technology declares.

    A stack spans wavelengths, so the test is membership in ``tech.json``'s ``wavelengths``
    map rather than equality. A multi-wavelength device need only match one of them -- it may
    legitimately reach beyond the band the stack was characterized at -- so what this catches
    is an element filed under an entirely unrelated stack.
    """
    declared = load_tech(pdk_name).get("wavelengths")
    if not declared:
        return
    tech_wl = [int(part) / 1000 for key in declared for part in key[:-2].split("+")]
    if not any(np.isclose(wl, tech_wl, rtol=1e-3).any() for wl in wavelength):
        raise ValueError(
            "Element wavelength {} matches none the technology {!r} declares ({}); it was "
            "designed for a different stack.".format(
                wavelength, pdk_name, ", ".join(sorted(declared))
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


def _ensure_active_pdk():
    """Gdsfactory needs an active PDK to resolve layers; activate the generic one if none."""
    if getattr(gf.pdk, "_ACTIVE_PDK", None) is None:
        gf.gpdk.PDK.activate()


def _technology_name(pdk_name):
    """A technology folder, given as a ``str`` or ``Path``, as one cell-name token.

    A folder inside :data:`LIBRARY` is named by its path from there, however it is spelled.
    """
    path = (LIBRARY / pdk_name).resolve()
    if path.is_relative_to(LIBRARY.resolve()):
        pdk_name = path.relative_to(LIBRARY.resolve()).as_posix()
    return re.sub(r"[/\\:]", "_", str(pdk_name).strip("/\\"))


def load_component(pdk_name, name, **kwargs):
    """Build a library element as a ``gf.Component``, optionally litho-biased.

    Parameters
    ----------
    pdk_name : str
        Technology folder name, or an absolute path to one.
    name : str
        Element stem, without a suffix.
    **kwargs
        Process biases, in microns: ``bias_width``/``bias_spacing`` for a ribbon device (see
        :func:`_draw_ribbons`), which a coupler also cuts by ``crop``; ``bias_tooth``/
        ``bias_gap`` for a focusing grating (see
        :func:`layout.coupling.grating.render_focusing_grating`), which also takes ``width``,
        its waveguide width at ``o1``, and ``adiabat``, its taper length. Each distinct set
        gets its own cell; an option the
        element's geometry does not take is an error, whatever its value, and a zero one
        names the unbiased cell.

    Returns
    -------
    gf.Component
        Cached by ``<pdk>_<element>[_<options>]`` cell name, so library files must not
        change in-process, and a same-named cell already in the layout -- one imported from
        an earlier GDS, say -- is returned as it is, unread and unchecked. A ribbon device carries ``o1``, ``o2``, ... clockwise from
        the lower left, each with its guide's ``pathlength``; a 2x2 adds the ``ll``/``ul``/
        ``ur``/``lr`` aliases. A grating carries ``o1``.
    """
    # Ahead of the cache: a zero-valued option leaves no trace in the cell name.
    _check_knobs(kwargs, _KNOBS[parse_element(name)["type"]], name)
    cell_name = f"{_technology_name(pdk_name)}_{name}{_cache_suffix(kwargs)}"
    try:
        return gf.Component(base=gf.kcl[cell_name].base)  # kcl yields a KCell; re-wrap it
    except (KeyError, ValueError):
        pass

    data = load_element(pdk_name, name)
    _ensure_active_pdk()
    if "ribbons" in data["geometry"]:
        component = _draw_ribbons(data["geometry"]["ribbons"], name, **kwargs)
    else:
        from layout.coupling import grating  # lazy: grating imports this module back

        params = data["geometry"]["focusing_grating"]
        params = {**params, "wavelength": data["wavelength"][0]}
        component = grating.render_focusing_grating(params, **kwargs)
    component.name = cell_name
    return component


def _draw_ribbons(ribbons, name, bias_width=0.0, bias_spacing=0.0, crop=0.0):
    """Draw ribbon rows ``[x, y, w]`` as polygons with ports at the guide ends.

    Parameters
    ----------
    ribbons : list of dict
        The element's ``geometry.ribbons``.
    name : str
        Named in errors.
    bias_width : float
        Added to every drawn waveguide width, in microns -- an under-etch. Holds the
        center-to-center pitch, so a coupler's gap closes by the same amount.
    bias_spacing : float
        Added to every center-to-center pitch, in microns, holding the drawn width; the
        guides move apart by rank of west-end ``y``, each of a coupler's two by
        ``bias_spacing / 2``. A one-guide element raises on a non-zero value.
    crop : float
        Fraction of each end's S-bend cut away, from 0 to 1, measured in the guide's offset
        from its row nearest the other guide: 0.5 cuts a symmetric S-bend at its inflection,
        1 leaves the coupling region. A cut end is drawn square to the guide. Two guides only.

    Returns
    -------
    gf.Component
        Each port at its row's biased center, its square width rounded to 2 nm plus
        ``bias_width`` wide, facing along the guide out of a guide's first and last row, with
        ``pathlength`` the guide's polyline length.
    """
    if not abs(bias_width / _PORT_GRID - np.round(bias_width / _PORT_GRID)) <= 1e-6:
        raise ValueError(
            f"bias_width={bias_width} is not a multiple of 2 nm; a port width sits on the 2 nm "
            "grid, so a width bias must too."
        )
    n = len(ribbons)
    if bias_spacing and n < 2:
        raise ValueError(
            f"bias_spacing={bias_spacing} needs two or more waveguides to separate; "
            f"{name!r} draws {n}."
        )
    if crop and (n != 2 or not 0 < crop <= 1):
        raise ValueError(f"crop={crop} needs two guides and 0 <= crop <= 1; {name!r} draws {n}.")
    rows = [np.asarray(ribbon["xyw"], dtype=float) for ribbon in ribbons]
    if crop:
        rows = [_crop_rows(xyw, partner, crop) for xyw, partner in zip(rows, rows[::-1])]
        if min(len(xyw) for xyw in rows) < 2:
            raise ValueError(f"crop={crop} leaves {name!r} no coupling section to draw.")
    ranks = np.argsort(np.argsort([xyw[0, 1] for xyw in rows], kind="stable"))
    component = gf.Component()
    for ribbon, (x, y, w), rank in zip(ribbons, (xyw.T for xyw in rows), ranks):
        width = w + bias_width
        if np.any(width <= 0):
            raise ValueError(
                f"bias_width={bias_width} narrows {name!r} to {width.min():.4f} um; the "
                "waveguide would invert."
            )
        y = y + (2 * rank - (n - 1)) * bias_spacing / 2
        layer = layers.layer(ribbon["layer"])
        # Each end's tangent; a stored end runs along x, a cut one along the guide.
        turns = np.arctan2(np.diff(y)[[0, -1]], np.diff(x)[[0, -1]]) if crop else np.zeros(2)
        upper, lower = np.column_stack((x, y + width / 2)), np.column_stack((x, y - width / 2))
        for end, turn in zip((0, -1), turns):
            square = width[end] / 2 * np.cos(turn) * np.array([-np.sin(turn), np.cos(turn)])
            center = np.array((x[end], y[end]))
            upper[end], lower[end] = center + square, center - square
        component.add_polygon(np.vstack((upper, lower[::-1])), layer=layer)
        pathlength = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
        for port, end, turn, facing in zip(ribbon["ports"], (0, -1), turns, (180.0, 0.0)):
            component.add_port(
                port,
                center=(float(x[end]), float(y[end])),
                width=round(w[end] * np.cos(turn) / _PORT_GRID) * _PORT_GRID + bias_width,
                orientation=facing + np.degrees(turn),
                layer=layer,
                port_type="optical",
            )
            component.ports[port].info["pathlength"] = pathlength
    if n == 2:
        component.add_ports([component.ports[port].copy(name=c) for c, port in _CORNERS.items()])
    logger.debug(
        "rendered ribbons {!r}: {} guides, bias_width={} bias_spacing={}",
        name,
        n,
        bias_width,
        bias_spacing,
    )
    return component


def _crop_rows(xyw, partner, crop):
    """Rows ``xyw`` cut at each end where ``crop`` of that end's S-bend offset is gone.

    The offset is measured from the guide's row nearest ``partner``, and each cut row is
    interpolated between the two rows around it.
    """
    offset = np.abs(xyw[:, 1] - xyw[np.argmin(np.abs(xyw[:, 1] - partner[:, 1])), 1])
    within = [np.flatnonzero(offset <= (1 - crop) * offset[end] + 1e-12) for end in (0, -1)]
    first, last = within[0][0], within[1][-1]
    cuts = []
    for keep, outer, end in ((first, first - 1, 0), (last, last + 1, -1)):
        if outer < 0 or outer >= len(xyw):
            cuts.append(xyw[keep])
            continue
        level = (1 - crop) * offset[end]
        t = (offset[outer] - level) / (offset[outer] - offset[keep])
        cuts.append(xyw[outer] + t * (xyw[keep] - xyw[outer]))
    rows = np.vstack((cuts[0], xyw[first : last + 1], cuts[1]))
    return rows[np.r_[True, np.hypot(*np.diff(rows[:, :2], axis=0).T) > 1e-9]]


# Optional gf.Pdk assembly.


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
    LayerStack
    """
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
    """Assemble an (optional) gdsfactory ``Pdk`` from a technology folder.

    Binds a ``strip_<wavelength>`` cross-section for each ``wavelengths`` entry giving both
    ``width`` and ``radius``, plus a plain ``strip`` when there is exactly one, and registers
    every element as a cell built by :func:`load_component`.
    """
    tech = load_tech(pdk_name)
    cross_sections = {
        "strip_" + key: functools.partial(
            gf.cross_section.strip,
            width=float(entry["width"]),
            radius=float(entry["radius"]),
            layer=layers.layer("wg"),
        )
        for key, entry in sorted(tech.get("wavelengths", {}).items())
        if "width" in entry and "radius" in entry
    }
    if len(cross_sections) == 1:
        cross_sections.setdefault("strip", *cross_sections.values())
    if "strip" not in cross_sections:
        warnings.warn(
            "PDK {!r} binds no plain 'strip': it declares {} routing wavelengths, so a gdsfactory "
            "component or route needs an explicit cross-section ({}) or gets gdsfactory's generic "
            "strip -- 0.5 um wide, R=10 um, on {} rather than wg, unfabricable here. Layout's "
            "optical factories and routers take no width or radius from it.".format(
                pdk_name,
                len(cross_sections),
                ", ".join(sorted(cross_sections)) or "none",
                _generic_strip_layer(),
            )
        )
    logger.debug("resolved cross_sections for pdk={}: {}", pdk_name, sorted(cross_sections))

    folder = LIBRARY / pdk_name
    cells = {
        path.stem: functools.partial(load_component, pdk_name, path.stem)
        for path in sorted(folder.glob("*.json"))
        if path.name != "tech.json"
    }
    logger.info(
        "built pdk {!r}: {} elements, {} cross-sections from {}",
        pdk_name,
        len(cells),
        len(cross_sections),
        folder,
    )
    return gf.Pdk(
        name=_technology_name(pdk_name),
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
