# PDK

A file-based process design kit for `layout`.

Wouldn't it be dumb if everyone re-simulated the same grating coupler? Let's not do that anymore. `layout.pdk` stores finished, frozen devices -- grating couplers, tapered fibers, directional couplers, muxes, polarization rotators -- and hands them back as `gdsfactory` components, grouped by the fabrication stack they were designed for.

Everything here is a file, and a folder is a **technology** if it holds a `tech.json`. Technologies nest, so a fabrication stack reads as a path: `ln600/etch300/cladSiO2` is a 600 nm lithium niobate film, etched 300 nm, clad in oxide.

## Loading a device

```python
import gdsfactory as gf
from layout import pdk

print(pdk.list_pdks())  # every technology on disk

c = gf.Component()
gc = pdk.load_component("ln400/etch300/cladAir", "gc_1550nm_invdes_f200_bw100")
c.add_ref(gc)

card = pdk.load_element("ln400/etch300/cladAir", "gc_1550nm_invdes_f200_bw100")
print(card["description"], card.get("performance"))
```

`load_component` builds an element from its file; `load_element` returns the validated file itself, for its description, design and performance. Both take the stem without a suffix. The file is the source of truth: its geometry is drawn as stored, and every setting the renderer reads is stored in it, so a renderer default cannot restyle committed geometry. `build_pdk` and `activate` will assemble a real `gf.Pdk` out of a technology if you want one, but nothing here requires it.

### Applying a litho bias

An element can be loaded with a process bias already applied, for a dose or etch sweep on a mask:

```python
nominal = pdk.load_component("ln600/etch300/cladSiO2", "dc_1550nm_magic_f547_TE")
fatter = pdk.load_component("ln600/etch300/cladSiO2", "dc_1550nm_magic_f547_TE", bias_width=0.05)
```

The bias is part of the element's identity -- each distinct set of options gets its own cell, so a second bias is never served the first one's geometry -- and any option the element's geometry does not take is an error, whatever its value. A zero bias is the renderer's own default, so it names the unbiased cell rather than a second copy of it.

| geometry | knobs | meaning |
|----------|-------|---------|
| `focusing_grating` (`gc_*`) | `bias_tooth`, `bias_gap` | added to each drawn tooth / each gap between teeth; either alone moves the period |
| `ribbons` (`dc_*`, `mux_*`, `tf_*`, `rot_*`, `taper_*`) | `bias_width`, `bias_spacing` | added to each drawn waveguide width / to the center-to-center pitch |

For a ribbon device the algebra is the one `layout.devices.couplers.directional_coupler` uses, so an imported coupler and a hand-built one bias identically:

```python
width = w + bias_width  # an under-etch: more metal, at a fixed pitch
gap = g + bias_spacing - bias_width
pitch = p + bias_spacing  # bias_width does not move it
```

Each guide's rows become `w + bias_width` wide, and `bias_spacing` moves the guides apart by rank of west-end `y`, each of a coupler's two by `bias_spacing / 2`. A one-guide element has nothing to separate, so a non-zero `bias_spacing` there is an error. Port widths sit on a 2 nm grid, so `bias_width` must be a multiple of 2 nm.

### Ports

A ribbon device's ports are its guides' ends, `o1`, `o2`, ... clockwise from the lower left: with N guides ranked by the `y` of their west ends, an order their east ends must keep, guide k (k = 1 lowest) runs from `o<k>` in the west to `o<2N+1-k>` in the east. A 2x2 is therefore numbered as `directional_coupler` is, and also carries the aliases `ll`/`ul`/`ur`/`lr`, so a loaded coupler or mux stands in for it as a `coupler_spec`. A file numbered otherwise is refused. Each port is its row's `w` rounded to 2 nm wide, and its `pathlength` is the length of its guide's centerline, the polyline through the rows' `(x, y)`.

## Adding a device

Elements and `tech.json` are written by photonicspipeline, never by hand: the writers check each file with `validate_element` and `validate_tech` before writing it, generate the name from the header, and print the canonical layout.

```python
from photonicspipeline.misc.files import pdk_technology, save_pdk_technology

tech = pdk_technology("ln", 0.6, cladding="SiO2", etch=0.3)  # 'ln600/etch300/cladSiO2'
save_pdk_technology(f"{LIBRARY}/{tech}", stack, wavelengths)  # LIBRARY is layout/layout/pdk
device.pdk_element(
    f"{LIBRARY}/{tech}",
    "One paragraph.",
    kind="dc",
    technique="magic",
    min_feature=0.547,
    design={...},
    performance=[...],
    provenance={...},
)
grating.pdk_element(f"{LIBRARY}/{tech}", "One paragraph.", a=0.8, technique="invdes")
```

1. Choose or create the stack folder `<mat><thick>/[etch<n>/]clad<Clad>/` (or `taperedfiber/<mat><thick>/`) and give it a `tech.json`.
2. Write the element with `Component.pdk_element` or `GratingCoupler.pdk_element` (`photonicspipeline.misc.files.save_pdk_element` underneath). Reuse a `<type>` code, or add a new one to the table below if the device is a new class.
3. Confirm it resolves before committing it: `pdk.load_component(<technology>, <stem>)` must return a valid `gf.Component`, and `pytest tests/pdk` must pass.

Creating a *stack* is a bigger commitment than adding a device: it needs a `tech.json` with a full `stack` block and a `wavelengths` entry per design wavelength. Check `list_pdks()` first. A fully etched film has no `etch<nm>` level -- a fully-etched 600 nm film is `ln600/clad...`, never `ln600/etch600/clad...`.

## Directory layout

```
pdk/
  <mat><thick>/[etch<etch>/]clad<Clad>/      # one fabrication stack (a technology)
      tech.json                              #   stack metadata (required)
      <stem>.json                            #   one element
      [<stem>.png]                           #   optional, untracked
  taperedfiber/<mat><thick>/                 # thin LN films used only for fiber couplers
      tech.json
      tf_*.json
```

- `<mat><thick>` -- film and its thickness in nm: `ln600`, `sin150`.
- `etch<nm>` -- present only for a partial etch (`ln600/etch300`, `ln600/etch500`); a fully-etched film (SiN, and the tapered-fiber LN) omits it.
- `clad<Clad>` -- `cladAir` or `cladSiO2`.
- **No wavelength folder.** A stack hosts devices at several wavelengths, some of them multi-wavelength, so the design wavelength is a filename token rather than a directory.
- The thin LN films (100-250 nm) exist only for tapered-fiber couplers and are grouped under `taperedfiber/`; they are full-etch and air-clad, as each `tech.json` records.
- `taperedfiber/<mat><thick>` is a **suspended membrane** -- no BOX, air above *and* below (`box_thickness: 0`). It is not a thin film on oxide, so do not file a bonded-film device there.

`<stem>.json` is the element and the only file the repository and the wheel carry. **One** performance figure `<stem>.png` may sit beside it, untracked. Campaign-wide artifacts -- multi-device summary plots, animations, result CSVs -- do **not** belong in a stack folder; keep them with the design campaign.

## Element files

Schema `layout.pdk.element/2`. Units are microns, degrees and linear power ratios, and no key carries a unit suffix. The keys, in file order; any other key is an error:

| key | required | contents |
|-----|----------|----------|
| `schema` | yes | `"layout.pdk.element/2"` |
| `type` | yes | the stem's type token |
| `wavelength` | yes | design wavelengths, a list, ascending |
| `technique`, `min_feature`, `polarization`, `bandwidth`, `qualifiers` | no | the other stem tokens; an absent key is an omitted token |
| `description` | yes | one paragraph |
| `design` | no | descriptive parameters under photonicspipeline's names (`a`, `gap`, `L_c`, `R`, `theta`, ...); never drawn |
| `performance` | no | rows `{"at": {conditions}, <quantity>: value, ...}` |
| `provenance` | no | strings and numbers, e.g. `source`, `version`, `date`, `model`, `resolution` |
| `notes` | no | a list of caveats and method remarks |
| `geometry` | yes | exactly one of `ribbons` and `focusing_grating` |

The header holds each stem token's value, so `min_feature` is the token (`0.547` for `f547`); an exact value lives in `design`. `performance` conditions are named by photonicspipeline's knobs -- `wavelength`, `polarization`, `cladding`, `e`, `a`, `h`, `theta`, `resolution` -- plus `stat` (`"worst"`; absent is nominal). A list-valued `at.wavelength` beside list-valued quantities is a spectrum.

**`ribbons`** is a list of guides, each `{"layer", "ports": [west, east], "xyw": [[x, y, w], ...]}`. The outline is `y +/- w/2` at each `x`; `x` never decreases; the first row is the west port and the last the east port. A ribbon is one guide sampled west to east with both edges at one `x`, so warped or rotated devices, `follow_waveguide` facets, rings, MMIs and anything two-valued in `x` need a new geometry kind, which `layout.pdk.element/2` can add without breaking its files.

**`focusing_grating`** holds every parameter `layout.coupling.grating.render_focusing_grating` reads: `layer`, `wg_width`, `neff_slab`, `focus_distance`, `NA`, `adiabat`, `support_width`, `support_inset`, `follow_taper` and `teeth` (`[gap, tooth]` rows). It is drawn at the element's one `wavelength`, a whole number of nanometers; its port is `o1`.

Geometry rows print one per line at eight decimals, every float outside `geometry` keeps ten significant digits, and a long list of numbers wraps onto full lines. The description, header and metadata come first, so the top of a file is its card.

## `tech.json`

One per stack folder, and a folder is a technology iff it has one (schema `layout.pdk.tech/2`):

```json
{
 "schema": "layout.pdk.tech/2",
 "stack": {"film_material": "MgOLN", "film_thickness": 0.6, "etch_depth": 0.3, "sidewall_angle": 30.0,
  "cladding_material": "SiO2", "cladding_thickness": 0.8, "box_thickness": 4.7},
 "wavelengths": {"1064nm": {"width": 0.6, "radius": 40.0, "neff_slab": 1.90, "source": "...", "note": "..."}}
}
```

`stack` holds exactly the knobs `build_layer_stack` reads, all required. `film_material` is `MgOLN` for every lithium niobate film: 5 % MgO-doped, the film on the wafers and the one the library's LN indices model ([Gayer 2008](https://doi.org/10.1007/s00340-008-2998-2)). `wavelengths` is keyed by the same token the element names use, and each entry may hold `width` and `radius` (`gf.cross_section.strip`'s routing width and radius), `neff_slab`, `source` and `note`. The stored `radius` is a constant-curvature radius, while gdsfactory's Euler bends (`p=0.5`) take it as the floorplan radius and turn tighter in the middle: 0.67 to 0.71 of it for bends up to 90 deg, 0.91 at 180 deg. A value that was never measured is left out rather than filled with a placeholder.

`build_pdk` registers one `strip_<wl>` cross-section per entry giving both `width` and `radius`, plus a plain `strip` when the stack defines exactly one -- otherwise a `gdsfactory` component or route that does not name `strip_<wl>` silently falls back to `gdsfactory`'s generic 0.5 um / R=10 um strip, which no stack here can fabricate. Layout's optical factories name no cross-section, and its routers take the width from the ports and the radius from `radius=`, so activating a PDK changes nothing layout draws.

The element reader checks that an element's wavelength is one the stack declares. That check is **skipped entirely when a stack has no `wavelengths` map**, so a stack without one accepts an element designed for any wavelength.

## Element filenames

```
<type>_<wavelength>[_<technique>][_f<feature>][_<pol>][_bw<band>][_<qualifier>...]
```

Tokens read left-to-right from *what the device is* toward *how it was made*, and **any token that carries no information is omitted** -- a default value, or a "none". All lengths are in nm. The writer generates the stem from the header and the reader checks every token against it.

`f<feature>` is a guarantee, not a request: an element is safe for any process whose minimum feature is at or below it. A writer may therefore publish the achieved value rather than the design target, as long as it never overstates.

| token | meaning | values | omit when |
|-------|---------|--------|-----------|
| `type` | device class (first, so like devices sort together) | `gc` grating coupler / `tf` tapered fiber / `dc` directional coupler / `mux` wavelength mux / `rot` polarization rotator / `taper` waveguide taper | never |
| `wavelength` | design wavelength(s) | `780nm`, `1324nm`, `1550nm`; multiple joined with `+`: `1300+1550nm` | never |
| `technique` | design method | `invdes` / `analytic` (gratings) / `coopt` (co-optimized multi-wl) / `magic` (magic-width coupler: width CD nulled) | a plain build with no distinct method (single-wl `tf`, `mux`) |
| `f<feature>` | minimum feature, as a **lower bound** | `f200` = 0.20 um: nothing in the device is narrower than 200 nm | the element has no minimum feature to guarantee |
| `pol` | polarization designed / guided | `TE` / `TM` / `TETM` | grating couplers (TE by design) |
| `bw<band>` | design bandwidth | `bw100` = 0.10 um | `bw = 0` (single-frequency) |
| `qualifier` | descriptor first (what it does), then variant (how this build differs) | `hmulti` (height-tolerant), `fabtol` (tolerant over the fabrication box it records), `adiabatic` (a mux built as an adiabatic coupler) `r<nm>` (a coupler's fan-out bend radius, on a variant of a plain build) and `w<nm>` (a grating's 4w free-space beam footprint at the chip surface) are the ones the library uses; `5050` / `te0tm0` / `compact` are reserved spellings with no files yet. Lowercase alphanumeric, never a word that spells a slot token (`te`, `magic`, `f200`); reuse before inventing | a plain build (`tolerance = none`) |

Trailing qualifiers carry a device-specific descriptor and then a variant, in that order -- a coupler's splitting ratio then its bend style (`dc_1550nm_5050_compact`), a rotator's mode pair (`rot_1550nm_te0tm0`), a taper's robustness variant (`tf_1300nm_f200_TE_hmulti`). Only the last names a file that exists; the other two show the scheme.

Keep stems to `[A-Za-z0-9_+]`: a stem becomes a GDSII structure name via `<technology>_<element>`, and `+` already sits outside the strict GDSII charset, so a foundry flow may need it flattened.
