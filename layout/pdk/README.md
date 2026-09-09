# PDK

A file-based process design kit for `layout`.

Wouldn't it be dumb if everyone re-simulated the same grating coupler? Let's not do that anymore. `layout.pdk` stores finished, frozen devices -- grating couplers, tapered fibers, directional couplers, muxes, polarization rotators -- and hands them back as `gdsfactory` components, grouped by the fabrication stack they were designed for.

Everything here is a file, and a folder is a **technology** if it holds a `tech.json`. Technologies nest, so a fabrication stack reads as a path: `ln600/etch300/cladSiO2` is a 600 nm lithium niobate film, etched 300 nm, clad in oxide.

## Loading a device

```python
import gdsfactory as gf
from layout import pdk

print(pdk.list_pdks())                  # every technology on disk

c = gf.Component()
gc = pdk.load_component("ln400/etch300/cladAir", "gc_1550nm_invdes_f200_bw100")
c.add_ref(gc)
```

`load_component` dispatches on what the file turns out to be, so it builds either of the two things the library holds:

- **A photonicspipeline element** -- a device layout or focusing grating designed in `photonicspipeline` (`load_element` builds these on their own). Writers must store every parameter the renderer reads, because a renderer default that is not in the file silently restyles committed geometry the day it changes.
- **A layout-native component** -- a `@gf.cell` factory, optionally customized with `functools.partial`, frozen to JSON with *every* parameter resolved, so a later edit to a default cannot move committed geometry. Component-valued parameters are frozen recursively, and leaves are encoded losslessly -- `gdsfactory`'s `clean_value_json` is not used here, since it rounds floats to 3 digits.

Files are the source of truth. `build_pdk` and `activate` will assemble a real `gf.Pdk` out of a technology if you want one, but nothing here requires it.

### Applying a litho bias

An element can be loaded with a process bias already applied, for a dose or etch sweep on a mask:

```python
nominal = pdk.load_component("ln600/etch300/cladSiO2", "dc_1550nm_magic_f547_TE")
fatter  = pdk.load_component("ln600/etch300/cladSiO2", "dc_1550nm_magic_f547_TE", bias_width=0.05)
```

The bias is part of the element's identity -- each distinct set of options gets its own cell, so a second bias is never served the first one's geometry -- and any option the element's own kind does not take is an error, whatever its value. A zero bias is the renderer's own default, so it names the unbiased cell rather than a second copy of it.

| element | knobs | meaning |
|---------|-------|---------|
| focusing grating (`gc_*`) | `bias_tooth`, `bias_gap` | added to each drawn tooth / each gap between teeth; either alone moves the period |
| waveguide device (`dc_*`, `mux_*`, `rot_*`) | `bias_width`, `bias_spacing` | added to each drawn waveguide width / to the center-to-center pitch |

For a device the algebra is the one `layout.devices.couplers.directional_coupler` uses, so an imported coupler and a hand-built one bias identically:

```python
width = w + bias_width          # an under-etch: more metal, at a fixed pitch
gap   = g + bias_spacing - bias_width
pitch = p + bias_spacing        # bias_width does not move it
```

`bias_width` needs a waveguide to widen, so the loader recovers each arm's centerline from its ribbon polygon and validates the result against the element's own ports. An element whose polygons are not ribbons anchored on its ports -- a tapered fiber coupler, whose ports do not lie on its outline -- is refused rather than biased approximately. `bias_spacing` additionally needs two or more arms to separate, so on a single-arm element a non-zero value is an error.

### Port numbering on an imported 2x2

Of the 39 committed `dc_*` stems, only the 21 stored as `.h5` load at all: the other 18 (`dc_*_analytic_*_magic`) hold `a`/`gap`/`L_c`/`R` at the top level with neither `polygons` nor a `design` block, so `load_element` raises on every one -- the `BROKEN` count in `tests/pdk/test_library.py` pins them. Those 21 number their east ports the library's way, `o3` upper right, and ship the `ll`/`ul`/`ur`/`lr` aliases; the `mux_*` elements are the ones that put `o1`/`o3` on the lower guide. `couplers.coupler_element` relabels by corner either way, so an imported coupler can stand in for `directional_coupler` as a `coupler_spec`.

## Adding a device

Names are **generated, never hand-written**. These two functions are the contract's executable form, and `layout.pdk.parse_element` is the reader-side check that rejects anything off-contract.

```python
from photonicspipeline.misc.files import pdk_technology, pdk_element

tech = pdk_technology("ln", 0.6, cladding="SiO2", etch=0.3)   # 'ln600/etch300/cladSiO2'
stem = pdk_element("gc", 1.55, technique="invdes", min_feature=0.2, bandwidth=0.1)
                                                              # 'gc_1550nm_invdes_f200_bw100'
```

1. Choose or create the stack folder `<mat><thick>/[etch<n>/]clad<Clad>/` (or `taperedfiber/<mat><thick>/`) and give it a `tech.json`.
2. Name the element `<type>_<wavelength>[_<technique>]...`, dropping every token that is a default or absent (see *Element filenames*). Reuse a `<type>` code, or add a new one to the table below if the device is a new class.
3. Write `<stem>.h5` (`FocusingGrating.save` / `Device.save`) **and its `<stem>.json` copy**; optionally add `<stem>.gds` and one performance `<stem>.png`. The `.h5` is gitignored, so an element committed without its `.json` reaches nobody else.
4. Confirm it resolves before committing it: `pdk.load_element(<technology>, <stem>)` must return a valid `gf.Component`, and so must its `.json` copy -- `pytest tests/pdk` checks that the two render alike. Loading exercises the `__schema__` and `kind` tags and the renderer, so this catches a malformed payload, a mis-tagged file, or an unsupported device class before it enters the library.

Creating a *stack* is a bigger commitment than adding a device: it needs a `tech.json` with a full `stack` block and a `wavelengths` entry per design wavelength. Check `list_pdks()` first. A fully etched film has no `etch<nm>` level -- a fully-etched 600 nm film is `ln600/clad...`, never `ln600/etch600/clad...`.

## Directory layout

```
pdk/
  <mat><thick>/[etch<etch>/]clad<Clad>/      # one fabrication stack (a technology)
      tech.json                              #   stack metadata (required)
      <element>.h5  .json  [.gds] [.png]     #   frozen devices
  taperedfiber/<mat><thick>/                 # thin LN films used only for fiber couplers
      tech.json
      tf_*.h5 ...
  tests/                                     # fixtures; a technology only so they resolve
```

- `<mat><thick>` -- film and its thickness in nm: `ln600`, `sin150`.
- `etch<nm>` -- present only for a partial etch (`ln600/etch300`, `ln600/etch500`); a fully-etched film (SiN, and the tapered-fiber LN) omits it.
- `clad<Clad>` -- `cladAir` or `cladSiO2`.
- **No wavelength folder.** A stack hosts devices at several wavelengths, some of them multi-wavelength, so the design wavelength is a filename token rather than a directory.
- The thin LN films (100-250 nm) exist only for tapered-fiber couplers and are grouped under `taperedfiber/`; they are full-etch and air-clad, as each `tech.json` records.
- `taperedfiber/<mat><thick>` is a **suspended membrane** -- no BOX, air above *and* below (`box_thickness: 0`, `substrate_material: "Air"`). It is not a thin film on oxide, so do not file a bonded-film device there.

### Files per element

| file | required | contents |
|------|----------|----------|
| `<stem>.h5` | local only | the canonical photonicspipeline element (schema `pp.pdk.element/1`); the loader prefers it, but `.gitignore` keeps it out of the repository |
| `<stem>.json` | yes | a readable copy of the `.h5` (grating copies also embed verification metrics); the loader falls back to it, and it is the only form a clone or a wheel carries |
| `<stem>.gds` | optional | flattened GDS of the rendered element |
| `<stem>.png` | optional, at most one | **one performance figure** for the device (efficiency / spectrum / field) -- the element's thumbnail, not a layout render |

A stack-level `.json` may instead be a frozen layout-native component (schema `layout.pdk.component/1`) rather than a copy of an element. The two `.json` roles are told apart by schema, and a component never shares a stem with an element `.h5`. None is committed today: every `.json` in the library is currently an element copy or a `tech.json`.

Campaign-wide artifacts -- multi-device summary plots, result CSVs -- do **not** belong in a stack folder; keep them with the design campaign.

## `tech.json`

One per stack folder, and a folder is a technology iff it has one (schema `layout.pdk.tech/1`). It holds `name`, `stack` (the physical film / etch / cladding knobs, all wavelength-independent), and `layers`.

Anything wavelength-dependent lives under a `wavelengths` map, keyed by the same token the element names use:

```json
"wavelengths": {
  "1550nm": {
    "design":     {"single_mode_width": {"wg": 0.8}, "bend_radius": {"min": 100}, "neff_slab": 1.96},
    "provenance": {"source": "...", "note": "..."}
  }
}
```

`build_pdk` registers one `strip_<wl>` cross-section per entry, plus a plain `strip` when the stack defines exactly one -- otherwise routing that does not name `strip_<wl>` silently falls back to `gdsfactory`'s generic 0.5 um / R=10 um strip, which no stack here can fabricate.

The element loader checks that an element's wavelength is one the stack declares. That check is **skipped entirely when a stack has no `wavelengths` map**, so a stack without one -- the `taperedfiber/*` stacks today -- accepts an element designed for any wavelength.

## Element filenames

```
<type>_<wavelength>[_<technique>][_f<feature>][_<pol>][_bw<band>][_<qualifier>...]
```

Tokens read left-to-right from *what the device is* toward *how it was made*, and **any token that carries no information is omitted** -- a default value, or a "none". All lengths are in nm.

`f<feature>` is a guarantee, not a request: an element is safe for any process whose minimum feature is at or below it. A writer may therefore publish the achieved value rather than the design target, as long as it never overstates.

| token | meaning | values | omit when |
|-------|---------|--------|-----------|
| `type` | device class (first, so like devices sort together) | `gc` grating coupler / `tf` tapered fiber / `dc` directional coupler / `mux` wavelength mux / `rot` polarization rotator / `taper` waveguide taper | never |
| `wavelength` | design wavelength(s) | `780nm`, `1324nm`, `1550nm`; multiple joined with `+`: `1300+1550nm` | never |
| `technique` | design method | `invdes` / `analytic` (gratings) / `coopt` (co-optimized multi-wl) / `magic` (magic-width coupler: width CD nulled) | a plain build with no distinct method (single-wl `tf`, `dc`, `mux`) |
| `f<feature>` | minimum feature, as a **lower bound** | `f200` = 0.20 um: nothing in the device is narrower than 200 nm | the element has no min-feature knob (`dc`, `mux`) |
| `pol` | polarization designed / guided | `TE` / `TM` / `TETM` | grating couplers (TE by design) |
| `bw<band>` | design bandwidth | `bw100` = 0.10 um | `bw = 0` (single-frequency) |
| `qualifier` | descriptor first (what it does), then variant (how this build differs) | `hmulti` (height-tolerant) is the only one the library uses; `5050` / `te0tm0` / `compact` are reserved spellings with no files yet. Lowercase alphanumeric; reuse before inventing | a plain build (`tolerance = none`) |

Trailing qualifiers carry a device-specific descriptor and then a variant, in that order -- a coupler's splitting ratio then its bend style (`dc_1550nm_5050_compact`), a rotator's mode pair (`rot_1550nm_te0tm0`), a taper's robustness variant (`tf_1300nm_f200_TE_hmulti`). Only the last names a file that exists; the other two show the scheme.

Keep stems to `[A-Za-z0-9_+]`: a stem becomes a GDSII structure name via `<technology>_<element>`, and `+` already sits outside the strict GDSII charset, so a foundry flow may need it flattened.

## Elements stored as design parameters

A newer photonicspipeline device format stores design *parameters* (`a`, `gap`, `L_c`, `R`, ...) and no polygons. `layout.pdk.render_design` draws those, building the coupler with `couplers.directional_coupler` at the designed cross-section -- `a` and `gap` are full precision in the block while the file's port widths are rounded, so the block is what is trusted. Width and pitch are snapped to the even-database-unit grid a drawn width must sit on.

This is a layout-native build from the designed cross-section, **not** a copy of the geometry photonicspipeline drew: the block records no bend shape (`theta_deg` and `trench` describe a cross-section variant this library does not draw), so the fan-out to the ports is this library's. Where the drawn device has to match the simulated one exactly, the element must carry its polygons, as the older ones do. An element with neither polygons nor a design block is an error -- drawing nothing silently is the one failure a layout library must never have.

### Segmented blocks: a walked cross-section

A device that is not one coupling length -- an adiabatic coupler, a mode-evolution taper -- stores its cross-section *per segment* instead: `a` (mean or first rail width), `b` (the width asymmetry), a `gap` or `spacing`, and a per-segment length array `L`. Any cross-section knob may be a scalar (held along the device) or an array (walked); `differential_asymmetry`, `centered` and `oy` carry their photonicspipeline meanings. `layout.pdk.render_segments` draws it, and `render_device` picks it over `render_design` when `L` has more than one entry.

This block does **not** have the coupler block's caveat. Its propagation axis is straight and every turn the device makes is already in the swept `gap`, so there is no bend for the library to substitute: the rebuild redraws the stored outline rather than restyling it, and `mux_780+1550nm_adiabatic` comes back to the stored bounding box and area. It is not identical, though. The outline is resampled, so a small XOR residue against the stored polygons remains; and `render_segments` numbers the east ports by this library's corner contract (`o3` upper right) while every stored `mux_*` puts `o1`/`o3` on the lower guide, which is the numbering `resonators.opos` assumes. Every committed segmented element ships polygons, so the loader never reaches this path today -- but a segmented mux stored without them would come out of `opos` with crossed arms. The outline is sampled at segment centers and stops there, which is photonicspipeline's `crop_ends`: a segment states its cross-section at its middle, so the half-segment past the first and last centers is not geometry the device claims.
