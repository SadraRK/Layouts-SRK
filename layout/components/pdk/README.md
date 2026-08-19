# PDK naming and layout

A file-based process design kit. Each **technology** is a fabrication stack (film / etch /
cladding); a stack folder holds frozen device **elements** and a `tech.json`. This file is the
naming contract — new devices must follow it so the library stays uniform and browsable.

## Adding a device — the short version

Names are **generated, never hand-written**. These two functions are the contract's executable
form; `layout.pdk.parse_element` is the reader-side check that rejects anything off-contract.

```python
from photonicspipeline.misc.files import pdk_technology, pdk_element

tech = pdk_technology("ln", 0.6, cladding="SiO2", etch=0.3)   # 'ln600/etch300/cladSiO2'
stem = pdk_element("gc", 1.55, technique="invdes", min_feature=0.2, bandwidth=0.1)
                                                              # 'gc_1550nm_invdes_f200_bw100'
```

Then write `<stem>.h5` into `pdk/<tech>/`, optionally with `<stem>.json`, `<stem>.gds`, and one
performance `<stem>.png`; confirm it resolves with `layout.pdk.load_element(tech, stem)` and run
`pytest tests/pdk`. The rest of this file is the reference for each token.

Creating a *stack* is a bigger commitment than adding a device: it needs a `tech.json` with a full
`stack` block and a `wavelengths` entry per design wavelength. Check `list_pdks()` first. A fully
etched film has no `etch<nm>` level — a fully-etched 600 nm film is `ln600/clad…`, never
`ln600/etch600/clad…`.

## Directory layout

```
pdk/
  <mat><thick>/[etch<etch>/]clad<Clad>/      # one fabrication stack (a technology)
      tech.json                              #   stack metadata (required)
      <element>.h5  [.json] [.gds] [.png]    #   frozen devices
  taperedfiber/<mat><thick>/                 # thin LN films used only for fiber couplers
      tech.json
      tf_*.h5 ...
  tests/                                     # test fixtures, not a real technology
```

- `<mat><thick>` — film and its thickness in nm: `ln600`, `sin150`.
- `etch<nm>` — present only for a partial etch (`ln600/etch300`, `ln600/etch500`); a fully-etched
  film (SiN, and the tapered-fiber LN) omits it.
- `clad<Clad>` — `cladAir` or `cladSiO2`.
- **No wavelength folder.** A stack hosts devices at several wavelengths (some multi-wavelength),
  so the design wavelength is a filename token, not a directory.
- The thin LN films (100–250 nm) exist only for tapered-fiber couplers and are grouped under
  `taperedfiber/`; they are full-etch and air-clad (recorded in each `tech.json`).
- `taperedfiber/<mat><thick>` is a **suspended membrane** — no BOX, air above *and* below
  (`box_thickness: 0`, `substrate_material: "Air"`). It is not a thin film on oxide; do not file a
  bonded-film device here.

## `tech.json`

One per stack folder — a folder is a technology iff it has one (schema `layout.pdk.tech/1`). Holds
`name`, `stack` (the physical film / etch / cladding knobs, wavelength-independent), and `layers`.

Anything wavelength-dependent lives under a `wavelengths` map, keyed by the same token the element
names use:

```json
"wavelengths": {
  "1550nm": {
    "design":     {"single_mode_width": {"wg": 0.8}, "bend_radius": {"min": 100}, "neff_slab": 1.96},
    "provenance": {"source": "...", "note": "..."}
  }
}
```

`build_pdk` registers one `strip_<wl>` cross-section per entry, plus a plain `strip` when the stack
defines exactly one — otherwise routing that does not name `strip_<wl>` silently falls back to
gdsfactory's generic 0.5 µm / R=10 µm strip, which no stack here can fabricate.

The element loader checks that an element's wavelength is one the stack declares. That check is
**skipped entirely when a stack has no `wavelengths` map** — so a stack without one (the
`taperedfiber/*` stacks today) accepts an element designed for any wavelength.

## Element filenames

```
<type>_<wavelength>[_<technique>][_f<feature>][_<pol>][_bw<band>][_<qualifier>...]
```

Tokens read left-to-right from *what the device is* toward *how it was made*, and **any token that
carries no information is omitted** — a default value, or a "none". All lengths are in nm.

`f<feature>` is a guarantee, not a request: an element is safe for any process whose minimum
feature is at or below it. A writer may therefore publish the achieved value rather than the design
target, as long as it never overstates.

| token | meaning | values | omit when |
|-------|---------|--------|-----------|
| `type` | device class (first, so like devices sort together) | `gc` grating coupler · `tf` tapered fiber · `dc` directional coupler · `mux` wavelength mux · `rot` polarization rotator · `taper` waveguide taper | never |
| `wavelength` | design wavelength(s) | `780nm`, `1324nm`, `1550nm`; multiple joined with `+`: `1300+1550nm` | never |
| `technique` | design method | `invdes` · `analytic` (gratings) · `coopt` (co-optimized multi-λ) · `magic` (magic-width coupler: width CD nulled) | a plain build with no distinct method (single-λ `tf`, `dc`, `mux`) |
| `f<feature>` | minimum feature, as a **lower bound** | `f200` = 0.20 µm: nothing in the device is narrower than 200 nm | the element has no min-feature knob (`dc`, `mux`) |
| `pol` | polarization designed / guided | `TE` · `TM` · `TETM` | grating couplers (TE by design) |
| `bw<band>` | design bandwidth | `bw100` = 0.10 µm | `bw = 0` (single-frequency) |
| `qualifier` | descriptor first (what it does), then variant (how this build differs) | in use: `5050` · `te0tm0` · `compact` · `hmulti` (height-tolerant). Lowercase alphanumeric; reuse before inventing | a plain build (`tolerance = none`) |

Trailing qualifiers carry a device-specific descriptor and then a variant, in that order — a
coupler's splitting ratio then its bend style (`dc_1550nm_5050_compact`), a rotator's mode pair
(`rot_1550nm_te0tm0`), a taper's robustness variant (`tf_1300nm_f200_TE_hmulti`).

Keep stems to `[A-Za-z0-9_+]`: a stem becomes a GDSII structure name via `<technology>_<element>`,
and `+` already sits outside the strict GDSII charset, so a foundry flow may need it flattened.

## Files per element

For an element with stem `<stem>`:

| file | required | contents |
|------|----------|----------|
| `<stem>.h5` | yes | the canonical photonicspipeline element (schema `pp.pdk.element/1`); the layout loader reads this |
| `<stem>.json` | optional | a readable / interop copy of the `.h5` (grating copies also embed verification metrics); the layout loader reads it when no `.h5` is present |
| `<stem>.gds` | optional | flattened GDS of the rendered element |
| `<stem>.png` | optional, at most one | **one performance figure** for the device (efficiency / spectrum / field) — the element's thumbnail, not a layout render |

A stack-level `.json` may instead be a frozen **layout-native component** (schema
`layout.pdk.component/1`, e.g. `tests/bragg_default.json`). The two `.json` roles are told apart by
schema, and a component never shares a stem with an element `.h5`.

Campaign-wide artifacts — multi-device summary plots, result CSVs — do **not** belong in a stack
folder; keep them with the design campaign.

## Litho bias

An element can be loaded with a process bias applied, for a dose/etch sweep on a mask:
`load_component(tech, stem, bias_width=0.05)`. The bias is part of the element's identity — each
distinct set of options gets its own cell — and an option the element's renderer does not take is
an error, never a silent no-op.

| element | knobs | meaning |
|---------|-------|---------|
| focusing grating (`gc_*`) | `bias_tooth`, `bias_gap` | added to each drawn tooth / each gap between teeth; either alone moves the period |
| waveguide device (`dc_*`, `mux_*`, `rot_*`) | `bias_width`, `bias_spacing` | added to each drawn waveguide width / to the centre-to-centre pitch |

For a device the algebra is the one `layout.components.couplers.directional_coupler` uses, so an
imported coupler and a hand-built one bias identically:

    width = w + bias_width          # an under-etch: more metal, at a fixed pitch
    gap   = g + bias_spacing - bias_width
    pitch = p + bias_spacing        # bias_width does not move it

`bias_width` needs a waveguide to widen, so the loader recovers each arm's centreline from its
ribbon polygon and validates the result against the element's own ports. An element whose polygons
are not ribbons anchored on its ports (a tapered fiber coupler, whose ports do not lie on its
outline) is refused rather than biased approximately. `bias_spacing` additionally needs two or more
arms to separate; on a single-arm element a non-zero value is an error.

### Elements with a `design` block instead of polygons

A newer pp device format stores design *parameters* (`a`, `gap`, `L_c`, `R`, …) and no polygons.
Those are drawn by `layout.components.devices.render_design`, which builds the coupler with
`couplers.directional_coupler` at the designed cross-section — `a` and `gap` are full precision in
the block, while the file's port widths are rounded, so the block is what is trusted. Width and
pitch are snapped to the even-database-unit grid a drawn width must sit on.

This is a layout-native build from pp's designed cross-section, **not** a copy of the geometry pp
drew: the block records no bend shape (`theta_deg` and `trench` describe a cross-section variant
this library does not draw), so the fan-out to the ports is this library's. Where the drawn device
must match the simulated one exactly, the element has to carry its polygons, as the older ones do.
An element with neither polygons nor a design block is an error — drawing nothing silently is the
one failure a layout library must never have.

#### Segmented blocks: a walked cross-section

A device that is not one coupling length — an adiabatic coupler, a mode-evolution taper — stores
its cross-section *per segment* instead: `a` (mean or first rail width), `b` (the width
asymmetry), a `gap` or `spacing`, and a per-segment length array `L`. Any cross-section knob may
be a scalar (held along the device) or an array (walked); `differential_asymmetry`, `centered` and
`oy` carry their pp meanings. `layout.components.devices.render_segments` draws it, and
`render_device` picks it over `render_design` when `L` has more than one entry.

This block does **not** have the coupler block's caveat. Its propagation axis is straight and every
turn the device makes is already in the swept `gap`, so there is no bend for the library to
substitute: the rebuild reproduces the stored polygons exactly (`mux_780+1550nm_adiabatic` rebuilds
to the same 389.3320 µm bounding box and the same four ports, to the last digit), rather than
restyling them. The outline is sampled at segment centres and stops there, which is pp's
`crop_ends`: a segment states its cross-section at its middle, so the half-segment past the first
and last centres is not geometry the device claims.

An imported 2×2 coupler is numbered the pp way — `o1`/`o3` on the lower guide — which is
transposed from this library's `o3 = upper right`. Use `couplers.coupler_element(tech, stem, ...)`
to get it in the library's convention, with `ll`/`ul`/`ur`/`lr` aliases, so it can stand in for
`directional_coupler` as a `coupler_spec`.

## Adding a device

1. Choose or create the stack folder `<mat><thick>/[etch<n>/]clad<Clad>/` (or
   `taperedfiber/<mat><thick>/`) and give it a `tech.json`.
2. Name the element `<type>_<wavelength>[_<technique>]…`, dropping every token that is a default or
   absent (see *Element filenames*). Reuse a `<type>` code, or add a new one to the table above if
   the device is a new class.
3. Write `<stem>.h5` (`FocusingGrating.save` / `Device.save`); optionally add `<stem>.json`,
   `<stem>.gds`, and one performance `<stem>.png`.
4. Confirm the element resolves through the loader before committing it: `layout.pdk.load_element(
   <technology>, <stem>)` must return a valid `gf.Component`, and the same must hold for its `.json`
   copy when one is provided. Loading exercises the `__schema__` and `kind` tags and the renderer, so
   this check catches a malformed payload, a mis-tagged file, or an unsupported device class before it
   enters the library.