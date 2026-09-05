# `layout` — API uniformity audit

Read-only audit of the public surface of the `layout` package, produced by the
api-uniformity skill. Goal: one interface where one concept wears one name / order /
default / return type / unit — **without** over-aligning genuine domain differences.
Every finding below is grounded in a method **body**, not just a signature.

## What the API actually is

Not a class hierarchy with `plot()`/`solve()` methods. Three surfaces:

1. **Component factories** — `@gf.cell` (or deliberately un-cached) functions returning
   `gf.Component`, across `components/` (bragg, couplers, gratings, modulators, ppln,
   resonators, rf, weaving), `superconducting/`, `core/` (diagnostics, markers, logos,
   qrcodes, text, chip, asml). Uniformity lives in **parameter names, defaults, layer
   handling, return annotations, and dead/duplicated factories**.
2. **Port helpers** — free functions in `core/ports.py` monkey-patched onto `gf.Port` by
   `install()` (`extend`, `bend_*`, `measure`, `flipped`, …).
3. **Routers** — `core/routing.py` `connect*` family, plus the `pdk/` persistence layer.

"Blast radius" counts below are real call-sites in `tapeout/` + `tests/`.

## Compatibility policy — decide first (shapes every rec below)

The user's standing preference is **pure cleanup → hard renames, update all call-sites, no
deprecation aliases**. All recommendations assume that. If aliases are wanted instead, the
P0/P1 renames change substantially. **This is decision 0.**

---

## Implementation status — 2026-07-23

Executed per the user's picks plus unpinning gdsfactory. Verified in WSL `mpjax` (gf 9.45): the
refactor **fixed 8 pre-existing test failures** (the RF/coplanar crash cascade) and introduced
**zero** regressions (suite failing-node count 22→14; the remaining 14 are gf-9.45 version
drift, unrelated to this work). Two Fable review rounds run; their fixes applied.

**DONE** (library + all tapeout/test call-sites updated): 0 (RF crash), 2a (radius kw-only),
6a (`connect` `**kwargs` forwards lead/smoothing/min_radius, and now raises rather than silently
dropping), 8a (path_w→width, path_len→length, taperlength→taper_length, pads_spec→pad_spec),
3a (bragg/coupler/crossing/grating/device/directional_coupler_spec → `*_spec`), 4a′ (rf
`coplanar_spec` + stub `feed_spec` → `crosssection_spec`), 10a (`text()`→`Layers.label`),
11a-SAFE (marker/chip tuple defaults → `Layers.*`), 12 (`_one_target`), 13 (`build_pdk` uses
exported `load_element`), gdsfactory unpinned.

**DEFERRED — need explicit sign-off (blast radius / geometry risk, not simple renames):**
- **1a** (`connect_intersection` → return `gf.Component`): ~165 in-place call-sites (75 library
  + ~90 via the `route0` alias in tapeout); direct-call default radius 200 vs `connect`'s 100 —
  a geometry-risk wave, not a rename. Use the routing stress-render recipe if pursued.
- **17 alias removal** (`route`/`route0`): not dead — imported by ~17 tapeout scripts, ~90 calls;
  removal needs that migration and should sequence AFTER 1a settles `connect_intersection`.
- **11a-MAJOR** (add `layer=` to ring_point/racetrack/q_switch/resonator/stub/get_harq): rejected
  as over-alignment — these are genuinely multi-layer (2–5 process layers) and already use the
  `Layers` registry; a single `layer=` would misrepresent them.

## Decision ledger

Tags: **[SAFE]** = mechanical/behavior-preserving · **[MAJOR]** = API/behavior change (needs
sign-off). Priority **P0** (public, high blast) → **P3** (cosmetic). Each item: lettered
options, one marked **(rec)**.

> **Reviewed by a Fable pass (execution-verified in WSL `mpjax`).** Corrections folded in
> below: the RF-rename crash promoted to P0-0; `coupler_gap` removed from item 8 (it's
> intrinsic — self-contradiction fixed); `base_width` de-escalated; `width1/width2` refined;
> `pm_pm_trap` shadow downgraded from bug to smell; counts corrected; missed items 16-17 added.

### P0-0 — LIVE BREAKAGE (fix before any refactor)

**0. The 2026-07-22 RF-rename (commit 0753133) left the modulator/weaving surface crashing.**
`[MAJOR — correctness]` — top P0.
That commit renamed `coplanar_pads`' `rf_width/rf_gap/rf_ground → width/gap/ground` and
**deleted `rf_amp`**, but only half-updated callers. `coplanar()` eagerly builds
`gf.get_component(partial(pad_spec, …, amp=None))` **unconditionally** (rf.py:265, before the
`sides` branch) → `coplanar_pads()` has no `amp`/`**kwargs` (rf.py:144-149) → `TypeError` on
**every** `coplanar()` call. Since `coplanar` is the default `coplanar_spec`, this takes down
`am_bent`, `am_pm_pm`, `pm_pm`, `q_switch`, `am_bent_qswitch_test`, `pm_pm_trap`. Also
`weaving.py:310` (`coplanar_pads(rf_amp=None)`) and six stale test call-sites
(`get_rf_cross_section(rf_width=/rf_gap=/rf_ground=)` test_rf.py:26/30/36/39;
`coplanar_pads(rf_amp=…)` test_rf.py:88/91). This is the "pm_pm_trap crash" the 2026-07 memory
already tracks — but it's the whole RF/modulator surface, not one function.
- a) **(rec)** Drop the `amp=None` from `coplanar` (rf.py:265) and the `rf_amp=None` from
  weaving.py:310; fix the six test call-sites to the new `width/gap/ground` names. One pass,
  behavior-restoring.

### P0 — high blast, public

**1. `connect_intersection` breaks the router contract.** `[MAJOR]` — blast: ~50 in-package +
~20 in tests + default method of `connect` (~60).
The other five routers are `(port1, port2, …) -> gf.Component` with ports `o1`/`o2` and
`info["length"]`, taking explicit `bend`/`cross_section`/`radius`. `connect_intersection`
alone: `(component, port1, port2, …) -> float`, **draws into the caller's `component`
in place**, hides `radius` inside `bend=` (default **200** vs the **100** the others get via
`connect`, routing.py:168/1841), and buries `cross_section`/`bend` in `**kwargs`
(routing.py:114-189). You cannot write `c = connect_intersection(p1, p2)`.
The *draw-in-place* half is mildly intrinsic to its `bend_towards` implementation; the
float return, `component`-first arg, and kwargs-buried knobs are the alignable part.
- a) **(rec)** Refactor to return a `gf.Component` like its siblings, expose
  `radius`/`bend`/`cross_section` explicitly; `connect` reads `info["length"]`.
- b) Keep in-place+float but at least surface `radius`/`cross_section` as named params and
  unify the default radius to 100.
- c) Leave; document the divergence loudly.

**2. `radius` is positional in ata/aaa/manhattan but keyword-only in circular/spline.**
`[MAJOR]` — blast: ata 25, manhattan 21, aaa 17, circular 16.
`connect_ata/aaa/manhattan(port1, port2, radius, *, …)` (required positional);
`connect_circular(*, radius=None)` and `connect_spline(*, radius=100.0)` (keyword-only).
Required-ness *is* intrinsic (ata/aaa/manhattan have no default arc); circular's optional is
intrinsic (radius is geometry-solved, used only as a warn-threshold, routing.py:1406-1420).
The **positional-vs-keyword split is accidental**.
- a) **(rec)** Make `radius` keyword-only everywhere; keep required where it has no default.
- b) Make it positional everywhere it's required, keyword where optional (status quo).

**3. Component-valued params: `_spec` suffix vs bare name.** `[MAJOR]` — blast: kwarg-name
renames, mostly passed positionally/by default but some by keyword in tapeout.
Same usage (a callable returning a Component), two conventions: bare `bragg=`, `coupler=`
(bragg.py:89-90), `grating=`, `device=` (gratings.py:34), `crossing=` (couplers.py:56),
and the verbose `directional_coupler_spec=` (couplers.py:142) — vs the `_spec` convention
everywhere else (`coupler_spec`, `coplanar_spec`, `tether_spec`, `stub_spec`, `pad_spec`,
`resonator_spec`, …).
- a) **(rec)** Standardize on `<role>_spec`; rename the bare/verbose forms.
- b) Standardize on bare names (drop `_spec`).
- c) Leave.

**4. `coplanar_spec` names two different *types*.** `[MAJOR / document]` — genuine
load-bearing ambiguity, not simple drift.
It is a **CrossSection** in rf.py (`coplanar_waveguide`/`coplanar_pads`/`coplanar`, read as
`.sections[…]`, rf.py:85/100/164) but a **component factory** in modulators/weaving
(`am_bent`/`am_pm_pm`/`q_switch`, called as `coplanar_spec()`, modulators.py:30/36). One
name, two incompatible contracts.
- a) **(rec)** Rename the cross-section one (e.g. `coplanar_cross_section` / `rf_spec`) so
  `*_spec` consistently means "component factory."
- b) Leave but document the split prominently.
- Scope note (Fable): `stub(feed_spec: CrossSectionSpec)` (superconducting/resonators.py:23)
  is a second "`_spec` = cross-section" instance; and three module-level default cross-sections
  live under two conventions — `rf_default` (rf.py:80) vs `feed_crosssection`/
  `resonator_crosssection` (microwave.py:16/23), the latter misspelling `cross_section`. Any
  item-4 policy must cover these.

### P1 — structural / duplication

**5. `ppln_electrode` / `ppln_electrode_metal` / `pad_electrode_metal` are ~90%
copy-paste.** `[MAJOR refactor]` — blast: ppln_electrode 46, the metal variants 3 each.
Bodies differ only by: `_metal` adds central poling-limit rectangles (ppln.py:334-341) and
inlines pad code instead of the `add_pads` helper; `pad_electrode_metal` is
`ppln_electrode_metal` with **one commented-out pin line** (ppln.py:544) + different default
`electrode_support_y`/`electrode_gap`/`outer_gap`. Near-identical 15-param signatures.
A merge must reconcile three *semantic* forks the bare "dup" framing hides (Fable):
`period=None` means "adaptive-poling box, return early" in `ppln_electrode` (ppln.py:158-166)
but "default to 4 µm" in the metal variants (ppln.py:311/494); `pad_electrode_metal` still
*builds* `ppln_pins` cells it never places (ppln.py:539 live / :544 commented — dead work);
the metal variants name follow-on segments `name + "_segmentN"` vs `ppln_electrode`'s
`cell_name + …`, dropping the `ppln_` prefix (collision-prone for `name=""`).
- a) **(rec)** Extract one core factory; express the three as thin wrappers / params
  (infer mode from which args are set, per the no-bandage rule) — reconciling the forks above.
- b) Leave; document them as intentional siblings.

**6. `connect(method=…)` can't reach `lead`, `smoothing`, `min_radius`.** `[SAFE]` (additive).
`connect` hand-dispatches a bespoke kwarg set per method (routing.py:1899-1926), so
manhattan's `lead`, spline's `smoothing`, and circular's `min_radius` are unreachable
through the public entry point.
- a) **(rec)** Thread the three through `connect` (forward when present).
- b) Leave; document that they're only reachable via the direct `connect_*`.

**7. Missing `-> gf.Component` annotations.** `[SAFE]`.
Only 11 factories are annotated (6 diagnostics, the ppln metal trio, ppln_pins,
directional_coupler_straight). Every other factory returns a Component unannotated —
including `ppln_electrode_2layer` while its three same-file siblings are annotated
(ppln.py:12). Pure drift.
- a) **(rec)** Add `-> gf.Component` across the factory family.

**8. Length / width abbreviations spelled several ways for the *same* quantity.** `[MAJOR]` —
small blast.
`path_w`/`path_len` (resonators.py:36) abbreviate width/length; **`taperlength`**
(resonators.py:119/166 — v3/v4) vs `taper_length` everywhere else, and the same file even
maps `taper_length=taperlength` at resonators.py:141; `pad_spec` (rf.py:258) vs `pads_spec`
(superconducting/resonators.py:253) singular/plural.
- a) **(rec)** Rename the odd ones to the majority spelling (`width`, `length`,
  `taper_length`, `pad_spec`).
- **NOT here** (Fable catch): `base_width` in bragg is *not* plain drift — its fin is
  `base_width + 2*perturbation` (bragg.py:36), the same base-vs-widened structure as
  `crossing`'s `width`/`base_width` (intrinsic); renaming one and not the other creates a new
  split. `coupler_gap` (superconducting/resonators.py:30) is **intrinsic** — `stub` carries
  both `ground_gap=11` and `coupler_gap=2` in one signature (a real second gap), so it stays.

### P2 — cleanup / cosmetic

**9. Dead `nonuniform_ring_racetrack_v3`.** `[SAFE]`. Only references outside its own `def`
are in `test_resonators.py`; `v4` is the live one (used by `racetrack`/`TestDeepRT`). Delete
v3 + its test, or promote if v3 is the wanted behavior. **(rec)** delete.

**10. `text()` defaults `layer="WG"` (a gdsfactory *generic-PDK* string), not a `Layers.*`
constant.** `[MAJOR — behavior]` — a bare `text()` resolves through the active PDK, unlike every
sibling factory (text.py:569/611). Fable found `"WG"` currently resolves to `(1,0)`, which in
this package's map is `Layers.label`, **not** `Layers.wg` (=(10,0)) — so text lands on the label
layer today.
- a) **(rec)** default to `Layers.label` — behavior-*preserving*, drops the generic-PDK string.
- b) default to `Layers.wg` — cleaner-looking but a behavior *change* (moves existing text).

**11. Layer defaults bypass the `Layers` registry.** `[SAFE/MAJOR]`. The **caliper family +
`recframe`** hardcode `(1,0)`/`(2,0)` tuple defaults (markers.py:62/100/153/167); `chip()`
hardcodes `(0,0)` with a literal `# TODO: idk what layer` (chip.py:27). `ring_point`,
`racetrack`, `q_switch`, `resonator`, `stub`, `get_harq` hardcode layers with **no `layer=`
param at all**. (Correction: `DLalignmarker`/`_array` *already* use `Layers.label`/
`Layers.globalmarker` — not offenders.)
- a) **(rec)** [SAFE] point the tuple defaults at the equal `Layers.*` constants (values
  coincide — `Layers.label`=(1,0), `Layers.outline`=(0,0)); [MAJOR] add `layer=` params to the
  hardcoded factories.

**12. Duplicated `n_targets != 1` guard.** `[SAFE]`. `measure` (ports.py:272-274) and
`mirrored` (ports.py:395-397) re-implement the identical "exactly one of other/x/y" check;
`extend_to` already avoids it by delegating to `measure`. **(rec)** extract
`_one_target(other, x, y)`.

**13. `build_pdk` calls private `_pp.load_element` instead of its own public wrapper.**
`[SAFE]` (pdk/__init__.py:265). **(rec)** call the exported name.

**14. snake_case / prefix outliers.** `[SAFE]` — small blast. `TestDeepRT` (CamelCase; a
hardcoded clone of `racetrack` — *not* pytest-collected, but the name misleads),
`DLalignmarker`/`_array` (CamelCase), `get_cal`/`get_mj`/`get_harq` (verb `get_` prefix on
nouns), factory `path` shadowing `gf.path` + its shadow `path_length` local in
phononics.py. **(rec)** rename to snake_case nouns; leave `TestDeepRT`'s existence to item 9's
sibling review.

### P3 — note only

**15. `bend_to` / `bend_towards` documented twin** (ports.py:723). Intentional (`bend_to`
matches `extend_to`/`route_to`). Leave, or pick one canonical if strictness is wanted.

**16. Dead / ignored parameters (Fable).** `[SAFE]` — these imply physics they don't deliver.
`use_eff` and `p` are never read in `coupler_pulley` (resonators.py:69, body 74-113); `use_eff`
also unread in v3/v4; `time_trap` in `am_pm_pm` is referenced only in commented-out code
(modulators.py:116/160-165), yet `pm_pm_trap` passes `time_trap=True` (weaving.py:285) — today
that only perturbs the `@gf.cell` cache key. **(rec)** delete the dead params (and either wire
up or drop `time_trap`).

**17. Legacy-alias inventory (schedule under decision 0's no-alias policy).** `[SAFE]`.
In-code "remove once tapeouts migrate" aliases: `route` (routing.py:572), `"route0"`
(routing.py:1823), `crossing_tapered` (couplers.py:79), `test_grating` (gratings.py:113 — a
`test_`-prefixed public name), and the `modulators.__getattr__` legacy shim (modulators.py:362).
**(rec)** grep the blast radius and hard-remove per decision 0.

---

## Correctness issues surfaced during the audit (not uniformity — fix regardless)

- **`amp`/`rf_amp` crash → see P0-0** (the top ledger item; live, execution-verified).
- **qrcode doc/code contradiction.** `qrcode` docstring says `pixel_type=None` falls back to
  "square" (qrcodes.py:64-65); the code's per-layer `.get(layer, "lines")` falls back to
  **"lines"** (qrcodes.py:77). Fix the doc (or the code).
- **`y_junction` is a placeholder** — its own docstring admits it ignores every param and
  exposes no ports (couplers.py:88-99). A factory in name only.
- **`TestDeepRT`'s on-chip label lies about the geometry** — the ring is drawn with
  `0.96`/`1.6` widths (resonators.py:325-327) but the printed text reads `1.2`/`2.0`
  (resonators.py:365-366). A real bug if `TestDeepRT` survives item 9's sibling review.
- **API smell (not a bug):** `pm_pm_trap`'s `coupler_spec` isn't forwarded to the inner
  `am_pm_pm` (weaving.py:285). Fable confirmed this is behavior-inert — `am_pm_pm` only
  instantiates `coupler_spec` in its `am_length != 0` branch (modulators.py:251), and
  `pm_pm_trap` pins `am_length=0`. It's a same-name-two-meanings shadow, harmless today.

## Intrinsic differences — leave & document (do NOT align)

Confirmed against bodies; aligning these would hide physics/roles:
- `coupler_spec` **and** `coupler_spec2` in `am_bent` — two real coupler slots (input/output
  DC, modulators.py:72/75). Only the numeric `2` naming is cosmetic.
- Multi-width devices: `crossing.width`(body) vs `base_width`(port); `width_ring`/`width_arm`/
  `width_bus`; `waveguide_width` vs RF trace `width` (optical vs RF). The two-width *concept*
  (bend vs straight) is intrinsic — **but** `width1`/`width2` (v3/v4, resonators.py:128/177)
  and `width_ring`/`width_arm` (racetrack) are the *same two quantities* across a direct call
  chain (`racetrack` forwards `width1=width_ring, width2=width_arm`, resonators.py:257-262);
  the numeric pair should adopt the semantic names (alignable — Fable). Only the concept is
  intrinsic, not the two spellings.
- Multi-gap devices: `electrode_gap` + `outer_gap` (tip-to-tip vs envelope, ppln.py:638);
  `ground_gap` + `coupler_gap`.
- `window_layer` (ppln pad vs pad-window), `label_layer` (geometry vs text), markers
  `layer1`/`layer2` (genuine dual-layer). The *values* being hardcoded is the accidental
  part (item 11), the two-layer *concept* is intrinsic.
- Routers: `routing_width`/`taper_length` absent exactly where there's no straight to widen;
  `lead` (manhattan first-turn), `smoothing` (spline), `min_radius` (circular reject
  threshold) are each single-router concepts. `bend_width` vs `routing_width` are the two
  legs of the documented three-width routing policy (routing.py:1773-1783), **not** a
  duplicate. spline's `radius` as a *maximum* and circular's geometry-solved optional radius
  are correct.
- Port helpers: `get_*` value-reads correctly install as **properties**
  (`direction`/`position`/`pathlength`); `measure`/`intersect` are methods because they take
  args. `mirrored` is a deliberate participle (avoids shadowing kfactory's boolean
  `port.mirror`). `measure`/`extend_to` treat `other` as a **point**; `mirrored` treats it as
  a **line** — different, documented.
- Persistence: no `save_tech`/`save_element` (those artifacts are authored outside the
  package); `save_asml_mask(filename)` vs `pdk.save(pdk_name, component_name)` are different
  backends; `build_*` vs `load_*` verb split is clean; qrcode `array_*` prefixing and the
  `pixel_type=None` per-layer sentinel are deliberate.
- `get_rf_cross_section -> gf.CrossSection` and the ppln electrodes / `render_focusing_grating`
  being intentionally **not** `@gf.cell` are correct — document, don't "fix."
