# `layout` review — record of a four-pass review

Pass 1 was comprehensive: four reviewers (API uniformity; `core/`;
`devices`+`resonators`+`coupling`; `electrooptics`+`nonlinear`+`superconducting`+`pdk`) plus an
independent sweep. Passes 2-4 reviewed only the resulting diff, two reviewers each. Every
finding was re-measured before it was written down or acted on.

| gate | before | after |
|---|---|---|
| `pytest -q -m "not slow"` | 4 failed / 256 passed / 769 subtests | 4 failed / 260 passed / **1154 subtests** |
| `pytest -q -m slow` | (did not exist) | **4 passed / 19 subtests** |
| ruff `F,E7,E9,B006,B008` on `layout/` + `tests/` | 22 | 19 |
| build sweep | — | 43 modules, 77 factories; only the two declined items fail |

The four failures are the pre-existing `test_parse_element_rejects_off_contract_names` holds,
unchanged throughout.

---

## Applied

### Silently wrong drawn output
* **`stub` shorted the resonator onto the feedline.** `superconducting/resonators.py` guarded
  `coupler_length <= stub_length`, but the coupler's end circle reaches the trace half a stub
  width earlier. Measured merged `metal1` regions: 518 → 5 (correct), 519/520 → **4**. The bound
  is now `coupler_length >= stub_length - stub_width/2`; 518.74 → 5, 518.75+ raises. The
  threshold is exact and independent of `feedline_signal_width`, and holds for non-default
  `stub_width`; the galvanic branch is untouched. Covered by a new test.
* **Two-layer PPLN lost its interleave under a chirp.** `nonlinear/ppln.py` computed the phase
  offset once from the period at `range_x[0]` and applied it as a rigid translation, so the top
  layer sat half the *initial* period off everywhere. Measured on the pin row, `period=(5, 6)`
  over 1000 um: deviation ran 0 → **-0.4545 um**, exactly `(T_local - T_0)/2`. A per-pin
  correction brings it to **0.0005 um** (the 1 nm grid). Constant-period output is byte-identical
  to before across every variant, and the segment and pad bookkeeping does not move. Covered by
  a new test.
* **`add_coordinate_qrcode` truncated its placement** to whole microns toward zero
  (`(100.7, -200.7)` → `(100, -200)`). The cast is gone. It had also made `qrcode_array`'s
  collision check disagree with the placement it then made.
* **`transducer` etched a pitch it did not draw** — a hardcoded `p=500nm` against a 1.0 um
  default. It now introspects `phononic_shield_spec`, as `resonator` already did. Both sites use
  `:g`, so a `partial(phononic_shield, pitch=0.5)` prints `p=0.5um` where `int()` gave `p=0um`.
  **One drawn-text change:** the transducer's tether label goes `p=500nm` → `p=1um`, so masks
  compared against earlier runs will differ.
* **`render_segments` inverted the right-hand port pair** — `o3` was lower-right. It now matches
  `directional_coupler` corner for corner. Latent: no committed element reaches that path.
* **`_index2hex` mapped two perturbations to one cavity-class name** (`+10` and `-6` both `'A'`).
  Range is now -6..9; every caller stays within ±6.
* **Default GDS labels named the placed instance, not the cell.** `coupling/grating.py` and
  `coupling/testing.py` etched `grating_..._0_-103800_A270` — the tail is the placement
  transform. Now `grating_P0p8_BT0_BG0_W0p8_Lwg`.
* **`_taper_to_common_width` warned on a bound twice too strict.** `routing.py` tested
  `separation < 2 * taper_length`, but `_taper_to_width` no-ops on the port already at the target
  width, so exactly one taper is ever drawn. A clean 150 um route with `taper_length=100` warned;
  it no longer does. Geometry is unaffected — this is the warning band only, in the most-used
  router, and it has no test.

### Crashes and unusable entry points
* `sweep()` and `Reticle.metadata` leaked a raw kfactory `Cellname ... already exists` on their
  second call; both now raise in their own words, following `ppln_electrode`'s existing pattern.
* `ppln_pins` and `ppln_electrode` gained guards naming the parameter at fault instead of letting
  kfactory report a negative extent.
* `phc.fanout` could not execute: `edge_mapping=` where the parameter is `edge_mapping_spec`, an
  `extend(begin_port, distance=...)` self-argument, and a debug `print`. The same wrong keywords
  were fixed in three `cavity_bank` calls in `tapeout/ichr/2608_phc_sin_ant.py`.
* `get_modified_cavity`'s `"a52"` placeholder left `c` unbound, turning an informative
  `ValueError` into `UnboundLocalError`; its message also omitted classes `A` and `B`.

### Parameters that did nothing
* `am_pm_pm(reverse=, time_trap=)` — measured: all four combinations produced an identical
  4942-polygon hash, because `rf.coplanar` reads only the signs of `sides` and both orders carry
  one of each. Removed, with their six call sites.
* `mzi_coupler_4port(layer=, delta_length=)` — measured identical geometry either way.

### Naming and contract
* `racetracks.test_multiple` → **`cascade`**. It is a device-chaining factory, and any test
  module importing it made pytest collect it and error `fixture 'device_spec' not found` — which
  is why 60 lines of mirroring and pathlength logic had no coverage. It now has a test.
  `chain` was tried first and rejected: the package already uses "chain" for a port sequence
  (23 uses plus a local `def chain` in `routing.py`).
* `racetrack(test_device_spec=)` → `device_spec`; `mzi(heater_crosssection=)` → `heater_width`
  (the derived cross-section is a local `heater_cs`); `spiral_ring(length_contct_spiral=)` →
  `length_contact_spiral`.
* **The electrooptics port zoo.** `am_pm_pm` emitted `o0` and an `IN` that was a distinct port in
  one branch and a duplicate of `o1` in the other; `pm_pm_trap` emitted `IN`/`OUT`/`bypass` while
  its siblings used `o1..o3`. Now `o1`..`o6`, with `rf1..rf4` exported for the first time.
  `recycler` gained the `o1..o4` its own docstring claimed, so it really does drop into an `mzi`.
  `pm_pm_trap`'s `bypass` **kept its name**: nothing is drawn at it, and `racetracks.py` states
  the convention that such placement helpers stay descriptive.
* The reorg's hard-rename policy now records that pre-existing function aliases (`route`,
  `route0`, `crossing_tapered`) are out of its scope.

### Tests and infrastructure
* **365 commented-out lines in `tests/core/test_routing.py`** are four `@pytest.mark.slow` tests
  again, all passing, each with a non-vacuity gate. `slow` is registered in `pyproject.toml`; the
  default run deselects it and is unchanged.
* **`tests/pdk/test_library.py`** walks every committed element through the renderer: 355 render
  with geometry, 18 `dc_*_analytic_*_magic` fail the documented way, and the count is gated so
  new breakage fails.
* **`layout/pdk/tests/tech.json`** — the fixture technology had no `tech.json`, so
  `load_tech("tests")` raised and the elements `generate.py` writes could never be read back.
  `generate.py` now writes it too.
* The five empty group `__init__.py` files carry orienting docstrings, as `core` and
  `superconducting` already did.

---

## Needs a look before tape-out

**`pm_pm_trap`'s `OUT` → `o2` un-breaks a path nobody has rendered.** `2509_YFAv8.py:246` and
`2509_YFAv8_refactor.py:229` route to `timelens.ports["o2"]` unconditionally. For
`version in {trap, qswitch, qswitch_full}` — and `qswitch` is the default — `timelens` is
`pm_pm_trap`, which at HEAD had only `IN`/`OUT`/`bypass`, so those lines raised `KeyError`. They
now resolve. The intent is clearly right (the refactor script's own comment read "bragg.o2 and
timelens.OUT both face the same way"), but the resulting geometry has never been looked at.

---

## Open — not applied

**1. `mzi(arrangement="vertical")` ignores most of `unbalance_length`.** Measured `arm_lengths`
diff: horizontal `u=0` → exactly 0.0, `u=150` → 150.0; vertical `u=0` → **-76.34**, `u=150` →
+73.66. Silently wrong FSR; the 1-arm path warns above 0.01 um, vertical does not.

**2. `phononic_cap` draws nothing** — `if False:` around its polygon, `inset` overwritten.
Measured zero polygons, yet `resonator` and `phononic_test` place it at 3 live sites. Restoring
it changes real device geometry.

**3. `pm_pm_trap()` fails at its own defaults** (`PortWidthMismatchError`, coupler `ul` 0.8 um vs
`o4` 2.0 um). Both live callers already pass `coupler_spec=directional_coupler_straight`.

**4. `cascade` crashes for devices whose far port is off the 90-degree grid.** Measured: `bragg`
chains at n=2,3; `y_junction` and `directional_coupler` both raise `Found off-grid instances`.
The o1-o3 path its docstring advertises still has no test.

**5. `qrcode_array` is `@gf.cell` but mutates a module global.** Measured: two identical calls
return the same cached cell, so referencing it twice writes duplicate `n=` serials — against the
module's own contract that `n=` is unique within a build.

**6. `get_modified_cavity`'s three perturbation axes are no-ops for the new-formalism classes** —
they sit inside the old-formalism branch, so a `cavity_bank` sweeping `period_perturb` over a
new-formalism spec yields N identical geometries under N distinct names.

**7. Bus pathlength is promised and not stamped.** `coupler_pulley` gives `base` = 104.7198 but
`l`/`r` = None; `racetrack`'s `o1`/`o2` are both None, against the module docstring.

**8. `am_pm_pm`'s `o1` and `o4` are internal nodes, not free faces.** Probing the drawn region
2/10/50 um ahead of each port: `o1` is covered at all three in both configurations, `o4` at 2 and
10 with the loop on. The docstring now says so rather than calling them inputs, but whether they
*should* be open faces is a design question. `pm_pm` exposes only `{o2, o4}` for the same reason
— its `wg1` and `wg2` are consumed by the loopback — and since `pm_pm` is `am_pm_pm(am_length=0)`
renumbering only that branch would make `o2` mean two things.

**9. `resonator`'s `a=` label cannot track its geometry.** Its `wg_width` is a hardcoded local,
not a parameter, so `f"a={1000*wg_width:.0f}nm"` is permanently `a=1000nm`. In `transducer` the
same expression tracks a real parameter. Promoting `resonator`'s to a parameter would mirror
`transducer`, whose signature it otherwise parallels.

**10. `cavity_bank`'s HF undercut window.** The `(200, 0)` layer appears nowhere else in the
package. Worth confirming the window is still wanted.

**11. `phc.py`'s `*_spec` migration is incomplete** — `cavity_spec`/`edge_mapping_spec` sit
beside bare `coupler=`/`bank=`/`cavity=`/`grating=` in the same file.

---

## Claims that did not survive measurement

Each was asserted during the review and then refuted; recorded so the reasoning is not repeated.

* `REORG_PLAN.md` §10 records `layout.resonators.phc`'s quarantine as `cavitypipeline` being
  absent. Measured: it died first on `from layout.couplers.grating import grating` — a package
  that does not exist, introduced by the reorg and masked by the missing dependency. `tidy3d` is
  installed; only `cavitypipeline` is genuinely absent.
* The first `stub` bound used `>`, which left the exactly-tangent case still shorted. Refuted by
  re-measuring at 518.75.
* The `cavity_bank` label and HF window were removed by indexing on the first match of a comment
  string that occurred twice. Refuted by diffing every removed line against HEAD; restored
  byte-identical.
* The `o1` → `o5` half of the port renumber was missed in four tape-out sites. Because `o1`
  survived with a new meaning it did not raise — it silently rerouted. Refuted by re-deriving the
  full old→new mapping instead of checking names in isolation.
* `rings.py`'s docstring was over-trimmed, deleting a true statement (`ring_point` does stamp
  `pathlength`) along with two false ones. The true half now sits on the function that does it.
* A PDK test asserted that every technology declares `wavelengths`; `taperedfiber/*` legitimately
  does not, and `_check_wavelength` no-ops for them. The invented rule was removed.
* The README comment was changed to say gdsfactory resolves *cross-sections* through the active
  PDK. Measured: both snippets raise inside `gf.get_layer`. Reverted to "layers".
