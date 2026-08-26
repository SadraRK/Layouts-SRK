# Reorganization plan — `layout` package

Restructure of `layout/components/` into topic packages. **Not yet implemented.**
Baseline: `834cd00`, working tree clean. Decisions taken are recorded in §6.

---

## 1. Target tree

```
layout/
  core/                       unchanged, minus two files
    __init__.py               ports.install()  +  ROOT / GDS  (was core/paths.py)
    constants.py layers.py ports.py routing.py text.py markers.py qrcodes.py diagnostics.py
    asml/ logos/
    (chip.py DELETED, paths.py MERGED)
  pdk/                        <- components/pdk/   (389 tracked + 326 UNTRACKED data files)
    __init__.py               file-based PDK loader + pp device renderer (<- components/devices.py)
    photonicspipeline.py      <- components/photonicspipeline.py
    README.md, ln300/ ln400/ ln600/ sin150/ sin250/ taperedfiber/ tests/
  devices/                    what is left: generic passive building blocks
    couplers.py bragg.py interferometers.py coiled.py
  resonators/
    rings.py                  <- resonators.ring_point
    racetracks.py             <- resonators.racetrack, nonuniform_ring_racetrack_v4,
                                 coupler_pulley, test_multiple
    spiral.py                 <- resonators.spiral_ring
    crystals.py               <- components/cavities.py
    opos.py                   <- components/opos.py
  coupling/
    tapered.py                <- components/tapered.py, minus the edge parts
    edge.py                   <- tapered.edge_coupler
    grating.py                <- components/gratings.py
    testing.py                <- components/testing.py + tapered.make_ec, both renamed:
                                 connect_grating_couplers, connect_edge_couplers
  electrooptics/
    rf.py modulators.py weaving.py
  nonlinear/
    chi2.py                   <- components/ppln.py
    chi3.py                   <- components/coiled.py
  superconducting/            <- components/superconducting/, verbatim
    microwave.py phononics.py resonators.py transducers.py
tests/                        mirrors the above, one-for-one
```

Dependency direction stays `everything -> core`; `core` imports nothing above it. New
cross-group edges the split creates, all downward or sideways and none cyclic:

* `coupling.tapered -> coupling.edge` (`edge_coupler_spec` default)
* `coupling.testing -> coupling.edge` (`make_ec` builds `edge_coupler`s), `coupling.grating`
* `resonators.opos -> pdk`, `devices.interferometers`
* `electrooptics.weaving -> electrooptics.modulators -> devices.couplers`, `electrooptics.rf`
* `superconducting.* -> electrooptics.rf`
* `pdk.photonicspipeline -> pdk`(lazy), `coupling.grating`

`resonators.rings` and `resonators.racetracks` do **not** import each other: `coupler_pulley`
is called only by `racetrack` (`resonators.py:439`) and `test_multiple` only by `nonuniform_ring_racetrack_v4`
(`resonators.py:255`); the module constants `Euler_ratio`, `NL_RFFSR0` and `NL_Matchpath` are
read only at `resonators.py:397,407,432`, all inside `racetrack`. All five go to
`racetracks.py` and the rings/racetracks split has zero cross-edge.

## 2. Module rename map

| old | new | call sites |
|---|---|---|
| `layout.components.pdk` | `layout.pdk` | 27 |
| `layout.components.devices` | `layout.pdk` (merged into `__init__`) | 3 |
| `layout.components.photonicspipeline` | `layout.pdk.photonicspipeline` | 3 |
| `layout.components.couplers` | `layout.devices.couplers` | 33 |
| `layout.components.bragg` | `layout.devices.bragg` | 25 |
| `layout.components.interferometers` | `layout.devices.interferometers` | 11 |
| `layout.components.resonators` | `layout.resonators.rings` / `.racetracks` | 34 |
| `layout.components.cavities` | `layout.resonators.crystals` | 1 |
| `layout.components.opos` | `layout.resonators.opos` | 1 |
| `layout.components.tapered` | `layout.coupling.tapered` / `.edge` / `.testing` | 5 |
| `layout.components.gratings` | `layout.coupling.grating` | 27 |
| `layout.components.testing` | `layout.coupling.testing` | 10 |
| `layout.components.rf` | `layout.electrooptics.rf` | 22 |
| `layout.components.modulators` | `layout.electrooptics.modulators` | 19 |
| `layout.components.weaving` | `layout.electrooptics.weaving` | 9 direct + 16 via the shim |
| `layout.components.ppln` | `layout.nonlinear.chi2` | 12 |
| `layout.components.coiled` | `layout.nonlinear.chi3` | 3 |
| `layout.components.superconducting.*` | `layout.superconducting.*` | 17 |
| `layout.core.paths` (`ROOT`, `GDS`) | `layout.core` | 44 |
| `layout.core.chip` | **deleted** | 4 (tests only) |

~220 import lines across `layout/` (in-package), `tests/` (23 modules), `tapeout/` (49 scripts).
The counts here are re-measured; the first draft under-counted from a stale module map.
Policy is the docket's **(b)**: hard renames, no deprecation shims, `tapeout/` migrated too.

## 3. The two file splits

**`components/resonators.py` (755 L) -> `rings.py` + `racetracks.py` + `spiral.py`.**

| function | goes to | why |
|---|---|---|
| `ring_point` | `rings.py` | the ring family |
| `racetrack`, `nonuniform_ring_racetrack_v4` | `racetracks.py` | the racetrack family |
| `coupler_pulley` | `racetracks.py` | called only by `racetrack` |
| `test_multiple` | `racetracks.py` | called only by `nonuniform_ring_racetrack_v4` |
| `Euler_ratio`, `NL_RFFSR0`, `NL_Matchpath` | `racetracks.py` | read only inside `racetrack` |
| `spiral_ring` | `spiral.py` | closes two spirals into one loop; shares nothing with the other two |
| `path` | **removed?** — see §6 | called by nothing |

The module docstring's length-bookkeeping and port-naming sections (`resonators.py:1-21`) are
shared and get split, not duplicated.

**`components/tapered.py` (787 L) -> `coupling/tapered.py` + `coupling/edge.py` + `coupling/testing.py`.**
`edge_coupler` (the facet coupler primitive) goes to `edge.py`. `make_ec` — which runs every
port of a device out to the chip facets, caps each with an `edge_coupler` and labels it — goes
to `testing.py` beside `sweep` and `grating_coupled_test`, since it is whole-chip test
furniture rather than a coupler. The `tapered_fiber_*` family stays in `tapered.py` and imports
`edge_coupler` for its `edge_coupler_spec` defaults. `cavities.make_taper` stays with the
photonic-crystal code it was written for.

Measured: the package's `make_ec` has **no callers at all** outside its own module —
`tapeout/ichr/2608_broad_opa.py:335` and `2608_lcoln_800.py:321` each define their own local
`make_ec` with a different signature (per-port, not per-component), so the move is free. Same
for `cavities.make_taper`: `2603_phc_sin_250.py:317` and `2608_phc_sin_250.py:374` define their
own copies and neither imports `layout.components.cavities`, so its only caller is `edge_cavity`
in the same file.

## 4. Function renames

Two, both in `coupling/testing.py`:

| was | now |
|---|---|
| `testing.grating_sweep` | `connect_grating_couplers` |
| `tapered.make_ec` | `connect_edge_couplers` |

Both land in the package's `connect_*` family, beside `core.routing.connect` and its backends.
The auto-label sentinel inside the first (`label="test_grating"`, which feeds
`gf.Component(label + c.name)`) is **not** touched, so no drawn text moves. Sections below were
written while the first was briefly `grating_coupled_test`; the names above are the final ones.

The two `make_ec` definitions in `tapeout/ichr/2608_broad_opa.py` and `2608_lcoln_800.py` are
*local* functions with a different signature (per-port, not per-component) that never imported the
package one, so they keep their name.

## 5. Consequences — read these

**5.1 Cell names change. Measured, not assumed.** gdsfactory serializes a function-valued
parameter as `{function, module, settings}` and hashes that into the cell name:

```
clean_value_name(partial(grating, period=1.0))
  -> function_grating_settings_period_1_module_layoutcomponentsgratings
grating_sweep(grating_spec=partial(grating, period=1.0))
  -> grating_sweep_DSNone_GSFgrating_Mlayoutpcomponentspgrat_fbfe8ce8
```

So every `@gf.cell` whose parameters include a `*_spec` from a moved module gets a different
name — the module is spelled into the name for a `partial`, and into the hash suffix for a
bare function. **Geometry is byte-identical, but drawn label text is not.** `testing.py:233` and
`gratings.py:120` draw the two cell names as GDS text on the default-label branch, so a
default-labelled loopback around a device whose params include a moved-module spec changes the
*text on the chip*. Explicitly-labelled calls are unaffected. Cell names in newly written GDS
will not match masks written before the move. Inherent to moving modules at all, not to any choice here.
The ASML round trip is **not** exposed: `Reticle.from_gds` parses its own
`<patch>__layer=...` metadata contract built from caller-chosen literals, never a `@gf.cell`
auto-name.

**5.2 The committed PDK is not affected.** `pdk._freeze` records `func.__module__` in every
frozen component spec, so a move would invalidate committed specs — but measured, **0 of 389**
committed JSON files carry the `layout.pdk.component/1` schema or a `module` key (373 are
`pp.pdk.element/1`, 16 are `tech.json`). Nothing to migrate. Freeze new specs *after* the move.

**5.3 A third of the PDK is not in git. Move the directory, never the file list.** Measured:
`git ls-files` returns 389 JSON + README + code and **zero** `.h5`; on disk there are 110 `.h5`,
110 `.gds` and 106 `.png`, all caught by `.gitignore:4` (`*.h5`) and its siblings. A per-file
`git mv` scripted over `git ls-files` — the natural reading of step 7.1 — strands all 326 of
them at the old path, where `pdk.LIBRARY = Path(__file__).parent` can no longer see them and git
cannot restore them. Use one directory-level `git mv` (the OS rename carries untracked files),
and verify the on-disk counts before and after. Note `pyproject.toml` promises `**/*.h5` in the
wheel for files the repository does not contain — a pre-existing inconsistency this pass should
either fix or state. `pyproject.toml`'s package-data key `"layout.components.pdk"` must
become `"layout.pdk"` or the wheel ships no PDK; `packages.find include = ["layout*"]` already
covers the new subpackages.

**5.4 The PDK loses its import-light property. Accepted, per §6 Q2.** `pdk/__init__.py`
currently imports **without gdsfactory** (documented, with a lazy `_logger()` and deferred
imports built for it); `devices.py:24` is `import gdsfactory as gf` at module scope, so after
the merge `import layout.pdk` pulls the whole gdsfactory stack. The merged `__init__.py` is
~815 lines. The lazy `_logger()` and deferred imports become dead weight and should be
collapsed in the same pass rather than left as vestigial machinery for a property no longer held.

**5.5 `layout.superconducting.resonators` and `layout.resonators` will both exist.** Distinct
paths, so no import breakage, but the ambiguity is live. It exists today
(`components.resonators` vs `components.superconducting.resonators`); the move neither worsens
nor fixes it.

**5.6 `crystals.py` cannot be import-verified.** `cavities.py` imports `cavitypipeline` and
`tidy3d` at module scope (neither in `pyproject.toml`) and calls `gf.gpdk.PDK.activate()` as an
import side effect. No test covers it. The move is a `git mv` plus an import-line rewrite and
can only be syntax-checked here.

**5.7 `core/paths.py -> core/__init__.py`** is safe: `ROOT = parents[2]` is the same depth from
`core/__init__.py` as from `core/paths.py`, and `from layout.core.paths import GDS` already
executes `core/__init__.py` (hence `ports.install()`, hence gdsfactory) today — so nothing gets
heavier. 44 tapeout lines become `from layout.core import GDS`.

**5.8 Deleting `core/chip.py`** removes `chip()`, a 4-line outline rectangle used by no
`layout/` module and no `tapeout/` script — only by `tests/core/test_chip.py` (deleted with it)
and one docstring example in `tests/helpers.py` (rewritten).

**5.9 Docs to rewrite:** `README.md` (§module list), `layout/components/pdk/README.md` (3
module paths), and NOTES.md §1's module map — **NOTES.md and CLEANUP_DOCKET.md are currently
absent from the working tree**, deleted outside git during this session.

## 6. Decisions taken

* **Q1 nesting — top-level packages.** `layout.electrooptics.rf`, `layout.resonators.rings`,
  `layout.pdk`. `couplers`/`bragg`/`interferometers` stay at `layout.components.*` unchanged.
* **Q2 `devices.py` — literal merge** into `layout/pdk/__init__.py`, per the brief; see §5.4
  for what that costs. `photonicspipeline.py` -> `layout/pdk/photonicspipeline.py`.
* **Q3 split leftovers — `coupler_pulley` and `test_multiple` to `racetracks.py`**, which is
  where their only callers are. `path`: **open** — see below.
* **Q4 `edge.py` — `edge_coupler` only**; `make_ec` goes to `coupling/testing.py`.

**Still open: does `resonators.path` get deleted?** Measured: it is called by no module in
`layout/`, not even by `resonators.py` itself, and by no script in `tapeout/`. Its only
importer is `tests/components/test_resonators.py`, which tests it in `test_path` and in two
subtests of `test_pathlengths`. Deleting it is a public-API removal — [MAJOR].

## 7. Implementation order

1. `git mv` every pure move, no content edits — history follows the files.
2. Split `resonators.py` and `tapered.py`; merge `devices.py` into `pdk/__init__.py`; delete
   `core/chip.py`; fold `core/paths.py`.
3. Rewrite imports: `layout/` first, then `tests/`, then `tapeout/`.
4. `pyproject.toml`, `README.md`, `pdk/README.md`, NOTES.md §1.
5. Verify: import every module; `grep` for zero surviving old paths; pytest in WSL `mpjax`
   against the recorded baseline (**4 failed / 257 passed / 669 subtests**, the four being the
   known holds). Any other failure is a regression.

## 8. Review findings — awaiting sign-off

A skeptical review pass ran against this plan. Every claim below was re-verified here against
the tree at `834cd00`; the ones that did not survive verification are listed at the end.

**R1 [SAFE CLEANUP] — move the PDK as a directory, not a file list.** Folded into §5.3. No
decision needed; it changes how step 7.1 is executed, not what the tree becomes.

**R2 [SAFE CLEANUP] — the `modulators` shim and the 16 scripts routing through it.**
`modulators.py:361-372` forwards `q_switch`, `recycler`, `am_bent_qswitch_test`, `pm_pm_trap`
and `q_switch_length_full` to `weaving` via `__getattr__`, commented "remove once the tapeout
scripts migrate their imports". 16 tapeout scripts still import weaving names *through*
`modulators`, which is why the first draft of §2 showed weaving at 2 call sites. Policy (b)
migrates `tapeout/`, so each of those import lines splits across two modules and **the shim is
deleted** in the same pass — its stated reason to exist ends here. Not budgeted in the first
draft; it is now.

**R3 [SAFE CLEANUP] — `__init__.py` in every new group package.** `resonators/`, `coupling/`,
`electrooptics/`, `nonlinear/`, `superconducting/` each get an empty one, matching `core/`,
`components/` and today's `superconducting/`.

The five taxonomy objections below are the user's calls, already made once in §6. They are
recorded with their evidence so the decision is made against the code rather than against the
first draft's summary. Default is **as briefed** unless the user says otherwise.

**R4 [MAJOR] — `coiled.py -> nonlinear/chi3.py`.** The module is an exact-pathlength passive
delay waveguide ("replacing `gf.components.spiral`", `coiled.py:181`); no material, no
nonlinearity in its 272 lines. Its two tapeout users are `2608_selfref.py` and
`2608_broad_opa.py` — and an OPA is a chi2 experiment, so the application argument is half
wrong. Alternative: leave it in `components/` as a generic passive.

**R5 [MAJOR] — `ppln.py -> nonlinear/chi2.py`.** Every public name in the module is `ppln_*`;
a file named `chi2.py` whose symbols all say `ppln` is harder to grep than the concrete name 12
call sites already type. Alternative: `nonlinear/ppln.py`. Note that with R4 also taken,
`nonlinear/` holds one module.

**R6 [MAJOR] — `rf.py -> electrooptics/`.** `rf.py` is generic coplanar-electrode geometry with
no electro-optic content, and `superconducting/microwave.py:15` and
`superconducting/resonators.py:22` import it directly — which is where the
`superconducting -> electrooptics.rf` edge in §1 comes from. Alternative: `components/rf.py`,
so `electrooptics/` and `superconducting/` both depend on it downward and symmetrically.

**R7 [MAJOR] — `cavities.py -> resonators/crystals.py`.** These are photonic-crystal nanobeam
cavities (module docstring line 2). "Crystal resonator" names a different, established thing
(bulk crystalline whispering-gallery). The house term is in the tapeout filenames:
`2603_phc_sin_250.py`, `2608_phc_sin_solinide.py`. Alternative: `resonators/phc.py`.

**R8 [MAJOR] — `testing.py -> coupling/`.** `sweep()` (`testing.py:11-92`) is a generic grid
placer over any `device_spec` — no gratings, no coupling. Only `grating_sweep` is
coupling-flavoured, and it is the documented sibling of `gratings.grating_loopback` (the two
docstrings cross-reference each other's `separation` sign). Alternative: `grating_coupled_test`
joins `grating_loopback` in `coupling/grating.py`; `sweep` and `make_ec` stay in a generic
`components/testing.py`, and `coupling/testing.py` never exists.

**Not adopted — checked and rejected.**

* The review argued `devices.py` should stay its own module rather than merge into
  `pdk/__init__.py` (the import-light property is engineered throughout: docstring contract at
  lines 26-27, lazy `_logger()` at 42-44, an explicit `if "gdsfactory" in sys.modules` branch at
  149, in-function imports at 242/288/308/334/371). All verified — and already weighed in §5.4
  when the merge was chosen. Proceeding with the merge as briefed.
* The review claimed the new group packages would be dropped from the wheel without
  `__init__.py`. Not true: `[tool.setuptools.packages.find]` defaults `namespaces = true`, and
  the env runs setuptools 82. They get `__init__.py` for consistency, not for correctness.
* The review cited `sweeping/gds_labels_read.py` as a downstream consumer of cell names. It no
  longer exists in `../sweeping`. Nothing to check there.

## 9. Final decisions — §8 resolved, implementing this

| item | decision |
|---|---|
| R4 | `coiled.py` **stays** with the generic passives (now `layout/devices/coiled.py`) — not renamed |
| R5 | `ppln.py` -> `layout/nonlinear/ppln.py` — keeps its name; `nonlinear/` holds it alone |
| R6 | `rf.py` -> `layout/electrooptics/rf.py`, as briefed |
| R7 | `cavities.py` -> `layout/resonators/phc.py` |
| R8 | `sweep()` -> `layout/core/sweep.py`; `grating_coupled_test` and `make_ec` stay in `coupling/testing.py` |

`sweep()` moves to `core` without violating the `components -> core` direction: measured, its
body (`testing.py:11-92`) touches only `gf` and `np` — no `Layers`, no `connect`, no `grating`.
It gets its own `core/sweep.py` rather than joining `core/diagnostics.py`, which is fab
feature-size ladders, a different concern.

### The tree being built

```
layout/
  core/          __init__(ports.install + ROOT/GDS) constants layers ports routing text
                 markers qrcodes diagnostics sweep   asml/ logos/
  pdk/           __init__(loader + device renderer) photonicspipeline  + committed data
  devices/       couplers bragg interferometers coiled
  resonators/    rings racetracks spiral phc opos
  coupling/      tapered edge grating testing
  electrooptics/ rf modulators weaving
  nonlinear/     ppln
  superconducting/  microwave phononics resonators transducers
```

Deleted in this pass: `core/chip.py` (+ its test), `core/paths.py` (folded into `core/__init__`),
`components/devices.py` (folded into `pdk/__init__`), `resonators.path`, and the
`modulators.__getattr__` weaving shim.

## 10. Done — verification record

Staged, not committed: **492 files changed, +2116/-1885**; git detected **423 renames**, so
history follows every moved file. 15 added, 5 deleted, 49 modified.

| check | result |
|---|---|
| PDK data survived the move | 794 files before, **794 after** — 110 `.h5`, 110 `.gds`, 106 `.png`, 389 `.json`, all present |
| `compileall layout tests` | clean |
| import every module | **32 / 33**; the one failure is `layout.resonators.phc` (`cavitypipeline` absent — pre-existing quarantine) |
| pytest (WSL `mpjax`) | **4 failed, 255 passed, 659 subtests** |
| ruff `F,E7,E9,B006,B008` on `layout/` | **7 findings**, the same seven deliberate ones as before |
| old module paths surviving | 0 |

The 4 failures are exactly the recorded holds — `test_naming::test_parse_element_rejects_off_contract_names`
×4. Baseline was 4 failed / 257 passed / 669 subtests; the deltas are all deletions this pass
accounts for: `test_chip` (1 test, 4 subtests), `test_path` (1 test, 4 subtests), the two `path`
subtests of `test_pathlengths`, and `test_legacy_modulators_access` (1 test) — 3 tests and 10
subtests removed, 1 test added by splitting `test_pathlengths` across rings and racetracks.
Net −2 tests, −10 subtests. Exact.

Smoke-built, since these have no test coverage and all four were split or moved:
`edge_coupler` (2 polys), `make_ec` (18, ports `ec_o1`/`ec_o2`), `grating_coupled_test` (34),
`sweep` (68), `spiral_ring` (51), `tapered_fiber_coupler` (35), `ppln_pins` (2). The `TOP` cell
name conflict logged by `tapered_fiber_coupler` is the pre-existing logo-GDS collision.

§5.1 confirmed in the built output — `grating_coupled_test(device_spec=partial(ring_point, radius=60))`
now names its cell `grating_coupled_test_DSFring_point_Mlayoutpresonatorspr_40af709c`, the new
module path spelled into the name.

### Follow-ups, resolved

**`.gitignore` vs `pyproject.toml` on the PDK binaries — fixed by narrowing the promise.**
`pyproject` shipped `"**/*.h5"` as package data for 110 files `.gitignore:4` keeps out of the
repository. Measured before deciding: every one of the 110 `.h5` has a `.json` sibling, and
rendering all 110 from each form gives **identical geometry** (polygon count, per-layer area and
bbox, all 110). The `.h5`-only keys are design metadata the renderer never reads — `R`, `L_c`,
`L_c_xsec`, `Dn` on 25 files, plus `NaN` spectra that JSON writes as `null`. Package data is now
`["README.md", "**/*.json"]`, and `pdk/README.md` records the real contract: the `.h5` is
local-only, the `.json` copy is required and is what a clone or a wheel carries.

Verified by building and installing the wheel clean: 389 JSON (16 of them `tech.json`), all
eight subpackages, zero `.h5`, and **355 of 373 committed elements load** — the same 355/373 the
repository itself gives. The 18 that fail are `dc_*_analytic_*_TE_magic` elements with no `.h5`
at all, whose `.json` carries neither polygons nor a design block: already broken, untouched by
this change, and worth regenerating from photonicspipeline.

Committing the `.h5` instead would put 4.5 MB of binaries (13.2 MB with the `.gds` and `.png`)
into git for data no renderer reads. The cost of the choice made: a clone no longer carries the
design metadata those 25 files hold.

**`GitHub/CLAUDE.md`** now describes the eight-subpackage tree, the `everything -> core`
dependency rule, and the `.h5`/`.json` PDK rule.

### Left undone

* **NOTES.md and CLEANUP_DOCKET.md** were moved out of the working tree by the user; the module
  map in NOTES is theirs to update.
* **18 dead PDK elements** (`dc_*_analytic_*_TE_magic`), pre-existing — see above.

## 11. Second review round — on the implemented diff

A skeptical review pass ran against the staged change (not the plan). Verdict: **ship as-is**,
no MAJOR findings. It reproduced the baselines independently — 4 failed / 255 passed / 659
subtests staged against 4 / 257 / 669 on a pristine HEAD checkout, ruff at 7 — and confirmed the
mechanical rewrite is symbol-clean: ruff `F821,F401` over `layout tests tapeout`, HEAD vs staged,
differs only by `grating_sweep` -> `grating_coupled_test` in three scripts where the name was
already unused. All three file splits reconstruct byte-for-byte against `git show HEAD:...`
except the rewritten docstrings and the one added cross-module import each.

Three findings, all applied:

**R9 [SAFE CLEANUP] — one file missed the migration.** `tapeout/ran/testing.ipynb` (tracked)
still carried `from layout.components.resonators import spiral_ring`. The rewriter walked `*.py`
only, and §10's "old module paths surviving: 0" was measured with `--include="*.py"` — so the
claim was narrower than it read. Fixed to `layout.resonators.spiral`; the notebook still parses
as JSON. A sweep over every file type now returns nothing outside `.git` and `.ruff_cache`.

**R10 [SAFE CLEANUP] — §5.4's own cleanup was only partly executed.** Four deferrals whose sole
purpose was the abandoned import-light property survived in `pdk/__init__.py`: `from gdsfactory
import pdk as gpdk`, the two `gdsfactory.technology` imports, and `from layout.core.layers import
layer as _layer` twice. Measured that hoisting is free — `import gdsfactory` already loads
`gdsfactory.technology` and `.layer_stack`, and `gf.pdk` is the same module object — so all four
are now module scope, and `_layer` is gone in favour of the module's own `layers.layer`.
`build_layer_stack`, `build_pdk` (364 cells, 36 cross-sections) and `_ensure_active_pdk` all
exercise correctly. The four in-function imports that remain are genuine cycle-breakers:
three into `photonicspipeline` (which imports `layout.pdk` at module scope) and one into
`couplers` (which imports the pdk back).

**R11 [SAFE CLEANUP] — the `.h5` = `.json` contract had no guard.** §10 measured it once;
nothing enforced it. `tests/pdk/test_element_copies.py` now walks every committed pair and
asserts equal rendered geometry, skipping where no `.h5` is present — so it gates the author's
machine, where elements are written, and is inert in a clone. 1 test, 110 subtests, 6.9 s.

After all three: **4 failed, 256 passed, 769 subtests**; ruff on `layout/` still 7.

## 12. `tapeout/` audit

Every `layout` import in `tapeout/` resolved statically (AST, not by importing, so modules with
absent third-party deps are still covered): **51 files, 936 imported names, 0 missing modules.**
Both notebooks are included — `2511_lc_nonlinear.ipynb` has no layout imports, `ran/testing.ipynb`
has two and both resolve. Also confirmed zero old dotted paths or `layout/components/` path
strings in any file type, no surviving `grating_sweep` call, no stale `devices.`/`gratings.`
module aliases, and all 44 `GDS` imports on the single new form `from layout.core import GDS`.

Six imported names did not resolve. All five distinct symbols were checked against `HEAD` and
**none exists there either** — pre-existing rot in stale scripts, untouched by the move. Two had
an unambiguous correct name and were fixed:

| script | was | now |
|---|---|---|
| `ran/LN spiral resonator.py:14` | `get_rf_cross_section` | `get_rf_crosssection` |
| `ran/LN spiral resonator.py:15` | `ramped_chirped_bragg` | `bragg_ramped_chirped` |

Both were imported and never called, so no call site changed; they remain unused imports.

Four still do not resolve, and none has a counterpart to rename to:

* `core.diagnostics.feature_size_test` (`ichr/2606_tfln.py:10`, `ichr/2607_yfa_duv.py:10`) —
  `diagnostics` defines only `lines_n_gaps`; the name has never existed.
* `nonlinear.ppln.ppln_electrode_metal`, `.pad_electrode_metal` (`kamila/metal_pole.py:23`) —
  neither has ever existed in `ppln`.

Fixing those means writing the missing functions or rewriting the scripts against the current
API, not a rename.

## 13. `components/` -> `devices/`

`layout/components/` is now `layout/devices/`, and `tests/components/` is `tests/devices/`. The
name was free because the old `components/devices.py` had already been folded into
`pdk/__init__.py` (§6 Q2). Everything the package still holds there is unchanged: `couplers.py`,
`bragg.py`, `interferometers.py`, `coiled.py`.

Sections 1-12 above were written while the package was still called `components`; references to
`layout.components.<module>` for modules that moved *away* (`rf`, `gratings`, `ppln`, `tapered`,
…) are HEAD paths and correctly stay as they are. Only the four modules that remained were
renamed here.

**The trap:** `gf.components.*` is gdsfactory's own namespace and appears in **66** files across
the tree. Every replacement was anchored to `layout.components` / `layout/components`, never a
bare `components`, and the count of files using `gf.components.` is 66 before and after.

Counts: 111 dotted references rewritten across `layout/`, `tests/`, `tapeout/`, both READMEs and
the workspace `CLAUDE.md`. `pyproject.toml` needed no change — it never named the package, and
`packages.find`'s `include = ["layout*"]` picks up the new name.

**One loose end.** A live Jupyter kernel (`anaconda3/envs/slmsuite`, running since 2026-08-23)
holds a handle on the old `layout/components/` directory, so the now-empty folder could not be
removed. All five files moved out of it. Git does not track empty directories, so the rename is
complete as far as the repository is concerned and nothing needs to change in the commit; delete
the empty folder once that kernel is closed.
