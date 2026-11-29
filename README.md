# Celeris Precision Control Tower

## UI quality checkpoint

The interface audit and implementation are recorded in [UI-UX-AUDIT.md](UI-UX-AUDIT.md), with a resumable checklist in [UI-UX-PLAN.md](UI-UX-PLAN.md). The four Stitch light workspaces remain intact. Filters and the run picker share outside-click/Escape/focus behavior; Explorer shows monthly observation proportions and request coverage, with separate request and shipment scales. Historical ranges stop at the cutoff by default and explicitly describe custom-range intersections.

**Change run** now lists complete saved runs, including reviewed frozen B2, with accurate model/status labels. Selecting a run changes only the URL-pinned view. Unpinned entry still resolves the existing active default; no model is silently activated. Development comparison selection is separate from the saved forecast identity. New challenger results remain unintegrated.

Build/typecheck with `npm --prefix ui run build`; serve with `./.venv/Scripts/python.exe -m celeris.cli serve --ui ui/dist --port 8000`; run browser checks with `npm --prefix ui test` and Python checks with `./.venv/Scripts/python.exe -m pytest -q`. The workspace audit captures all 11 tabs/views at 1440/1024/1023/390 px. Validation: 336 Python tests, 71 full-suite browser tests, 11 final affected checks and TypeScript/production build pass. All 734 existing protected files remain unchanged; four original/reviewed submissions still validate 58,219 rows each. Local before/after screenshots, gallery, logs and protected-artifact verification are under ignored `outputs/ui-audit/`; these generated artifacts are not bundled in Git clones.

## Reproduce the controlled development experiments

Use the original seven-file input ZIP, Python 3.12 and the committed lockfile. Install optional training dependencies with `uv sync --locked --group experiments` (on this workspace, uv is `.tools/bin/uv.exe`). No Colab or GPU is required. In PowerShell:

```powershell
# For a clone without saved runs, first reconstruct M1 and then M1F:
./.venv/Scripts/python.exe -m celeris.cli pipeline --input "student_data (6)ee1afb6.zip" --model-backtest
./.venv/Scripts/python.exe -m celeris.cli feature-benchmark --input "student_data (6)ee1afb6.zip" --run-id ORIGINAL_M1_RUN_ID
# Pass the new M1F run ID printed above (IDs differ between machines):
./.venv/Scripts/python.exe -m celeris.cli challenger-benchmark --input "student_data (6)ee1afb6.zip" --run-id M1F_RUN_ID
./.venv/Scripts/python.exe -m celeris.cli verify-challengers outputs/challengers/BUNDLE_ID
./.venv/Scripts/python.exe -m pytest -q
```

On this existing workspace use M1F run `20261128T063047Z_378d95e8` directly: do not regenerate original runs. The challenger command writes a separate immutable `outputs/challengers/ID` bundle with models, category mappings, input features/provenance, per-model predictions, feature importance, pooled/fold/cohort metrics, fixed selection gates and `REPORT.md`. Its manifest hashes all registered artifacts. A failed execution stays under `outputs/.staging/ID` with failure/progress evidence; never treat it as complete. No active pointer, final submission or holdout evidence is modified. The initial `pipeline` command above is for a new clone and creates its own provisional active run; the challenger command never activates.

The experiment protocol was committed before fitting as `ed3d3a1`. Existing M1/M1F predictions must reproduce before a challenger trains. Groups are tested separately; four LightGBM configurations use MAE/Tweedie, and only a promising LightGBM result triggers the declared horizon-band follow-up. Blends use three fixed weights. The consumed final holdout cannot be reused to select a winner; reported improvement remains development evidence. No unsupported advanced feature is enabled by a lower WAPE alone.

**Completed development experiments, 29 November 2026:** [full matrix, results and continuation decisions](EXPERIMENTS.md). Fourteen new candidates were evaluated on identical development populations. **C_25 (75% B2 + 25% A_ALL CatBoost) is the only candidate passing all 45 predeclared checks:** WAPE **33.2236%**, versus B2 **34.6044%**, a **3.990% relative improvement**; bias **-6.2138%**, versus B2 **-5.2985%**. Both folds improve. A_ALL has the lowest WAPE (31.6636%) but fails bias checks. This is development evidence, not a new final-holdout score or automatic promotion. All 334 Python tests pass; independent bundle verification reproduces all 26 saved models and three blends. The run took 32.72 minutes on CPU. Missing-data capabilities remain on hold, DishTS stays excluded, and the frozen B2 submission and original pointer are unchanged. The local continuation plan is `docs/09-Performance-Experiments-Handoff.md` (ignored).

Verified bundle: `outputs/challengers/20261129T061645430894Z_e217ee20`; manifest SHA-256 `79253584a9c167bba0d50d973afdbf20351a33c42cd6c38ac3a0c66a165bb2c3`. It includes 90 registered payload files and 1,952,136 original/challenger prediction rows. Keep the generated bundle outside Git; reconstruct it with the commands above or supply it separately with its manifest. Input ZIP, docs, environments and outputs stay ignored.

**Latest checkpoint, 29 November 2026:** the frozen B2 point policy, one-time holdout and as-of refit are complete. The reviewed run is `20261129T043541205395Z_433b6a61`, with a valid 58,219-row submission and holdout WAPE 31.79%, bias +3.68%. Open `/planning?run_id=20261129T043541205395Z_433b6a61&tab=accuracy` after starting the local UI. The original active B1 run is preserved. Production P90, unsupported event/launch/cannibalization effects and B2 uncertainty remain visibly blocked, as requested when the user confirmed no additional data are available. See the frozen-policy section below for the exact protocol and commands.

**Scope decision (28 November 2026):** the DishTS-inspired forecasting model is permanently on hold and will not be implemented. Its normalization variants and alternative protocols are outside the implementation queue. Historical design and feasibility evidence remain archived; the configuration gate stays closed. This supersedes earlier conditional language about reopening that experiment.

The M2 forecasting candidate was independently predeclared in `config/intermittent_protocol.json`: one TSB comparison, with fixed 0.1 size/probability smoothing, at most 24 origin-history months, and at least 12 contiguous measured active months ending no more than one month before origin. Eligible series need two positive months and an observed zero. Gaps stop the suffix; unknowns never become zeros. Unsupported series retain B1, with lifecycle zeros taking precedence. Initialization uses the first positive size and the reciprocal wait through that month. Subsequent months update probability each month and size only on positives; forecasts hold the terminal product across 19 horizons. It compares exact saved development populations with all inherited models, without search, promotion, final refit or locked evaluation. The [TSB method reference](https://nixtlaverse.nixtla.io/statsforecast/docs/models/tsb.html) motivates the recursion; the support rules and initialization are this project's fixed protocol. No dependency was added.

Local, auditable demand forecasting for the supplied MKS dataset. Project specifications live in the local `docs/` folder, which is intentionally excluded from Git. The supplied input ZIP/PDF, generated outputs and local environments are also excluded; place your input archive in the project directory before running the pipeline.

The backend provides an audited Python pipeline, two provisional baselines, origin-local development backtests, estimated price/revenue schedules, immutable Parquet/DuckDB artifacts and a local FastAPI service. Analytical serving is read-only; planning jobs write separate SQLite records and versioned outputs. It produces the complete **58,219-row submission**. A local React control tower exposes four workspaces with shared filters, run pinning, timelines, forecast/accuracy tables, source evidence and saved B1/B2 sensitivity scenarios. Unsupported forecasting and procurement capabilities remain visibly blocked.

## Run locally

Python 3.12 and uv are required. From the repository directory in PowerShell:

```powershell
uv sync --frozen
uv run celeris pipeline --input 'student_data (6)ee1afb6.zip'
# Include both frozen development backtests:
uv run celeris pipeline --input 'student_data (6)ee1afb6.zip' --backtest
uv run celeris validate
uv run celeris serve --port 8000
```

The API binds to loopback. Open [API documentation](http://127.0.0.1:8000/docs) or [health](http://127.0.0.1:8000/api/health). To include the React interface, build it and use `serve --ui ui/dist` as described below.

This workspace already has an isolated `.venv` and a local uv bootstrap in `.tools/bin/uv.exe`. Without putting uv on PATH:

```powershell
& ./.tools/bin/uv.exe sync --frozen --python C:/Users/tarun/anaconda3/python.exe --cache-dir .uv-cache
& ./.venv/Scripts/python.exe -m celeris.cli pipeline --input 'student_data (6)ee1afb6.zip'
& ./.venv/Scripts/python.exe -m celeris.cli validate
& ./.venv/Scripts/python.exe -m celeris.cli serve --port 8000
& ./.venv/Scripts/python.exe -m pytest -q
```

The Anaconda interpreter supplies Python 3.12.7; project packages live in `.venv`. Its base packages were not modified. The baseline estimators and original CatBoost reference run on CPU. GPU environment setup and benchmarking remain deferred. Dependencies are pinned in `uv.lock`.

## Portable provisional run packages

With Git available, package one saved run and a clean, committed source snapshot without retraining or changing the workspace's active run:

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli package-run --run-id 20261128T054046Z_bb7e304e --destination outputs/packages/b1-checkpoint.zip
& ./.venv/Scripts/python.exe -m celeris.cli verify-package outputs/packages/b1-checkpoint.zip
& ./.venv/Scripts/python.exe -m celeris.cli restore-package outputs/packages/b1-checkpoint.zip --destination outputs/rehearsals/b1-checkpoint
```

The ZIP contains the committed Python/UI source, tests, configuration, both lockfiles, font licences, the original run manifest and every registered artifact. `package_manifest.json` records the source commit, original run/input hashes, every payload hash/size, exact submission row count and explicit limitations. `RESTORE.txt` gives installation and serving commands. The source snapshot comes from Git, requires a clean working tree, and describes the packaged serving code; the original run retains its own fitting-code provenance. No model equivalence or reproducible refit is inferred from a source snapshot.

Verification streams every member's hash, checks the exact inventory and original artifact registrations, and validates the submission against saved forecast points, rounding, test keys and lifecycle. Historical target tables are copied and hashed as opaque files, not decoded for evaluation. Unsafe paths, symlinks, case-colliding names, altered provenance and unsupported final-release claims are rejected. Packages publish only after verification and never overwrite an existing destination. Restoration verifies before writing and requires a new directory; its local active pointer selects the packaged run and cannot change the originating workspace. Hashes establish integrity, not publisher authenticity.

Local `docs/`, input ZIP/PDFs, environments and built UI are excluded. By default, separate evidence bundles and planning records are excluded; use the explicit selections documented below to include them. Saved run artifacts themselves contain supplied data and original evidence; the package is not redacted. Missing standalone event/interval/anomaly/scenario/procurement evidence remains explicitly unavailable after restore. Install dependencies and rebuild the UI using `RESTORE.txt`; cached or network-accessible dependencies are required. These are **provisional checkpoint packages**, not the final submission package or a Gate C/D pass. These older B1 checkpoints predate the frozen B2 policy and holdout below. Validated future joint paths and full release acceptance remain open. DishTS remains excluded.

**Rehearsal, 29 November 2026:** package `outputs/packages/b1-checkpoint.zip` pins source commit `49c31db` and original run `20261128T054046Z_bb7e304e`. Its 156 hashed payload files occupy 84,882,388 compressed bytes; ZIP SHA-256 is `158eae631a2547aaf0881957104681e58c3c6c598f048d98abafea9fd1bd24e1`. Restoration into `outputs/rehearsals/b1-checkpoint` preserved all payload hashes and the exact 58,219-row submission. The source implementation and the independently restored environment each pass all 255 Python tests. A separate Python 3.12.7 environment and fresh UI dependency directory installed from existing local caches with `uv sync --frozen --offline` and `npm ci --offline` (uv 0.13.10, Node 24.19.0, npm 11.17.0); both lockfiles stayed unchanged. The restored production UI build, CLI validation and full submission export pass. Seven Edge smoke checks cover the four workspaces, local fonts and no page overflow at 1440/1023/390 px, with no JavaScript errors. This uses local caches, not a network-only clean-machine installation or a full model refit. All 148 protected original run/pointer files remain byte-identical; both original M1/M1F submissions still validate. Evidence: `outputs/package-verification.json`; screenshot: `outputs/rehearsals/ui-package-rehearsal-mobile.png`. Generated packages and environments remain ignored.

## Local control tower

Node.js 24 or later is required for the UI. Its dependencies are pinned separately in `ui/package-lock.json`; Python continues to use the existing environment and `uv.lock`.

```powershell
npm --prefix ui ci
npm --prefix ui run build
# Generate corrected anomaly/driver evidence for the active run (does not activate a model):
& ./.venv/Scripts/python.exe -m celeris.cli detect
& ./.venv/Scripts/python.exe -m celeris.cli serve --ui ui/dist --port 8000
```

Open [Celeris](http://127.0.0.1:8000/overview). The API and built UI share the same loopback server, including direct links to `/overview`, `/demand`, `/planning` and `/evidence`. The API remains usable without a UI build when `--ui` is omitted. For hot reload, run the API on port 8000 and `npm --prefix ui run dev` in a second terminal; Vite proxies `/api` to that server.

The Stitch light shell uses a 224 px rail, five searchable multi-select filters, horizontal workspace tabs and shared Radix evidence/download drawers. Archivo, Plus Jakarta Sans and Source Code Pro are bundled locally with their OFL licences under `ui/public/assets/licenses/`; fonts and charts need no runtime CDN. ECharts loads as a separate chunk. Below 1024 px, navigation and filters become accessible drawers; compact tables scroll within their panels.

The initial active run is resolved once and written into the URL. All analytical requests, evidence and exports then use that run until an explicit run change. Change run accepts another saved ID, including an inactive M1F benchmark, without changing the active pointer. Browser Back/Forward restores filters and tabs; workspace navigation remembers the last tab. Units/revenue and recent/full-history choices persist in the URL. Old requests are cancelled or ignored when scope changes. Evidence/download drawers replace one another, close with Escape and restore focus, including panel export buttons that open Downloads through URL state. Initial run pinning retains explicit event/interval/reconciliation pages; deliberate run changes reset their dependent state.

Responsive checks cover 1440, 1366, 1024, 1023 and 390 px widths, the rail breakpoint, reduced motion, keyboard focus containment/return and the skip link. Below 1024 px, ordinary buttons, field controls and event/detail summaries have enlarged touch targets; narrow chart bars retain their chart geometry and accessible descriptions. Tables scroll inside their panels without horizontal page overflow. The current checkpoint passes 226 Python tests, 43 full-suite browser checks and 12 final affected-path checks (44 unique browser checks), plus the production build. All 148 protected run/pointer files and both original 58,219-row submissions remain unchanged.

Available views include Overview's real demand/revenue timeline, evidence worklist and clickable family/region/channel mix panels; Demand Explorer's historical observations, observation-state strip, seasonal profile and flagged-month chart linked to evidence; Forecast's point/integer/revenue detail; development Accuracy by model, horizon, family, region or label basis; and Data health/Anomalies with original source rows and a flagged-month timeline above the register. Chart data has an accessible table alternative. Quality summaries are explicitly full-run; issue registers apply commercial filters to attributable rows. Downloaded submissions and other artifacts always remain full-run, with counts, scope and SHA-256 displayed. Missing data is shown as unavailable, and empty selections do not fabricate zero demand.

Seasonal profiles normalise each observed month by its own year's observed monthly mean and require at least six observed months in a year; fewer than two qualifying years is reported as a limited or unsupported profile rather than a pattern. Flagged months count distinct ledger issues and highlight corrections and quarantines; months without an attributable issue month stay in the register only.

Mix panels, seasonal-profile and flagged-month charts complete that part of step 09. Advanced detectors, lifecycle/stockout/driver/Planner views, timeline date ranges, filtered analytical downloads, point reconciliation, development interval evidence and B1 sensitivity scenarios are implemented in the checkpoints below. Future uncertainty paths and procurement remain follow-up work. Their unavailable states remain explicit. No controls train models, activate runs or evaluate the locked holdout.

With the built UI/API running against a complete development-backtest run, run browser checks in a second terminal:

```powershell
npm --prefix ui test
```

The browser suite uses installed Microsoft Edge on Windows; on other systems install Playwright Chromium with `cd ui` followed by `npx playwright install chromium`. Checks cover real API integration, run/filter persistence, Back/Forward, evidence/download focus, scoped and full-run exports, recovery from failures, mobile/tablet layout and local font/chart loading, plus scenarios, procurement readiness, intervals, reconciliation and event-calendar provenance. Screenshots and failure traces go to ignored `outputs/`. The Python suite covers data contracts, temporal boundaries, original scoring populations, immutable bundles, API scope/integrity, scenario jobs, event availability and rolling inventory conservation. Current validation results and remaining modelling limitations are recorded in the checkpoint sections below; original M1 and M1F benchmark/submission artifacts remain unchanged.

## Implemented behavior

- Read all seven CSV members directly from the ZIP, without extraction or source modifications. Preserve original strings, source ordinals, hashes, field profiles and raw payloads. In particular, `NA` is a North America alias, not a pandas null token.
- Resolve Record_ID by latest load. Quarantine conflicting latest ties or invalid timestamps; never arbitrarily sum monthly collisions.
- Normalize explicit date formats and known aliases. A transposed future year can be repaired only when Year/Month and a following-month load corroborate it. Missing regions can reuse agreeing prior versions of the same commercial record. Remaining unsupported keys stay quarantined. Reconcile the PMP-004 master conflict using family and transaction evidence. Keep raw values and field-level correction records.
- Keep observed zeros, absent calendar rows, missing targets and inactive lifecycle periods distinct. No fuzzy customer mapping, guessed missing regions or automatic negative-to-positive conversion.
- Compare quantities, revenue and cross-region prices. Repair prices only when a majority across at least three regions is independently corroborated by revenue/quantity; reconstruct missing quantities only from revenue and corroborated prices. Negative quantities remain unresolved. Other financial mismatches exclude shipment proxies; known inventory requests remain independently available.
- Validate stockout conservation; use requested units without adding carried backlog. Mask unverified next-month backlog and supply-event shipment targets. Preserve event day overlap and customer/region conjunctions.
- Preserve macro uncertainty. Conflicting monthly values use a labelled provisional median; suspicious scales and missing fields remain unknown. No full-history interpolation.
- Compute B1 seasonal naive and B2 trailing 12-calendar-month mean. Forecast all 19 horizons from origin history, with predecessor/comparable fallbacks and launch/EOL masks. B1 is a preselected provisional default, not a backtest winner.
- Build a SKU-month price schedule from observed regional consensus; apply supplied annual price changes and temporary surcharge expiry. Predecessor/comparable launch estimates carry explicit assumptions and lower confidence. Forecast revenue is estimated sales value, separate from booked historical revenue; unknown prices remain null.
- Preserve test order, round half up to non-negative integers, and validate the exact four-column submission. Analytical totals use the continuous point forecast; exported integer totals are separate. No uncalibrated uncertainty bands are exposed.
- With `--backtest`, rebuild December 2022 and August 2023 snapshots from original loads available strictly before the following month. Freeze commercial identities at each origin, evaluate all 19 horizons, and report WAPE/MAE/bias and coverage. Save calendar-window features, source-prefix hashes and availability policies. Both baselines share scoring labels; no automatic champion promotion occurs.
- With `--model-backtest`, also train the original pooled direct-horizon CatBoost M1 on quarterly origin snapshots and eligible labels available at each fit cutoff. Save nested training rows, source provenance, feature dictionary, coverage and serialized models. B1 remains the submission model.
- Stage each run, verify persisted artifacts, then atomically update `outputs/active_run.json`. Failed runs retain their failure metadata and cannot replace a valid active run.

## Outputs and API

`outputs/active_run.json` identifies the current `outputs/runs/<run_id>/` directory. It contains `submission.csv`, both baseline forecasts, canonical observations, raw/source records, correction and issue ledgers, reference tables, a quality report, input profiles, model provenance, DuckDB catalog and a hash manifest. Generated data and environments are excluded from version control.

`celeris validate` rechecks artifact hashes, exact submission coverage/order, equality to saved forecast quantities, finite nonnegative points, half-up rounding, configured row count and complete lifecycle membership. `manifest.json` records the input/configuration/code hashes, interpreter, tested package versions, model status and known limitations.

| Endpoint | Purpose |
| --- | --- |
| `/api/health`, `/api/run` | Readiness and current run manifest |
| `/api/filters` | Available commercial filter values |
| `/api/overview` | Historical shipments/revenue, known requests, observation-state counts and provisional forecast totals |
| `/api/mix` | Scoped family, region and channel mix for observed shipments and the forecast horizon, with shares and totals |
| `/api/seasonal` | Calendar-month seasonal index from year-normalised observed shipments, with support status and coverage |
| `/api/history`, `/api/forecast` | Paginated rows with family, SKU, region, channel and customer filters |
| `/api/accuracy`, `/api/backtests` | Filtered development metrics and prediction evidence; 409 if this run has no backtests |
| `/api/prices` | Shared SKU-month prices, basis, confidence and assumptions |
| `/api/quality` | Full-run quality and disposition counts |
| `/api/issues`, `/api/evidence/{issue_id}` | Scoped issue register and original source evidence |
| `/api/anomalies/timeline` | Distinct ledger flags per issue month with the first issue id for evidence |
| `/api/anomalies` | Paged expert register from the saved detection bundle; filters `detector`, `classification`, `severity`, `sku`, `region`; 409 until `celeris detect` has run |
| `/api/anomalies/{anomaly_id}` | One register row with its typed evidence, window provenance and classification |
| `/api/drivers` | Cohort lag associations (family and application, early/late windows) and same-calendar event indices with limitations |
| `/api/downloads`, `/api/export/{kind}` | Allowlisted, hash-checked full-run artifacts |

Pass `run_id` to pin a request. Filters are `family`, `sku`, `region`, `channel`, `customer`; repeat query parameters for multiple selections, e.g. `region=India&region=Europe`. Values are OR within a dimension and AND between dimensions, using bound SQL parameters. Faceted options respect other dimensions; family options omit the child SKU restriction so the UI can clear incompatible SKUs on a family change. Facet counts are history/test assignment rows, not demand totals or distinct series. Row endpoints also accept `limit` (maximum 1,000) and `offset`. All downloads currently have explicit `full_run` scope; official submission always ignores filters. The quality summary is also explicitly full-run. Filtered analytical exports and filtered quality summaries remain follow-up work.

Accuracy accepts `group_by=overall|horizon|family|region|actual_basis`, `model_id=B1|B2|M1|M1F` and `origin=YYYY-MM`. Candidates return no rows for runs without their benchmark. WAPE/bias are fractions (`0.10` means 10%); positive bias is overforecast. Zero actual-demand denominators return null. Filtered metrics recompute additive error and actual totals instead of averaging percentages. Overview revenue totals remain null if any selected nonzero-demand row is unpriced.

## Backtest knowledge boundaries

Each development snapshot uses only sales loads available by its origin. This intentionally leaves the origin month's just-ended sales unavailable if their loads arrive next month. Later revisions cannot overwrite earlier snapshots. The evaluation population consists of commercial relationships already observed at origin; newly observed relationships are reported as uncovered truth, rather than silently supplying future customer identities.

Inventory lacks publication timestamps, so availability on the first day of the next month is an explicit assumption. Master metadata is the supplied static reference; events are restricted to events that have started by the origin, but their publication/revision vintages are unknown. These limits are recorded in every backtest, so this is not claimed as a fully reconstructed production-vintage replay. B1/B2 consume no future macro or event covariates.

Evaluation truth is rebuilt through March 2025 with revisions loaded before May 2025; April 2025 onward delivery-month labels are excluded. The two development windows overlap and their pooled errors are not independent trials. The March 2025 locked origin is rejected by this development evaluator. It has not been evaluated.

## Validation and next work

### Original M1 development benchmark

```powershell
& ./.tools/bin/uv.exe sync --frozen --python ./.venv/Scripts/python.exe --cache-dir .uv-cache
& ./.venv/Scripts/python.exe -m celeris.cli pipeline --input 'student_data (6)ee1afb6.zip' --model-backtest
& ./.venv/Scripts/python.exe -m celeris.cli validate
```

This explicitly requested modelling stage trains CPU CatBoost with MAE, depth 6, at most 300 iterations, seed 42 and four threads. `model_iterations` (1–600), `model_depth` (2–8) and `model_threads` (1–16) can be set in the pipeline JSON; small iteration budgets are useful for smoke tests. There is no automatic search or promotion.

Training origins are calendar quarter ends, starting after three calendar months of eligible history. Every example uses features reconstructed at its own origin and labels reconstructed at its fit cutoff. Missing labels are excluded; observed zeros remain; trusted request and shipment-proxy labels receive unit weight. The explicit feature allowlist includes historical lags, rolling/intermittency summaries, commercial identities, calendar and supplied static lifecycle metadata. Future actuals, price and macro paths are not features in this first M1 version.

For each outer origin, an inner origin six months earlier supplies a temporal validation window. The selector's training labels and cleaning are rebuilt at that inner cutoff; validation uses only later labels already available at the outer cutoff. [CatBoost early stopping](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit) chooses the tree count there, then M1 is refitted at the outer cutoff. Evaluation labels never enter the iteration selection. All 19 horizons must have refit training support; otherwise that fold explicitly falls back to B1. Series with fewer than three eligible observations in the trailing year also use B1. All predictions obey the common lifecycle masks and nonnegative guard.

Artifacts include `m1_fit.parquet`, `m1_summary.json`, `m1_feature_dictionary.json`, `training_snapshot.parquet`, `training_coverage.parquet`, each fold's `m1_YYYY_MM_refit/inner_fit/inner_validation.parquet`, and `m1_YYYY-MM.cbm`. They retain the exact example populations, input hashes, resolved parameters, timings, frame memory and save/reload prediction checks. Frame memory is not peak process RAM. Original B1/B2 rows and score masks are preserved in the combined backtest artifacts. The experiment gate stays closed; the locked evaluation and final M1 refit remain later work.

Tests cover duplicate resolution, missing-versus-zero semantics, corroborated repairs, price projection, backlog handling, event scopes, temporal load cutoffs, post-origin/locked-label perturbations, cold starts/lifecycle limits, metric denominators, submission contracts, API filtering/export behavior, deterministic reruns and failure-safe activation.

### Saved-run residual and cohort diagnostics

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli diagnose
# Pin an immutable benchmark instead of following the active run:
& ./.venv/Scripts/python.exe -m celeris.cli diagnose --run-id 20261128T054046Z_bb7e304e
```

This command reads hash-verified development artifacts without training, changing submissions or activating a run. Each invocation creates a separate `outputs/diagnostics/<source_run_id>/<diagnostic_id>/` bundle containing `summary.json`, `cohort_metrics.csv`, `paired_comparisons.csv` and a manifest with source, implementation and output hashes. Baseline-only backtest runs are supported; a run without backtests is rejected. These derived bundles are local analysis artifacts and are not yet in the API download catalog.

Diagnostics reject unequal model populations, differing labels/masks, duplicate keys, invalid forecasts, estimated scoring truth and locked-period targets. Shared slices include each horizon, horizon bands 1–6/7–12/13–19, family, region, label basis and origin-only demand/history cohorts. Demand patterns use eligible observations in the trailing 12 calendar months: fewer than three known months is short history; otherwise no positive observations is observed-all-zero, a mixture of zeros and positives is observed-intermittent, and all positive observations is observed-regular. These describe the available history; absent months are never converted to zero. History coverage is reported separately. A supported cohort requires at least 100 scored labels and 10 series. Cohort definitions are descriptive and do not select a model.

Metrics retain additive error totals, signed residual quantiles, fallback/lifecycle/clipping counts and matched M1 differences against both baselines. WAPE and bias are fractions; undefined zero-demand ratios stay null. Fallback and clipping shares use all predicted rows, while errors use only eligible labels. Inactive lifecycle rows are counted separately from fallbacks. Residual quantiles are not forecast intervals. Runtime reproduces saved fit/fold measurements and frame memory, not a new timing or peak-memory benchmark.

Supply the matching input archive to add origin-local context to an existing baseline, M1 or M1F run:

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli diagnose --input 'student_data (6)ee1afb6.zip' --run-id 20261128T063047Z_378d95e8
```

This verifies the archive hash, rebuilds each development snapshot and requires exact reproduction of the saved historical features, source-prefix hashes and commercial prediction population. It adds five diagnostic dimensions: same-calendar-month history support, observed customer/channel changes, lifecycle stage, historical calendar-event exposure and target-month overlap with already-started events. Every model retains the same saved predictions, labels and score masks. M1F comparisons include M1 as well as B1/B2. The default `diagnose` command still works without raw inputs.

`origin_context.parquet` retains the seasonal values/counts/ages, adjacent assignment counts, launch/EOL distances and event counts underlying the cohorts. `context_event_exposure.parquet` preserves event IDs, scopes and day-level overlap; `context_snapshot.parquet` retains source-prefix, event-prefix and master hashes. These are separate, hash-manifested diagnostic artifacts, not new model inputs or changes to a saved run. No candidate is fitted or promoted.

Customer changes require adjacent calendar months with known customer and channel; missing months never establish a switch or lost account. Historical events use each month's assignment; outlook events use the origin's frozen assignment and must have started by that origin's month-end. Multiple events are aggregated before joining predictions; maximum event overlap is neither a sum nor a union. No calendar match does not prove the absence of a disruption. Seasonal zeros remain valid observations and missing months remain unknown. Lifecycle bands include the first 12 active months and final 12 active months, with the EOL band taking precedence and the EOL month remaining active. Supplied master/event publication vintages are still unavailable; these assumptions are explicit in the saved policy.

The full-data M1F context review on 28 November 2026 produced bundle `20261128T072124Z_ef9621d8`: 108,452 context rows, 476 cohort metrics and 595 paired comparisons, with 87,447 scored labels per model across the overlapping folds. Rebuilding and verifying the bundle took 100.18 seconds, excluding the subsequent submission validator. All original M1 and derived M1F run files and the active pointer were byte-for-byte unchanged; all 59 M1F artifacts and 58,219 submission rows passed validation. All 49 tests pass with the existing two dependency deprecation warnings.

The review supports retaining the mixed-result assessment. December's cohort with one prior same-calendar-month observation has 3.54% worse M1F MAE than M1 (8,238 labels, 903 series); August's repeated-history cohort improves by 1.44% (37,195 labels, 2,742 series), while its one-observation and no-observation cohorts regress slightly. Launch-year cohorts regress in both folds. Neither origin has future target overlap with an event already started at that origin, so this policy supplies no event-outlook contrast for assessing model differences. Historical event exposure is nearly universal because it includes broad calendar events. These descriptive cohorts neither establish causal effects nor justify a new candidate or promotion by themselves; M1F, the locked evaluation and the disabled distribution-shift protocol retain their previous status.

For M1 runs, the report also computes an optimistic calendar bound for the proposed full-19-month E2 experiment at both outer and inner cutoffs. It assumes complete auxiliary labels and zero publication delay, requires four earlier mature auxiliary origins before an OOF origin, and counts residual-label origin support at every horizon. Passing this bound only requests a later as-of label audit. The current quarterly protocol fails: December 2022 has no horizon-19 OOF residual support, and both inner fits also have none. The experiment remains off; monthly sampling or shorter auxiliary windows would require a separately declared review.

### M1F feature comparison

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli feature-benchmark --input 'student_data (6)ee1afb6.zip' --run-id 20261128T054046Z_bb7e304e
# Substitute the new run ID printed by that command:
& ./.venv/Scripts/python.exe -m celeris.cli validate --run-id NEW_RUN_ID
& ./.venv/Scripts/python.exe -m celeris.cli diagnose --run-id NEW_RUN_ID
```

Use an original `--model-backtest` run from your own pipeline; its ID replaces the example above. `feature-benchmark` creates an **inactive derived run** in `outputs/runs/`. Read it through the API with `run_id=NEW_RUN_ID`, including `/api/accuracy?run_id=NEW_RUN_ID&model_id=M1F`. The active pointer and protected submission remain unchanged. The source archive must match the original hash, all source artifacts are verified, and M1's original inference predictions must reproduce before M1F is fitted. No locked evaluation or champion selection occurs.

M1F retains M1's 37 features and adds 10 history-derived features and 40 macro features. History features describe recent level differences/ratios, coefficient of variation, positive-month mean, zero-share change, last-observation difference and a horizon interaction. They use only saved origin summaries; missing values and zero denominators remain unknown. Training examples and labels come from the exact saved M1 refit/inner-fit/inner-validation tables. The objective, unit weights, seed, depth, iteration cap, six-month inner validation and lifecycle/short-history constraints are unchanged. M1F is one fixed feature-bundle comparison, not a parameter search or the gated distribution-shift experiment.

Each of the eight macro indicators contributes exact origin-minus-1 and origin-minus-3 values, a three-month change, a hold-last path value and its age. The assumed release delay is one month. Only values with `observed` quality are eligible; ambiguous scales and provisional duplicate medians are excluded. Hold-last uses the latest eligible value only if it is at most three months old at origin; otherwise the path is unknown. The same assumed value applies across all 19 forecast horizons. Every training origin builds its own prefix, and every inner split retains its original cutoff. Publication/revision vintages are absent, so this is an explicitly assumed availability policy, not a verified production-vintage replay. Future supplied macro values are not used.

The derived run preserves B1/B2/M1 prediction values and model files, rekeys inherited Parquet run IDs, and regenerates its catalog and combined backtests. It saves M1F models, all enriched training and prediction inputs, resolved fit settings, reload checks, source-example hashes, macro-prefix provenance, the feature dictionary, cohort metrics and `m1f_comparisons.csv` against B1/B2/M1. `m1f_summary.json` contains runtime and comparison evidence. The derived run's elapsed time measures only this comparison; the inherited baseline pipeline was not rerun. Macro associations are not causal effects, and joint-feature results cannot establish which indicator helped without ablations.

The full-data comparison completed on 28 November 2026 as run `20261128T063047Z_378d95e8`, derived from `20261128T054046Z_bb7e304e`:

| Development origin | Scored rows per model | B2 WAPE | M1 WAPE | M1F WAPE | M1F bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| December 2022 | 43,132 | 36.01% | 35.00% | 35.28% | −15.32% |
| August 2023 | 44,315 | 33.29% | 33.59% | 33.20% | −12.30% |

M1F's pooled WAPE is 34.20%, versus M1's 34.27% (0.18% relative improvement), but pooled bias worsens from −13.07% to −13.75% and the early fold deteriorates. This is mixed evidence; M1F is retained as a candidate without promotion. These overlapping development folds are not independent trials. The active B1 forecast remains unchanged.

The comparison took 238.64 seconds, including 74.92 seconds for the two selector-plus-refit stages, which selected 93 and 72 iterations. This timing reuses saved M1 examples and does not include rebuilding the original pipeline. Both original M1 inference checks and both M1F save/reload checks had zero maximum prediction difference. All 59 derived artifacts and the 58,219-row submission passed validation. Original B1/B2/M1 predictions and submission bytes were preserved; pinned API checks returned both M1F folds, all 38 horizon slices, empty-filter results and the identical submission download. All 45 tests pass, with two dependency deprecation warnings.

### Expert anomaly and driver register

The continuation audit corrected this backend under detector policy v2. Earlier local bundles are retained for audit but rejected by the API because they included locked-period inventory and used incomplete scope/missing-value handling. Run `celeris detect` again to create a new, separate bundle. Existing forecasts and submissions are unchanged.

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli detect
& ./.venv/Scripts/python.exe -m celeris.cli detect --run-id 20261128T054046Z_bb7e304e
```

`celeris detect` reads the saved analytical tables, verifies their hashes, and writes a separately versioned bundle under `outputs/anomalies/<run_id>/<detection_id>/`: `anomaly_register.parquet`, `detector_summary.csv`, `driver_lag_stability.parquet`, `driver_event_effects.parquet`, `summary.json` and a hash manifest with the source run/artifact hashes, code hashes and detector policy. It never activates a run, touches the active pointer or alters the source run.

Every register row carries the source run, the observation window used, an anomaly id, detector, classification (`error`, `real_event` or `uncertain`), severity, confidence and typed evidence. Detector windows stop at March 2025, so months inside the locked April 2025–October 2026 evaluation period never enter. The eight detectors cover structural level breaks confirmed across consecutive windows, month-before-price-rise buying with a year-over-year excess, autocorrelation changes in the recent versus previous 12-month ordering cycle, observed customer/channel switches, suspected lost accounts after consecutive observed zero months (checked against stockouts, EOL and successor SKUs), master-versus-transaction lifecycle and mapping conflicts, supply constraints with the requested unit estimate, and holiday exposure against the same calendar month in prior unexposed years.

Driver tables report family and application (ICE/EV/Universal) lag associations after trailing-year level control, split into early and late windows, plus same-calendar event indices. These describe associations, not causal effects. Master and event publication vintages remain unavailable, so a conflict can be a late correction rather than a wrong transaction. Missing records never establish account loss; observed-zero signals remain uncertain. The paged `/api/anomalies`, `/api/anomalies/{anomaly_id}` and `/api/drivers` endpoints serve the bundle; they return 409 until `celeris detect` has produced one for the pinned run.

Version-2 bundles additionally save commercial finding membership, compact development-only driver inputs and `macro_associations.parquet`. All five API filters apply: register filters match historical assignments inside each finding's evidence window while preserving its full evidence population; driver filters recompute descriptive statistics on the selected observations. Pass `detection_id` to pin both listing and detail calls to the same immutable bundle. Source lineage and bundle hashes are verified. Non-finite evidence is JSON null.

`/api/drivers` labels `cohort_lags` as demand autocorrelation and reports actual macro associations separately. Macro analysis uses fixed calendar lags 1/2/3/6, observed-quality values, year-over-year indicator differences and log changes in matched-series shipment totals. Early/late windows report sample counts, support (at least 12 nonconstant pairs) and sign agreement; every lag is retained, without a best-lag search. Publication/revision vintages are unavailable. These retrospective saved-run diagnostics are not training or model-selection inputs, do not establish causality, and do not implement an EV transition model.

The local `docs/07-Implementation-Status.md` tracks detailed implementation progress; `docs/08-Continuation-Audit.md` records the handoff review. Step 11 is the still-unfinished expert forecast layer; step 12's evidence-reuse views and step 13's B1 scenario workflow are implemented. The quarterly distribution-shift no-go remains in force. Future calibrated uncertainty, macro-sensitive selected-model inference, procurement and final packaging remain open.

The Anomalies tab now exposes the expert register, detector/classification filters and shared evidence drawer. Macro drivers shows fixed-lag indicator associations by family or ICE/EV/Universal application, paired-month support and sign agreement, with separate demand-autocorrelation/event tables. The URL pins a detection ID alongside the forecast run; changing the forecast run clears that pin. No-bundle and empty-filter states are explicit. Lifecycle, Stockouts and Planner exceptions are also implemented below; the remaining expert forecast features are still open.

### Fixed M2 intermittent comparison

The launch-ramp support audit was predeclared in `config/launch_protocol.json`. It requires at least six measured predecessor months from a snapshot taken before successor launch and at least nine measured successor months in a fully matured first year, including coverage in each fixed age band. A transferable curve requires three distinct donor successor SKUs in the same family/application/size cohort, excluding the target SKU; multiple regions do not count as independent launches. The audit counts first-year targets only on the saved development populations. It does not fit a curve, estimate cannibalization, change forecasts or unlock evaluation labels. Passing support would require a separately declared candidate before fitting.

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli intermittent-benchmark --input 'student_data (6)ee1afb6.zip' --run-id 20261128T063047Z_378d95e8
```

Replace the example ID with your own baseline, M1 or M1F backtest run. The command verifies the source artifacts and archive, rebuilds both origin snapshots, and requires exact reproduction of the source prefixes, saved historical features, commercial populations and B1 predictions before evaluating M2. The committed protocol is checked by a semantic SHA-256; edited parameters are rejected. Future observations do not update the 19-month forecast. Unsupported history and inactive lifecycle rows retain explicit reasons, and all models share the original keys, measured labels and scoring masks.

Each invocation writes a new immutable bundle under `outputs/intermittent/<source_run_id>/<benchmark_id>/`. It includes inherited and M2 predictions, the 24-month input calendar with measured/suffix/use flags, terminal TSB states and support reasons, snapshot provenance, cohort metrics, comparisons with every inherited model, the frozen protocol and a hash manifest. `summary.json` reports both full-population metrics and the identical origin-selected rows where TSB actually applied, so fallback performance is not mistaken for TSB benefit. This is a development comparison bundle, not an active model run or an API/UI model selection. Source runs, B1/B2/M1/M1F, submission files and the active pointer remain unchanged. The remaining expert forecast features are still pending.

The 28 November 2026 comparison produced bundle `20261128T122731Z_0df09e6f` from M1F run `20261128T063047Z_378d95e8`. It retained 87,447 scored rows per model across the two overlapping folds. M2 pooled WAPE was **39.7207%**, versus B1 **39.7151%**, B2 **34.6044%**, M1 **34.2667%** and M1F **34.2038%**. Most M2 rows use the declared B1 fallback; this full-population result is not a pure TSB score.

| Origin | TSB-applied series | Scored TSB-applied rows | B1 WAPE on those rows | TSB WAPE on those rows | TSB bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| December 2022 | 23 | 394 | 38.61% | 38.34% | +17.27% |
| August 2023 | 39 | 692 | 37.13% | 37.98% | +1.86% |

The fixed candidate offers no consistent improvement and is **not promoted**. Its support rules were not relaxed after seeing the result. The bundle contains eight verified artifacts, 542,260 combined prediction rows, 5,708 series states, 136,992 calendar-input rows, 470 cohort metrics and 376 M2/reference comparisons. Preparation/evaluation took 94.40 seconds before bundle serialization. All 82 Python tests pass; the only warnings are the existing Starlette HTTPX and pandas/NumPy deprecations. Both protected source runs revalidate with 58,219 submission rows each, and all 105 original M1/M1F run/pointer files remain byte-identical. No locked evaluation, model activation or dependency change occurred. Local verification evidence is `outputs/m2-verification.json`.

### Lifecycle and predecessor launch support

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli launch-audit --input 'student_data (6)ee1afb6.zip' --run-id 20261128T054046Z_bb7e304e
```

The audit rebuilds both frozen origin snapshots and separate prelaunch snapshots, verifying saved source prefixes, historical features and commercial populations. It creates an immutable `outputs/launch_support/<run_id>/<audit_id>/` bundle with pair/region support, explicit monthly measured/missing flags, commercial evidence membership, snapshot provenance, the committed protocol and summary. Source run files and the active pointer are unchanged. The protocol hash is checked before execution; changing its thresholds requires a separately declared protocol.

Bundle `20261128T124334Z_5be2a0ea` contains six verified artifacts: 99 pair-region-origin support rows, 906 calendar inputs, 123 commercial membership rows and six snapshots. December 2022 has one eligible donor SKU and 40 scored first-year targets; August 2023 has two eligible donor SKUs and 26 such targets. Neither fold has any target supported by three other comparable donor SKUs. The result is **no-go for this transferable-ramp protocol**. No launch curve or cannibalization effect was fitted, no thresholds were relaxed, and baseline forecasts remain provisional. This does not prove that another separately declared protocol cannot work.

Demand Intelligence's Lifecycle tab now shows supplied launch/EOL timelines, nine predecessor links, three planned launches and three EOL dates in the forecast horizon. `/api/lifecycle` counts unique SKUs, supports all five commercial filters and links each mapped pair to its existing forecast. Launch and EOL months remain active. Commercial filters select matching history/test assignments; related SKUs are context rather than additions to counts. Static master publication vintages are unavailable, and lifecycle metadata is not evidence of a validated ramp.

`/api/launch-support` and `/api/launch-support/{support_id}` expose the support audit and its monthly evidence. The URL pins `launch_audit_id` alongside the run; changing the run clears the audit pin. All five filters match either member's origin-known assignment, while donor counts and the global decision retain the full declared cohort. The shared evidence drawer displays measured versus excluded calendar months and snapshot cutoffs. A missing audit produces an explicit state without hiding the lifecycle dates; planned test assignments do not fabricate historical commercial relationships.

Validation: 88 Python tests and 14 Edge/Playwright checks pass; TypeScript/production build passes. Both protected source runs validate with 58,219 submission rows each, and all 148 original run/pointer files remain byte-identical. Evidence is in `outputs/launch-verification.json`; desktop/mobile screenshots are `outputs/ui-lifecycle.png` and `outputs/ui-lifecycle-mobile.png`. Dependencies and lockfiles are unchanged. Calibrated intervals, cannibalization, future-event modelling and the other remaining expert features are still pending.

### Stockouts and supplied loss evidence

Demand Intelligence's Stockouts tab now reads `/api/stockouts` for the pinned run. It separates requested units, carried-in backlog, shipments, backorders and supplied lost units, with the balance `requested + carried = shipped + backordered + lost`. Requested units alone are new monthly demand. Fulfilled workload is calculated from summed shipments divided by summed requested-plus-carried units; it is not a mean of supplied percentages or the fulfillment rate of current-month requests.

The view stops at **March 2025**. All five filters use same-month canonical assignments, with family supplied by the master for inventory-only rows. Absent customer/channel assignments are not borrowed from later months. Coverage is matching inventory rows divided by canonical calendar rows, not the prevalence of stockouts. Missing inventory months retain unknown amounts; supplied zeros remain zeros. Inventory-only rows, shipment disagreements, balance failures and unresolved supply/quantity targets are reported separately. No latent losses are estimated and forecasts are unchanged.

Selecting a balance opens `/api/stockouts/{evidence_id}` in the shared evidence drawer, including the original inventory payload and source-row ordinal. Consumed source hashes are verified before serving analytical evidence, and filters apply to detail requests too. This is retrospective saved-run evidence that may include later revisions of development-period observations; it is not an origin-vintage training replay.

The active original M1 run exposes 5,421 supplied inventory rows across 75 development months, covering 5,421 of 188,262 canonical calendar rows (2.8795%). The other 182,841 calendar rows have unknown inventory coverage. Supplied totals are 216,487 requested, 2,918 carried, 132,038 shipped, 12,504 backordered and 74,863 lost units. All supplied balances reconcile; 47 rows disagree with cleaned sales shipments. These are partial-coverage totals, not estimated losses across the full population. Evidence: `outputs/stockouts-verification.json`; mobile screenshot: `outputs/ui-stockouts-mobile.png`. The production build and all 16 browser checks pass; protected run/pointer files remain byte-identical. No dependency or lockfile changes were needed.

The Stockouts checkpoint passed all **91 Python tests**, including development-period isolation, missing-versus-zero coverage, backlog arithmetic, same-month commercial scope, inventory-only records, source integrity and raw-evidence links. The remaining warnings are the existing dependency deprecations.

### Planner exceptions

Overview now has an expandable, paginated Planner exceptions worklist. `/api/exceptions` combines planned lifecycle dates, supplied historical stockout balances, dated quality-ledger findings and saved detector signals. All five commercial filters apply, and the URL retains category, severity, ranking, page, forecast run and detector bundle. Evidence actions open the existing drawer; planned dates link to the Lifecycle tab. The scope KPI counts evidence items before worklist filters, not unique SKUs or unresolved tasks.

Default ranking is high/review/info, then newest date and stable ID. Severity is a review heuristic, not a calibrated probability. Impact ranking requires `sort=impact&impact_unit=supplied_lost_units` or `backordered_units` and includes only positive supplied amounts in that unit. A monthly record containing both amounts remains one item and is eligible for either ranking. There is no combined loss/backlog total, monetary estimate or resolution workflow. One supply item combines its monthly flags; supply-constraint detector findings and matching shipment-disagreement ledger issues are suppressed to avoid repeating the same evidence. Other findings may overlap.

Supply and quality scope uses same-month assignments; signals use assignments inside their saved evidence window. These historical findings stop at **March 2025**, exclude undated ledger issues and retain retrospective-revision limitations. Planned lifecycle dates use supplied master metadata inside the forecast horizon and matching test assignments. Missing detector bundles leave other categories visible with explicit incomplete coverage; an explicitly pinned missing or invalid bundle fails rather than silently switching. Source and detector integrity checks apply. Missing evidence never means no risk.

On active run `20261128T054046Z_bb7e304e` with detector bundle `20261128T114544Z_6bbc61e4`, the unfiltered worklist has 36,222 distinct items: 28 lifecycle, 5,421 supply, 21,944 data-quality and 8,829 signal findings. These category counts are not additive impacts. Both protected M1/M1F runs still validate with 58,219 submission rows each; all 148 protected run/pointer files remain byte-identical. Verification is in `outputs/planner-verification.json`; the mobile screenshot is `outputs/ui-planner-mobile.png`.

Validation: **96 Python tests**, **19 Edge/Playwright checks**, and the TypeScript/production build pass. Tests cover all five filters, stable pagination, independent loss/backlog ranking, evidence links, detector pinning, partial coverage, locked-period isolation, source tampering and immutable runs. No dependencies or lockfiles changed. Step 12's four evidence-reuse views are implemented. Calibrated uncertainty, coherent paths, future-event modelling, reconciliation, scenarios and procurement remain pending. The failed launch-ramp protocol stays unsupported; M2 remains unpromoted and DishTS remains permanently on hold.

### Uncertainty support protocol

`config/uncertainty_protocol.json` predeclares a support audit before calibration. Only strictly earlier saved development forecasts can provide residuals at an outer origin. Labels must be rebuilt from loads available at that origin; finalized backtest actuals, later revisions and scoring masks cannot become calibration labels. Measured zero is valid; missing, estimated and inactive targets are excluded. Counts distinguish rows, series and prior origins rather than treating pooled rows as independent trials.

A series path requires all 19 eligible horizons at one prior origin. A joint path requires that same origin to cover every SKU-region in the current saved forecast population, without filling gaps or dropping unsupported series. No complete prior joint path means the saved backtests cannot supply this path construction. Passing this necessary support check would still require a separately predeclared calibration method and temporal validation; it does not establish coverage or authorize P90 procurement. This audit produces no quantiles, model changes, locked evaluation or activation.

The protocol was committed and pushed as `e60625c` before implementation and evaluation. Run the audit with:

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli uncertainty-audit --input 'student_data (6)ee1afb6.zip' --run-id 20261128T063047Z_378d95e8
```

Replace the example ID with your own saved development run. The command verifies the archive and source artifacts, reproduces each origin's source prefix, historical features and commercial forecast population, and validates complete matched 19-horizon model keys. It reads only saved forecast columns, excluding finalized actuals and scoring masks. Residual labels come from the reconstructed cutoff snapshot. Missing, ineligible, estimated, inactive and not-yet-mature targets retain explicit exclusion reasons; excluded values and residuals remain null.

Every invocation writes a new immutable bundle under `outputs/uncertainty_support/<run_id>/<audit_id>/` containing residual inputs, model/horizon support, series-path support, joint-path support, snapshot provenance, the protocol, summary and hash manifest. Model and prior-origin identities are retained. Marginal residual availability cannot establish a full path, and the joint population cannot be shrunk to manufacture support.

Full-data audit `20261128T140857Z_18eb4916` on the M1F comparison run includes B1, B2, M1 and M1F. December 2022 has no earlier saved forecast origin. At August 2023, each model has **15,982 eligible residuals across horizons 1–7**, all from the December 2022 forecast. Horizons 8–19 have no eligible cutoff-vintage labels. Neither cutoff has a complete 19-month series path or joint path. This rejects the declared construction from the existing saved backtests; it does not reject all uncertainty methods or turn marginal residual quantiles into calibrated intervals.

The seven artifacts contain 214,548 residual-input rows (63,928 eligible across four models), 152 horizon summaries, 11,292 series-path rows, four joint-path summaries and two snapshot records. All 148 protected run/pointer files remain byte-identical; both original M1/M1F submissions still validate with 58,219 rows. Evidence: `outputs/uncertainty-verification.json`. A separate future protocol must generate earlier out-of-time calibration forecasts and specify temporal validation, dependence handling and coverage criteria before fitting ranges or P90 paths. DishTS remains permanently excluded.

The audit tests exercise cutoff-vintage revisions, measured zeros, missing/estimated/inactive labels, forbidden final-truth reuse, whole-path support, population completeness, future/locked isolation, source reproduction, integrity failures and immutable outputs. The full-suite run also exposed and fixed launch-audit ordering within the same second: new IDs include microseconds, and latest-audit selection orders both new and legacy IDs chronologically. Existing bundles and explicit pins remain intact.

Validation: **109 Python tests pass** with only existing dependency deprecations. This backend step changes no UI, dependencies or lockfiles; the previous UI checkpoint remains 19 passing browser checks and a successful production build.

### Earlier B1 residual-bank protocol

`config/residual_bank_protocol.json` predeclares 12 quarterly forecast origins from March 2020 through December 2022. The unchanged B1 estimator generates all 19 horizons from each origin's independently rebuilt raw-load snapshot and then attaches only measured labels available at each frozen December-2022/August-2023 calibration cutoff. Earlier missing origins remain explicitly unavailable; later assignments or observations cannot backfill them. Both saved outer B1 forecasts must reproduce exactly before a bank can be published. The protocol was pushed as `f565126` before implementation or full-data generation.

This is model-specific uncertainty-data preparation, separate from the permanently held DishTS branch. Origin features, provenance, missingness and whole-path support are retained in a new immutable bundle. No intervals, normalized targets, uncertainty fit, coverage claim, model promotion or final evaluation are authorized by support counts. A later calibration candidate still requires a frozen split, dependence/pooling method and validation gates before evaluation.

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli residual-bank --input 'student_data (6)ee1afb6.zip' --run-id 20261128T054046Z_bb7e304e
```

The command accepts a saved development run containing B1, verifies its archive and artifacts, and reproduces both outer source prefixes, features, commercial keys, predictions and fallback reasons exactly. It never reads finalized outer actuals or scoring masks as calibration labels. Each invocation publishes a new `outputs/residual_banks/<source_run_id>/<bank_id>/` directory after all checks pass. Per-origin forecast, feature and master tables retain issuance context; residual inputs are partitioned by calibration cutoff. Additional tables report marginal-horizon, complete-series and complete-joint support, with snapshot provenance, protocol, summary and artifact hashes. Missing labels remain null; a complete series path never establishes a complete joint draw across the current population. B1 residuals cannot calibrate M1, M1F or M2 without their own forecasts.

Full-data bank `20261128T151940399127Z_248385b1`, attached to original M1 run `20261128T054046Z_bb7e304e`, contains all 12 declared earlier origins and the August-2023 reference. Its 47 verified artifacts include per-origin forecasts/features/master context, two residual partitions, horizon/series/joint support and provenance. Both saved outer B1 forecasts, including fallback reasons, reproduce exactly.

| Calibration cutoff | Eligible residual rows | Earlier origins represented | Supported horizons | Complete series-origin paths | Complete joint population paths |
| --- | ---: | ---: | ---: | ---: | ---: |
| December 2022 | 264,430 | 11 | 19 | 2,060 | 0 |
| August 2023 | 360,468 | 12 | 19 | 3,303 | 0 |

These overlapping rows are not independent observations. Complete series paths do not cover every series at a shared origin, so a later joint uncertainty candidate needs an explicit missing-component and dependence policy. No intervals are enabled by these counts. Validation: **120 Python tests pass**; all 148 protected run/pointer files remain byte-identical, and both original M1/M1F submissions revalidate at 58,219 rows. Verification: `outputs/residual-bank-verification.json`. No UI, dependency or lockfile changes were made; the previous UI checkpoint remains 22 passing browser checks and a successful production build.

### Saved B1 sensitivity scenarios

Forecast & Planning → What-if accepts a name, one inclusive future-month adjustment window per selected indicator, and additive deltas in index points, percentage points or days. All eight indicator names and numeric bounds are fixed; unknown units, nonfinite values, empty forecast scopes, unsupported baselines and out-of-horizon windows are rejected. Bounds are input guardrails, not calibrated economic limits. Baselines hold the latest observed value measured by cutoff-minus-one, at most three months old; supplied future macro values never enter this path. Publication/revision vintages remain unavailable.

The currently saved B1 forecasts have no macro inputs. Every permitted adjustment therefore preserves their exact continuous points, half-up rounded units, lifecycle zeros and estimated revenue. The saved adjusted macro path remains visible, with a zero-response explanation. No elasticity, causal effect, retraining, future uncertainty range or model promotion is inferred. Other selected models require their own frozen inference adapter before they can be used here.

`POST /api/scenarios` accepts `base_run_id`, `name`, `scope` (the five commercial filter arrays) and `adjustments` (`indicator`, `start_month`, `end_month`, `delta`, `unit`). It returns HTTP 202 with a server-generated `scenario_id` and status. `GET /api/scenarios/options?run_id=...` supplies bounds/baselines; `GET /api/scenarios?run_id=...` lists recent jobs. `GET /api/scenarios/{id}` polls queued/running/complete/failed/interrupted status; `/result` provides the saved summary, monthly comparison, macro paths and paginated leaf rows. `POST /api/scenarios/{id}/retry` creates a new job only for a failed/interrupted request with matching source and policy. Browser mutation requests enforce the same local origin; direct local API clients may omit browser origin headers.

`outputs/planning.sqlite` stores requests and normalized adjustments. One process lock and one background worker serialize execution outside short database transactions. Startup marks interrupted running jobs explicitly and resumes queued jobs. Exact run/scope/assumption/source/policy/implementation fingerprints reuse an existing queued/running/complete request, retaining its original name. Failed retries have distinct IDs. Each completed job atomically publishes hashed artifacts under `outputs/scenarios/{scenario_id}/`; all reads/exports verify original source and result integrity.

Form drafts persist across tabs for each run. Saved results pin `scenario_id` in the URL; changed global filters show a frozen-scope mismatch notice. Downloads offers `/api/scenarios/{id}/export-preview` and `/export`, with complete scenario forecast/macro CSVs, assumptions and metadata hashes. These exports retain the original scenario scope regardless of current filters, viewport or pagination, and are not official submissions.

Full-data zero-delta and PMI −3 scenarios each preserve **58,219 forecast rows** and **3,329,825.517159692 continuous units** exactly. PMI changes from the September-2026 baseline **52.1 to 49.1** across November 2026–May 2028; both forecast deltas remain zero. All **148 protected files** remain byte-identical, and both original submissions validate. Validation: **171 Python tests, 34 browser checks and production build pass**. Tests cover immutable/cached outputs, concurrent duplicate requests, process locking, restart/retry, missing inputs, units/bounds, same-origin writes, source tampering, frozen exports, draft persistence and mobile layout. Local evidence: `outputs/scenario-verification.json` and `outputs/ui-scenarios-mobile.png`. Dependencies and lockfiles are unchanged.

### Saved forecast event calendar

`celeris event-calendar --run-id <saved-run-id>` publishes an immutable evidence bundle under `outputs/event_calendars/<run-id>/`. It matches the supplied calendar against both original B1 development populations and the exact future test assignments. Only prediction columns are loaded from development backtests; finalized actuals, scoring masks and locked evaluation targets are not consumed.

Announcement availability requires an explicit `known_from` timestamp by the end of the issue month. An event start date does not establish when it became known. Customer-plus-region scopes are conjunctive, region lists are alternatives, day overlaps are inclusive, and open-ended events retain their unknown end date. Inactive lifecycle matches remain context only. Overlapping event matches are reported separately from distinct exposed forecast leaves; neither represents an estimated demand effect.

`GET /api/event-calendar` accepts all five filters, `population=forecast|2022-12|2023-08`, pagination and an optional `event_calendar_id` pin. Unavailable unpinned evidence is explicitly uncached; invalid pins and source/bundle tampering fail closed. `/api/event-calendar/export` requires the pin and returns all selected events and leaf matches as two CSVs plus policy, scope and source/content hashes, independently of pagination. The ZIP is reproducible for identical inputs.

Full-data evidence finds **14 / 12 / 10 matching events** at December 2022, August 2023 and the current forecast respectively. The future calendar has **12,096 event-leaf matches across 10,875 distinct forecast rows**. All supplied announcement dates are unknown, so **zero matches qualify as known-at-origin model inputs**. No event effect is fitted or applied and no forecast is changed; a declared availability policy and validated candidate are still required for event-sensitive inference.

Forecast's **Supplied event calendar** panel loads on demand (`events=show`), pins `event_calendar_id`, and switches between the saved future and development populations using `event_population`. Commercial filters recompute event counts and distinct matched leaves; pagination has its own URL state. Expand an event for its original description, conjunction scope, announcement date and lifecycle/input-availability counts. Downloads exports the pinned population and full current commercial selection. Run changes clear the bundle pin, while Back/Forward and navigation retain it. The timeline viewport does not trim event evidence.

### Rolling procurement arithmetic (internal, not activated)

`celeris.demand_paths.JointDemandPaths` checks an exact common leaf population for every equally weighted sample, finite nonnegative demand, month-start keys and structural lifecycle zeros. Sample IDs preserve dependence across both months and SKU-regions. Aggregation sums within each sample before taking the empirical inverse-CDF P90; monthly or SKU marginal P90s are never summed. These are structural checks, not statistical validation.

`celeris.procurement_engine.simulate_procurement` implements the rolling finished-goods policy against explicit paths and complete inventory assumptions. It receives goods at the beginning of their due month, clears backlog, reviews every R months, nets the L+R window target against stock and receipts due within that window, rounds orders up to lot size, and schedules them at decision+L. Zero-lead receipts arrive immediately. Continuous point demand advances balances once per month, including nonreview months. Shortages remain explicit backlog; receipts beyond the window cannot cover it. Incomplete calendars, partial commercial slices, source/path mismatches and unknown assumptions reject the simulation.

The engine is internal and always labels results `unvalidated_simulation`, with `planning_available=false`. No API accepts caller-provided paths or a self-declared validation flag. Production procurement remains blocked until a separately predeclared future path provider passes validation and integration; this arithmetic checkpoint does not complete step 14. No purchase costs, raw materials, achieved service level or model promotion are inferred. Hand-calculated fixtures and conservation checks cover timing, dependence, rounding, lifecycle and horizon boundaries.

### Procurement assumptions and readiness

Forecast & Planning → Procurement now saves a readiness review against the baseline run. Enter a decision range and optional per-SKU-region beginning on-hand, existing backlog, lead time, review period, lot size and scheduled receipts, with a user-supplied provenance label. Blank inputs remain unknown; explicit zeros are retained. An unknown receipt schedule differs from a confirmed empty schedule. No current inventory or purchasing cost is inferred from historical shipment/backlog flows. Drafts persist across tabs; entries outside the current selection remain local and are excluded from that review.

Each review freezes all selected forecast rows and input assumptions. A customer/channel slice that omits part of a SKU-region cannot use whole-series inventory. At every R-month review, the calendar check requires demand from the decision month through `decision + L + R - 1`; the earliest new receipt is `decision + L`. Missing months and beyond-horizon windows are explicit, and their point totals remain null. Complete point totals are descriptive references only. Existing receipts retain their original due dates; past-due entries require an explicit correction, and beyond-horizon receipts remain flagged. Repeated window receipt counts do not simulate or net an inventory balance.

**Procurement planning remains blocked:** no validated future joint demand path provider is enabled. Gross P90 and net order quantities stay null even when all input/calendar checks pass. Development marginal bounds cannot supply protection-window P90, and no purchase cost, order release, achieved service level or scenario-based plan is claimed.

`GET /api/procurement/options` uses the five commercial filters to list eligible relationships and forecast bounds. `POST /api/procurement/reviews` accepts `base_run_id`, `name`, `scope`, `start_month`, `end_month` and optional `assumptions[]`; it returns HTTP 201 with a complete assessment and a server-generated `review_id`. Each assumption identifies `sku_id`, `region`, `provenance`, nullable `on_hand`, `backlog`, `lead_time_months`, `review_period_months`, `lot_size`, and nullable `receipts` (`month`, `units`). The assessment is lightweight and synchronous; it is not a queued procurement plan. `GET /api/procurement/reviews?run_id=...` lists recent reviews. `/api/procurement/reviews/{id}` and `/export` reload the verified snapshot and download its complete JSON report.

Atomic bundles under `outputs/procurement_reviews/{review_id}/` contain the report, exact input scope, calendar checks, source/policy/implementation hashes and manifest. Saved reviews use `procurement_review_id` URL pins; changed filters show a mismatch notice, while deliberate run changes clear the pin. The Downloads drawer exports the full frozen review regardless of current filters or visible pages. Saved source/artifact and content lineage are verified; original runs and submissions remain untouched.

Full-data review covers **58,219 forecast rows across 3,068 SKU-region relationships**, all correctly missing inventory assumptions. An explicitly labelled test fixture for PMP-001/India with lead time two and monthly reviews yields **19 windows, with the final two incomplete**; the last requires June/July 2028 beyond the saved horizon. No planning quantities are produced. Validation: **189 Python tests, 37 browser checks and the production build pass**. All **148 protected files** remain byte-identical; both original submissions validate. Evidence: `outputs/procurement-verification.json`; mobile screenshot: `outputs/ui-procurement-mobile.png`. Dependencies and lockfiles are unchanged. Validated joint paths and the actual rolling P90/net-order engine remain unfinished.

### Marginal interval candidate protocol

`config/interval_protocol.json` freezes one B1 absolute-error interval candidate before fitting or evaluation. At each December-2022/August-2023 origin it uses only the matching earlier-origin bank's cutoff-vintage labels. Pooling is by family and exact horizon, with a global same-horizon fallback; support requires 100 rows, 20 series and five prior origins. Each prior origin receives equal total weight. The weighted 80th percentile absolute error supplies a symmetric radius around the unchanged B1 point, with a zero lower bound and structural lifecycle zeros. Unsupported rows retain null bounds. This does not transform forecast targets or reopen the held DishTS branch.

The original outer scoring populations evaluate coverage, width and interval score. Gates require full interval availability, 75–90% coverage in each origin, total width divided by actual demand no greater than 2, and at least 65% coverage in supported horizon/family/region/actual-basis cohorts. These are predeclared engineering screens, not statistical guarantees. Overlapping windows remain dependent despite equal-origin weighting. Endpoints are not labelled P10/P90; point forecasts are not relabelled medians. A pass or rejection is retained without automatic activation, aggregate uncertainty, P90 procurement or locked evaluation.

The protocol was pushed as `a0bd508` before implementation or evaluation. Run the fixed comparison against an explicit compatible residual-bank ID:

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli interval-benchmark --run-id 20261128T054046Z_bb7e304e --bank-id 20261128T151940399127Z_248385b1
```

The CLI checks bank/source lineage, registered artifact hashes, the frozen bank protocol and exact outer B1 forecast reproduction. It fits both cutoff partitions using prediction-only inputs before reading finalized development truth for evaluation. Each invocation writes a separate `outputs/interval_comparisons/<source_run_id>/<comparison_id>/` bundle with fitted pool support/radii, all original B1 forecast rows and unchanged labels/masks, interval metrics, gate decisions, protocol, summary and hash manifest. Unsupported active intervals remain null; inactive lifecycle forecasts retain structural zero bounds. The source bank, original runs and active pointer remain unchanged.

The full-data candidate supplies bounds for **108,452 development forecast rows** and passes **76 frozen checks**. December 2022 covers **38,173 / 43,132 scored labels (88.50%)**, with mean width **75.67 units** and width/actual ratio **1.4083**. August 2023 covers **39,191 / 44,315 (88.44%)**, with mean width **75.07 units** and ratio **1.3390**. Pooled coverage is **88.47%** over overlapping folds and is descriptive only. Both folds exceed the nominal 80% coverage: these are conservative empirical results, not evidence of exact 80% calibration or distribution-free coverage. The candidate remains inactive; model-specific earlier forecasts and validation would be required for M1/M1F/M2. Joint-path dependence and aggregate ranges require a separate declared method.

Accuracy's **B1 interval validation** panel loads on demand with `intervals=show`. Its `interval_comparison_id` URL pin survives navigation and is cleared on deliberate run changes. The Accuracy origin/group controls and all five commercial filters recompute coverage and width on selected original scored rows. The panel's global pass/rejection and full-cohort metrics retain the complete population. B1 evidence is independent of the point-model selector; selecting M1 does not apply B1 ranges to it. The paginated saved bounds retain missing intervals, original actuals/masks and lifecycle reasons. Current forecast ranges remain unavailable.

`GET /api/intervals` serves this read-only evidence, accepting `interval_comparison_id`, a frozen development `origin`, `group_by=overall|horizon|family|region|actual_basis`, and pagination. An absent unpinned comparison returns an explicit unavailable state; invalid explicit pins and integrity failures fail closed. Source/comparison hashes, bank-manifest lineage and the frozen protocol are checked. Initial active-run bootstrap retains explicit deep-link evidence pins instead of silently replacing them.

Downloads adds `interval_predictions` and `interval_metrics` CSV/metadata ZIPs, with matching preview routes and `scope=current_filters`. Links pin the comparison returned by the preview. Metrics are recomputed across all matching pages; empty selections retain headers. Metadata includes the full frozen policy, original run hashes, comparison hashes and unchanged global gate decision. Coverage uses all original scored rows as its denominator, counting unsupported scored rows as uncovered; `coverage_on_available`, width and interval score separately describe available bounds. The official submission remains unchanged.

### Whole-residual B1 joint-path comparison

Protocol `config/joint_path_protocol.json` was committed and pushed as `bb85a14` before implementation or evaluation. Candidate `B1_PATH19` resamples complete 19-month signed B1 residual vectors from the matching cutoff-vintage bank. A missing, immature, estimated or lifecycle-excluded component disqualifies the entire donor. Each historical origin needs 20 complete donor series; at least five supported origins are required. Each gets 32 equally weighted samples. Within each sample all target series share that historical origin; each target independently draws one family donor (20-series minimum), otherwise a global donor from the same origin, and retains its entire time vector. Stable identity-based PCG64 seeds make draws independent of input order and other target membership. Donor pooling and conditional independence are assumptions; residual dependence between different series within one origin is not retained.

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli joint-path-benchmark --run-id 20261128T054046Z_bb7e304e --bank-id 20261128T151940399127Z_248385b1
```

Samples add residuals to unchanged B1 points, clip below zero and preserve every lifecycle zero. P10/sample-P50/P90 use the empirical inverse CDF. B1 points are not relabelled medians. Window and aggregate quantiles sum within samples first. This follows the sample-wise coherence principle described in [Forecasting: Principles and Practice](https://otexts.com/fpp3/hierarchical-forecasting.html#reconciled-distributional-forecasts); the donor construction and validation gates are project-specific. Both folds' samples are fixed before finalized outer truth is read. All original scoring rows/masks remain intact. Rolling windows of 1/3/6/12/19 months require every component's original measured scoring label; full total/family/region group-months do too. Scored-component aggregates are separate descriptive diagnostics and cannot pass full-population gates. Missing labels never become zero.

Each invocation saves an immutable `outputs/joint_path_comparisons/<run_id>/<comparison_id>/` bundle: donor catalogue, pool support, sample provenance, demand and donor-index NPZ matrices, original forecast/label/mask rows with quantiles, complete window/aggregate evidence, metrics, gate decisions, policy and hashes. Matrix columns use the fold's `path_row_index`; donor-index columns use its `series_index`, and sample IDs refer to `path_sample`. Arrays load with `allow_pickle=False`. The command never reads the raw archive, fits a point model, activates a run or enables future ranges/procurement.

**Result: rejected.** Bundle `20261128T195310802345Z_5ba32819` contains 13 verified artifacts and all 108,452 original B1 development forecast rows. December 2022 uses 2,060 complete donors across five origins and 160 samples; August 2023 uses 3,303 donors across eight origins and 256 samples. Marginal 80% coverage is 82.77% and 86.95%, respectively. All declared SKU-region window checks pass, with inclusive P90 coverage ranging from 93.80% to 97.48%. However, neither fold contains any fully measured total/family/region group-month: **18 of 126 gates fail** because full-population aggregate support/coverage/width cannot be established. Partial observed totals are not evidence for missing demand. No thresholds are relaxed and no replacement candidate is selected from these outcomes. Production joint paths, aggregate ranges and procurement remain unavailable.

Validation: **273 Python tests pass**, including whole-path provenance, equal-origin mass, order invariance, lifecycle/clipping, missing components, quantile dependence, original truth preservation and a truth-read barrier. All 148 protected run/pointer files remain unchanged; both original submissions still validate at 58,219 rows. Evidence: `outputs/joint-path-verification.json`. Dependencies and lockfiles are unchanged; DishTS remains excluded.

Accuracy's **B1 joint-path validation** panel loads this saved experiment on demand, independently of the point-model selector. `joint_path_comparison_id` pins the immutable comparison in the URL; navigation and explicit deep-link pages retain it, while deliberate run changes clear dependent pins/pages. The shared origin/group controls recompute selected marginal metrics on original scored labels. Rolling-window controls show saved sample P10/P50/P90, original B1 point sums, measured truth availability, coverage and pinball loss. Every window component must satisfy all five commercial filters; changing a monthly customer/channel cannot silently include an out-of-scope component. The full-population rejection, failed gates and full versus scored-component aggregate diagnostics stay separately labelled and unaffected by filters. Empty scopes never remove that rejection.

`GET /api/joint-paths` accepts the five filters, `joint_path_comparison_id`, frozen development `origin`, marginal `group_by`, `view=predictions|windows`, `window_length=1|3|6|12|19` and pagination. Unpinned missing evidence returns an explicit uncached unavailable state; explicit missing/invalid pins, source/bank lineage errors, artifact tampering and altered activation claims fail closed. Source predictions/labels/masks are checked for exact equality. The API reads saved evidence only and never returns production sample paths or accepts a validation flag.

Downloads offers `joint_path_predictions`, `joint_path_windows`, `joint_path_metrics` and `joint_path_window_metrics` through the shared preview/export routes with `scope=current_filters`. ZIPs include all matching rows regardless of the displayed page, header-only CSVs for empty scopes, exact CSV/source/bundle hashes, frozen protocol and the unchanged global decision. Links pin the comparison returned by the preview. India/August-2023 verification exports contain 9,234 prediction rows, 6,804 six-month windows, 19 horizon-metric rows and one six-month window-metric row; the actual browser download's hash and provenance match. Evidence: `outputs/joint-path-evidence-verification.json`; mobile screenshot: `outputs/ui-joint-path-mobile.png`.

Evidence-access validation: **277 Python tests, 47 full-suite browser checks and the production build pass**. Tests cover scoped metrics and whole-window membership, frozen global decisions, empty selections, invalid pins/lineage/tampering, lazy loading, original-model separation, pagination, Back/Forward, export focus return, mobile layout and deliberate run-change resets. Both original submissions still validate at 58,219 rows; all 148 protected files and the residual bank/comparison remain byte-identical. No production provider, procurement activation or locked evaluation is introduced.

### Bottom-up point reconciliation

Forecast now includes **Reconciled point totals** for total, business unit, family, SKU, region, family/region, channel, customer and region/channel. The product path is SKU within family within business unit, using the saved test row's assignments. Commercial dimensions remain attributes of each monthly leaf; they never create additional forecast rows. All five filters apply before aggregation. Groupings are alternative views and must not be added together.

Continuous point totals and sums of already-rounded leaf units are separate, with the rounding difference shown explicitly. A parent revenue estimate is null if any contributing leaf has unknown revenue. Null assignments form explicit unassigned groups. Exact test indices and keys, source hashes, finite nonnegative values, half-up leaf rounding and product-path consistency are checked before aggregation. Each grouping must reproduce monthly leaf counts, continuous totals within floating-point tolerance, integer totals and revenue coverage. Forecast values and inherited lifecycle zeros are unchanged; these are point totals, not aggregate medians or uncertainty quantiles.

`GET /api/reconciliation?level=family` returns stable paged monthly totals and full-selection summary/provenance. `level` accepts `total|business_unit|family|sku|region|family_region|channel|customer|region_channel`. The global Downloads drawer exports all matching groups as a CSV/metadata ZIP via `/api/export/reconciliation?scope=current_filters&level=family`, with a matching preview route. Timeline viewports and displayed pages do not restrict these exports. The official submission remains complete and unchanged.

To persist an independently versioned full-population bundle:

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli reconcile --run-id 20261128T054046Z_bb7e304e
```

Each invocation publishes `outputs/reconciliations/<source_run_id>/<reconciliation_id>/` with leaf membership, point aggregates, coherence checks, summary/policy and a hash manifest. Only saved forecasts and test assignments are consumed; no historical targets or backtest truth are read. The source run and active pointer stay unchanged. This deterministic point aggregation needs no fitted reconciliation model. Aggregate ranges still require validated joint paths.

The original full-data B1 submission's 58,219 leaves yield **13,202 aggregate rows** and **171 passing monthly checks** across nine groupings. Its continuous total is **3,329,825.517159692 units**, versus **3,330,275 exported leaf units**. These remain the provisional B1 forecasts; this feature does not promote M1/M1F/M2, open the locked evaluation or authorize P90 procurement.

### Timeline month ranges

Overview, Demand Explorer and Forecast share inclusive month controls. `start_month=YYYY-MM&end_month=YYYY-MM` pins a custom viewport in the URL; workspace navigation, drawers and Back/Forward retain it. Reset restores the prior recent/full-history preset. Recent means the last 24 calendar months through the saved run cutoff plus the full forecast horizon, independent of the commercial selection's density. `/api/overview` supplies the saved calendar bounds in `timeline`.

The chart and its accessible table retain intervening calendar months with unknown values. The Explorer observation-state strip follows the same window and marks absent saved rows as unknown. Custom ranges also constrain flagged-month charts. Invalid or disjoint windows remain explicit; the app does not silently move dates. The forecast marker stays at the actual forecast start, even when only later forecast months are selected. History-only views intersect the selected window with the saved history bounds.

These are viewport controls. Headline totals, mix panels, seasonal profiles, detail registers, accuracy populations and exports retain their stated scopes; the Downloads drawer explains this distinction when a custom window is active. No forecast, model, scoring mask, saved run or official submission is changed. This does not unlock final evaluation or calibrate uncertainty.

### Filtered analytical downloads

The shared Downloads drawer now offers six exports for the current selection: analytical forecast, development cleaned history, development predictions, development metrics, dated quality issues and expert anomaly findings. Each ZIP contains a CSV and `metadata.json` with the run, applied commercial/view filters, row count, columns, CSV SHA-256 and consumed source hashes. The preview shows the row count and scope before downloading. Every matching row is included regardless of the displayed page. Empty selections produce a header-only CSV plus metadata. Raw numeric precision, missing values, measured zeros and quoted/multiline evidence text are retained; monthly dates use `YYYY-MM`.

`GET /api/export-preview/{kind}` previews a selection. `GET /api/export/{kind}?scope=current_filters` downloads its ZIP. Allowlisted kinds are `forecast`, `cleaned_history`, `backtest_predictions`, `metrics`, `quality_issues` and `expert_anomalies`. Both routes accept the five multi-select filters and `run_id`. Predictions/metrics additionally accept `model_id` and a frozen development `origin`; metrics accepts `group_by=overall|horizon|family|region|actual_basis`. Metrics are recomputed from additive totals on the selected predictions and their original scoring masks; undefined zero-denominator ratios remain blank. Expert exports accept `detection_id`, `detector` and `classification`, preserving the finding's full evidence population after membership filtering. Download links pin the exact run and detector bundle returned by the preview.

Filtered history, quality and expert exports stop at March 2025 and use saved retrospective evidence, which can contain later revisions. Quality exports omit undated issues and require same-month canonical assignments when commercially filtered. Forecast exports join the exact saved test indices/keys, preserve test order and distinguish continuous points from rounded integer units. They include the saved forecast/price basis and assumptions. Missing source artifacts or integrity failures produce explicit errors; unavailable uncertainty is never fabricated.

Existing full-artifact downloads retain their default `scope=full_run` behavior. **Submission downloads always return the complete original CSV**, even when `scope=current_filters` and unmatched filters are supplied. The drawer labels full saved artifacts separately. This step changes no saved source files or active pointer, and produces packages in memory without writing into immutable runs.

Validation: **115 Python tests**, **22 Edge/Playwright checks** and the production build pass. Full-data India exports contain 9,816 forecast rows, 34,179 development history rows, 9,234 B1 August-2023 predictions, one overall metric row, 10,590 dated quality issues and 992 supply-constraint findings. Each package hash and preview count agrees; metrics match the accuracy API, forecast values match saved points exactly, and a browser-downloaded 19-row SKU selection was inspected. All 148 protected run/pointer files remain byte-identical; both M1/M1F submissions validate at 58,219 rows. Evidence: `outputs/exports-verification.json`; screenshot: `outputs/ui-exports-mobile.png`. Dependencies and lockfiles are unchanged. Scenario/procurement exports await their respective engines; calibrated intervals and final evaluation remain pending, with DishTS permanently on hold.
## Explicit evidence in provisional packages

`package-run --evidence KIND/ID` includes an exact separately saved evidence bundle; repeat the flag for additional selections. Supported kinds are `anomalies`, `diagnostics`, `event_calendars`, `intermittent`, `interval_comparisons`, `joint_path_comparisons`, `launch_support`, `reconciliations`, `residual_banks` and `uncertainty_support`. Each selection must belong to the packaged run. Interval and joint-path comparisons automatically include their exact residual bank. There is no implicit newest-bundle selection.

The extended package records every selected manifest and registered artifact, checks source-run and dependency hashes, and restores their original paths and bytes. Missing dependencies, unsafe paths, duplicate registrations, mismatched lineage and unregistered payloads fail closed. Unselected bundles remain unavailable. Existing run-only packages remain supported. This is archival integrity verification: historical target tables are not decoded, and statistical validity/current API policy compatibility remain the responsibility of the evidence consumers. Original rejection decisions and provisional release limitations remain unchanged.

`--evidence scenarios/ID` and `--evidence procurement_reviews/ID` additionally preserve selected completed scenario results and saved inventory-readiness assumptions. Scenario jobs are exported from one read-only SQLite transaction, including committed WAL records, to `outputs/planning_snapshot.json`. Only selected completed jobs and their failed/interrupted retry ancestors are included. Requests, adjustment rows, result hashes, fingerprints and retry lineage must agree. Restoration creates a new `planning.sqlite` from that validated snapshot before publishing the new directory. The live database, queued/running jobs, worker locks, unrelated jobs and browser-local drafts are excluded. Procurement reviews remain blocked; packaging never enables P90 planning. These packages use format v3; v1 run-only and v2 evidence packages remain readable.

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli package-run --run-id RUN_ID --destination outputs/packages/review.zip --evidence joint_path_comparisons/COMPARISON_ID --evidence scenarios/SCENARIO_ID --evidence procurement_reviews/REVIEW_ID
& ./.venv/Scripts/python.exe -m celeris.cli verify-package outputs/packages/review.zip
& ./.venv/Scripts/python.exe -m celeris.cli restore-package outputs/packages/review.zip --destination outputs/rehearsals/review
```

**Evidence/planning rehearsal, 29 November 2026:** `outputs/packages/b1-evidence-planning.zip` pins source `5f58292` and original B1 run `20261128T054046Z_bb7e304e`. It contains 286 hashed payload files and 12 bundles: verified anomalies, diagnostics, launch support, events, marginal intervals, rejected joint paths, their required residual bank, point reconciliation, two completed full-run scenarios and two blocked procurement reviews. ZIP SHA-256: `80a5eccf9aac731f437438444817b3ab46fe59cb3c1ec2313d5822b544deba08`. All payload hashes match after restoration; both saved scenarios retain 58,219 rows and zero point response. The restored API preserves the rejected path decision, blocked procurement and exact complete submission download even with unmatched filters. The older v1 package still verifies.

Validation: **300 Python tests, 77 focused package/scenario/procurement checks, production UI build, 15 restored API checks, six existing evidence browser tests and nine saved-record/layout browser checks pass**. The browser checks cover all four workspaces, local fonts, saved scenario/review download pins and 1440/1023/390 px layouts without JavaScript errors. All 384 protected source files, including all 148 original run/pointer files, remain byte-identical; both original 58,219-row submissions validate. This rehearsal imports the restored Python source using the existing Python 3.12 environment and existing locked UI dependencies; it is not a new dependency-installation or final-evaluation rehearsal. Evidence: `outputs/package-evidence-verification.json`; screenshot: `outputs/rehearsals/ui-evidence-package-mobile.png`. Dependencies and lockfiles are unchanged. Final champion policy, locked evaluation/refit, validated production paths and full release acceptance remain open.


## Frozen B2 point policy and one-time final evaluation

`config/final_policy.json` fixes the selected point model before holdout access. B2 is an explicit development-only accuracy/bias tradeoff, not a claim that it minimizes development WAPE: its pooled WAPE/bias are 34.60%/-5.30%, versus M1F's 34.20%/-13.75%. Original B1/B2/M1/M1F/M2 comparisons remain unchanged. This decision is made after development analysis; the evaluation protocol is frozen before the locked April 2025?October 2026 targets are scored.

The CLI requires clean committed implementation, the exact policy, original archive and pinned source/benchmark hashes. `freeze-final-policy` verifies matched development populations and saves the decision and source fingerprints. `evaluate-final` rebuilds the March 2025 load-as-of snapshot and persists the complete 19-horizon B2 prediction set before accessing the truth snapshot. An exclusive archive-scoped receipt prevents concurrent or repeated scoring. A successful repeat only verifies the saved evidence. Failure after the receipt is retained and cannot be retried automatically. Final metrics use original measured-label rules and report unknown relationships and unscored rows; no retuning, bias correction or selection follows from the holdout.

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli freeze-final-policy
& ./.venv/Scripts/python.exe -m celeris.cli evaluate-final --input "student_data (6)ee1afb6.zip"
& ./.venv/Scripts/python.exe -m celeris.cli refit-final --input "student_data (6)ee1afb6.zip"
```

`refit-final` requires completed evaluation evidence and publishes an **inactive** versioned B2 run using data available before November 2026, exact original test keys and half-up rounding. Fitting history/master/provenance, frozen policy, selection decision and final evaluation are separately registered artifacts. Inherited development comparisons and retrospective historical tables stay identifiable; they do not become fitting inputs. The original runs and active pointer are preserved. Repeating a successful refit verifies and returns the same saved run.

This completes the point-policy execution path, not full Gate C/D acceptance. B2 has no macro response. B1 marginal intervals cannot transfer to B2; rejected B1 joint paths remain rejected. Production P90 procurement, validated launch/cannibalization effects and event effects remain unavailable. DishTS remains permanently excluded. Package commands still produce provisional checkpoints and cannot claim a complete final release.


The actual one-time evaluation and refit completed under frozen source `4ff1550`. The new inactive run is `20261129T040947597515Z_8310f9cb`; its exact 58,219-row submission validates. Open `/planning?run_id=20261129T040947597515Z_8310f9cb&tab=accuracy` to inspect the saved holdout separately from the unchanged development comparisons. The March 2025 holdout retains 57,931 predictions, scores 47,134 measured labels, and reports WAPE **31.7940054%**, bias **+3.6803196%**, MAE **17.2607911**. There are 10,797 unscored prediction rows and 309 eligible labels from relationships unknown at origin. The result did not change the selected model or policy.

`GET /api/final-evaluation` verifies the portable pre-truth evidence, policy, receipts, original predictions and summary before serving filtered metrics and paged rows. The five commercial filters affect descriptive selection only; global results and capability blocks stay fixed. `final_predictions` and `final_metrics` analytical exports retain every matching row, exact hashes, the policy and full-population result. Original development exports remain development-only. Saved B2 scenarios preserve exact point/integer values under macro changes and report zero response; B1 scenarios remain readable. Overview and timeline labels follow the saved model.

The user confirmed that no additional event announcement or complete aggregate-demand data are available and requested visible validation blocks. This checkpoint leaves production P90 and unsupported effects unavailable. It does not claim full Gate C/D acceptance or change the original active pointer.


Frozen point runs use package format v4. The package retains the completed policy/evaluation/refit status and all capability blocks, includes the registered `final_evidence.zip`, and supports explicitly selected evidence, completed scenarios and blocked procurement reviews. Verification checks the archived final prediction/receipt lineage and summary as well as the complete submission contract. Restoration exposes saved final metrics without opening raw inputs or executing inference. V1/v2/v3 provisional packages remain supported; no format can assert a complete final release while advanced capabilities remain blocked.


**Reviewed catalogue correction:** run `20261129T043541205395Z_433b6a61` is an immutable metadata-only revision of the initial refit `20261129T040947597515Z_8310f9cb`. The first refit retained inherited B1/B2 model records but replaced their referenced baseline table. The revision restores the exact inherited baseline comparison and explicitly labels model-record provenance. It preserves the initial refit's forecast values, submission bytes, fitting inputs and final-evidence archive exactly; no fit or holdout execution is repeated. `refit-final` now verifies and returns this corrected catalogue on subsequent calls.

Verification: all **400 protected original files** remain byte-identical; both original runs and both new catalogues validate 58,219 submission rows. Inherited baseline/development tables match the source exactly, and successful evaluation/refit commands verify saved evidence without opening raw inputs. The 318-test full Python suite passes; subsequent focused event and catalogue suites pass 18 and 9 tests, respectively. The full browser run passes 49 checks; its first interval load exceeded an existing 5-second wait, then all seven affected checks pass with an explicit 15-second readiness wait and unchanged focus assertions. Three additional checks pass against the corrected run. The production UI build passes. Evidence: `outputs/finalization-verification.json`; screenshot: `outputs/ui-final-evaluation-mobile.png`. Commits use the configured user identity without assistant attribution.


Frozen execution hashes intentionally require exact source bytes, including line endings. A Git export can change LF/CRLF while leaving serving behavior intact; this does not authorize another evaluation or refit. Portable packages serve the saved evidence without requiring the original executable checkout. Synthetic finalization tests pin their own fixture source bytes so they run in either checkout, and explicitly verify that changing bytes still fails the execution freeze.


**Frozen point-package rehearsal, 29 November 2026:** `outputs/packages/b2-frozen-point-review-v2.zip` pins source `710a06d` and reviewed B2 run `20261129T043541205395Z_433b6a61`. The v4 package contains 232 hashed payload files and five selected bundles: descriptive anomalies/drivers, event calendar, point reconciliation, a completed full-population PMI scenario and a blocked procurement review. Its SHA-256 is `aae876c576d6b28228cc8a8c7a922b6f12b90ffb99282db03320ebd030cffab1`. The registered final evidence archive includes the exact pre-truth prediction set, fitting snapshot, frozen policy, access receipt and saved holdout result.

Restoration into a new directory preserves every payload hash and validates the exact 58,219-row submission. Seventeen restored API checks and eleven browser checks pass, including all four workspaces, local fonts, final metrics/exports, focus return, saved scenario/review records, event evidence and 1440/1023/390 px layouts with no JavaScript errors. The actual browser download contains 19 India horizon metrics with correct CSV hash, unchanged full-population results and capability blocks. The scenario retains all 58,219 B2 rows with zero point response; procurement remains blocked. Legacy v1 and v3 packages still verify. All 400 protected original files remain byte-identical.

The rehearsal explicitly imports restored source with the existing Python 3.12 environment and builds using existing locked UI dependencies; it is not a fresh dependency-installation test. Git export converts some source/lockfile line endings but changes no dependency contents; the frozen policy's bytes are identical. The first candidate package's synthetic fixture mismatch was corrected in `710a06d` without weakening real execution hashes. The first package, every run and the one-time holdout remain unchanged. **All 322 Python tests pass against the restored source** (376.40 seconds; existing dependency deprecation warnings only). All 100 packaged source run/evidence artifacts remain unchanged as well as the 400 protected original files. Evidence: `outputs/final-package-v2-verification.json`; screenshot: `outputs/rehearsals/ui-final-package-mobile.png`.

```powershell
& ./.venv/Scripts/python.exe -m celeris.cli verify-package outputs/packages/b2-frozen-point-review-v2.zip
& ./.venv/Scripts/python.exe -m celeris.cli restore-package outputs/packages/b2-frozen-point-review-v2.zip --destination outputs/rehearsals/b2-review-new
```

The point-forecast deliverable and saved evidence workflow are complete. Full Gate C/D remain unclaimed: the user confirmed no additional data are available and requested visible validation blocks for unsupported production P90, event effects, launch/cannibalization and B2 uncertainty. DishTS remains permanently excluded. The source workspace retains its original active B1 pointer; opening the reviewed run explicitly or restoring its package exposes the completed B2 checkpoint.
