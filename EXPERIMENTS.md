# Controlled development experiments

This is a separate development investigation. The frozen B2 submission and its consumed final evaluation are not changed. Missing-data features are on hold; DishTS and its normalization alternatives remain excluded.

The matrix and engineering selection rule were committed and pushed as `ed3d3a1` before fitting. Implementation began at `eb2e7e5`. `config/challenger_protocol.json` is the authoritative specification; the loader pins its normalized JSON digest. The detailed local continuation plan is `docs/09-Performance-Experiments-Handoff.md` (intentionally ignored). See README for exact local setup and CLI commands.

## Existing features and controlled comparisons

M1 already contains 37 inputs: seven categorical identities, lags 0/1/2/5/11, 3/6/12-month known/missing counts, means, standard deviations and zero shares, positive-demand recency/counts, demand interval/CV squared, horizon, calendar sine/cosine, time trend and supplied lifecycle distances. M1F adds ten history interactions and 40 macro-prefix inputs. Missing observations remain missing; a measured zero is retained.

| Candidate | Inputs / change |
| --- | --- |
| A0 | M1 plus the existing ten history interactions, without macro. |
| A_LONG | A0 plus lags 17/23 and 18/24-month observed/missing counts, means, population standard deviations, zero shares and known-observation linear slopes. Slopes require six known months and use actual calendar spacing. |
| A_GROUP | A0 plus family-region and region observed-component monthly sums, known-pair-month coverage, origin-known membership counts, and own trailing mean divided by the positive observed-group monthly mean. All use the prior 12 calendar months. These are incomplete observed aggregates, never complete demand truth. |
| A_SEASON | A0 plus origin-known same-calendar-month mean, standard deviation, count, last observation and its age. There is no future demand input. |
| A_ALL | A0 plus long, group and seasonal groups. |
| A_MACRO | A_ALL plus the existing M1F macro features; measured month no later than origin minus one, with the existing quality/staleness rules and assumed publication delay. |
| B_L1_15 / B_L1_31 | LightGBM MAE on A_ALL with 15 / 31 leaves. |
| B_TW_15 / B_TW_31 | LightGBM Tweedie, power 1.5, on A_ALL with 15 / 31 leaves. |
| B_BANDS | Conditional single follow-up using the best promising B configuration, separately refitted on horizons 1–6 / 7–12 / 13–19. |
| C_25 / C_50 / C_75 | Fixed 25% / 50% / 75% ML weight, remainder B2; one strongest development ML source across both folds. |

CatBoost retains the original depth 6, learning rate .05, maximum 300 iterations, MAE and unit weights. LightGBM uses maximum 300 rounds, learning rate .05, minimum leaf 40, L2 1 and MAE early stopping. Seed 42 and four CPU threads are fixed. Only the inner temporal validation chooses iteration count. No unrestricted search, stacking, target normalization, bias correction or hidden candidate selection is used. LightGBM objective semantics are documented in the [official parameter reference](https://lightgbm.readthedocs.io/en/stable/Parameters.html).

## Validation boundaries

Every candidate uses the exact saved M1 refit/inner-fit/inner-validation keys, labels and weights. Newly rebuilt features must reproduce the original feature matrix, and both original M1/M1F predictions must reproduce before new fits start. Outer populations stay fixed at December 2022 and August 2023, each with 19 horizons. The two development windows overlap; their results are dependent and already reused for model selection.

The April 2025–October 2026 final evaluation was consumed by the prior frozen B2 policy. Its labels are not used for new fitting, feature selection, blend selection or promotion, and it is not rerun. All newly scored targets come from saved development prediction tables. New candidates are not directly compared against B2's 31.79% final-holdout WAPE because that is a different evaluation population.

The original six-month inner split has measured labels only through horizon 5 on this dataset because of load availability. It has no validation labels at horizons 6–19. Conditional horizon-band refits therefore reuse the pooled model's selected round count; later-band early stopping is not claimed. Band follow-up requires at least 1% relative pooled gain and no more than 2% regression in either development fold.

The final engineering screen requires at least 2% relative pooled WAPE improvement against B2, at most 1% regression in either fold, pooled absolute bias no worse than B2's absolute bias plus one percentage point and no more than 10%, and the declared per-fold bias guard. Supported major family/region/horizon-band/demand-pattern cohorts cannot regress more than 5%. All original prediction rows and lifecycle zeros must remain. Passing means a development challenger worth considering; it does not authorize activation or establish out-of-sample superiority.

## Initial diagnostic evidence

These observations come from the original saved M1/M1F comparisons and unchanged scoring masks, before inspecting new challenger results:

- M1F underforecast bias is -15.32% in December and -12.30% in August. In August, it worsens from -5.65% for horizons 1–6 to -17.06% for horizons 13–19. This identifies a long-horizon weakness; it does not prove a unique cause.
- Intermittent M1F WAPE is 49.42% / 53.75%, versus 33.30% / 31.27% on regular demand. However, regular-demand products contribute about 84% / 87% of absolute error, so sparsity alone does not explain pooled performance.
- Horizon-19 refit support is 14,871 rows versus 27,138 at horizon 1 in December, and 20,276 versus 34,064 in August. Long-horizon examples are supported, but fewer and older. The six-month inner split cannot directly tune them.
- `lag_0` is entirely missing in August's saved refit examples under the load-availability policy. `lag_1` is missing in 14.86%; the 12-month mean is missing in only 0.23%. This is evidence of a weak/redundant input and freshness limitations, not a reason to fill unknowns with zero.
- Original M1F PredictionValuesChange importance assigns about 77% / 81% to just `mean_12`, `positive_mean_12` and `year_trend`. Its 40 macro inputs together receive 7.18% / 6.86%; 45 / 48 of all 87 inputs receive zero importance in the respective fits. The fitted models mostly use demand level and time, despite the large input list. This measures fitted usage, not causal relevance or proof that every unused feature is intrinsically useless.
- Brake & Safety Systems, Precision Machined Parts and Thermal Management contribute the largest M1F family absolute errors. Cohort WAPE and additive contributions are reported separately so high demand volume is not mistaken for a uniquely poor model fit.
- MAE optimizes a different location of a skewed conditional demand distribution than a mean-oriented objective. That is a possible contributor to underforecasting, not an established causal diagnosis. The objective and blend comparisons test practical alternatives without post-hoc bias correction.

New group ablations and model-specific feature importance will distinguish useful extra evidence from unused inputs. Importance is descriptive and cannot prove macroeconomic causation or identify every redundancy. A_ALL versus A_MACRO isolates the macro bundle only within this fixed design.

## Artifact and reproduction contract

`challenger-benchmark` emits a new immutable `outputs/challengers/ID` directory. It includes source/protocol/implementation hashes, protected-file hashes, augmented nested inputs, origin and macro provenance, saved CatBoost/LightGBM models, training-only category dictionaries, fit settings/timings, original and challenger development predictions, cohort metrics, feature importance, selection gates and a report. Failed work remains visibly incomplete in `.staging`.

`verify-challengers` checks all registered hashes, exact matched populations, recomputed metrics/selection, all saved challenger model predictions across the full development population, and every fixed blend. The integration test uses a tiny synthetic seven-file archive and reduced fitting budget; it never supplies performance evidence for the real dataset.

Training and serving stay separate. The existing dashboard continues to serve the reviewed B2 run when explicitly URL-pinned; no new challenger is silently inserted into the active forecast. Event effects, launch/cannibalization, production joint paths and procurement stay unavailable. A successful macro model would still need saved scenario inference and zero-delta tests; uncertainty requires its own earlier-origin calibration and independent validation.

## Integration feasibility audit

The existing API's accuracy model allowlist and UI model selector currently recognize B1/B2/M1/M1F; they do not automatically discover the new experimental bundle. `scenarios.py` explicitly admits only saved B1/B2 identity responses. Therefore a successful comparison can be integrated, but copying a model file into outputs is insufficient. A separate read-only challenger-evidence adapter can expose exact development metrics/rows and complete exports while preserving the four workspaces and original runs. A future production-model adapter additionally needs an approved refit/evaluation policy, saved feature construction and category handling, lifecycle/coverage checks, price/reconciliation provenance and a full 58,219-key submission test. A model with no macro inputs cannot support meaningful macro scenarios, regardless of score.

Estimated follow-up engineering effort, subject to results: 2–4 focused hours for read-only model-comparison UI/API/export integration; another 4–8 hours for a separately approved production adapter/refit/package with regression checks. Macro scenarios and calibrated uncertainty are separate work, not included in these estimates. No estimate promises that unavailable statistical validation will pass. The current task does not authorize replacing B2 or consuming another final evaluation policy.

## Results checkpoint

Completed bundle: `outputs/challengers/20261129T061645430894Z_e217ee20`. It contains 90 registered payload files, 26 fitted model artifacts and 1,952,136 prediction rows across 18 models (four original references and 14 new candidates, including blends). All 87,447 eligible development labels per model and 108,452 prediction keys per model are unchanged. Manifest SHA-256: `79253584a9c167bba0d50d973afdbf20351a33c42cd6c38ac3a0c66a165bb2c3`.

**C_25 is the only candidate passing all 45 predeclared checks.** It blends 75% B2 with 25% A_ALL. The lowest-WAPE candidate, A_ALL, fails the pooled-bias and August-bias checks and is not the selected challenger. No forecast activation, final refit or holdout evaluation occurred.

| Model | Development WAPE | MAE | Bias | Relative WAPE gain vs B2 | All checks pass? |
| --- | ---: | ---: | ---: | ---: | --- |
| B1 | 39.7151% | 21.8087 | -5.2007% | -14.769% | Reference |
| B2 | 34.6044% | 19.0023 | -5.2985% | 0% | Reference |
| M1 | 34.2667% | 18.8168 | -13.0680% | 0.976% | No |
| M1F | 34.2038% | 18.7823 | -13.7537% | 1.158% | No |
| A0 | 34.4417% | 18.9129 | -12.8862% | 0.470% | No |
| A_LONG | 33.9560% | 18.6462 | -6.7643% | 1.874% | No |
| A_GROUP | 34.2757% | 18.8218 | -10.3900% | 0.950% | No |
| A_SEASON | 31.9302% | 17.5338 | -12.8166% | 7.728% | No |
| A_ALL | 31.6636% | 17.3874 | -8.9596% | 8.498% | No |
| A_MACRO | 31.8660% | 17.4985 | -9.1642% | 7.914% | No |
| B_L1_15 | 32.7569% | 17.9878 | -7.2404% | 5.339% | No |
| B_L1_31 | 32.4587% | 17.8240 | -6.9157% | 6.201% | No |
| B_TW_15 | 33.0052% | 18.1241 | -0.6996% | 4.622% | No |
| B_TW_31 | 32.8978% | 18.0651 | -0.3909% | 4.932% | No |
| B_BANDS | 32.5908% | 17.8966 | -5.2423% | 5.819% | No |
| **C_25** | **33.2236%** | **18.2441** | **-6.2138%** | **3.990%** | **Yes: 45/45** |
| C_50 | 32.2501% | 17.7094 | -7.1291% | 6.804% | No |
| C_75 | 31.7211% | 17.4189 | -8.0443% | 8.332% | No |

C_25 improves pooled WAPE by **1.3808 percentage points** versus B2, **1.0431 points** versus M1 and **0.9802 points** versus M1F (relative reductions 3.990%, 3.044% and 2.866%). Its pooled underforecast bias is 0.9153 percentage points worse than B2, within the fixed one-point tolerance; do not describe this as a bias improvement over B2.

| Development origin | B2 WAPE | C_25 WAPE | Relative improvement | C_25 MAE | B2 bias | C_25 bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| December 2022 | 36.0145% | 34.4710% | 4.286% | 18.5217 | -5.4649% | -5.3251% |
| August 2023 | 33.2891% | 32.0601% | 3.692% | 17.9738 | -5.1434% | -7.0429% |

### What the experiments established

- Same-calendar-month history is the strongest single added group. A_SEASON improves WAPE from A0's 34.4417% to 31.9302%; its underforecast bias still fails. Adding all groups produces 31.6636% and less negative bias, but still fails the declared bias limits.
- A_ALL's mean feature importance across the two fits assigns 21.40% to `season_mean`, 19.67% to `mean_24`, 15.92% to `year_trend`, 10.90% to `region_own_level_share` and 9.06% to `mean_18`. These fitted uses agree with the ablation evidence. Group-only gains are small; interactions in A_ALL do not establish an independently causal group effect.
- Longer-history features have uneven support. In December's refit examples, lag 17 is known on 47.95% of rows and lag 23 on 33.97%, while 18/24-month known-only means exist on 99.78%. Counts and missingness are retained, so a long-window mean never claims 24 measured months when fewer exist.
- Adding the existing macro bundle worsens A_ALL WAPE by 0.2024 percentage points and makes bias slightly more negative. There is no evidence here to favor the macro-enabled candidate or enable macro-responsive scenarios.
- Tweedie reduces pooled underforecast bias to below 1% in magnitude, supporting an objective-related contribution to the original bias, but it is less accurate than A_ALL. Both Tweedie candidates fail the 5% relative-regression screen for December Hydraulic Systems and August Middle East & Africa. For B_TW_31, those WAPEs are 41.2958% versus a 41.1128% gate limit, and 41.1446% versus a 40.9879% limit. Small gate failures remain failures; no thresholds were loosened.
- B_BANDS uses the declared B_L1_31 source and improves its pooled bias, but fails August absolute bias (10.3035% versus 10% allowed) and Middle East & Africa WAPE (41.4007% versus 40.9879% allowed).
- Blending softens A_ALL's underforecasting and variation enough for C_25 to pass every fixed screen. Larger ML weights lower WAPE further but fail bias limits. This is development-selected evidence; the reused, overlapping folds cannot establish an unbiased independent performance gain.

### Verification, runtime and next decision

All **334 Python tests passed** (352.98 seconds). After a verifier-only null-output normalization cleanup, all **12 affected tests passed** (53.11 seconds) and the actual bundle verified again without verifier warnings. The full-data bundle independently verifies every payload hash, matched metric/selection calculation, all 26 saved model outputs over the complete development populations and all three blends. The 308 protected run, finalization, package and active-pointer files hashed at run start remain unchanged. Additional evidence bundles were not edited; do not confuse this specific 308-file inventory with older 400-file verification inventories. Both the original B1 and reviewed B2 submissions revalidate all 58,219 rows. Final verification record: `outputs/challenger-verification.json`. Existing Python 3.12 and all prior locked package versions remain unchanged; LightGBM 4.6.0 is optional. All 45 installed packages pass dependency checks; locked offline sync reports no changes.

The real-data command took **1,963.46 seconds (32.72 minutes)**, including feature/snapshot preparation and scoring. The 26 fits together took **679.17 seconds (11.32 minutes)**. CPU is adequate; there is no measured need to require Colab. The experiment used the original saved M1/M1F examples, so reconstructing those source runs on a new clone adds their own runtime. Source labels/provenance, feature definitions, configuration and seeds are in the bundle and committed code.

Recommended next work is read-only integration of this verified comparison (estimated 2–4 focused hours) and a separately reviewed production-refit decision for C_25 (estimated additional 4–8 hours after the policy decision). The current code and experiment evidence are reproducible and ready to hand off without replacing B2. A new independent final score is unavailable under the consumed holdout policy. Do not retune the blend on that holdout, or call its development WAPE a new final score.

No previously blocked advanced feature is activated. C_25 uses no macro inputs; event/launch/cannibalization data remain missing; uncertainty requires a new model-specific residual bank and validation; production P90/procurement still lack valid joint-path support and operational inputs. Point improvements make C_25 worth further work, not those unsupported capabilities automatically feasible.
