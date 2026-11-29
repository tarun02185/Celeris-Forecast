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

## Results checkpoint

Full-data execution is in progress. Do not infer a winner from this document until the completed bundle and verification result are recorded below.
