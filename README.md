# Celeris: demand forecasting and dashboard

Celeris turns messy monthly sales records into a traceable demand history, a 19-month forecast and a dashboard that explains the results.

## Problem statement

The supplied problem describes a demand-planning task for Celeris Automobili Industrial. A planner needs to understand past demand and forecast future units for each product and region. The sales extract contains duplicate records, inconsistent dates and product names, missing values, and unusual quantities or prices. Shipments can also be lower than customer demand when stock is unavailable.

The solution must clean these inputs, show data-quality issues and demand patterns, and predict every row in the supplied test file. The required output is **58,219 forecasts for November 2026 through May 2028**, in the original test-row order.

The full [problem statement](inputs/problem-statement.pdf) and [original dataset](inputs/dataset.zip) are included. The dataset contains sales history, forecast keys, product details, inventory and stockout records, macro indicators, an events calendar and a sample submission.

## Proposed solution

1. **Clean the data.** Resolve duplicate records using load timestamps; standardize dates, product IDs, regions and numeric fields; record supported corrections and quarantine unresolved records. Keep missing values separate from real zeros.
2. **Build a demand history.** Use known customer requests where available and eligible shipment observations otherwise. Keep source records and correction evidence so dashboard numbers can be traced back to the input.
3. **Build time-aware features.** Create lags, rolling statistics, seasonal history, group demand and product-lifecycle features. At each development origin, use only the history available at that time.
4. **Compare three forecasting approaches.** Evaluate them on identical rows and eligible labels. Fit the selected Tweedie model with the fixed final recipe and round its predictions only at the final export step.
5. **Explain the results.** Serve the saved forecasts and compact historical tables through a Python API and React dashboard. The dashboard opens without retraining.

## Forecasting models

| Model | How it works | Development WAPE | Development bias |
| --- | --- | ---: | ---: |
| **Recent-average baseline** | Mean demand from the most recent 12 months, with predecessor or comparable-product fallbacks when history is limited. | 34.6044% | -5.2985% |
| **Baseline + CatBoost blend** | 75% recent-average prediction plus 25% CatBoost prediction trained with mean absolute error. Blend continuous predictions before rounding. | 33.2236% | -6.2138% |
| **CatBoost Tweedie 1.5 — selected** | A pooled tree model for nonnegative demand, using history, calendar, group and lifecycle features. The final fit uses 130 trees. | **31.5157%** | **-2.8116%** |

The code and exported data identify these models as `B2`, `C_25` and `V2_A_TW15`. The saved final Tweedie run uses `TW15_PRODUCTION`. These are identifiers for the named models above.

WAPE measures total absolute error relative to total actual demand; lower is better. Negative bias means underforecasting. Tweedie reduced development WAPE by about **8.93% relative to the recent-average baseline**.

These results use December 2022 and August 2023 forecast origins, with 19 horizons each. Each model has 108,452 predictions: 87,447 eligible labels are scored and 21,005 rows remain unscored. The folds overlap and were reused during development, so these are **development results, not an independent final test**.

The final model uses data through October 2026 for training and origin features. April 2025–October 2026 is not scored or used to select settings during reproduction. Seasonal fallback predictions handle short histories, lifecycle rules enforce inactive-period zeros, and final units are rounded half up.

## Dashboard

| Workspace | What you can inspect |
| --- | --- |
| **Overview** | Historical demand, forecast units, estimated revenue, product/region mix and planner exceptions. |
| **Demand Intelligence** | Historical charts, product lifecycles, stockout evidence and descriptive macro associations. |
| **Forecast & Planning** | Monthly forecasts, product-level details, reconciled totals and the three-model accuracy comparison. |
| **Data & Evidence** | Data health, anomaly findings, source records, corrections and downloadable results. |

Family, product, region, channel and customer filters apply throughout the dashboard. The official forecast download always contains the complete 58,219-row submission, even when a filter is selected.

## 1. Quick launch: view included results

Extract the entire final ZIP into a folder. Internet access is needed on the first launch to download Python and dependencies.

- **Windows:** double-click `start.bat`.
- **macOS or Linux:** open a terminal in the extracted folder and run `bash start.sh`.

The launcher installs uv if needed, obtains Python 3.12, installs the exact locked dependencies, checks the packaged files and opens **http://127.0.0.1:8000/overview**. Keep the terminal open while using the dashboard; press Ctrl+C to stop it.

The built frontend, trained Tweedie model, final forecast and dashboard data are included. Quick launch requires neither Node.js nor model training. First setup needs roughly 2 GB of free disk space for Python and dependencies.

If uv is already installed, the equivalent manual commands are:

```text
uv sync --frozen --no-dev
uv run --frozen --no-dev python -m celeris.submission verify
uv run --frozen --no-dev python -m celeris.submission serve
```

If port 8000 is in use, add `--port 8001` to the serve command and open http://127.0.0.1:8001/overview.

## 2. Complete reproduction: rebuild from the original dataset

After setup, run this from the extracted folder:

```text
uv run --frozen --no-dev python -m celeris.submission reproduce --output reproduced
```

The command reads `inputs/dataset.zip` and checks its identity. It rebuilds cleaning, preprocessing, time-aware features, training, inference and development evaluation for all three models. It then trains the fixed final Tweedie model, validates the full forecast and builds a new dashboard dataset and anomaly evidence.

Training uses CPU and takes substantially longer than quick launch. It needs several GB of memory and additional working disk space. Progress appears in the terminal. Generated training tables and models are written under the new `reproduced/` folder; the included results remain unchanged. Choose a new output folder for each fresh run.

View the rebuilt results with:

```text
uv run --frozen --no-dev python -m celeris.submission serve --output reproduced
```

To regenerate only the final forecast from the included trained model, without fitting:

```text
uv run --frozen --no-dev python -m celeris.submission predict --output replayed
```

If a reproduction is interrupted after development training completes, its verified checkpoint can be reused in a new output folder:

```text
uv run --frozen --no-dev python -m celeris.submission reproduce --output reproduced-retry --development-checkpoint reproduced/work/development
```

This requires the completed checkpoint and unchanged source files. It never reopens the locked period for model evaluation.

## Files and outputs

| Path | Contents |
| --- | --- |
| `inputs/` | Original dataset ZIP and problem statement PDF. |
| `src/celeris/` | Cleaning, preprocessing, features, retained models, evaluation, reproduction and backend API. |
| `ui/` | React frontend source, dependency lockfile, built dashboard and font licences. |
| `outputs/runs/` | Selected Tweedie model, final forecast CSV and compact tables needed by the dashboard. |
| `outputs/anomalies/` | Precomputed historical evidence used by the dashboard. |
| `outputs/comparisons/` | Verified full-horizon recent-average baseline forecast and its provenance. |
| `pyproject.toml`, `uv.lock` | Python dependencies and exact locked versions. |
| `submission_manifest.json` | File sizes and SHA-256 checksums for the packaged release. |

The compact comparison table retains the development predictions for all three models. The blend has development predictions only; it is not presented as a final 19-month production forecast. The official selected forecast is `outputs/runs/<run-id>/submission.csv`, also available through the dashboard.

Its columns are `Date`, `SKU_ID`, `Region` and `Units_Sold_Forecast`. Dates, keys and row order match the original test file; predictions are finite, nonnegative integers.

To rebuild the frontend from source, install Node.js 24 or later and run:

```text
npm --prefix ui ci
npm --prefix ui run build
```

To verify an unchanged extracted package:

```text
uv run --frozen --no-dev python -m celeris.submission verify
```

## Interpretation

Forecast revenue depends on estimated prices. Stockout recovery is an estimate where direct requested demand is unavailable, and macro associations describe historical relationships rather than proven causes. Missing labels remain excluded from scoring. The dashboard identifies these limitations alongside the relevant results.
