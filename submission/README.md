# Celeris demand dashboard

Celeris cleans the supplied sales data, forecasts monthly demand and shows the results in a local dashboard.

The submission contains the original dataset ZIP and problem statement PDF, Python pipeline and API, React frontend, saved CatBoost Tweedie 1.5 model, final forecast CSV and compact dashboard data.

Three model implementations are included:

- **B2:** a recent 12-month mean baseline with documented fallbacks.
- **C_25:** a blend of 75% B2 and 25% CatBoost MAE predictions, combined before rounding.
- **CatBoost Tweedie 1.5:** the selected model used by the dashboard and final submission CSV.

The final Tweedie forecast has 58,219 rows, covering November 2026 through May 2028. Model comparisons use the December 2022 and August 2023 development origins, with 19 months each. These are development results, not an independent final test. C_25 is included as a development comparison.

## 1. Quick launch

Extract the complete submission ZIP into a folder. Internet access is needed the first time to download dependencies.

On Windows, double-click `start.bat`. On macOS or Linux, run `bash start.sh` from the extracted folder. The launcher uses Python 3.12, installs the locked Python dependencies and starts the dashboard at **http://127.0.0.1:8000**. Keep its terminal open while using the dashboard; press Ctrl+C to stop it.

The built frontend is included, so quick launch does not need Node.js or model training. The dashboard provides Overview, Demand Explorer, Lifecycle, Stockouts, Macro Drivers, Forecast, Accuracy, Data Health, Anomalies and downloads. Filters and historical charts use the included dashboard data.

If uv is already installed, the manual commands are:

```text
uv sync --frozen --no-dev
uv run --frozen --no-dev python -m celeris.submission serve
```

## 2. Complete reproduction

Use the original dataset ZIP included in `inputs/`. Run from the extracted folder after setup:

```text
uv run --frozen --no-dev python -m celeris.submission reproduce --output reproduced
```

This rebuilds cleaned data, origin-specific features, development predictions and metrics for all three models, then fits the fixed 130-tree Tweedie model and generates the complete final forecast. It also writes a new set of dashboard data. Training runs on CPU and takes substantially longer than quick launch. Outputs go into a new directory; the included results stay intact.

The fixed final recipe uses data through October 2026 for training and features. April 2025 through October 2026 is not scored or used to select settings during reproduction. Missing labels are excluded, model comparisons retain the same scoring population, and final units are rounded half up.

To view the rebuilt dashboard:

```text
uv run --frozen --no-dev python -m celeris.submission serve --output reproduced
```

To rebuild the frontend, install Node.js 24 or later, then run:

```text
npm --prefix ui ci
npm --prefix ui run build
```

## Files

- `inputs/`: original dataset ZIP and problem statement PDF.
- `src/celeris/`: cleaning, preprocessing, features, models, evaluation and API code.
- `ui/`: frontend source, dependency lockfile and built dashboard.
- `outputs/`: compact saved dashboard data, model and forecasts.
- `uv.lock`: exact Python dependency versions.
- `submission_manifest.json`: file sizes and SHA-256 checksums.

Verify the packaged files with:

```text
uv run --frozen --no-dev python -m celeris.submission verify
```

Forecast revenue uses estimated prices. Stockout recovery and macro associations are descriptive estimates. The dashboard labels missing data and unsupported estimates explicitly.
