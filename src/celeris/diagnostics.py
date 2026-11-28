"""Read-only development diagnostics; derived bundles never activate model runs."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END, DEVELOPMENT_ORIGINS, aggregate_metrics
from .storage import file_hash, resolve_run, write_json

KEYS = ["origin_month", "target_month", "sku_id", "region"]
FEATURE_KEYS = ["origin_month", "sku_id", "region"]
SHARED = ["scoring_eligible", "actual_value", "actual_basis", "horizon", "family", "channel", "customer_name"]
SLICES = ["overall", "horizon", "horizon_band", "family", "region", "actual_basis", "demand_pattern", "history_support"]
COMPARISON_COLUMNS = ["origin_month", "slice_dimension", "slice_value", "model_id", "baseline_id", "n", "series_n",
                      "supported_cohort", "wape_delta", "relative_wape_reduction", "relative_mae_change", "absolute_bias_change"]
POLICY = {
    "version": 1,
    "demand_pattern": "Trailing 12 calendar months at origin: <3 known = short_history; otherwise 0 positive = observed_all_zero; positive < known = observed_intermittent; else observed_regular. Unknown months never become zeros.",
    "history_support": "Known eligible months in trailing 12: 0-2, 3-5, 6-11, 12.",
    "horizon_bands": ["1-6", "7-12", "13-19"],
    "supported_cohort": {"minimum_scored_labels": 100, "minimum_series": 10},
    "error_sign": "prediction minus actual; positive = overforecast",
    "selection": "Descriptive diagnostics only; no promotion or threshold tuning.",
}


def attach_cohorts(predictions, features):
    """Reject mismatched comparisons before deriving origin-only cohorts."""
    rows = predictions.copy()
    if rows.empty or rows[KEYS + ["model_id"]].isna().any().any():
        raise ValueError("Prediction keys must be present")
    if rows.duplicated(["model_id"] + KEYS).any():
        raise ValueError("Duplicate prediction keys")
    origins = pd.to_datetime(list(DEVELOPMENT_ORIGINS))
    horizon = (rows.target_month.dt.year - rows.origin_month.dt.year) * 12 + rows.target_month.dt.month - rows.origin_month.dt.month
    if (not rows.origin_month.isin(origins).all() or not rows.target_month.le(DEVELOPMENT_END).all()
            or not rows.target_month.dt.day.eq(1).all() or not horizon.between(1, 19).all()
            or not horizon.eq(rows.horizon).all()):
        raise ValueError("Diagnostics only accept frozen development origins and horizons; locked labels prohibited")
    if rows.scoring_eligible.isna().any() or not rows.scoring_eligible.isin([True, False]).all():
        raise ValueError("Scoring masks must be explicit booleans")
    rows["scoring_eligible"] = rows.scoring_eligible.astype(bool)
    if not np.isfinite(rows.prediction).all() or not rows.prediction.ge(0).all():
        raise ValueError("Predictions must be finite and nonnegative")
    scored = rows.loc[rows.scoring_eligible]
    if (not np.isfinite(scored.actual_value).all() or not scored.actual_value.ge(0).all()
            or not scored.actual_basis.isin(["known_requested", "shipment_proxy"]).all()):
        raise ValueError("Only finite, nonnegative eligible measured labels can be scored")
    models = sorted(rows.model_id.unique())
    if not {"B1", "B2"}.issubset(models):
        raise ValueError("Both B1 and B2 are required for matched diagnostics")
    reference = rows.loc[rows.model_id.eq("B1"), KEYS + SHARED].sort_values(KEYS).reset_index(drop=True)
    for model in models:
        other = rows.loc[rows.model_id.eq(model), KEYS + SHARED].sort_values(KEYS).reset_index(drop=True)
        if not reference.equals(other):
            raise ValueError(f"Matched scoring population or labels differ for {model}")
    selected = features[FEATURE_KEYS + ["feature_cutoff", "observed_count_12", "positive_count_12"]].copy()
    if selected.duplicated(FEATURE_KEYS).any() or not selected.feature_cutoff.eq(selected.origin_month).all():
        raise ValueError("Cohort features must be unique and cut off at their origin")
    known, positive = selected.observed_count_12, selected.positive_count_12
    if (not known.between(0, 12).all() or not positive.between(0, known).all()
            or not known.mod(1).eq(0).all() or not positive.mod(1).eq(0).all()):
        raise ValueError("Invalid origin observation counts")
    selected["demand_pattern"] = np.select([known.lt(3), positive.eq(0), positive.lt(known)],
        ["short_history", "observed_all_zero", "observed_intermittent"], default="observed_regular")
    selected["history_support"] = np.select([known.lt(3), known.lt(6), known.lt(12)],
        ["0-2", "3-5", "6-11"], default="12")
    rows = rows.merge(selected, on=FEATURE_KEYS, how="left", validate="many_to_one", indicator=True)
    if not rows._merge.eq("both").all():
        raise ValueError("Missing origin features; do not infer cohorts from future labels")
    rows["horizon_band"] = np.select([rows.horizon.le(6), rows.horizon.le(12)], ["1-6", "7-12"], default="13-19")
    rows["overall"] = "all"
    return rows.drop(columns="_merge")


def residual_metrics(rows, slices=SLICES):
    parts = []
    for dimension in slices:
        group_keys = ["model_id", "origin_month", dimension]
        metrics = aggregate_metrics(rows, group_keys)
        extras = []
        for values, group in rows.groupby(group_keys, dropna=False, sort=True):
            error = group.loc[group.scoring_eligible, "prediction"] - group.loc[group.scoring_eligible, "actual_value"]
            inactive = group.fallback_reason.eq("inactive_lifecycle")
            fallback = group.fallback_reason.notna() & ~inactive
            clipped = group["clipped"].eq(True) if "clipped" in group else pd.Series(False, index=group.index)
            extras.append(dict(zip(group_keys, values)) | {
                "underforecast_units": float(-error.clip(upper=0).sum()),
                "overforecast_units": float(error.clip(lower=0).sum()),
                "underforecast_rows": int(error.lt(0).sum()), "overforecast_rows": int(error.gt(0).sum()),
                "error_p10": error.quantile(.1), "error_p50": error.quantile(.5), "error_p90": error.quantile(.9),
                "fallback_rows": int(fallback.sum()), "fallback_share": float(fallback.mean()),
                "inactive_rows": int(inactive.sum()), "clipped_rows": int(clipped.sum()),
                "clipped_share": float(clipped.mean()),
            })
        metrics = metrics.merge(pd.DataFrame(extras), on=group_keys, validate="one_to_one")
        metrics["supported_cohort"] = metrics.n.ge(100) & metrics.series_n.ge(10)
        metrics["slice_value"] = metrics[dimension].astype(str)
        metrics["slice_dimension"] = dimension
        parts.append(metrics.drop(columns=dimension))
    return pd.concat(parts, ignore_index=True)


def paired_comparisons(metrics, include_m1=False):
    keys = ["origin_month", "slice_dimension", "slice_value"]
    comparisons = []
    for model in sorted(set(metrics.model_id) - {"B1", "B2"}):
        baselines = ["B1", "B2"] + (["M1"] if include_m1 and model != "M1" and "M1" in set(metrics.model_id) else [])
        for baseline in baselines:
            paired = metrics.loc[metrics.model_id.eq(model)].merge(
                metrics.loc[metrics.model_id.eq(baseline)], on=keys, suffixes=("", "_baseline"), validate="one_to_one")
            paired["baseline_id"] = baseline
            paired["wape_delta"] = paired.wape - paired.wape_baseline
            paired["relative_wape_reduction"] = (paired.wape_baseline - paired.wape) / paired.wape_baseline.where(paired.wape_baseline.ne(0))
            paired["relative_mae_change"] = (paired.mae - paired.mae_baseline) / paired.mae_baseline.where(paired.mae_baseline.ne(0))
            paired["absolute_bias_change"] = paired.bias.abs() - paired.bias_baseline.abs()
            comparisons.append(paired[COMPARISON_COLUMNS])
    return pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame(columns=COMPARISON_COLUMNS)


def temporal_feasibility(origins, cutoff):
    """Optimistic calendar bound, sufficient only to reject, never to approve E2.

    Assume every G window is complete and immediately available in its end month.
    Missing labels and publication delays can only reduce these counts.
    """
    cutoff = pd.Timestamp(cutoff)
    if cutoff > DEVELOPMENT_END:
        raise ValueError("Feasibility cannot use locked cutoffs")
    origins = pd.DatetimeIndex(sorted(set(pd.to_datetime(origins))))
    origins = origins[origins < cutoff]
    blocks = []
    for origin in origins:
        fit_cutoff = origin - pd.DateOffset(months=1)
        mature = origins[origins + pd.DateOffset(months=19) <= fit_cutoff]
        blocks.append({"origin": origin.strftime("%Y-%m"), "latest_permitted_g_cutoff": fit_cutoff.strftime("%Y-%m"),
                       "mature_g_origins_upper_bound": len(mature), "oof_eligible_upper_bound": len(mature) >= 4})
    eligible = pd.DatetimeIndex([row["origin"] for row in blocks if row["oof_eligible_upper_bound"]])
    counts = {str(h): int((eligible + pd.DateOffset(months=h) <= cutoff).sum()) for h in range(1, 20)}
    rejected = len(eligible) < 4 or any(n == 0 for n in counts.values())
    return {"cutoff": cutoff.strftime("%Y-%m"), "status": "no_go_calendar_support" if rejected else "requires_asof_label_audit",
            "oof_origins_upper_bound": len(eligible), "f_origins_per_horizon_upper_bound": counts, "blocks": blocks,
            "assumption": "Complete G windows, zero publication delay; no series-level maturity claimed. Passing this bound is not a go decision."}


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15))


def diagnose_run(output, run_id=None, archive=None):
    source, manifest = resolve_run(output, run_id)
    artifacts = {item["artifact_kind"]: item for item in manifest["artifacts"]}
    consumed = {}

    def read(name, columns=None):
        if name not in artifacts:
            raise ValueError(f"Run has no {name}; create a development backtest first")
        item = artifacts[name]
        path = (source / item["relative_path"]).resolve()
        if path.parent != source.resolve() or file_hash(path) != item["sha256"]:
            raise ValueError(f"Artifact integrity failure: {name}")
        consumed[name] = item["sha256"]
        return pd.read_parquet(path, columns=columns)

    predictions = read("backtest_prediction")
    features = read("origin_feature")
    rows = attach_cohorts(predictions, features)
    context_tables = {}
    policy = dict(POLICY)
    slices = list(SLICES)
    archive_hash = None
    if archive is not None:
        from .context import CONTEXT_POLICY, CONTEXT_SLICES, rebuild_context
        from .ingest import read_inputs

        archive_hash = file_hash(archive)
        if archive_hash != manifest.get("archive_sha256"):
            raise ValueError("Input archive differs from the saved run")
        frames, _, _ = read_inputs(archive)
        context, exposure, provenance = rebuild_context(frames, predictions, features, read("backtest_snapshot"))
        selected = context[KEYS + CONTEXT_SLICES]
        rows = rows.merge(selected, on=KEYS, how="left", validate="many_to_one", indicator=True)
        if not rows._merge.eq("both").all():
            raise ValueError("Missing origin context for saved predictions")
        rows = rows.drop(columns="_merge")
        slices += CONTEXT_SLICES
        policy["context"] = CONTEXT_POLICY
        context_tables = {"origin_context": context, "context_event_exposure": exposure, "context_snapshot": provenance}
    metrics = residual_metrics(rows, slices)
    comparisons = paired_comparisons(metrics, include_m1=True)
    runtime, feasibility = [], []
    if "M1" in set(predictions.model_id):
        fits = read("m1_fit")
        for fit in fits.itertuples():
            origin = fit.origin_month.strftime("%Y_%m")
            for role, cutoff in [("refit", fit.origin_month), ("inner_fit", fit.inner_origin)]:
                name = f"m1_{origin}_{role}"
                # Failed/unsupported fits may have no saved examples.
                training = read(name, ["origin_month"]) if name in artifacts else pd.DataFrame({"origin_month": []})
                bound = temporal_feasibility(training.origin_month, cutoff)
                bound.update({"outer_origin": fit.origin_month.strftime("%Y-%m"), "role": role})
                feasibility.append(bound)
            runtime.append({"origin_month": fit.origin_month.strftime("%Y-%m"), "status": fit.status,
                "train_rows": fit.train_rows, "selected_iterations": fit.selected_iterations,
                "fit_seconds": fit.fit_seconds, "fold_elapsed_seconds": fit.elapsed_seconds,
                "non_fit_seconds": max(0., fit.elapsed_seconds - fit.fit_seconds),
                "frame_memory_bytes": fit.frame_memory_bytes, "reload_max_abs_error": fit.reload_max_abs_error})
    feasibility_status = ("no_go_current_quarterly_protocol" if any(f["status"] == "no_go_calendar_support" for f in feasibility)
                          else "requires_asof_label_audit" if feasibility else "not_assessed")
    summary = {"source_run_id": manifest["run_id"], "policy": policy,
        "context_status": "origin_rebuilt" if context_tables else "not_requested; supply --input for origin context",
        "pooled_metrics": records(aggregate_metrics(rows, ("model_id",))),
        "overall_metrics": records(metrics.loc[metrics.slice_dimension.eq("overall")]),
        "runtime": runtime, "pipeline_elapsed_seconds": manifest.get("elapsed_seconds"),
        "distribution_shift_feasibility": {"status": feasibility_status, "mode": "off", "folds": feasibility},
        "limitations": ["Overlapping development windows are not independent trials.",
            "Observed demand-pattern cohorts describe known origin labels; incomplete history remains explicit.",
            "Residuals are descriptive; quantiles are not calibrated forecast intervals.",
            "Runtime uses saved measurements; frame bytes are not peak process memory.",
            "Calendar feasibility can reject the current protocol but cannot approve implementation or quantify per-series coverage.",
            "Event and master publication/revision vintages are absent; context uses an explicit availability assumption.",
            "Customer changes describe observed assignments, not confirmed lost accounts; gaps cannot establish a switch."]}
    diagnostic_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    root = Path(output).resolve() / "diagnostics" / manifest["run_id"]
    stage, final = root / (".staging_" + diagnostic_id), root / diagnostic_id
    stage.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(stage / "cohort_metrics.csv", index=False, lineterminator="\n")
    comparisons.to_csv(stage / "paired_comparisons.csv", index=False, lineterminator="\n")
    for name, table in context_tables.items():
        table.to_parquet(stage / f"{name}.parquet", index=False)
    write_json(stage / "summary.json", summary)
    bundle = {"diagnostic_id": diagnostic_id, "source_run_id": manifest["run_id"],
        "source_manifest_sha256": file_hash(source / "manifest.json"), "source_artifact_hashes": consumed,
        "source_archive_sha256": archive_hash,
        "implementation_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "policy_sha256": sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest(),
        "artifacts": [{"relative_path": path.name, "sha256": file_hash(path)} for path in sorted(stage.iterdir())]}
    write_json(stage / "manifest.json", bundle)
    stage.rename(final)
    return final
