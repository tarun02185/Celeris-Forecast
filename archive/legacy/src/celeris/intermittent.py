"""Fixed TSB development comparison; never mutates or activates source runs."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS, aggregate_metrics, prediction_keys, snapshot
from .diagnostics import KEYS, attach_cohorts, paired_comparisons, records, residual_metrics
from .features import origin_features
from .forecast import baseline_forecast
from .ingest import read_inputs
from .storage import file_hash, resolve_run, validate_artifacts, write_json

LOGGER = logging.getLogger(__name__)
PROTOCOL_SHA256 = "2bc9bb5e9a6a05f31b8228ca68577e7db2d84074984b65d72e8d9709c695102c"
SERIES = ["sku_id", "region"]


def load_protocol(path):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("M2 requires the predeclared protocol; parameter search is not supported")
    return policy


def tsb_state(values, alpha_size=.1, alpha_probability=.1):
    """Terminal positive-size and occurrence-probability states, without future updates."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("TSB needs finite nonnegative observed monthly values")
    if not 0 < alpha_size <= 1 or not 0 < alpha_probability <= 1:
        raise ValueError("Invalid TSB smoothing parameters")
    positive = np.flatnonzero(values > 0)
    if not len(positive):
        return 0., 0.
    first = positive[0]
    size, probability = float(values[first]), 1. / (first + 1)
    for value in values[first + 1:]:
        occurs = float(value > 0)
        probability += alpha_probability * (occurs - probability)
        if occurs:
            size += alpha_size * (value - size)
    return size, probability


def origin_states(history, master, origin, policy):
    """Save the calendar window and explicit support decision for every known series."""
    origin = pd.Timestamp(origin)
    if origin not in pd.to_datetime(list(DEVELOPMENT_ORIGINS)):
        raise ValueError("M2 only accepts frozen development origins; locked origins prohibited")
    calendar = pd.date_range(origin - pd.DateOffset(months=policy["lookback_months"] - 1), origin, freq="MS")
    metadata = master.set_index("sku_id")
    states, inputs = [], []
    for (sku, region), group in history.loc[history.month.le(origin)].groupby(SERIES, sort=True):
        group = group.set_index("month")
        if not group.index.is_unique:
            raise ValueError("M2 history must have unique calendar months per series")
        info = metadata.loc[sku]
        window = group.reindex(calendar)
        active = (calendar >= info.launch_month) & (pd.isna(info.eol_month) | (calendar <= info.eol_month))
        measured = (window.training_eligible.eq(True)
                    & window.target_basis.isin(["known_requested", "shipment_proxy"])
                    & np.isfinite(window.target_value) & window.target_value.ge(0) & active)
        values = window.target_value.where(measured)
        known = np.flatnonzero(values.notna())
        end = int(known[-1]) if len(known) else None
        age = len(calendar) - 1 - end if end is not None else None
        start = end
        if end is not None:
            while start > 0 and pd.notna(values.iloc[start - 1]):
                start -= 1
        suffix = values.iloc[start:end + 1] if end is not None else values.iloc[:0]
        positives, zeros = int(suffix.gt(0).sum()), int(suffix.eq(0).sum())
        if age is None:
            reason = "no_measured_history"
        elif age > policy["maximum_age_months"]:
            reason = "stale_history"
        elif len(suffix) < policy["minimum_contiguous_months"]:
            reason = "short_contiguous_history"
        elif positives < policy["minimum_positive_months"]:
            reason = "insufficient_positive_months"
        elif zeros == 0:
            reason = "not_intermittent"
        else:
            reason = None
        size, probability = (tsb_state(suffix, policy["alpha_size"], policy["alpha_probability"])
                             if reason is None else (None, None))
        states.append({"origin_month": origin, "sku_id": sku, "region": region,
            "supported": reason is None, "support_reason": reason,
            "history_start": suffix.index.min() if len(suffix) else pd.NaT,
            "history_end": suffix.index.max() if len(suffix) else pd.NaT,
            "age_months": age, "contiguous_months": len(suffix), "positive_months": positives,
            "zero_months": zeros, "size_state": size, "probability_state": probability,
            "tsb_prediction": size * probability if reason is None else None})
        inputs.append(pd.DataFrame({"origin_month": origin, "sku_id": sku, "region": region,
            "month": calendar, "active": active, "measured": measured.to_numpy(),
            "target_value": values.to_numpy(), "target_basis": window.target_basis.to_numpy(),
            "in_contiguous_suffix": calendar.isin(suffix.index),
            "used_by_tsb": calendar.isin(suffix.index) & (reason is None)}))
    state_frame = pd.DataFrame(states)
    for column in ["size_state", "probability_state", "tsb_prediction"]:
        state_frame[column] = state_frame[column].astype(float)
    return state_frame, pd.concat(inputs, ignore_index=True)


def predict_m2(baseline, states, master):
    """Replace supported B1 rows only; preserve all keys, labels and score masks."""
    result = baseline.copy().reset_index(drop=True)
    joined = result.merge(states, on=["origin_month"] + SERIES, how="left", validate="many_to_one")
    if joined.supported.isna().any():
        raise ValueError("Missing M2 origin state")
    joined = joined.merge(master[["sku_id", "launch_month", "eol_month"]], on="sku_id", how="left", validate="many_to_one")
    if joined.launch_month.isna().any():
        raise ValueError("Missing M2 lifecycle metadata")
    inactive = (joined.target_month.lt(joined.launch_month)
                | (joined.eol_month.notna() & joined.target_month.gt(joined.eol_month)))
    use = joined.supported & ~inactive
    result["model_id"] = "M2"
    result["m2_applied"] = use
    result["baseline_fallback_reason"] = result.fallback_reason
    result["fallback_reason"] = joined.support_reason.map(lambda r: f"m2_{r}_b1" if pd.notna(r) else None)
    result.loc[use, "prediction"] = joined.loc[use, "tsb_prediction"]
    result["raw_prediction"] = joined.tsb_prediction
    result.loc[inactive, "prediction"] = 0.
    result.loc[inactive, "fallback_reason"] = "inactive_lifecycle"
    result["clipped"] = False
    result["forecast_integer"] = np.floor(result.prediction + .5).astype("int64")
    result["forecast_basis"] = np.where(use, "development_tsb", "development_b1_fallback")
    result.loc[inactive, "forecast_basis"] = "inactive_lifecycle"
    result["interval_method"] = None
    result["assumptions_json"] = json.dumps({"protocol_sha256": PROTOCOL_SHA256,
        "forecast": "terminal size times probability; no future observations or zero updates"}, sort_keys=True)
    return result


def evaluate_m2(frames, predictions, features, snapshots, policy):
    attach_cohorts(predictions, features)
    if "M2" in set(predictions.model_id):
        raise ValueError("Source already contains M2")
    if set(predictions.origin_month) != set(pd.to_datetime(list(DEVELOPMENT_ORIGINS))):
        raise ValueError("M2 requires both frozen development origins")
    results, states, inputs, provenance = [], [], [], []
    for origin in pd.to_datetime(list(DEVELOPMENT_ORIGINS)):
        started = time.perf_counter()
        LOGGER.info("M2 %s: rebuilding origin-available history", origin.strftime("%Y-%m"))
        history, master, source = snapshot(frames, origin.strftime("%Y-%m"))
        saved = snapshots.loc[snapshots.origin_month.eq(origin)]
        if len(saved) != 1 or saved.iloc[0].source_prefix_hash != source["source_prefix_hash"]:
            raise ValueError("Rebuilt M2 source prefix differs from saved snapshot")
        rebuilt = origin_features(history, origin)
        expected = features.loc[features.origin_month.eq(origin), rebuilt.columns]
        try:
            pd.testing.assert_frame_equal(rebuilt.sort_values(SERIES).reset_index(drop=True),
                expected.sort_values(SERIES).reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError("Rebuilt M2 features differ from saved origin inputs") from error
        baseline = predictions.loc[predictions.model_id.eq("B1") & predictions.origin_month.eq(origin)].copy()
        keys = prediction_keys(history, origin)
        probe = baseline_forecast(history, master, keys, origin.strftime("%Y-%m"))
        probe = probe.merge(keys[["test_row_index", "family", "channel", "customer_name"]], on="test_row_index", validate="one_to_one")
        probe = probe.rename(columns={"month": "target_month", "point": "prediction"}).assign(origin_month=origin)
        columns = KEYS + ["family", "channel", "customer_name", "prediction", "forecast_integer", "fallback_reason"]
        try:
            pd.testing.assert_frame_equal(probe[columns].sort_values(KEYS).reset_index(drop=True),
                baseline[columns].sort_values(KEYS).reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError("Rebuilt B1 population or predictions differ from saved baseline") from error
        state, history_input = origin_states(history, master, origin, policy)
        result = predict_m2(baseline, state, master)
        results.append(result)
        states.append(state)
        inputs.append(history_input)
        provenance.append(source | {"elapsed_seconds": time.perf_counter() - started,
            "master_sha256": sha256(pd.util.hash_pandas_object(master, index=True).values.tobytes()).hexdigest(),
            "b1_reproduction_max_abs_error": 0., "supported_series": int(state.supported.sum()),
            "series_count": len(state), "m2_applied_rows": int(result.m2_applied.sum())})
    combined = pd.concat([predictions, *results], ignore_index=True)
    cohort = attach_cohorts(combined, features)
    return combined, cohort, pd.concat(states, ignore_index=True), pd.concat(inputs, ignore_index=True), pd.DataFrame(provenance)


def benchmark_intermittent(archive, output, run_id=None, protocol=Path("config/intermittent_protocol.json")):
    started = time.perf_counter()
    policy = load_protocol(protocol)
    source, parent = resolve_run(output, run_id)
    validate_artifacts(source, parent)
    if file_hash(archive) != parent.get("archive_sha256"):
        raise ValueError("Input archive differs from the saved benchmark")
    artifacts = {a["artifact_kind"]: a for a in parent["artifacts"]}
    required = ["backtest_prediction", "origin_feature", "backtest_snapshot"]
    if not set(required).issubset(artifacts):
        raise ValueError("M2 requires a saved development backtest")
    tables = [pd.read_parquet(source / artifacts[name]["relative_path"]).drop(columns="run_id") for name in required]
    frames, _, _ = read_inputs(archive)
    predictions, cohorts, states, history, snapshots = evaluate_m2(frames, *tables, policy)
    # Retain matched comparisons against every inherited model, including M1F.
    metrics = residual_metrics(cohorts)
    comparisons = []
    for model in sorted(set(predictions.model_id) - {"M2"}):
        pair = metrics.loc[metrics.model_id.isin([model, "M2"])].copy()
        pair.loc[pair.model_id.eq(model), "model_id"] = "B1"
        comparisons.append(paired_comparisons(pair).assign(baseline_id=model))
    applied_keys = predictions.loc[predictions.model_id.eq("M2") & predictions.m2_applied.eq(True), KEYS]
    applied = predictions.merge(applied_keys, on=KEYS, how="inner", validate="many_to_one")
    summary = {"model_id": "M2", "source_run_id": parent["run_id"], "policy": policy,
        "promotion": "none; source runs, submission and active pointer unchanged",
        "pooled_metrics": records(aggregate_metrics(predictions, ("model_id",))),
        "overall_metrics": records(aggregate_metrics(predictions)),
        "applied_population_metrics": records(aggregate_metrics(applied)) if len(applied) else [],
        "runtime": records(snapshots), "elapsed_seconds": time.perf_counter() - started,
        "limitations": ["Single fixed TSB/B1 candidate; no tuning, selection or final refit.",
            "Support is based only on contiguous measured active origin history; coverage may be small.",
            "Unsupported series retain B1; full-population metrics cannot be attributed solely to TSB.",
            "Applied-population metrics compare every model on the same origin-selected rows.",
            "Overlapping development folds are not independent trials.",
            "Master publication vintages are unavailable; lifecycle uses the supplied static master.",
            "Constant 19-month point forecasts; no calibrated intervals or future demand observations."]}
    benchmark_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    root = Path(output).resolve() / "intermittent" / parent["run_id"]
    stage, final = root / (".staging_" + benchmark_id), root / benchmark_id
    stage.mkdir(parents=True, exist_ok=False)
    for name, frame in {"backtest_prediction": predictions, "m2_state": states,
                        "m2_history_input": history, "m2_snapshot": snapshots}.items():
        frame.to_parquet(stage / f"{name}.parquet", index=False)
    metrics.to_csv(stage / "cohort_metrics.csv", index=False, lineterminator="\n")
    pd.concat(comparisons, ignore_index=True).to_csv(stage / "paired_comparisons.csv", index=False, lineterminator="\n")
    write_json(stage / "protocol.json", policy)
    write_json(stage / "summary.json", summary)
    manifest = {"benchmark_id": benchmark_id, "status": "complete", "source_run_id": parent["run_id"],
        "source_manifest_sha256": file_hash(source / "manifest.json"),
        "source_archive_sha256": parent["archive_sha256"], "protocol_sha256": PROTOCOL_SHA256,
        "source_artifact_hashes": {name: artifacts[name]["sha256"] for name in required},
        "implementation_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "artifacts": [{"artifact_kind": p.stem, "relative_path": p.name, "sha256": file_hash(p),
                       "byte_size": p.stat().st_size} for p in sorted(stage.iterdir())]}
    write_json(stage / "manifest.json", manifest)
    validate_artifacts(stage, manifest)
    stage.rename(final)
    return final
