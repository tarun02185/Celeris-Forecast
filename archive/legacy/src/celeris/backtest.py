"""Development-only baseline evaluation, rebuilt from original available loads."""
from hashlib import sha256
import json
import time

import numpy as np
import pandas as pd

from .cleaning import clean_history, clean_master, resolve_loads
from .contracts import KEY, PipelineConfig, months
from .features import origin_features
from .forecast import baseline_forecast
from .ledger import Ledger
from .references import clean_events, clean_inventory, event_exposure, recover_targets
from .repairs import supported_months

DEVELOPMENT_ORIGINS = ("2022-12", "2023-08")
DEVELOPMENT_END = pd.Timestamp("2025-03-01")
POLICY = "load_asof_month_end; inventory_next_month_assumed; static_master_supplied; past_events_no_vintage"


def snapshot(frames, origin, available_before=None):
    cutoff = pd.Timestamp(origin)
    boundary = pd.Timestamp(available_before) if available_before is not None else cutoff + pd.offsets.MonthBegin(1)
    raw = frames["train"]
    loads = pd.to_datetime(raw.Load_Timestamp, format="mixed", errors="coerce")
    available = raw.loc[loads.lt(boundary)].copy()
    latest = resolve_loads(available, Ledger())
    candidates, _ = supported_months(latest, origin)
    historical_ids = latest.loc[candidates.le(cutoff), "Record_ID"]
    # Resolve versions before delivery-month filtering, so a later date change cannot resurrect an obsolete load.
    prefix = available.loc[available.Record_ID.isin(historical_ids)].copy()
    if prefix.empty:
        raise ValueError(f"No observations available at {origin}")
    ledger = Ledger()
    master = clean_master(frames["sku_master"], prefix, ledger)
    config = PipelineConfig(cutoff_month=origin)
    history, lineage = clean_history(prefix, master, ledger, config)
    inventory_dates = months(frames["inventory_stockouts"].Date)
    inventory_available = inventory_dates.le(cutoff) & (inventory_dates + pd.offsets.MonthBegin(1)).lt(boundary)
    inventory = clean_inventory(frames["inventory_stockouts"].loc[inventory_available])
    event_starts = pd.to_datetime(frames["events_calendar"].Start_Date, format="mixed", errors="coerce")
    events = clean_events(frames["events_calendar"].loc[event_starts.lt(boundary) & event_starts.le(cutoff + pd.offsets.MonthEnd(0))])
    exposure = event_exposure(history, events)
    history = recover_targets(history, inventory, events, exposure, lineage, ledger)
    provenance = {"origin_month": cutoff, "available_before": boundary, "raw_available_rows": len(prefix),
                  "latest_included_load": loads.loc[prefix.index].max(), "latest_included_month": history.month.max(),
                  "eligible_labels": int(history.training_eligible.sum()), "knowledge_policy": POLICY,
                  "source_prefix_hash": sha256(pd.util.hash_pandas_object(prefix, index=True).values.tobytes()).hexdigest(),
                  "source_row_min": int(prefix.index.min() + 1), "source_row_max": int(prefix.index.max() + 1)}
    return history, master, provenance


def prediction_keys(history, origin):
    # Commercial identity is frozen at the last known historical assignment, not copied from future labels.
    observed = history.loc[history.customer_name.notna() & history.channel.notna()]
    universe = observed.sort_values("month").drop_duplicates(["sku_id", "region"], keep="last")
    universe = universe[["sku_id", "region", "family", "channel", "customer_name"]]
    future = pd.DataFrame({"month": pd.date_range(pd.Timestamp(origin) + pd.offsets.MonthBegin(1), periods=19, freq="MS")})
    keys = universe.merge(future, how="cross").sort_values(["sku_id", "region", "month"]).reset_index(drop=True)
    keys["test_row_index"] = np.arange(len(keys))
    return keys


def aggregate_metrics(predictions, dimensions=("model_id", "origin_month")):
    """Ratios from additive numerators; zero demand has undefined WAPE/bias."""
    records = []
    for group, rows in predictions.groupby(list(dimensions), dropna=False, sort=True):
        group = group if isinstance(group, tuple) else (group,)
        scored = rows.loc[rows.scoring_eligible]
        actual = scored.actual_value.to_numpy(dtype=float)
        errors = scored.prediction.to_numpy(dtype=float) - actual
        n, actual_sum = len(scored), float(actual.sum())
        abs_sum, error_sum = float(np.abs(errors).sum()), float(errors.sum())
        record = dict(zip(dimensions, group))
        record.update({"n": n, "predicted_rows": len(rows), "unscored_rows": len(rows) - n,
                       "series_n": len(scored[["sku_id", "region"]].drop_duplicates()),
                       "abs_error_sum": abs_sum, "error_sum": error_sum, "actual_sum": actual_sum,
                       "mae": abs_sum / n if n else None, "wape": abs_sum / actual_sum if actual_sum else None,
                       "bias": error_sum / actual_sum if actual_sum else None,
                       "scoring_coverage": n / len(rows) if len(rows) else None,
                       "interval_coverage": None, "pinball_loss": None})
        records.append(record)
    return pd.DataFrame(records)


def metric_slices(predictions):
    parts = []
    for dimension in [None, "horizon", "family", "region", "actual_basis"]:
        dimensions = ["model_id", "origin_month"] + ([dimension] if dimension else [])
        part = aggregate_metrics(predictions, dimensions)
        part["slice_key"] = part[dimension].map(lambda value: json.dumps({dimension: value})) if dimension else "all"
        if dimension:
            part = part.drop(columns=[dimension])
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def evaluate_baselines(frames, origins=DEVELOPMENT_ORIGINS):
    for origin in origins:
        if pd.Timestamp(origin) + pd.DateOffset(months=19) > DEVELOPMENT_END:
            raise ValueError("Development evaluation cannot read locked April 2025+ targets")
    # Truth is finalized only within the development period; April transactions are never used.
    truth, _, truth_provenance = snapshot(frames, "2025-03", available_before="2025-05-01")
    truth = truth[KEY + ["target_value", "target_basis", "training_eligible"]].rename(columns={
        "target_value": "actual_value", "target_basis": "actual_basis", "training_eligible": "scoring_eligible"})
    predictions, features, provenance, coverage = [], [], [], []
    for origin in origins:
        started = time.perf_counter()
        history, master, snapshot_provenance = snapshot(frames, origin)
        keys = prediction_keys(history, origin)
        features.append(origin_features(history, origin))
        end = pd.Timestamp(origin) + pd.DateOffset(months=19)
        eligible_truth = truth.loc[truth.month.gt(pd.Timestamp(origin)) & truth.month.le(end) & truth.scoring_eligible]
        covered_truth = eligible_truth.merge(keys[KEY], on=KEY, how="inner", validate="one_to_one")
        coverage.append({"origin_month": pd.Timestamp(origin), "eligible_truth_rows": len(eligible_truth),
                         "covered_truth_rows": len(covered_truth), "unseen_series_truth_rows": len(eligible_truth) - len(covered_truth),
                         "coverage": len(covered_truth) / len(eligible_truth) if len(eligible_truth) else None,
                         "population_policy": "commercial_relationships_observed_by_origin"})
        for model in ["B1", "B2"]:
            predicted = baseline_forecast(history, master, keys, origin, model)
            predicted = predicted.merge(keys[["test_row_index", "family", "channel", "customer_name"]], on="test_row_index", validate="one_to_one")
            predicted = predicted.merge(truth, on=KEY, how="left", validate="one_to_one")
            predicted["scoring_eligible"] = predicted.scoring_eligible.eq(True) & predicted.actual_value.notna()
            predicted["actual_basis"] = predicted.actual_basis.fillna("unavailable")
            predicted["origin_month"] = pd.Timestamp(origin)
            predicted["horizon"] = (predicted.month.dt.year - pd.Timestamp(origin).year) * 12 + predicted.month.dt.month - pd.Timestamp(origin).month
            predicted["knowledge_policy"] = POLICY
            predicted = predicted.rename(columns={"month": "target_month", "point": "prediction"})
            predictions.append(predicted.drop(columns=["test_row_index"]))
        snapshot_provenance["elapsed_seconds"] = time.perf_counter() - started
        provenance.append(snapshot_provenance)
    result = pd.concat(predictions, ignore_index=True)
    # Both baselines must be scored on exactly the same keys and label mask.
    comparison = ["origin_month", "target_month", "sku_id", "region", "scoring_eligible", "actual_value"]
    left = result.loc[result.model_id.eq("B1"), comparison].reset_index(drop=True)
    right = result.loc[result.model_id.eq("B2"), comparison].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    metrics = metric_slices(result)
    summary = {"origins": list(origins), "max_target_month": result.target_month.max().strftime("%Y-%m"),
               "locked_evaluation_run": False, "selection": "No automatic champion promotion; B1 remains provisional",
               "knowledge_policy": POLICY, "truth_snapshot": {k: str(v) for k, v in truth_provenance.items()},
               "pooled_metrics": json.loads(aggregate_metrics(result, ("model_id",)).to_json(orient="records")),
               "limitations": ["Origins overlap; pooled origin-target errors are not independent experiments.",
                   "Master and reference publication vintages are absent; their availability is an explicit assumption.",
                   "Known requests and high-confidence shipment proxies are separately reported label bases.",
                   "New commercial relationships unknown at origin are excluded and reported in coverage."]}
    return {"backtest_prediction": result, "backtest_metric": metrics,
            "origin_feature": pd.concat(features, ignore_index=True), "backtest_snapshot": pd.DataFrame(provenance),
            "backtest_coverage": pd.DataFrame(coverage)}, summary
