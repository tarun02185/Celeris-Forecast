"""Earlier B1 forecasts and cutoff-vintage residuals; no uncertainty fit."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END, DEVELOPMENT_ORIGINS, prediction_keys, snapshot
from .diagnostics import records
from .features import origin_features
from .forecast import baseline_forecast, validate_lifecycle
from .ingest import read_inputs
from .storage import file_hash, resolve_run, validate_artifacts, write_json
from .uncertainty import FORECAST_KEY, PAIR, PREDICTION_COLUMNS, residual_support, validate_predictions

LOGGER = logging.getLogger(__name__)
POLICY_HASH = "768e786eb121c6dd1c9aa48cf791bb9882b073d8532bf0e454bf80908dae57d0"


def load_bank_protocol(path):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest() != POLICY_HASH:
        raise ValueError("Residual bank requires the predeclared protocol")
    return policy


def earlier_forecast(frames, origin):
    """Build the same B1 estimator using only the issue-origin snapshot."""
    origin = pd.Timestamp(origin)
    if origin.day != 1 or origin + pd.DateOffset(months=19) > DEVELOPMENT_END:
        raise ValueError("Residual-bank forecast cannot enter the locked evaluation period")
    history, master, provenance = snapshot(frames, origin.strftime("%Y-%m"))
    keys = prediction_keys(history, origin)
    features = origin_features(history, origin)
    if keys.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS), features, history, master, provenance
    forecast = baseline_forecast(history, master, keys, origin.strftime("%Y-%m"), "B1")
    validate_lifecycle(forecast, master)
    if (not np.isfinite(forecast.point).all() or forecast.point.lt(0).any()
            or forecast.duplicated(["month", *PAIR]).any() or len(forecast) != len(keys)):
        raise ValueError("Invalid earlier B1 forecasts")
    forecast = forecast.merge(keys[["test_row_index", "family", "channel", "customer_name"]], on="test_row_index", validate="one_to_one")
    forecast["origin_month"] = origin
    forecast["horizon"] = (forecast.month.dt.year - origin.year) * 12 + forecast.month.dt.month - origin.month
    forecast = forecast.rename(columns={"month": "target_month", "point": "prediction"})
    return forecast[PREDICTION_COLUMNS].sort_values(FORECAST_KEY).reset_index(drop=True), features, history, master, provenance


def verify_outer(origin, predictions, features, provenance, source_predictions, source_features, source_snapshots):
    expected = source_snapshots.loc[source_snapshots.origin_month.eq(origin)]
    if len(expected) != 1 or expected.iloc[0].source_prefix_hash != provenance["source_prefix_hash"]:
        raise ValueError("Residual bank source prefix differs from saved outer snapshot")
    try:
        pd.testing.assert_frame_equal(features.sort_values(PAIR).reset_index(drop=True),
            source_features.loc[source_features.origin_month.eq(origin), features.columns].sort_values(PAIR).reset_index(drop=True),
            check_dtype=False, check_exact=True)
        expected = source_predictions.loc[source_predictions.origin_month.eq(origin) & source_predictions.model_id.eq("B1"), PREDICTION_COLUMNS]
        pd.testing.assert_frame_equal(predictions[PREDICTION_COLUMNS].sort_values(FORECAST_KEY).reset_index(drop=True),
            expected.sort_values(FORECAST_KEY).reset_index(drop=True), check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("Residual bank B1 predictions, fallbacks, features or commercial keys differ from saved outer inputs") from error


def build_residual_bank(archive, output, run_id=None, protocol=Path("config/residual_bank_protocol.json")):
    policy = load_bank_protocol(protocol)
    source, parent = resolve_run(output, run_id)
    validate_artifacts(source, parent)
    if file_hash(archive) != parent.get("archive_sha256"):
        raise ValueError("Input archive differs from saved run")
    artifacts = {a["artifact_kind"]: a for a in parent["artifacts"]}
    required = ["backtest_prediction", "origin_feature", "backtest_snapshot"]
    if not set(required).issubset(artifacts):
        raise ValueError("Residual bank requires saved development backtests")
    # Finalized outer actuals and scoring masks are deliberately never loaded.
    saved = pd.read_parquet(source / artifacts["backtest_prediction"]["relative_path"], columns=PREDICTION_COLUMNS)
    validate_predictions(saved)
    if "B1" not in set(saved.model_id):
        raise ValueError("Residual bank requires the saved B1 reference")
    saved_features, saved_snapshots = [pd.read_parquet(source / artifacts[n]["relative_path"]).drop(columns="run_id", errors="ignore") for n in required[1:]]
    frames, _, _ = read_inputs(archive)
    bank_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    root = Path(output).resolve() / "residual_banks" / parent["run_id"]
    stage, final = root / (".staging_" + bank_id), root / bank_id
    stage.mkdir(parents=True, exist_ok=False)
    written, provenance, forecast_parts, cutoff_histories = [], [], [], {}

    def table(name, frame):
        target = stage / (name + ".parquet")
        frame.to_parquet(target, index=False)
        written.append({"artifact_kind": name, "relative_path": target.name, "sha256": file_hash(target), "row_count": len(frame)})

    declared = set(pd.to_datetime(policy["forecast_origins"]))
    cutoffs = set(pd.to_datetime(policy["calibration_cutoffs"]))
    for origin in sorted(declared | cutoffs):
        LOGGER.info("Residual bank: rebuilding B1 at %s", origin.strftime("%Y-%m"))
        try:
            prediction, features, history, master, evidence = earlier_forecast(frames, origin)
        except ValueError as error:
            if not str(error).startswith("No observations available") or origin in cutoffs:
                raise
            provenance.append({"origin_month": origin, "status": "no_available_observations", "declared_forecast_origin": True,
                               "outer_reference": False, "forecast_rows": 0})
            LOGGER.info("Residual bank: %s has no available observations; retaining the declared gap", origin.strftime("%Y-%m"))
            continue
        status = "available" if len(prediction) else "no_known_assignments"
        if origin in cutoffs:
            verify_outer(origin, prediction, features, evidence, saved, saved_features, saved_snapshots)
            cutoff_histories[origin] = history
        evidence = evidence | {"status": status, "declared_forecast_origin": origin in declared,
            "outer_reference": origin in cutoffs, "forecast_rows": len(prediction)}
        provenance.append(evidence)
        suffix = origin.strftime("%Y_%m")
        table("forecast_" + suffix, prediction)
        table("features_" + suffix, features)
        table("master_" + suffix, master)
        if len(prediction):
            forecast_parts.append(prediction)
    combined = pd.concat(forecast_parts, ignore_index=True)
    horizon_parts, path_parts, joint_parts, folds = [], [], [], []
    for cutoff in sorted(cutoffs):
        LOGGER.info("Residual bank: attaching labels available at %s", cutoff.strftime("%Y-%m"))
        # The outer reference defines the current population. Only declared
        # forecast origins can contribute earlier residuals.
        predictions = combined.loc[combined.origin_month.isin(declared) | combined.origin_month.eq(cutoff)]
        residuals, horizon, paths, joint = residual_support(predictions, cutoff_histories[cutoff], cutoff, policy)
        table("residual_input_" + cutoff.strftime("%Y_%m"), residuals)
        horizon_parts.append(horizon)
        path_parts.append(paths)
        joint_parts.append(joint)
        eligible = residuals.loc[residuals.eligible]
        complete_joint = int(joint.complete_joint_path.sum())
        folds.append({"calibration_cutoff": cutoff, "model_id": "B1", "candidate_rows": len(residuals),
            "eligible_residual_rows": len(eligible), "eligible_prior_origins": int(eligible.origin_month.nunique()),
            "eligible_series": len(eligible[PAIR].drop_duplicates()), "supported_horizons": int(horizon.eligible_rows.gt(0).sum()),
            "complete_series_paths": int(paths.complete_path.sum()), "complete_joint_paths": complete_joint,
            "decision": "requires_predeclared_calibration_and_validation",
            "joint_support": "complete_historical_vectors_available" if complete_joint else "no_complete_current_population_vector"})
    for name, parts in [("horizon_support", horizon_parts), ("series_path_support", path_parts), ("joint_path_support", joint_parts)]:
        nonempty = [frame for frame in parts if len(frame)]
        table(name, pd.concat(nonempty, ignore_index=True) if nonempty else parts[0])
    table("snapshot_provenance", pd.DataFrame(provenance))
    summary = {"source_run_id": parent["run_id"], "model_id": "B1", "policy": policy,
        "declared_origins": len(declared), "available_declared_origins": sum(p["status"] == "available" and p["declared_forecast_origin"] for p in provenance),
        "outer_reproduction": "exact_for_both_frozen_origins", "folds": records(pd.DataFrame(folds)),
        "limitations": ["This bank is not fitted uncertainty and supplies no quantiles or procurement amounts.",
            "Overlapping forecast windows and shared shocks make residual rows dependent.",
            "B1 residuals cannot calibrate another model without its own out-of-time forecasts.",
            "Static master lacks publication vintages; inventory follows the existing next-month availability assumption.",
            "A complete series path is not a complete joint population; missing components are not filled here."]}
    for name, value in [("summary", summary), ("protocol", policy)]:
        path = stage / (name + ".json")
        write_json(path, value)
        written.append({"artifact_kind": name, "relative_path": path.name, "sha256": file_hash(path)})
    manifest = {"schema_version": 1, "bank_id": bank_id, "source_run_id": parent["run_id"],
        "source_manifest_sha256": file_hash(source / "manifest.json"), "source_archive_sha256": parent["archive_sha256"],
        "source_artifact_hashes": {n: artifacts[n]["sha256"] for n in required}, "policy_sha256": POLICY_HASH,
        "implementation_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}, "artifacts": written}
    write_json(stage / "manifest.json", manifest)
    validate_artifacts(stage, manifest)
    stage.rename(final)
    return final
