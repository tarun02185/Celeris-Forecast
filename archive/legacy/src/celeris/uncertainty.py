"""Audit earlier saved residuals and joint-path support without fitting intervals."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END, DEVELOPMENT_ORIGINS, prediction_keys, snapshot
from .contracts import KEY
from .diagnostics import records
from .features import origin_features
from .ingest import read_inputs
from .storage import file_hash, resolve_run, validate_artifacts, write_json
from .training import development_cutoff

LOGGER = logging.getLogger(__name__)
POLICY_HASH = "d81bb5bc07bbd4729d688a0975d3e70e57c2ae3e626d305d913706d89805610e"
PAIR = ["sku_id", "region"]
FORECAST_KEY = ["origin_month", "target_month", *PAIR]
PREDICTION_COLUMNS = [*FORECAST_KEY, "model_id", "horizon", "prediction", "fallback_reason",
                      "family", "channel", "customer_name"]


def load_uncertainty_protocol(path):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest() != POLICY_HASH:
        raise ValueError("Uncertainty audit requires the predeclared protocol")
    return policy


def validate_predictions(rows):
    """Check forecast structure without consulting finalized actuals or masks."""
    if rows.empty or rows.duplicated(["model_id", *FORECAST_KEY]).any():
        raise ValueError("Saved forecasts must be nonempty and unique")
    if rows[PREDICTION_COLUMNS].drop(columns="fallback_reason").isna().any().any():
        raise ValueError("Saved forecasts have missing keys, assignments or predictions")
    if (set(rows.origin_month) != set(pd.to_datetime(list(DEVELOPMENT_ORIGINS)))
            or rows.target_month.gt(DEVELOPMENT_END).any()):
        raise ValueError("Uncertainty audit requires the frozen development origins and targets")
    expected = (rows.target_month.dt.year - rows.origin_month.dt.year) * 12 + rows.target_month.dt.month - rows.origin_month.dt.month
    if (not rows.horizon.eq(expected).all() or not rows.horizon.between(1, 19).all()
            or not rows.target_month.dt.day.eq(1).all()
            or not np.isfinite(rows.prediction).all() or rows.prediction.lt(0).any()):
        raise ValueError("Invalid saved forecast dates, horizons or predictions")
    if not rows.groupby(["model_id", "origin_month", *PAIR]).size().eq(19).all():
        raise ValueError("Each saved series forecast must contain all 19 horizons")
    population = FORECAST_KEY + ["horizon", "family", "channel", "customer_name"]
    reference = None
    for _, group in rows.groupby("model_id", sort=True):
        keys = group[population].sort_values(FORECAST_KEY).reset_index(drop=True)
        if reference is not None and not reference.equals(keys):
            raise ValueError("Saved model forecast populations differ")
        reference = keys


def residual_support(predictions, history, cutoff, policy):
    """Use only cutoff-vintage labels, including measured zeros, for prior forecasts."""
    cutoff = development_cutoff(cutoff)
    current = predictions.loc[predictions.origin_month.eq(cutoff)]
    if current.empty:
        raise ValueError("No current forecast population at calibration cutoff")
    labels = history.loc[history.month.le(cutoff), KEY + ["target_value", "target_basis", "training_eligible"]]
    if labels.duplicated(KEY).any():
        raise ValueError("Calibration labels require unique monthly keys")
    labels = labels.rename(columns={"month": "target_month"})
    prior = predictions.loc[predictions.origin_month.lt(cutoff), PREDICTION_COLUMNS].copy()
    rows = prior.merge(labels, on=["target_month", *PAIR], how="left", validate="many_to_one", indicator=True)
    value = pd.to_numeric(rows.target_value, errors="coerce")
    rows["exclusion_reason"] = np.select([
        rows.target_month.gt(cutoff), rows.fallback_reason.eq("inactive_lifecycle"), rows._merge.ne("both"),
        ~rows.training_eligible.eq(True), ~rows.target_basis.isin(policy["measured_basis"]),
        ~np.isfinite(value) | value.lt(0),
    ], ["target_not_mature", "inactive_lifecycle", "missing_label", "ineligible_label", "unmeasured_basis", "invalid_value"], default="eligible")
    rows["eligible"] = rows.exclusion_reason.eq("eligible")
    rows["calibration_cutoff"] = cutoff
    rows["available_target"] = value.where(rows.eligible)
    rows["residual"] = (value - rows.prediction).where(rows.eligible)
    rows = rows.drop(columns=["target_value", "training_eligible", "_merge"])
    horizon_rows, series_rows, joint_rows = [], [], []
    for model, targets in current.groupby("model_id", sort=True):
        pool = rows.loc[rows.model_id.eq(model)]
        target_pairs = set(map(tuple, targets[PAIR].drop_duplicates().to_numpy()))
        for horizon in range(1, policy["horizons"] + 1):
            candidates = pool.loc[pool.horizon.eq(horizon)]
            eligible = candidates.loc[candidates.eligible]
            horizon_rows.append({"calibration_cutoff": cutoff, "model_id": model, "horizon": horizon,
                "candidate_rows": len(candidates), "eligible_rows": len(eligible),
                "eligible_series": len(eligible[PAIR].drop_duplicates()),
                "eligible_prior_origins": eligible.origin_month.nunique(),
                "status": "available_residuals_not_calibrated" if len(eligible) else "no_available_residuals"})
        for origin, block in pool.groupby("origin_month", sort=True):
            complete_pairs = set()
            for pair, path in block.groupby(PAIR, sort=True):
                eligible_horizons = path.loc[path.eligible, "horizon"]
                complete = (len(path) == policy["horizons"] and path.horizon.nunique() == policy["horizons"]
                            and set(eligible_horizons) == set(range(1, policy["horizons"] + 1)))
                if complete:
                    complete_pairs.add(pair)
                series_rows.append({"calibration_cutoff": cutoff, "model_id": model, "prior_origin": origin,
                    "sku_id": pair[0], "region": pair[1], "eligible_horizons": int(path.eligible.sum()),
                    "complete_path": complete, "in_current_population": pair in target_pairs})
            covered = len(target_pairs & complete_pairs)
            joint_rows.append({"calibration_cutoff": cutoff, "model_id": model, "prior_origin": origin,
                "required_series": len(target_pairs), "complete_current_series": covered,
                "unsupported_current_series": len(target_pairs) - covered,
                "complete_joint_path": bool(target_pairs) and covered == len(target_pairs)})
    series = pd.DataFrame(series_rows, columns=["calibration_cutoff", "model_id", "prior_origin", *PAIR,
                                               "eligible_horizons", "complete_path", "in_current_population"])
    joint = pd.DataFrame(joint_rows, columns=["calibration_cutoff", "model_id", "prior_origin", "required_series",
                                             "complete_current_series", "unsupported_current_series", "complete_joint_path"])
    return rows, pd.DataFrame(horizon_rows), series, joint


def audit_uncertainty(archive, output, run_id=None, protocol=Path("config/uncertainty_protocol.json")):
    policy = load_uncertainty_protocol(protocol)
    source, parent = resolve_run(output, run_id)
    validate_artifacts(source, parent)
    if file_hash(archive) != parent.get("archive_sha256"):
        raise ValueError("Input archive differs from saved run")
    artifacts = {a["artifact_kind"]: a for a in parent["artifacts"]}
    required = ["backtest_prediction", "origin_feature", "backtest_snapshot"]
    if not set(required).issubset(artifacts):
        raise ValueError("Uncertainty audit requires saved development backtests")
    # Deliberately do not read finalized actual_value, actual_basis or scoring_eligible.
    predictions = pd.read_parquet(source / artifacts["backtest_prediction"]["relative_path"], columns=PREDICTION_COLUMNS)
    features, snapshots = [pd.read_parquet(source / artifacts[n]["relative_path"]).drop(columns="run_id", errors="ignore") for n in required[1:]]
    validate_predictions(predictions)
    frames, _, _ = read_inputs(archive)
    inputs, horizons, series, joints, provenance = [], [], [], [], []
    folds = []
    for origin in pd.to_datetime(list(DEVELOPMENT_ORIGINS)):
        LOGGER.info("Uncertainty support: rebuilding labels available at %s", origin.strftime("%Y-%m"))
        history, _, detail = snapshot(frames, origin.strftime("%Y-%m"))
        expected = snapshots.loc[snapshots.origin_month.eq(origin)]
        if len(expected) != 1 or expected.iloc[0].source_prefix_hash != detail["source_prefix_hash"]:
            raise ValueError("Uncertainty source prefix differs from saved snapshot")
        rebuilt = origin_features(history, origin)
        keys = prediction_keys(history, origin).rename(columns={"month": "target_month"}).assign(origin_month=origin)
        try:
            pd.testing.assert_frame_equal(rebuilt.sort_values(PAIR).reset_index(drop=True),
                features.loc[features.origin_month.eq(origin), rebuilt.columns].sort_values(PAIR).reset_index(drop=True),
                check_dtype=False, check_exact=True)
            columns = FORECAST_KEY + ["family", "channel", "customer_name"]
            reference = predictions.loc[predictions.origin_month.eq(origin) & predictions.model_id.eq(predictions.model_id.iloc[0])]
            pd.testing.assert_frame_equal(keys[columns].sort_values(FORECAST_KEY).reset_index(drop=True),
                reference[columns].sort_values(FORECAST_KEY).reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError("Uncertainty features or commercial population differ from saved inputs") from error
        residuals, horizon, paths, joint = residual_support(predictions, history, origin, policy)
        inputs.append(residuals)
        horizons.append(horizon)
        series.append(paths)
        joints.append(joint)
        provenance.append(detail)
        for model in sorted(predictions.model_id.unique()):
            h = horizon.loc[horizon.model_id.eq(model)]
            p = paths.loc[paths.model_id.eq(model)]
            j = joint.loc[joint.model_id.eq(model)]
            complete_joint = int(j.complete_joint_path.sum())
            folds.append({"calibration_cutoff": origin, "model_id": model,
                "eligible_residual_rows": int(h.eligible_rows.sum()),
                "supported_horizons": int(h.eligible_rows.gt(0).sum()),
                "complete_series_paths": int(p.complete_path.sum()), "complete_joint_paths": complete_joint,
                "decision": "requires_separately_predeclared_calibration_and_validation" if complete_joint else "unavailable_from_saved_backtests"})
    summary = {"source_run_id": parent["run_id"], "policy": policy, "folds": records(pd.DataFrame(folds)),
        "scope": "Saved outer development forecasts only; no refit, inner-validation or newly generated calibration forecasts.",
        "limitations": ["Support counts are not coverage, effective sample size or calibration approval.",
            "No quantiles, sample paths or procurement amounts have been generated.",
            "Zero joint support rejects only this saved-residual construction, not all possible uncertainty methods.",
            "Static master publication vintages are absent; inventory uses the existing next-month availability assumption.",
            "Missing prior series and partial horizons cannot be filled by dropping targets or stitching origins."]}
    audit_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    root = Path(output).resolve() / "uncertainty_support" / parent["run_id"]
    stage, final = root / (".staging_" + audit_id), root / audit_id
    stage.mkdir(parents=True, exist_ok=False)
    def combine(parts):
        nonempty = [frame for frame in parts if len(frame)]
        return pd.concat(nonempty, ignore_index=True) if nonempty else parts[0].copy()

    tables = {"residual_input": combine(inputs), "horizon_support": combine(horizons),
              "series_path_support": combine(series), "joint_path_support": combine(joints),
              "calibration_snapshot": pd.DataFrame(provenance)}
    for name, frame in tables.items():
        frame.to_parquet(stage / f"{name}.parquet", index=False)
    write_json(stage / "summary.json", summary)
    write_json(stage / "protocol.json", policy)
    manifest = {"schema_version": 1, "audit_id": audit_id, "source_run_id": parent["run_id"],
        "source_manifest_sha256": file_hash(source / "manifest.json"), "source_archive_sha256": parent["archive_sha256"],
        "source_artifact_hashes": {n: artifacts[n]["sha256"] for n in required}, "policy_sha256": POLICY_HASH,
        "implementation_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "artifacts": [{"artifact_kind": p.stem, "relative_path": p.name, "sha256": file_hash(p),
                       "row_count": len(tables[p.stem]) if p.stem in tables else None} for p in sorted(stage.iterdir())]}
    write_json(stage / "manifest.json", manifest)
    validate_artifacts(stage, manifest)
    stage.rename(final)
    return final
