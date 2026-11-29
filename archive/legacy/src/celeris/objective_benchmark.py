"""Bounded development-only execution from a committed, immutable v2 freeze."""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from .challengers import ROLES
from .challenger_features import numeric_features
from .diagnostics import KEYS, SHARED, attach_cohorts
from .objective_models import OBJECTIVES, fit_fixed, select_iterations
from .objective_protocol import CANDIDATES, check_protected, read_freeze, source_bundle
from .objective_selection import select_objectives
from .specialization import audit_support, horizon_band, route_predictions
from .storage import RunWriter, file_hash, write_json
from .training import frame_hash

LOGGER = logging.getLogger(__name__)
REFERENCES = ["B1", "B2", "A_ALL", "C_25"]


def load_inputs(source, policy):
    def table(name):
        return pd.read_parquet(source / f"{name}.parquet").drop(columns="run_id", errors="ignore")
    references = table("predictions")
    references = references.loc[references.model_id.isin(REFERENCES)].copy()
    if policy["inputs"]["numeric_features"] != numeric_features(["long", "group", "season"]):
        raise ValueError("Frozen A_ALL feature allowlist changed")
    audits = policy["inputs"]["folds"]
    if len(audits) != 2 or {a["origin"] for a in audits} != set(policy["origins"]):
        raise ValueError("Exactly the two frozen development folds are required")
    inherited = json.loads((source / "fits.json").read_text(encoding="utf-8"))
    prepared, features = {}, []
    for audit in audits:
        origin = audit["origin"]
        old_fit = [f for f in inherited if f["model_id"] == "A_ALL" and f["origin_month"] == origin]
        if len(old_fit) != 1 or audit["inherited_iterations"] != old_fit[0]["selected_iterations"]:
            raise ValueError("Inherited A_ALL tree count changed")
        prefix = f"features_{origin.replace('-', '_')}_"
        roles = {r: table(prefix + r) for r in ROLES}
        probe = table(prefix + "prediction")
        for role, rows in {**roles, "prediction": probe}.items():
            if frame_hash(rows) != audit["roles"][role]["frame_sha256"]:
                raise ValueError("Frozen development role or feature values changed")
        if audit_support(roles, origin) != audit["support"]:
            raise ValueError("Frozen support eligibility changed")
        base = references.loc[references.origin_month.eq(pd.Timestamp(origin)) & references.model_id.eq("B1")].sort_values(KEYS).reset_index(drop=True)
        global_points = references.loc[references.origin_month.eq(pd.Timestamp(origin)) & references.model_id.eq("A_ALL")].sort_values(KEYS).reset_index(drop=True)
        probe = probe.sort_values(["origin_month", "month", "sku_id", "region"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(base[KEYS], probe.rename(columns={"month": "target_month"})[KEYS], check_dtype=False, check_exact=True)
        prepared[origin] = (roles, probe, base, global_points, audit)
        features.append(probe[["origin_month", "feature_cutoff", "sku_id", "region", "observed_count_12", "positive_count_12"]].drop_duplicates())
    features = pd.concat(features, ignore_index=True)
    attach_cohorts(references, features)
    for record in policy["inputs"]["populations"]:
        rows = references.loc[references.model_id.eq(record["model_id"])]
        if (len(rows) != record["predicted_rows"] or int(rows.scoring_eligible.sum()) != record["scored_rows"]
                or frame_hash(rows[KEYS + SHARED].sort_values(KEYS).reset_index(drop=True)) != record["population_sha256"]):
            raise ValueError("Frozen development scoring population changed")
    return references, prepared, features


def constrained_points(base, probe, raw, model):
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (len(base),) or not np.isfinite(raw).all():
        raise ValueError("Nonfinite or incomplete objective output")
    result = base.copy()
    result["model_id"] = model
    inactive = base.fallback_reason.eq("inactive_lifecycle")
    short = probe.observed_count_12.fillna(0).lt(3) & ~inactive
    use = ~(inactive | short)
    result["raw_prediction"] = raw
    result.loc[use, "prediction"] = np.maximum(raw[use], 0)
    result.loc[use, "fallback_reason"] = None
    result.loc[short, "fallback_reason"] = model.lower() + "_short_history_b1"
    result["prediction_source"] = np.select([inactive, short], ["inactive_lifecycle", "short_history_B1"], default=model)
    result["clipped"] = use & (raw < 0)
    if not np.isfinite(result.prediction).all() or (result.prediction >= np.iinfo(np.int64).max).any():
        raise ValueError("Invalid final objective point")
    result["forecast_integer"] = np.floor(result.prediction + .5).astype("int64")
    result["forecast_basis"] = "development_only_objective_candidate"
    result["assumptions_json"] = json.dumps({"model": model, "activation": "none", "features": "A_ALL"})
    return result


def execute_matrix(writer, policy, references, prepared, features):
    """No retries. A specialist fit failure fails its candidates, not its support gate."""
    numeric = policy["inputs"]["numeric_features"]
    fits, outcomes, parts = [], [], []
    def fit(origin, stem, train, objective, count, kind, group, selector=None):
        LOGGER.info("Fitting %s (%s, %s, %s trees)", stem, objective, len(train), count)
        started = time.perf_counter()
        record = {"stem": stem, "origin": origin, "kind": kind, "group": group,
            "status": "started", "objective": objective, "iterations": count, "selector": selector}
        fits.append(record)
        try:
            predictor, spec = fit_fixed(writer.stage, stem, train, numeric, objective, count)
            record.update(status="complete", spec=spec, elapsed_seconds=time.perf_counter() - started)
            return predictor
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__, error=str(error), elapsed_seconds=time.perf_counter() - started)
            raise
        finally:
            write_json(writer.stage / "fit_progress.json", fits)
    def save(model, rows):
        rows = pd.concat(rows, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
        attach_cohorts(pd.concat([references, rows], ignore_index=True), features)
        writer.table("predictions_" + model.lower(), rows)
        parts.append(rows)
        outcomes.append({"model_id": model, "status": "complete", "prediction_rows": len(rows)})
    def failed(models, error):
        for model in models:
            outcomes.append({"model_id": model, "status": "failed", "error_type": type(error).__name__, "reason": str(error)})
        LOGGER.warning("Candidate failure retained: %s: %s", models, error)
    for model, objective in OBJECTIVES.items():
        candidate = []
        try:
            for origin, (roles, probe, base, _, _) in prepared.items():
                stem = model.lower() + "_" + origin.replace("-", "_")
                LOGGER.info("Selecting %s on strictly inner roles", stem)
                count, selector = select_iterations(roles["inner_fit"], roles["inner_validation"], numeric, objective,
                    maximum=policy["selector_maximum"])
                writer.json(stem + "_selector", selector)
                predictor = fit(origin, stem, roles["refit"], objective, count, "objective", model, selector)
                started = time.perf_counter()
                raw = predictor.predict(probe)
                fits[-1]["inference_seconds"] = time.perf_counter() - started
                candidate.append(constrained_points(base, probe, raw, model))
            save(model, candidate)
        except Exception as error:
            failed([model], error)
    for kind, models in (("family", ["V2_B_FAMILY", "V2_B_GLOBAL50"]), ("band", ["V2_C_BANDS"])):
        candidate = {model: [] for model in models}
        try:
            for origin, (roles, probe, base, global_points, audit) in prepared.items():
                replacements = {}
                for number, support in enumerate(audit["support"]):
                    if support["kind"] != kind or not support["supported"]:
                        continue
                    name = support["value"]
                    train_mask = roles["refit"].family.eq(name) if kind == "family" else horizon_band(roles["refit"].horizon).eq(name)
                    probe_mask = probe.family.eq(name) if kind == "family" else horizon_band(probe.horizon).eq(name)
                    stem = f"{kind}_{origin.replace('-', '_')}_{number}"
                    predictor = fit(origin, stem, roles["refit"].loc[train_mask], "MAE", audit["inherited_iterations"], kind, name)
                    selected = probe.loc[probe_mask]
                    raw = selected.rename(columns={"month": "target_month"})[KEYS].copy()
                    started = time.perf_counter()
                    raw["raw_prediction"] = predictor.predict(selected) if len(selected) else np.array([])
                    fits[-1]["inference_seconds"] = time.perf_counter() - started
                    replacements[name] = raw
                for model in models:
                    candidate[model].append(route_predictions(base, global_points, probe, replacements,
                        kind=kind, model_id=model, weight=.5 if model == "V2_B_GLOBAL50" else 1.))
            for model in models:
                save(model, candidate[model])
        except Exception as error:
            failed(models, error)
    outcomes.append({"model_id": "V2_D_C25_GLOBAL", "status": "skipped",
        "reason": policy["correction_audit"]["status"], "correction_tested": False})
    if len(fits) > policy["limits"]["saved_refit_models"]:
        raise ValueError("Declared fit budget exceeded")
    if sorted(r["model_id"] for r in outcomes if r["status"] != "skipped") != sorted(CANDIDATES):
        raise ValueError("Candidate outcome coverage differs from declared matrix")
    return pd.concat([references, *parts], ignore_index=True), fits, outcomes


def benchmark_objectives(output, freeze):
    output, freeze = Path(output).resolve(), Path(freeze).resolve()
    receipt, policy = read_freeze(freeze, require_current_source=True)
    identity = receipt["freeze_id"]
    if freeze != output / "objective_freezes" / identity:
        raise ValueError("Execution requires the original freeze directory")
    source = source_bundle(output, policy)
    check_protected(output, receipt["protected_inventory"])
    references, prepared, features = load_inputs(source, policy)
    claim = output / "objective_claims" / (identity + ".json")
    claim.parent.mkdir(parents=True, exist_ok=True)
    with claim.open("x", encoding="utf-8") as stream:
        json.dump({"freeze_sha256": file_hash(freeze / "freeze.json"),
            "started_utc": datetime.now(timezone.utc).isoformat(), "retry": "prohibited"}, stream)
    writer = RunWriter(output, identity)
    writer.final = output / "objective_experiments" / identity
    started = time.perf_counter()
    try:
        for name in ("protocol", "freeze"):
            shutil.copyfile(freeze / f"{name}.json", writer.stage / f"{name}.json")
            writer.register(name, writer.stage / f"{name}.json")
        predictions, fits, outcomes = execute_matrix(writer, policy, references, prepared, features)
        writer.table("predictions", predictions)
        writer.json("fits", fits)
        writer.json("outcomes", outcomes)
        complete = [r["model_id"] for r in outcomes if r["status"] == "complete"]
        selected, tables = select_objectives(predictions, features, policy["old_policy"], complete)
        for name, frame in tables.items():
            writer.table(name, frame)
            writer.csv(name, frame)
            # CSV and Parquet have distinct artifact identities.
            writer.artifacts[-1]["artifact_kind"] = name + "_csv"
        check_protected(output, receipt["protected_inventory"])
        writer.json("summary", {"selected_development_candidate": selected, "activation": "none",
            "status": "development_complete", "completed_candidates": complete,
            "elapsed_seconds": time.perf_counter() - started,
            "protected_files_unchanged": len(receipt["protected_inventory"]),
            "holdout_access": "none", "independent_final_evaluation": False,
            "limitations": ["Repeatedly reused, overlapping development folds; not independent final validation",
                "Inner validation supports only horizons 1-5; specialists inherit global counts",
                "No production refit, active-run change, or submission replacement"]})
        registered = {a["relative_path"] for a in writer.artifacts}
        for path in sorted(writer.stage.iterdir()):
            if path.is_file() and path.name not in registered:
                writer.register(path.name.replace(".", "_"), path)
        writer.publish({"run_id": identity, "kind": "objective_specialization_v2", "status": "complete",
            "activation": "none", "source_bundle": policy["source_bundle"],
            "source_run_id": policy["inputs"]["source_run_id"],
            "source_manifest_sha256": policy["source_manifest_sha256"],
            "protocol_sha256": receipt["protocol_sha256"], "freeze_sha256": file_hash(freeze / "freeze.json")}, activate=False)
        return writer.final
    except Exception as error:
        write_json(writer.stage / "failure.json", {"status": "failed", "error_type": type(error).__name__,
            "reason": str(error), "retry": "requires a separately declared new freeze"})
        raise
