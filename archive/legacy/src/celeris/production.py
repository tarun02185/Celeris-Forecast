"""Explicitly approved, one-time production refit. No evaluation or activation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .challenger_features import _extra_at_snapshot, numeric_features
from .contracts import KEY, PipelineConfig
from .enrichment import history_interactions
from .experiment_evidence import _validated
from .forecast import baseline_forecast, submission, test_keys
from .ingest import read_inputs
from .model import constrained_prediction
from .objective_models import PARAMETERS, fit_fixed, load_objective_predictor, target_contract
from .objective_preflight import protected_inventory, source_identity
from .objective_protocol import check_protected, environment
from .pipeline import validate_run, validate_saved_contract
from .prices import attach_forecast_prices, build_price_schedule
from .references import clean_events
from .storage import RunWriter, atomic_json, file_hash, resolve_run, validate_artifacts, write_json
from .training import TemporalExamples, feature_matrix, frame_hash

MODEL_ID = "TW15_PRODUCTION"
CUTOFF = "2026-10"
NUMERIC = numeric_features(["long", "group", "season"])


def recipe():
    return {"version": 1, "model_id": MODEL_ID, "development_candidate": "V2_A_TW15",
        "objective": "Tweedie:variance_power=1.5", "iterations": 130, "parameters": PARAMETERS,
        "numeric": NUMERIC, "origin": CUTOFF, "forecast_end": "2028-05", "expected_rows": 58219,
        "archive_sha256": "7a32aff920c94ed363280ed31c7236fe49ebc302978acbab830bfba82192c395",
        "source_run_id": "20261128T063047Z_378d95e8",
        "source_manifest_sha256": "e2c2a009195ce69ecc2db66d6cf7a091c8e2e53200137d6a91c600ef7ae850c9",
        "evidence_id": "20261129T102153592625Z_1f49b935",
        "evidence_manifest_sha256": "bc0d440548a37a766feeb6d85154942219386c7bdaef53bd404652e783119a79",
        "labels": "eligible_known_requests_or_trusted_shipment_proxy; unit weights; missing excluded",
        "closed_period_permission": "April 2025-October 2026 admitted only for final fit and origin features",
        "availability": "sales load strictly before following month; existing inventory next-month assumption; static master supplied",
        "training_origins": "existing quarterly origin schedule; origin-local cleaning/features; labels through October 2026",
        "transform": "s=max(1,max(training_labels)/1000); train y/s; infer s*Exponent once",
        "constraints": "B1 if observed_count_12<3; lifecycle zeros; nonnegative; half-up rounding",
        "validation_scope": "development_only; no new tuning, scoring or independent holdout claim",
        "activation": "inactive; original pointer unchanged; isolated release default only"}


def validate_policy(policy):
    if policy != recipe():
        raise ValueError("Unsupported production policy; a changed recipe needs a separate decision")


class ProductionExamples(TemporalExamples):
    """Separate admission boundary; development callers retain their original guard."""
    def __init__(self, frames, policy):
        validate_policy(policy)
        super().__init__(frames)

    @staticmethod
    def cutoff(value):
        value = pd.Timestamp(value)
        if pd.isna(value) or value != value.to_period("M").to_timestamp() or value > pd.Timestamp(CUTOFF):
            raise ValueError("Production examples exceed the approved October 2026 boundary")
        return value

    def features_at(self, origin):
        original = super().features_at(origin)
        history, _, _ = self.at(origin)
        extras = _extra_at_snapshot(history, original[["month", "sku_id", "region", "family"]], origin)
        result = history_interactions(original).merge(extras.drop(columns="family"), on=KEY, validate="one_to_one")
        for group in ("family_region", "region"):
            denominator = result[f"{group}_observed_monthly_sum_12"]
            result[f"{group}_own_level_share"] = result.mean_12 / denominator.where(denominator.gt(0))
        return result


def _sources(output, policy):
    source, parent = resolve_run(output, policy["source_run_id"])
    if file_hash(source / "manifest.json") != policy["source_manifest_sha256"]:
        raise ValueError("Production source manifest changed")
    if (parent.get("archive_sha256") != policy["archive_sha256"]
            or parent["config"]["cutoff_month"] != policy["origin"]
            or parent["config"]["forecast_end"] != policy["forecast_end"]
            or parent["config"]["expected_test_rows"] != policy["expected_rows"]):
        raise ValueError("Production source input or submission contract differs")
    validate_artifacts(source, parent)
    bundle, _ = _validated(output, "objective_experiments", policy["evidence_id"], policy["evidence_manifest_sha256"])
    summary = json.loads((bundle / "summary.json").read_text(encoding="utf-8"))
    if summary["selected_development_candidate"] != policy["development_candidate"]:
        raise ValueError("Production candidate differs from the verified selection")
    return source, parent


def freeze_production(output, approval_path):
    approval = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    policy = recipe()
    if (approval.get("decision") != "approved" or approval.get("policy") != policy
            or not approval.get("user_response") or not approval.get("recorded_utc")):
        raise ValueError("Explicit approval of the exact production policy is required")
    source = source_identity()
    if source["working_tree_status"] or environment()["versions"]["catboost"] != "1.2.10":
        raise ValueError("Production freeze requires clean committed source and locked CatBoost")
    _sources(output, policy)
    protected = protected_inventory(output)
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    destination = Path(output).resolve() / "production_freezes" / identity
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "policy.json", policy)
    write_json(destination / "approval.json", approval)
    write_json(destination / "freeze.json", {"freeze_id": identity, "source": source,
        "environment": environment(), "policy_sha256": file_hash(destination / "policy.json"),
        "approval_sha256": file_hash(destination / "approval.json"), "protected_inventory": protected})
    return destination


def read_freeze(path, current=False):
    path = Path(path).resolve()
    frozen = json.loads((path / "freeze.json").read_text(encoding="utf-8"))
    policy = json.loads((path / "policy.json").read_text(encoding="utf-8"))
    validate_policy(policy)
    approval = json.loads((path / "approval.json").read_text(encoding="utf-8"))
    if (file_hash(path / "policy.json") != frozen["policy_sha256"]
            or file_hash(path / "approval.json") != frozen["approval_sha256"]
            or approval.get("decision") != "approved" or approval.get("policy") != policy):
        raise ValueError("Production policy or approval changed")
    if current and (frozen["source"] != source_identity() or frozen["environment"] != environment()):
        raise ValueError("Production executable or environment differs from the freeze")
    return frozen, policy


def production_forecast(model, features, history, master, keys):
    baseline = baseline_forecast(history, master, keys, CUTOFF, "B1").rename(
        columns={"month": "target_month", "point": "prediction"})
    forecast = constrained_prediction(model, features, baseline, master, MODEL_ID, NUMERIC).rename(
        columns={"target_month": "month", "prediction": "point"})
    forecast["forecast_basis"] = "approved_tweedie_production_refit_development_validation_only"
    forecast["assumptions_json"] = json.dumps({"origin": CUTOFF, "model": MODEL_ID,
        "features": "A_ALL history/calendar/static-master/long/group/season; no macro",
        "short_history": "B1 if fewer than 3 eligible months in trailing 12",
        "rounding": "half_up", "validation": "development_only"})
    return forecast


def refit_production(archive, output, freeze_path):
    started = time.perf_counter()
    freeze_path = Path(freeze_path).resolve()
    frozen, policy = read_freeze(freeze_path)
    published = freeze_path / "published.json"
    if published.exists():
        saved = json.loads(published.read_text())
        path, _ = resolve_run(output, saved["run_id"])
        if file_hash(path / "manifest.json") != saved["manifest_sha256"]:
            raise ValueError("Published production manifest changed")
        verify_production(output, saved["run_id"])
        return path
    read_freeze(freeze_path, current=True)
    if file_hash(archive) != policy["archive_sha256"]:
        raise ValueError("Production input archive differs")
    source, parent = _sources(output, policy)
    check_protected(output, frozen["protected_inventory"])
    with (freeze_path / "fit_access.json").open("x", encoding="utf-8") as stream:
        json.dump({"started_utc": datetime.now(timezone.utc).isoformat(), "fits_authorized": 1,
                   "scoring_authorized": False}, stream)
    new_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    writer = RunWriter(output, new_id)
    try:
        frames, _, _ = read_inputs(archive)
        builder = ProductionExamples(frames, policy)
        history, master, snapshot = builder.at(CUTOFF)
        config = PipelineConfig.model_validate(parent["config"])
        keys = test_keys(frames["test"], master, config)
        original_keys = pd.read_parquet(source / "test_key.parquet").drop(columns="run_id")
        pd.testing.assert_frame_equal(keys, original_keys)
        train = builder.build(CUTOFF)
        if (not train.target_month.le(pd.Timestamp(CUTOFF)).all()
                or not train.origin_month.lt(train.target_month).all()
                or set(train.horizon.unique()) != set(range(1, 20))):
            raise ValueError("Production training population violates temporal or horizon support")
        # Future customer/channel assignments never supply model inputs. Unseen pairs
        # retain unknown features and take the unchanged B1 short-history fallback.
        available = builder.features_at(CUTOFF).drop(columns="test_row_index")
        features = keys[KEY + ["test_row_index"]].merge(available, on=KEY, how="left", validate="one_to_one")
        writer.table("production_training", train)
        writer.table("production_features", features)
        # Fit the persisted population so parquet's NaN representation and datetime
        # units cannot make the recorded input hash differ on independent replay.
        train = pd.read_parquet(writer.stage / "production_training.parquet").drop(columns="run_id")
        features = pd.read_parquet(writer.stage / "production_features.parquet").drop(columns="run_id")
        writer.table("production_history", history)
        writer.table("production_master", master)
        writer.table("production_snapshots", builder.provenance())
        writer.json("production_snapshot", snapshot)
        for name in ("policy", "approval", "freeze"):
            writer.json("production_" + name, json.loads((freeze_path / (name + ".json")).read_text()))
        model, spec = fit_fixed(writer.stage, "production_model", train, NUMERIC, policy["objective"], policy["iterations"])
        writer.register("production_model", writer.stage / "production_model.cbm")
        writer.register("production_model_spec", writer.stage / "production_model.json")
        forecast = production_forecast(model, features, history, master, keys)
        prices = build_price_schedule(history, master, keys, clean_events(frames["events_calendar"]), CUTOFF)
        forecast = attach_forecast_prices(forecast, prices)
        replaced = {"forecast", "submission", "price_schedule", "analytics", "model_run", "quality_report"}
        for artifact in parent["artifacts"]:
            if artifact["artifact_kind"] in replaced:
                continue
            src, dst = source / artifact["relative_path"], writer.stage / artifact["relative_path"]
            if src.suffix == ".parquet":
                table = pq.read_table(src)
                table = table.set_column(table.column_names.index("run_id"), "run_id", pa.array([new_id] * table.num_rows))
                pq.write_table(table, dst)
            else:
                shutil.copyfile(src, dst)
            writer.register(artifact["artifact_kind"], dst, artifact.get("row_count"))
        writer.table("forecast", forecast)
        writer.table("price_schedule", prices)
        writer.csv("submission", submission(forecast, keys))
        limitations = ["Production Tweedie refit has development validation only; no independent final holdout score.",
            "April 2025-October 2026 data was authorized solely for final training/features, never tuning or scoring.",
            "Inherited historical and development tables retain their original populations and models.",
            "Static master publication vintages and next-month inventory availability remain assumptions.",
            "No calibrated intervals, macro-sensitive inference, event effects or launch-ramp model.",
            "Forecast revenue uses estimated prices and supplied future annual changes."]
        report = json.loads((source / "quality_report.json").read_text())
        report.update(forecast_rows=len(forecast), forecast_priced_rows=int(forecast.price_estimate_usd.notna().sum()),
            fallback_counts=forecast.fallback_reason.fillna("tweedie_model").value_counts().to_dict(), limitations=limitations)
        writer.json("quality_report", report)
        models = pd.read_parquet(source / "model_run.parquet").drop(columns="run_id")
        models["record_scope"] = "inherited_development_or_baseline"
        writer.table("model_run", pd.concat([models, pd.DataFrame([{"model_id": MODEL_ID,
            "model_family": "CatBoost_Tweedie_1.5", "train_cutoff": pd.Timestamp(CUTOFF),
            "config_json": json.dumps(policy), "feature_hash": frame_hash(feature_matrix(train, NUMERIC)),
            "label_policy": policy["labels"], "covariate_policy": policy["availability"],
            "artifact_path": "production_model.cbm", "fit_seconds": spec["fit_seconds"],
            "record_scope": "approved_production_refit"}])], ignore_index=True))
        manifest = {**parent, "run_id": new_id, "created_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint": "approved_tweedie_production_refit", "selected_model": MODEL_ID,
            "production_refit": True, "locked_evaluation_run": False, "activation": "inactive",
            "source_run_id": parent["run_id"], "source_manifest_sha256": policy["source_manifest_sha256"],
            "production_policy_sha256": frozen["policy_sha256"], "production_source": frozen["source"],
            "production_freeze_id": frozen["freeze_id"], "validation_scope": "development_only",
            "environment": {**parent["environment"], **environment(), "device": "CPU",
                "gpu_fallback_reason": "Approved fixed CPU recipe"},
            "limitations": limitations, "elapsed_scope": "production_refit_only",
            "elapsed_seconds": time.perf_counter() - started}
        replay = verify_production_path(writer.stage, manifest, check_artifacts=False)
        writer.json("production_replay", replay)
        writer.catalog()
        validate_artifacts(writer.stage, {"artifacts": writer.artifacts})
        validate_saved_contract(writer.stage, manifest)
        check_protected(output, frozen["protected_inventory"])
        read_freeze(freeze_path, current=True)
        writer.publish(manifest, activate=False)
        atomic_json(published, {"run_id": new_id, "manifest_sha256": file_hash(writer.final / "manifest.json")})
        return writer.final
    except Exception as error:
        writer.json("production_failure", {"error": str(error), "retry": "requires separate review; never automatic"})
        raise


def verify_production_path(path, manifest, check_artifacts=True):
    """Independent raw-formula reconstruction; comparisons are replay, never scoring."""
    path = Path(path)
    if check_artifacts:
        validate_artifacts(path, manifest)
        validate_saved_contract(path, manifest)
    def table(name):
        return pd.read_parquet(path / (name + ".parquet")).drop(columns="run_id", errors="ignore")
    policy = json.loads((path / "production_policy.json").read_text())
    validate_policy(policy)
    if (manifest.get("selected_model") != MODEL_ID or manifest.get("validation_scope") != "development_only"
            or manifest.get("locked_evaluation_run") or manifest.get("activation") != "inactive"
            or file_hash(path / "production_policy.json") != manifest["production_policy_sha256"]):
        raise ValueError("Production identity or validation claim differs")
    approval = json.loads((path / "production_approval.json").read_text())
    frozen = json.loads((path / "production_freeze.json").read_text())
    if (approval.get("decision") != "approved" or approval.get("policy") != policy
            or file_hash(path / "production_approval.json") != frozen["approval_sha256"]
            or frozen["policy_sha256"] != manifest["production_policy_sha256"]
            or frozen["source"] != manifest["production_source"]):
        raise ValueError("Production approval differs")
    model = load_objective_predictor(path, "production_model")
    for name in ("depth", "learning_rate", "random_seed", "task_type", "boosting_type", "border_count", "max_ctr_complexity", "l2_leaf_reg"):
        actual, expected = model.model.get_all_params()[name], policy["parameters"][name]
        if not (np.isclose(actual, expected) if isinstance(expected, (int, float)) else actual == expected):
            raise ValueError("Saved model parameters differ from the approved recipe")
    train, features = table("production_training"), table("production_features")
    if (frame_hash(train) != model.spec["training_frame_sha256"]
            or target_contract(train, policy["objective"]) != model.spec["contract"]
            or model.spec["iterations"] != 130 or model.numeric != NUMERIC
            or not train.target_month.le(pd.Timestamp(CUTOFF)).all()
            or not train.feature_cutoff.eq(train.origin_month).all()
            or not train.origin_month.lt(train.target_month).all()):
        raise ValueError("Production training/feature contract differs")
    raw = model.model.predict(feature_matrix(features, NUMERIC), prediction_type="RawFormulaVal", thread_count=4)
    independent = np.exp(raw) * model.spec["contract"]["target_scale"]
    if not np.allclose(independent, model.predict(features), rtol=0, atol=1e-9):
        raise ValueError("Production exponential reconstruction differs")
    class RawPredictor:
        def predict(self, matrix):
            return independent
    expected = production_forecast(RawPredictor(), features, table("production_history"),
                                  table("production_master"), table("test_key"))
    saved = table("forecast")
    pd.testing.assert_frame_equal(saved[KEY + ["test_row_index"]], expected[KEY + ["test_row_index"]])
    if (not np.allclose(saved.point, expected.point, rtol=0, atol=1e-9)
            or not saved.forecast_integer.equals(expected.forecast_integer)
            or not saved.fallback_reason.equals(expected.fallback_reason)
            or not saved.model_id.eq(MODEL_ID).all()):
        raise ValueError("Saved production forecast does not replay")
    return {"status": "valid", "model_id": MODEL_ID, "training_rows": len(train),
        "forecast_rows": len(saved), "iterations": 130, "target_scale": model.spec["contract"]["target_scale"],
        "maximum_replay_error": float(np.max(np.abs(saved.point - expected.point))),
        "evaluation_performed": False, "activation": "none"}


def verify_production(output, run_id):
    path, manifest = resolve_run(output, run_id)
    validate_run(output, run_id)
    return verify_production_path(path, manifest)
