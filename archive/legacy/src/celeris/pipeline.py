from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from .cleaning import clean_history, clean_master
from .contracts import KEY, PipelineConfig
from .forecast import baseline_forecast, submission, test_keys, validate_lifecycle, validate_submission
from .ingest import raw_records, read_inputs
from .ledger import Ledger
from .prices import attach_forecast_prices, build_price_schedule
from .references import clean_events, clean_inventory, clean_macro, event_exposure, recover_targets
from .storage import RunWriter, file_hash, resolve_run, validate_artifacts, write_json


LIMITATIONS = [
    "Provisional CPU baseline submission; candidate evaluation does not automatically promote a champion.",
    "Unresolved keys, unit/currency errors and monthly collisions are excluded conservatively.",
    "Mixed macro scales remain unknown; duplicate month medians are provisional, not verified truth.",
    "Shipment proxies are not independently verified unconstrained demand.",
    "No launch-ramp, cannibalization or calibrated uncertainty yet.",
    "Forecast sales value uses estimated prices and approximate supplied future annual changes.",
    "Development snapshots respect load timestamps; reference publication vintages remain assumptions.",
]


def run_pipeline(archive, output, config=None):
    config = config or PipelineConfig()
    started = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    writer = RunWriter(output, run_id)
    try:
        frames, sources, profiles = read_inputs(archive)
        ledger = Ledger()
        master = clean_master(frames["sku_master"], frames["train"], ledger)
        history, lineage = clean_history(frames["train"], master, ledger, config)
        inventory = clean_inventory(frames["inventory_stockouts"])
        events = clean_events(frames["events_calendar"])
        exposures = event_exposure(history, events)
        history = recover_targets(history, inventory, events, exposures, lineage, ledger)
        macro = clean_macro(frames["macro_indicators"], ledger, config.cutoff_month)
        keys = test_keys(frames["test"], master, config)
        prices = build_price_schedule(history, master, keys, events, config.cutoff_month)
        forecasts, model_runs = {}, []
        feature_hash = sha256(pd.util.hash_pandas_object(history, index=False).values.tobytes()).hexdigest()
        for name in ["B1", "B2"]:
            fit_start = time.perf_counter()
            forecasts[name] = attach_forecast_prices(baseline_forecast(history, master, keys, config.cutoff_month, name), prices)
            validate_lifecycle(forecasts[name], master)
            model_runs.append({"model_id": name, "model_family": "seasonal_naive" if name == "B1" else "recent_mean",
                               "train_cutoff": pd.Timestamp(config.cutoff_month), "config_json": config.model_dump_json(),
                               "feature_hash": feature_hash, "label_policy": "known_requests_else_trusted_shipment_proxy",
                               "covariate_policy": "origin_history_only_supplied_lifecycle", "artifact_path": "baseline_forecast.parquet",
                               "fit_seconds": time.perf_counter() - fit_start})
        final = forecasts[config.baseline]
        exported = submission(final, keys)
        raw = raw_records(frames, ledger.dispositions)
        tables = {"source_file": sources, "raw_record": raw, "dim_sku": master, "observation": history,
                  "observation_source": lineage, "inventory_stockout": inventory, "business_event": events,
                  "event_exposure": exposures, "macro_value": macro, "price_schedule": prices, "test_key": keys, "forecast": final,
                  "baseline_forecast": pd.concat(forecasts.values(), ignore_index=True), "model_run": pd.DataFrame(model_runs), **ledger.frames()}
        issues = tables["quality_issue"]
        # Populate key fields from source rows after all rules have run, without guessing unresolved keys.
        lookup = lineage.set_index(["source_file_id", "source_row"])[KEY]
        linked = tables["issue_record"].merge(lookup, on=["source_file_id", "source_row"], how="left")
        keyed = issues.merge(linked[["issue_id"] + KEY], on="issue_id", suffixes=("", "_source"), validate="one_to_one")
        for field in KEY:
            keyed[field] = keyed[field].combine_first(keyed.pop(field + "_source"))
        tables["quality_issue"] = keyed
        if history.duplicated(KEY).any() or not history.loc[history.training_eligible, "target_value"].ge(0).all():
            raise ValueError("Canonical observation integrity failure")
        backtest_summary = None
        if config.evaluate_baselines or config.evaluate_m1:
            from .backtest import evaluate_baselines
            backtest_tables, backtest_summary = evaluate_baselines(frames)
            backtest_summary["selection"] = f"No automatic champion promotion; configured {config.baseline} baseline remains provisional"
            if config.evaluate_m1:
                from .model import evaluate_m1
                candidate_tables, candidate_summary = evaluate_m1(frames, backtest_tables, config, writer)
                tables["model_run"] = pd.concat([tables["model_run"], candidate_tables.pop("candidate_model_run")], ignore_index=True)
                backtest_tables.update(candidate_tables)
                backtest_summary["m1"] = candidate_summary
                backtest_summary["pooled_metrics"] = candidate_summary["pooled_metrics"]
                writer.json("m1_summary", candidate_summary)
            tables.update(backtest_tables)
            writer.json("backtest_summary", backtest_summary)
            writer.csv("backtest_predictions", backtest_tables["backtest_prediction"])
            writer.csv("metrics", backtest_tables["backtest_metric"])
        for name, frame in tables.items():
            writer.table(name, frame)
        writer.csv("submission", exported)
        writer.csv("anomaly_register", tables["quality_issue"])
        writer.json("input_profiles", profiles)
        report = {"raw_rows": len(raw), "source_rows": {k: len(v) for k, v in frames.items()},
                  "dispositions": raw.groupby(["source_file_id", "disposition"]).size().unstack(fill_value=0).to_dict("index"),
                  "unique_affected_rows": len(tables["issue_record"][["source_file_id", "source_row"]].drop_duplicates()),
                  "issue_instances": len(issues), "issues_by_rule": issues.issue_type.value_counts().to_dict(),
                  "observation_states": history.observation_state.value_counts().to_dict(),
                  "eligible_targets": int(history.training_eligible.sum()),
                  "known_requests": int(history.demand_requested.notna().sum()),
                  "forecast_rows": len(final), "fallback_counts": final.fallback_reason.fillna("seasonal_observation").value_counts().to_dict(),
                  "forecast_priced_rows": int(final.price_estimate_usd.notna().sum()),
                  "limitations": LIMITATIONS}
        writer.json("quality_report", report)
        writer.catalog()
        config_json = config.model_dump_json()
        manifest = {"run_id": run_id, "status": "complete", "checkpoint": "provisional_baseline",
                    "created_at": datetime.now(timezone.utc).isoformat(), "cutoff_month": config.cutoff_month,
                    "config": config.model_dump(), "config_hash": sha256(config_json.encode()).hexdigest(),
                    "input_manifest_hash": sha256(sources.to_json(orient="records").encode()).hexdigest(),
                    "archive_sha256": file_hash(archive), "seed": config.seed,
                    "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                        "device": "CPU", "gpu_fallback_reason": "Baseline estimators require no GPU; CatBoost benchmark deferred to model stage",
                        "versions": {name: importlib.metadata.version(name) for name in ["celeris", "pandas", "numpy", "pyarrow", "duckdb", "pydantic", "fastapi"]
                                     + (["catboost"] if config.evaluate_m1 else [])}},
                    "elapsed_seconds": round(time.perf_counter() - started, 3), "limitations": LIMITATIONS}
        manifest["backtest_status"] = "development_complete" if backtest_summary else "not_run"
        manifest["candidate_status"] = "m1_development_complete" if config.evaluate_m1 else "not_run"
        if config.evaluate_m1:
            manifest["environment"]["gpu_fallback_reason"] = "M1 CPU reference profile; isolated GPU benchmark not yet performed"
        source_files = sorted(Path(__file__).parent.glob("*.py"))
        manifest["implementation_hash"] = sha256("".join(f.name + file_hash(f) for f in source_files).encode()).hexdigest()
        lockfile = Path(__file__).resolve().parents[2] / "uv.lock"
        manifest["lockfile_sha256"] = file_hash(lockfile) if lockfile.exists() else None
        # Validate persisted files before the active pointer can move.
        validate_submission(pd.read_csv(writer.stage / "submission.csv", keep_default_na=False), keys)
        validate_artifacts(writer.stage, {"artifacts": writer.artifacts})
        writer.publish(manifest)
        return writer.final, report
    except Exception as error:
        write_json(writer.stage / "failure.json", {"run_id": run_id, "status": "failed", "error": str(error)})
        raise


def validate_run(output, run_id=None):
    path, manifest = resolve_run(output, run_id)
    validate_artifacts(path, manifest)
    return validate_saved_contract(path, manifest)


def validate_saved_contract(path, manifest):
    """Validate saved forecast semantics without decoding historical target tables."""
    keys = pd.read_parquet(path / "test_key.parquet")
    exported = pd.read_csv(path / "submission.csv", keep_default_na=False)
    validate_submission(exported, keys)
    forecast = pd.read_parquet(path / "forecast.parquet")
    expected = submission(forecast, keys)
    if not np.array_equal(exported.to_numpy(), expected.to_numpy()):
        raise ValueError("Submission values do not match saved forecast")
    points = forecast.point.to_numpy(dtype=float)
    if not (np.isfinite(points).all() and (points >= 0).all()
            and np.array_equal(np.floor(points + 0.5), forecast.forecast_integer.to_numpy())):
        raise ValueError("Saved forecast points must be finite, nonnegative and rounded half up")
    master = pd.read_parquet(path / "dim_sku.parquet")
    if master.sku_id.duplicated().any() or not forecast.sku_id.isin(master.sku_id).all():
        raise ValueError("Saved forecast lifecycle membership is incomplete or ambiguous")
    if len(keys) != manifest["config"]["expected_test_rows"]:
        raise ValueError("Saved test population differs from configured row count")
    validate_lifecycle(forecast, master)
    return {"run_id": manifest["run_id"], "status": "valid", "submission_rows": len(keys), "artifacts": len(manifest["artifacts"])}
