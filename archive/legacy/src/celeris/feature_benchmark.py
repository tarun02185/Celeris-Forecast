"""A fixed M1F feature comparison reusing the original nested M1 populations."""
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import logging
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .backtest import DEVELOPMENT_ORIGINS, aggregate_metrics, metric_slices
from .contracts import PipelineConfig
from .diagnostics import attach_cohorts, paired_comparisons, records, residual_metrics
from .enrichment import ENRICHED_NUMERIC_FEATURES, FEATURE_POLICY, OriginEnrichment, enriched_dictionary
from .ingest import read_inputs
from .model import constrained_prediction, parameters, pool
from .storage import RunWriter, file_hash, resolve_run, validate_artifacts, write_json
from .training import CATEGORICAL_FEATURES, TemporalExamples, feature_matrix, frame_hash

LOGGER = logging.getLogger(__name__)
KEYS = ["origin_month", "target_month", "sku_id", "region"]


def benchmark_features(archive, output, run_id=None):
    from catboost import CatBoostRegressor

    started = time.perf_counter()
    source, parent = resolve_run(output, run_id)
    validate_artifacts(source, parent)
    if file_hash(archive) != parent["archive_sha256"]:
        raise ValueError("Input archive differs from the original M1 benchmark")
    artifacts = {a["artifact_kind"]: a for a in parent["artifacts"]}
    if "m1_fit" not in artifacts or "m1f_fit" in artifacts:
        raise ValueError("Select an original M1 benchmark without M1F results")
    config = PipelineConfig.model_validate(parent["config"])
    predictions = pd.read_parquet(source / "backtest_prediction.parquet").drop(columns="run_id")
    origin_features = pd.read_parquet(source / "origin_feature.parquet").drop(columns="run_id")
    attach_cohorts(predictions, origin_features)  # Validate the frozen development population before fitting.
    fits = pd.read_parquet(source / "m1_fit.parquet")
    if set(fits.origin_month) != set(pd.to_datetime(list(DEVELOPMENT_ORIGINS))):
        raise ValueError("Both frozen M1 development origins are required")
    frames, _, _ = read_inputs(archive)
    builder, enrichment = TemporalExamples(frames), OriginEnrichment(frames["macro_indicators"])
    new_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    writer = RunWriter(output, new_id)
    results, fit_records = [], []
    try:
        for fit in fits.sort_values("origin_month").itertuples():
            fold_started = time.perf_counter()
            origin, inner = fit.origin_month, fit.inner_origin
            if inner != origin - pd.DateOffset(months=6):
                raise ValueError("Original M1 inner cutoff does not match the frozen six-month protocol")
            slug = origin.strftime("%Y_%m")
            LOGGER.info("M1F %s: loading original nested examples", origin.strftime("%Y-%m"))
            roles = {}
            for role in ["refit", "inner_fit", "inner_validation"]:
                name = f"m1_{slug}_{role}"
                if name not in artifacts:
                    roles[role] = pd.DataFrame()
                    continue
                original = pd.read_parquet(source / artifacts[name]["relative_path"]).drop(columns="run_id")
                # File hashes were verified above. In-memory pandas hashes cannot be
                # compared across Parquet's seconds-to-milliseconds timestamp coercion.
                expected_rows = getattr(fit, {"refit": "train_rows", "inner_fit": "inner_train_rows",
                                             "inner_validation": "inner_validation_rows"}[role])
                if len(original) != expected_rows:
                    raise ValueError("Saved M1 example population count mismatch")
                expected_cutoff = inner if role == "inner_fit" else origin
                if (not original.fit_cutoff.eq(expected_cutoff).all() or not original.target_month.le(expected_cutoff).all()
                        or not original.target_month.gt(original.origin_month).all()
                        or (role == "inner_validation" and not original.origin_month.eq(inner).all())):
                    raise ValueError("Saved examples violate nested cutoffs")
                if not original.target_basis.isin(["known_requested", "shipment_proxy"]).all() or not original.sample_weight.eq(1).all():
                    raise ValueError("Saved examples must use eligible measured labels with unit weights")
                roles[role] = enrichment.transform(original)
                writer.table(f"m1f_{slug}_{role}", roles[role])
            train, inner_train, validation = (roles[r] for r in ["refit", "inner_fit", "inner_validation"])
            baseline = predictions.loc[predictions.model_id.eq("B1") & predictions.origin_month.eq(origin)].copy()
            baseline = baseline.drop(columns=["raw_prediction", "clipped"], errors="ignore")
            probe = builder.features_at(origin)
            _, master, _ = builder.at(origin)
            reference = None
            if fit.status == "fitted":
                if fit.artifact_path not in {a["relative_path"] for a in artifacts.values()}:
                    raise ValueError("Original M1 model is not registered")
                reference = CatBoostRegressor()
                reference.load_model(str(source / fit.artifact_path))
            reproduced = constrained_prediction(reference, probe, baseline, master)
            expected = predictions.loc[predictions.model_id.eq("M1") & predictions.origin_month.eq(origin)]
            pd.testing.assert_frame_equal(reproduced[KEYS].reset_index(drop=True), expected[KEYS].reset_index(drop=True))
            reference_error = float(np.max(np.abs(reproduced.prediction.to_numpy() - expected.prediction.to_numpy())))
            if reference_error > 1e-9:
                raise ValueError("Rebuilt origin features do not reproduce the original M1 predictions")
            probe = enrichment.transform(probe)
            writer.table(f"m1f_{slug}_prediction_input", probe)
            counts = train.groupby("horizon").size().reindex(range(1, 20), fill_value=0) if len(train) else pd.Series(0, index=range(1, 20))
            supported = counts.gt(0).all() and len(inner_train) > 0 and len(validation) > 0
            model, model_path, resolved, selected, reload_error, fit_seconds = None, None, None, None, None, 0.
            if supported:
                LOGGER.info("M1F %s: fitting %s rows with %s features", origin.strftime("%Y-%m"), len(train),
                            len(CATEGORICAL_FEATURES) + len(ENRICHED_NUMERIC_FEATURES))
                fit_started = time.perf_counter()
                selector = CatBoostRegressor(**parameters(config))
                selector.fit(pool(inner_train, ENRICHED_NUMERIC_FEATURES),
                    eval_set=pool(validation, ENRICHED_NUMERIC_FEATURES), early_stopping_rounds=30, use_best_model=True)
                selected = max(1, selector.get_best_iteration() + 1)
                model = CatBoostRegressor(**parameters(config, selected))
                model.fit(pool(train, ENRICHED_NUMERIC_FEATURES))
                fit_seconds = time.perf_counter() - fit_started
                model_path = writer.stage / f"m1f_{origin.strftime('%Y-%m')}.cbm"
                model.save_model(str(model_path))
                writer.register(f"m1f_{slug}_model", model_path)
                restored = CatBoostRegressor()
                restored.load_model(str(model_path))
                matrix = feature_matrix(probe, ENRICHED_NUMERIC_FEATURES)
                reload_error = float(np.max(np.abs(model.predict(matrix) - restored.predict(matrix))))
                if reload_error > 1e-9:
                    raise ValueError("Saved M1F predictions differ after reload")
                resolved, model = model.get_all_params(), restored
            predicted = constrained_prediction(model, probe, baseline, master, "M1F", ENRICHED_NUMERIC_FEATURES)
            results.append(predicted)
            fit_records.append({"model_id": "M1F", "origin_month": origin, "inner_origin": inner,
                "status": "fitted" if supported else "fallback", "fallback_reason": None if supported else "insufficient_temporal_support",
                "selected_iterations": selected, "train_rows": len(train), "inner_train_rows": len(inner_train),
                "inner_validation_rows": len(validation), "training_frame_hash": frame_hash(train),
                "inner_training_frame_hash": frame_hash(inner_train), "validation_frame_hash": frame_hash(validation),
                "feature_names_json": json.dumps(CATEGORICAL_FEATURES + ENRICHED_NUMERIC_FEATURES),
                "parameters_json": json.dumps(resolved or parameters(config), sort_keys=True),
                "source_examples_json": json.dumps({role: artifacts[f"m1_{slug}_{role}"]["sha256"]
                    for role in ["refit", "inner_fit", "inner_validation"] if f"m1_{slug}_{role}" in artifacts}, sort_keys=True),
                "artifact_path": model_path.name if model_path else None, "reload_max_abs_error": reload_error,
                "reference_reload_max_abs_error": reference_error, "fit_seconds": fit_seconds,
                "elapsed_seconds": time.perf_counter() - fold_started,
                "frame_memory_bytes": int(sum(r.memory_usage(deep=True).sum() for r in roles.values())),
                "clipped_rows": int(predicted.get("clipped", pd.Series(dtype=bool)).sum()),
                "fallback_rows": int(predicted.fallback_reason.notna().sum())})
            del roles, train, inner_train, validation
        combined = pd.concat([predictions, *results], ignore_index=True)
        cohort_metrics = residual_metrics(attach_cohorts(combined, origin_features))
        comparisons = paired_comparisons(cohort_metrics)
        # Add a matched M1 reference comparison without changing the baseline diagnostic contract.
        reference_metrics = cohort_metrics.loc[cohort_metrics.model_id.isin(["M1", "M1F"])].copy()
        reference_metrics.loc[reference_metrics.model_id.eq("M1"), "model_id"] = "B1"
        versus_m1 = paired_comparisons(reference_metrics)
        versus_m1 = versus_m1.loc[versus_m1.baseline_id.eq("B1")].assign(baseline_id="M1")
        comparisons = pd.concat([comparisons, versus_m1], ignore_index=True)
        replaced = {"backtest_prediction", "backtest_metric", "backtest_predictions", "metrics", "backtest_summary", "model_run", "analytics"}
        LOGGER.info("M1F: preserving source artifacts in a separate, inactive run")
        for artifact in parent["artifacts"]:
            if artifact["artifact_kind"] in replaced:
                continue
            src, dst = source / artifact["relative_path"], writer.stage / artifact["relative_path"]
            if src.suffix == ".parquet":
                table = pq.read_table(src)
                index = table.column_names.index("run_id")
                table = table.set_column(index, "run_id", pa.array([new_id] * table.num_rows))
                pq.write_table(table, dst)
            else:
                shutil.copyfile(src, dst)
            writer.register(artifact["artifact_kind"], dst, artifact.get("row_count"))
        model_runs = pd.read_parquet(source / "model_run.parquet").drop(columns="run_id")
        model_runs = pd.concat([model_runs, pd.DataFrame([{
            "model_id": "M1F_" + r["origin_month"].strftime("%Y_%m"), "model_family": "global_catboost_enriched",
            "train_cutoff": r["origin_month"], "config_json": r["parameters_json"],
            "feature_hash": r["training_frame_hash"], "label_policy": "eligible_known_requests_or_trusted_shipment_proxy; unit_weights",
            "covariate_policy": "origin_history_and_macro_hold_last", "artifact_path": r["artifact_path"], "fit_seconds": r["fit_seconds"]}
            for r in fit_records])], ignore_index=True)
        summary = {"model_id": "M1F", "source_run_id": parent["run_id"], "policy": FEATURE_POLICY,
            "promotion": "none; source submission and active run unchanged", "runtime": records(pd.DataFrame(fit_records)),
            "pooled_metrics": records(aggregate_metrics(combined, ("model_id",))),
            "limitations": ["Macro publication and revision vintages absent; one-month delay is assumed.",
                "Hold-last macro paths are assumptions, not known future observations.",
                "One joint feature bundle; improvements cannot be attributed causally to individual macro indicators.",
                "Development windows overlap; no independent-trial or calibrated-uncertainty claim."]}
        writer.json("m1f_summary", summary)
        writer.json("m1f_feature_dictionary", enriched_dictionary())
        writer.table("m1f_fit", pd.DataFrame(fit_records))
        writer.table("m1f_macro_provenance", enrichment.provenance())
        writer.table("m1f_cohort_metric", cohort_metrics)
        writer.csv("m1f_comparisons", comparisons)
        writer.table("model_run", model_runs)
        writer.table("backtest_prediction", combined)
        writer.table("backtest_metric", metric_slices(combined))
        writer.csv("backtest_predictions", combined)
        writer.csv("metrics", metric_slices(combined))
        backtest_summary = json.loads((source / "backtest_summary.json").read_text(encoding="utf-8"))
        backtest_summary["m1f"] = summary
        backtest_summary["pooled_metrics"] = summary["pooled_metrics"]
        backtest_summary["limitations"] += summary["limitations"]
        writer.json("backtest_summary", backtest_summary)
        writer.catalog()
        manifest = {k: v for k, v in parent.items() if k != "artifacts"}
        manifest.update({"run_id": new_id, "created_at": datetime.now(timezone.utc).isoformat(),
            "source_run_id": parent["run_id"], "source_manifest_sha256": file_hash(source / "manifest.json"),
            "source_implementation_hash": parent["implementation_hash"], "feature_benchmark_policy": FEATURE_POLICY,
            "candidate_status": "m1f_development_complete", "elapsed_seconds": round(time.perf_counter() - started, 3),
            "elapsed_scope": "derived_feature_benchmark_only; inherited pipeline not rerun",
            "source_pipeline_elapsed_seconds": parent["elapsed_seconds"]})
        manifest["implementation_hash"] = sha256("".join(p.name + file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))).encode()).hexdigest()
        manifest["limitations"] = parent["limitations"] + summary["limitations"]
        manifest["environment"]["versions"] = {name: importlib.metadata.version(name) for name in parent["environment"]["versions"]}
        validate_artifacts(writer.stage, {"artifacts": writer.artifacts})
        if file_hash(writer.stage / "submission.csv") != file_hash(source / "submission.csv"):
            raise ValueError("Feature comparison changed the protected submission")
        writer.publish(manifest, activate=False)
        return writer.final
    except Exception as error:
        write_json(writer.stage / "failure.json", {"run_id": new_id, "status": "failed", "error": str(error)})
        raise
