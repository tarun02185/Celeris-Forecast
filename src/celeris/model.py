"""Original M1 CPU CatBoost benchmark; no promotion or experimental normalizer."""
import json
import logging
import time

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS, aggregate_metrics, metric_slices
from .forecast import validate_lifecycle
from .training import (CATEGORICAL_FEATURES, FEATURES, LABEL_POLICY, TemporalExamples,
                       feature_dictionary, feature_matrix, frame_hash)

LOGGER = logging.getLogger(__name__)


def parameters(config, iterations=None):
    return {"loss_function": "MAE", "eval_metric": "MAE", "iterations": iterations or config.model_iterations,
            "depth": config.model_depth, "learning_rate": 0.05, "random_seed": config.seed,
            "task_type": "CPU", "thread_count": config.model_threads, "boosting_type": "Plain",
            "border_count": 64, "max_ctr_complexity": 1, "allow_const_label": True,
            "allow_writing_files": False, "verbose": False}


def pool(rows, numeric_features=None):
    from catboost import Pool
    return Pool(feature_matrix(rows, numeric_features), label=rows.target_value, weight=rows.sample_weight,
                cat_features=CATEGORICAL_FEATURES)


def constrained_prediction(model, features, baseline, master, model_id="M1", numeric_features=None):
    """Keep the full baseline population and apply the common lifecycle/fallback policy."""
    result = baseline.copy()
    result["model_id"] = model_id
    if model is None:
        result.loc[~result.fallback_reason.eq("inactive_lifecycle"), "fallback_reason"] = model_id.lower() + "_insufficient_temporal_support_b1"
        return result
    raw = model.predict(feature_matrix(features, numeric_features))
    if not np.isfinite(raw).all():
        raise ValueError("M1 emitted nonfinite predictions")
    values = features[["month", "sku_id", "region", "observed_count_12"]].copy()
    values["raw_prediction"] = raw
    values = values.rename(columns={"month": "target_month"})
    result = result.merge(values, on=["target_month", "sku_id", "region"], how="left", validate="one_to_one")
    supported = result.observed_count_12.fillna(0).ge(3)
    active = ~result.fallback_reason.eq("inactive_lifecycle")
    use_model = supported & active
    result.loc[use_model, "prediction"] = result.loc[use_model, "raw_prediction"].clip(lower=0)
    result.loc[use_model, "fallback_reason"] = None
    result.loc[~supported & active, "fallback_reason"] = model_id.lower() + "_short_history_b1"
    result["forecast_integer"] = np.floor(result.prediction + .5).astype("int64")
    result["forecast_basis"] = "development_candidate_unconstrained_demand"
    result["assumptions_json"] = json.dumps({"model": model_id, "features": "origin_history_calendar_static_master" if numeric_features is None else "origin_history_calendar_static_master_macro_prefix",
        "label_policy": LABEL_POLICY, "short_history": "B1 if fewer than 3 eligible months in trailing 12"})
    result["clipped"] = use_model & result.raw_prediction.lt(0)
    validate_lifecycle(result.rename(columns={"target_month": "month", "prediction": "point"}), master)
    return result.drop(columns=["observed_count_12"])


def evaluate_m1(frames, baseline_tables, config, writer):
    from catboost import CatBoostRegressor
    builder = TemporalExamples(frames)
    predictions, fit_records, coverage = [], [], []
    all_baselines = baseline_tables["backtest_prediction"]
    for origin in DEVELOPMENT_ORIGINS:
        LOGGER.info("Preparing nested M1 training for development origin %s", origin)
        started = time.perf_counter()
        outer = pd.Timestamp(origin)
        inner = outer - pd.DateOffset(months=6)
        train = builder.build(outer)
        inner_train = builder.build(inner)
        validation = builder.labelled_at(inner, outer)
        counts = train.groupby("horizon").size().reindex(range(1, 20), fill_value=0) if len(train) else pd.Series(0, index=range(1, 20))
        reason = None
        if counts.eq(0).any() or inner_train.empty or validation.empty:
            reason = "insufficient_temporal_support"
        for role, rows in [("refit", train), ("inner_fit", inner_train), ("inner_validation", validation)]:
            if rows.empty:
                continue
            for horizon in range(1, 20):
                subset = rows.loc[rows.horizon.eq(horizon)]
                coverage.append({"outer_origin": outer, "role": role, "horizon": horizon, "n": len(subset),
                                 "series_n": len(subset[["sku_id", "region"]].drop_duplicates())})
            writer.table(f"m1_{origin.replace('-', '_')}_{role}", rows)
        model, best_iterations, resolved = None, None, None
        fit_seconds, reload_error = 0.0, None
        model_path = None
        if reason is None:
            # The inner fit rebuilds both cleaning and labels at the earlier cutoff.
            if not inner_train.target_month.le(inner).all() or not validation.target_month.gt(inner).all():
                raise ValueError("Inner temporal holdout overlaps training labels")
            fit_start = time.perf_counter()
            LOGGER.info("M1 %s: %s inner rows, %s validation rows, %s refit rows", origin,
                        len(inner_train), len(validation), len(train))
            selector = CatBoostRegressor(**parameters(config))
            selector.fit(pool(inner_train), eval_set=pool(validation), early_stopping_rounds=30, use_best_model=True)
            best_iterations = max(1, selector.get_best_iteration() + 1)
            LOGGER.info("M1 %s: refitting with %s selected iterations", origin, best_iterations)
            model = CatBoostRegressor(**parameters(config, best_iterations))
            model.fit(pool(train))
            fit_seconds = time.perf_counter() - fit_start
            model_path = writer.stage / f"m1_{origin}.cbm"
            model.save_model(str(model_path))
            writer.register(f"m1_{origin.replace('-', '_')}_model", model_path)
            probe = feature_matrix(builder.features_at(origin))
            restored = CatBoostRegressor()
            restored.load_model(str(model_path))
            reload_error = float(np.max(np.abs(model.predict(probe) - restored.predict(probe))))
            if reload_error > 1e-9:
                raise ValueError("Saved M1 predictions differ after reload")
            resolved = model.get_all_params()
            model = restored
        baseline = all_baselines.loc[all_baselines.model_id.eq("B1") & all_baselines.origin_month.eq(outer)].copy()
        _, master, _ = builder.at(origin)
        predicted = constrained_prediction(model, builder.features_at(origin), baseline, master)
        predictions.append(predicted)
        fit_records.append({"model_id": "M1", "origin_month": outer, "inner_origin": inner,
            "status": "fallback" if reason else "fitted", "fallback_reason": reason, "selected_iterations": best_iterations,
            "train_rows": len(train), "inner_train_rows": len(inner_train), "inner_validation_rows": len(validation),
            "training_frame_hash": frame_hash(train), "inner_training_frame_hash": frame_hash(inner_train),
            "validation_frame_hash": frame_hash(validation), "feature_names_json": json.dumps(FEATURES),
            "parameters_json": json.dumps(resolved or parameters(config), sort_keys=True), "label_policy": LABEL_POLICY,
            "artifact_path": model_path.name if model_path else None, "reload_max_abs_error": reload_error,
            "frame_memory_bytes": int(sum(rows.memory_usage(deep=True).sum() for rows in [train, inner_train, validation])),
            "fit_seconds": fit_seconds, "elapsed_seconds": time.perf_counter() - started,
            "clipped_rows": int(predicted.get("clipped", pd.Series(dtype=bool)).sum()),
            "fallback_rows": int(predicted.fallback_reason.notna().sum())})
    candidate = pd.concat(predictions, ignore_index=True)
    comparison = ["origin_month", "target_month", "sku_id", "region", "scoring_eligible", "actual_value"]
    expected = all_baselines.loc[all_baselines.model_id.eq("B1"), comparison].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, candidate[comparison].reset_index(drop=True))
    result = pd.concat([all_baselines, candidate], ignore_index=True)
    writer.json("m1_feature_dictionary", feature_dictionary())
    runs = pd.DataFrame([{"model_id": "M1_" + row["origin_month"].strftime("%Y_%m"),
        "model_family": "global_catboost" if row["status"] == "fitted" else "baseline_fallback",
        "train_cutoff": row["origin_month"], "config_json": row["parameters_json"],
        "feature_hash": row["training_frame_hash"], "label_policy": LABEL_POLICY,
        "covariate_policy": "origin_history_calendar_static_master", "artifact_path": row["artifact_path"],
        "fit_seconds": row["fit_seconds"]} for row in fit_records])
    return {"backtest_prediction": result, "backtest_metric": metric_slices(result),
            "candidate_model_run": runs,
            "m1_fit": pd.DataFrame(fit_records), "training_snapshot": builder.provenance(),
            "training_coverage": pd.DataFrame(coverage)}, {
                "model_id": "M1", "device": "CPU", "promotion": f"none; submission uses configured {config.baseline} baseline",
                "inner_validation_months": 6, "training_origin_frequency": "calendar_quarter_end",
                "label_policy": LABEL_POLICY,
                "pooled_metrics": json.loads(aggregate_metrics(result, ("model_id",)).to_json(orient="records")),
                "limitations": ["No macro, event, price or latent-demand model features yet.",
                    "CPU reference only; GPU environment and performance comparison remain deferred.",
                    "Static master vintages are assumed; nested sales loads respect availability.",
                    "Frame memory is measured; it is not process peak RAM or a GPU memory benchmark."]}
