"""Bounded CatBoost/LightGBM fitting and explicit persisted inference contracts."""
import json
import time

import numpy as np
import pandas as pd

from .training import CATEGORICAL_FEATURES, feature_matrix


def categorical_matrix(rows, numeric, categories=None):
    result = feature_matrix(rows, numeric)
    if categories is None:
        categories = {name: sorted(result[name].unique().tolist()) for name in CATEGORICAL_FEATURES}
    for name in CATEGORICAL_FEATURES:
        # Unknown categories are NaN, not fitted on validation or prediction populations.
        result[name] = pd.Categorical(result[name], categories=categories[name])
    return result, categories


class SavedPredictor:
    def __init__(self, model, numeric, categories=None):
        self.model, self.numeric, self.categories = model, numeric, categories

    def predict(self, matrix):
        if self.categories is not None:
            matrix, _ = categorical_matrix(matrix, self.numeric, self.categories)
        return self.model.predict(matrix)


def load_predictor(directory, stem):
    spec = json.loads((directory / f"{stem}.json").read_text())
    if spec["engine"] == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor()
        model.load_model(str(directory / f"{stem}.cbm"))
    else:
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(directory / f"{stem}.txt"))
    return SavedPredictor(model, spec["numeric"], spec["categories"])


def fit_model(directory, stem, roles, numeric, engine, settings, seed=42, threads=4, fixed_iterations=None):
    train, inner, validation = (roles[k] for k in ("refit", "inner_fit", "inner_validation"))
    if train.empty or not set(range(1, 20)).issuperset(set(train.horizon)):
        raise ValueError("Missing or invalid temporal training population")
    started = time.perf_counter()
    categories = None
    if engine == "catboost":
        from catboost import CatBoostRegressor, Pool
        def pool(rows):
            return Pool(feature_matrix(rows, numeric), label=rows.target_value,
                        weight=rows.sample_weight, cat_features=CATEGORICAL_FEATURES)
        params = dict(loss_function="MAE", eval_metric="MAE", iterations=settings["iterations"],
            depth=settings["depth"], learning_rate=settings["learning_rate"], random_seed=seed,
            task_type="CPU", thread_count=threads, boosting_type="Plain", border_count=64,
            max_ctr_complexity=1, allow_const_label=True, allow_writing_files=False, verbose=False)
        selector = CatBoostRegressor(**params)
        selector.fit(pool(inner), eval_set=pool(validation), early_stopping_rounds=settings["early_stopping_rounds"], use_best_model=True)
        iterations = max(1, selector.get_best_iteration()+1)
        model = CatBoostRegressor(**(params | {"iterations": iterations}))
        model.fit(pool(train))
        model.save_model(str(directory / f"{stem}.cbm"))
        importance = model.get_feature_importance()
        importance_kind = "PredictionValuesChange; descriptive, not causal"
        resolved = model.get_all_params()
    else:
        import lightgbm as lgb
        params = dict(objective=settings["objective"], metric="l1", num_leaves=settings["num_leaves"],
            learning_rate=settings["learning_rate"], min_data_in_leaf=settings["min_data_in_leaf"],
            lambda_l2=settings["lambda_l2"], seed=seed, num_threads=threads,
            deterministic=True, force_col_wise=True, verbosity=-1)
        if settings["objective"] == "tweedie":
            params["tweedie_variance_power"] = settings["tweedie_variance_power"]
        if fixed_iterations is None:
            x, inner_categories = categorical_matrix(inner, numeric)
            v, _ = categorical_matrix(validation, numeric, inner_categories)
            dataset = lgb.Dataset(x, label=inner.target_value, weight=inner.sample_weight, categorical_feature=CATEGORICAL_FEATURES)
            valid = lgb.Dataset(v, label=validation.target_value, weight=validation.sample_weight, reference=dataset)
            selector = lgb.train(params, dataset, num_boost_round=settings["iterations"], valid_sets=[valid],
                callbacks=[lgb.early_stopping(settings["early_stopping_rounds"], verbose=False)])
            iterations = max(1, selector.best_iteration)
        else:
            iterations = fixed_iterations
        x, categories = categorical_matrix(train, numeric)
        dataset = lgb.Dataset(x, label=train.target_value, weight=train.sample_weight, categorical_feature=CATEGORICAL_FEATURES)
        model = lgb.train(params, dataset, num_boost_round=iterations)
        model.save_model(str(directory / f"{stem}.txt"))
        importance = model.feature_importance(importance_type="gain")
        importance_kind = "split gain; descriptive, not causal"
        resolved = params
    from .storage import write_json
    write_json(directory / f"{stem}.json", {"engine": engine, "numeric": numeric,
        "categories": categories, "iterations": iterations, "parameters": resolved})
    fitted = SavedPredictor(model, numeric, categories)
    restored = load_predictor(directory, stem)
    probe = feature_matrix(train.iloc[:min(1000, len(train))], numeric)
    reload_error = float(np.max(np.abs(fitted.predict(probe)-restored.predict(probe))))
    if reload_error > 1e-9:
        raise ValueError("Model save/load prediction mismatch")
    record = {"stem": stem, "engine": engine, "selected_iterations": iterations,
        "fit_seconds": time.perf_counter()-started, "reload_max_abs_error": reload_error,
        "train_rows": len(train), "inner_rows": len(inner), "validation_rows": len(validation),
        "parameters": resolved, "feature_count": len(numeric)+len(CATEGORICAL_FEATURES),
        "later_band_iteration_policy": "pooled inner-selected count" if fixed_iterations is not None else None}
    importances = pd.DataFrame({"feature": CATEGORICAL_FEATURES+numeric, "importance": importance, "kind": importance_kind})
    return restored, record, importances
