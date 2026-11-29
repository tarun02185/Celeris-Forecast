"""Versioned objective fitting primitives; never used by the original challengers.

Callers must validate temporal roles and freeze a complete experiment before real
fitting. This module accepts only training/inner-validation tables, never outer
outcomes, and records the original-unit reconstruction used for tree selection.
"""
import json
from pathlib import Path
import re
import time

import numpy as np

from .storage import file_hash, write_json
from .training import CATEGORICAL_FEATURES, feature_matrix, frame_hash

OBJECTIVES = {"V2_A_TW15": "Tweedie:variance_power=1.5"}
PARAMETERS = dict(depth=6, learning_rate=0.05, random_seed=42,
    task_type="CPU", thread_count=4, boosting_type="Plain", border_count=64,
    max_ctr_complexity=1, l2_leaf_reg=3, allow_const_label=True,
    allow_writing_files=False, verbose=False)
MATRIX_POLICY = {
    "categorical_order": CATEGORICAL_FEATURES,
    "categorical_missing": "__UNKNOWN__",
    "categorical_encoding": "CatBoost native strings; no outer-fitted dictionary",
    "numeric_dtype": "float32", "numeric_missing": "NaN", "numeric_infinity": "reject",
}


def target_contract(rows, objective):
    if objective not in {*OBJECTIVES.values(), "MAE"}:
        raise ValueError("Undeclared objective")
    labels = rows.target_value.to_numpy(dtype=float)
    if (not len(labels) or not np.isfinite(labels).all() or (labels < 0).any()
            or not rows.sample_weight.eq(1).all()):
        raise ValueError("Training requires finite nonnegative labels and unit weights")
    maximum = float(labels.max())
    scale = max(1., maximum / 1000.) if objective.startswith("Tweedie:") else 1.
    return {"objective": objective, "target_scale": scale,
        "training_maximum": maximum,
        "prediction_type": "RawFormulaVal" if objective in {"MAE", "RMSE"} else "Exponent",
        "reconstruction": "target_scale * explicit_prediction_type; no second exponential"}


def reconstruct(values, contract):
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=float) * contract["target_scale"]
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("Nonfinite or invalid original-unit model prediction")
    return result


def choose_iterations(stages, actual):
    """Score every staged point in original units; exact ties keep the first tree."""
    actual = np.asarray(actual, dtype=float)
    if not len(actual) or not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Invalid inner-validation labels")
    scores = []
    for stage in stages:
        predicted = np.asarray(stage, dtype=float)
        if predicted.shape != actual.shape or not np.isfinite(predicted).all():
            raise ValueError("Invalid staged predictions")
        score = float(np.abs(predicted - actual).mean())
        if not np.isfinite(score):
            raise ValueError("Nonfinite staged MAE")
        scores.append(score)
    if not scores:
        raise ValueError("Missing staged predictions")
    return int(np.argmin(scores)) + 1, scores


def _pool(rows, numeric, contract):
    from catboost import Pool
    return Pool(feature_matrix(rows, numeric),
        label=rows.target_value / contract["target_scale"],
        weight=rows.sample_weight, cat_features=CATEGORICAL_FEATURES)


def select_iterations(inner_fit, inner_validation, numeric, objective, *, maximum=300):
    """A bounded selector. Production orchestration must pin maximum=300."""
    from catboost import CatBoostRegressor
    if type(maximum) is not int or not 1 <= maximum <= 300:
        raise ValueError("Selector budget must be 1..300")
    contract = target_contract(inner_fit, objective)
    target_contract(inner_validation, objective)  # Validate labels; never reuse its scale.
    started = time.perf_counter()
    selector = CatBoostRegressor(**PARAMETERS, loss_function=objective, iterations=maximum)
    selector.fit(_pool(inner_fit, numeric, contract))
    stages = selector.staged_predict(feature_matrix(inner_validation, numeric),
        prediction_type=contract["prediction_type"], eval_period=1, thread_count=4)
    count, scores = choose_iterations((reconstruct(s, contract) for s in stages),
        inner_validation.target_value)
    if len(scores) != maximum:
        raise ValueError("Selector did not produce every declared tree count")
    return count, {"contract": contract, "selected_iterations": count,
        "original_unit_mae_by_tree": scores, "selection": "minimum MAE; smallest tree on exact ties",
        "parameters": selector.get_all_params(),
        "inner_fit_hash": frame_hash(inner_fit), "inner_validation_hash": frame_hash(inner_validation),
        "inner_fit_rows": len(inner_fit), "inner_validation_rows": len(inner_validation),
        "inner_validation_horizons": sorted(map(int, inner_validation.horizon.unique())),
        "selector_seconds": time.perf_counter() - started}


class ObjectivePredictor:
    def __init__(self, model, spec):
        self.model, self.spec = model, spec
        self.numeric = spec["numeric"]

    def predict(self, matrix):
        matrix = feature_matrix(matrix, self.numeric)
        raw = self.model.predict(matrix,
            prediction_type=self.spec["contract"]["prediction_type"], thread_count=4)
        return reconstruct(raw, self.spec["contract"])


def _paths(directory, stem):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", stem):
        raise ValueError("Invalid model stem")
    directory = Path(directory)
    return directory / f"{stem}.cbm", directory / f"{stem}.json"


def fit_fixed(directory, stem, train, numeric, objective, iterations):
    """Fit exactly the inherited/selected tree count without accessing validation."""
    from catboost import CatBoostRegressor
    if type(iterations) is not int or not 1 <= iterations <= 300:
        raise ValueError("Fixed iterations must be 1..300")
    model_path, spec_path = _paths(directory, stem)
    if model_path.exists() or spec_path.exists():
        raise FileExistsError("Saved objective models are immutable")
    contract = target_contract(train, objective)
    if not numeric or len(set(numeric)) != len(numeric) or set(numeric) & set(CATEGORICAL_FEATURES):
        raise ValueError("Invalid numeric feature order")
    started = time.perf_counter()
    model = CatBoostRegressor(**PARAMETERS, loss_function=objective, iterations=iterations)
    model.fit(_pool(train, numeric, contract))
    if model.tree_count_ != iterations:
        raise ValueError("Fixed tree count was not honored")
    model.save_model(str(model_path))
    spec = {"schema_version": 2, "engine": "catboost", "numeric": list(numeric),
        "matrix_policy": MATRIX_POLICY, "contract": contract, "iterations": iterations,
        "parameters": model.get_all_params(), "training_rows": len(train),
        "training_frame_sha256": frame_hash(train), "model_sha256": file_hash(model_path),
        "fit_seconds": time.perf_counter() - started}
    write_json(spec_path, spec)
    restored = load_objective_predictor(directory, stem)
    probe = feature_matrix(train, numeric)
    expected = ObjectivePredictor(model, spec).predict(probe)
    if not np.allclose(expected, restored.predict(probe), rtol=0, atol=1e-9):
        raise ValueError("Saved objective model does not replay")
    return restored, spec


def load_objective_predictor(directory, stem):
    from catboost import CatBoostRegressor
    model_path, spec_path = _paths(directory, stem)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if (spec.get("schema_version") != 2 or spec.get("engine") != "catboost"
            or spec.get("matrix_policy") != MATRIX_POLICY or file_hash(model_path) != spec["model_sha256"]):
        raise ValueError("Invalid saved objective contract or model hash")
    contract = spec["contract"]
    objective, maximum = contract["objective"], contract["training_maximum"]
    expected_type = "RawFormulaVal" if objective in {"MAE", "RMSE"} else "Exponent"
    expected_scale = max(1., maximum / 1000.) if objective.startswith("Tweedie:") else 1.
    if (objective not in {*OBJECTIVES.values(), "MAE"} or not np.isfinite(maximum) or maximum < 0
            or contract["prediction_type"] != expected_type or contract["target_scale"] != expected_scale):
        raise ValueError("Invalid target scale/link contract")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    if (model.tree_count_ != spec["iterations"]
            or model.feature_names_ != CATEGORICAL_FEATURES + spec["numeric"]
            or model.get_all_params()["loss_function"] != objective):
        raise ValueError("Model and inference specification differ")
    return ObjectivePredictor(model, spec)
