import json

import numpy as np
import pandas as pd
import pytest

from celeris.objective_models import (OBJECTIVES, choose_iterations, fit_fixed,
    load_objective_predictor, reconstruct, select_iterations, target_contract)
from celeris.training import CATEGORICAL_FEATURES, feature_matrix


@pytest.fixture
def examples():
    count = 76
    rows = pd.DataFrame({name: ["a", "b", None, "c"] * 19 for name in CATEGORICAL_FEATURES})
    rows["horizon"] = np.arange(count) % 19 + 1
    rows["signal"] = np.arange(count) % 11
    rows.loc[0, "signal"] = np.nan
    rows["target_value"] = (np.arange(count) % 11) * 150.
    rows["sample_weight"] = 1.
    return rows


@pytest.mark.parametrize("objective", [*OBJECTIVES.values(), "MAE"])
def test_explicit_prediction_link_scale_and_saved_replay(tmp_path, examples, objective):
    numeric = ["signal", "horizon"]
    predictor, spec = fit_fixed(tmp_path, "model", examples, numeric, objective, 3)
    assert predictor.model.tree_count_ == 3
    expected_scale = 1.5 if objective.startswith("Tweedie:") else 1.
    assert spec["contract"]["target_scale"] == expected_scale
    matrix = feature_matrix(examples, numeric)
    raw = predictor.model.predict(matrix, prediction_type="RawFormulaVal")
    expected = raw if objective in {"MAE", "MAE"} else np.exp(raw) * expected_scale
    np.testing.assert_allclose(predictor.predict(matrix), expected, rtol=1e-12)
    restored = load_objective_predictor(tmp_path, "model")
    np.testing.assert_allclose(restored.predict(matrix), expected, rtol=1e-12)
    unseen = examples.iloc[:2].copy()
    unseen["family"] = "unseen"
    assert np.isfinite(restored.predict(unseen)).all()
    with pytest.raises(FileExistsError, match="immutable"):
        fit_fixed(tmp_path, "model", examples, numeric, objective, 3)


@pytest.mark.parametrize("objective", OBJECTIVES.values())
@pytest.mark.parametrize("target", [0., 7.])
def test_zero_and_constant_labels_are_supported(tmp_path, examples, objective, target):
    examples["target_value"] = target
    predictor, spec = fit_fixed(tmp_path, "constant", examples, ["signal", "horizon"], objective, 2)
    assert np.isfinite(predictor.predict(examples)).all()
    assert spec["contract"]["target_scale"] == 1.


def test_selector_uses_training_scale_and_scores_each_stage_in_original_units(examples):
    train, valid = examples.iloc[:50].copy(), examples.iloc[50:].copy()
    valid["target_value"] = 10000.
    chosen, record = select_iterations(train, valid, ["signal", "horizon"], "Tweedie:variance_power=1.5", maximum=4)
    assert record["contract"]["target_scale"] == 1.5
    assert len(record["original_unit_mae_by_tree"]) == 4
    assert record["original_unit_mae_by_tree"][chosen - 1] == min(record["original_unit_mae_by_tree"])
    # Reconstruct the independently fitted staged API outputs explicitly.
    from catboost import CatBoostRegressor, Pool
    from celeris.objective_models import PARAMETERS
    model = CatBoostRegressor(**PARAMETERS, loss_function="Tweedie:variance_power=1.5", iterations=4)
    model.fit(Pool(feature_matrix(train, ["signal", "horizon"]), label=train.target_value / 1.5,
        weight=train.sample_weight, cat_features=CATEGORICAL_FEATURES))
    scores = [float(np.abs(np.asarray(stage) * 1.5 - valid.target_value).mean())
        for stage in model.staged_predict(feature_matrix(valid, ["signal", "horizon"]), prediction_type="Exponent")]
    np.testing.assert_allclose(scores, record["original_unit_mae_by_tree"], rtol=1e-12)
    assert valid.target_value.eq(10000.).all()


def test_staged_ties_keep_smallest_tree_and_nonfinite_values_fail():
    assert choose_iterations([[0., 2.], [2., 0.], [5., 5.]], [1., 1.]) == (1, [1., 1., 4.])
    for values in ([[np.inf]], [[np.nan]], [], [[1., 2.]]):
        with pytest.raises(ValueError):
            choose_iterations(values, [1.])
    with pytest.raises(ValueError, match="Nonfinite"):
        reconstruct([np.inf], {"target_scale": 1.})


@pytest.mark.parametrize("column,value", [("target_value", -1), ("target_value", np.nan),
    ("target_value", np.inf), ("sample_weight", 0.5), ("sample_weight", np.nan)])
def test_invalid_targets_and_weights_fail(examples, column, value):
    examples.loc[0, column] = value
    with pytest.raises(ValueError, match="labels and unit weights"):
        target_contract(examples, "MAE")


def test_fixed_band_fit_needs_no_inner_validation(tmp_path, examples):
    band = examples.loc[examples.horizon.ge(13)].copy()
    predictor, spec = fit_fixed(tmp_path, "late", band, ["signal", "horizon"], "MAE", 5)
    assert predictor.model.tree_count_ == spec["iterations"] == 5
    assert spec["training_rows"] == len(band)


@pytest.mark.parametrize("field,value", [("prediction_type", "RawFormulaVal"), ("target_scale", 2.)])
def test_saved_link_and_scale_tampering_rejected(tmp_path, examples, field, value):
    fit_fixed(tmp_path, "model", examples, ["signal", "horizon"], "Tweedie:variance_power=1.5", 2)
    path = tmp_path / "model.json"
    spec = json.loads(path.read_text())
    spec["contract"][field] = value
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="scale/link"):
        load_objective_predictor(tmp_path, "model")


def test_saved_feature_order_and_model_byte_changes_fail(tmp_path, examples):
    fit_fixed(tmp_path, "model", examples, ["signal", "horizon"], "MAE", 2)
    path = tmp_path / "model.json"
    spec = json.loads(path.read_text())
    spec["numeric"].reverse()
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="specification differ"):
        load_objective_predictor(tmp_path, "model")
    with (tmp_path / "model.cbm").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="hash"):
        load_objective_predictor(tmp_path, "model")
