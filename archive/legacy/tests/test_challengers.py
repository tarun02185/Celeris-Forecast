import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from celeris.backtest import evaluate_baselines
from celeris.challenger_features import ChallengerFeatures, extra_at, numeric_features
from celeris.challenger_models import categorical_matrix, fit_model, load_predictor
from celeris.challengers import blend_predictions, check_roles, load_protocol, select_challenger
from celeris.training import CATEGORICAL_FEATURES, TemporalExamples, feature_matrix
from test_repairs_prices_backtest import temporal_frames


def test_protocol_rejects_changed_selection_budget(tmp_path):
    import json
    policy = load_protocol("config/challenger_protocol.json")
    policy["selection"]["minimum_relative_pooled_gain"] = 0
    path = tmp_path/"protocol.json"
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="protocol"):
        load_protocol(path)


def test_long_seasonal_and_group_features_preserve_unknowns():
    months = pd.date_range("2021-01", "2022-12", freq="MS")
    a = pd.DataFrame({"month": months, "sku_id": "A", "region": "India", "target_value": 10., "training_eligible": True})
    b = a.assign(sku_id="B", target_value=20.)
    b.loc[b.month.eq("2022-06"), ["target_value", "training_eligible"]] = [np.nan, False]
    a.loc[a.month.eq("2022-01"), "target_value"] = 0.
    history = pd.concat([a, b], ignore_index=True)
    keys = pd.DataFrame({"month": pd.to_datetime(["2023-01", "2023-01"]), "sku_id": ["A", "B"], "region": "India", "family": "F"})
    result = extra_at(history, keys, "2022-12").set_index("sku_id")
    assert result.loc["A", "season_count"] == 2
    assert result.loc["A", "season_mean"] == 5
    assert result.loc["A", "zero_share_24"] == pytest.approx(1/24)
    assert result.loc["B", "observed_count_24"] == 23
    assert result.loc["B", "missing_count_24"] == 1
    assert result.loc["B", "zero_share_24"] == 0
    assert result.region_known_fraction_12.eq(23/24).all()
    assert result.region_observed_monthly_sum_12.eq(27.5).all()
    future = history.iloc[:1].assign(month=pd.Timestamp("2023-01"), target_value=999999.)
    pd.testing.assert_frame_equal(result, extra_at(pd.concat([history, future]), keys, "2022-12").set_index("sku_id"))
    with pytest.raises(ValueError, match="Duplicate"):
        extra_at(pd.concat([history, history.iloc[:1]]), keys, "2022-12")
    with pytest.raises(ValueError, match="locked"):
        extra_at(history, keys, "2025-04")


def test_new_features_exclude_later_loads_and_future_macro(temporal_frames):
    temporal_frames["macro_indicators"] = pd.DataFrame({"Date": ["2022-05", "2022-11", "2022-12"], "ISM_Manufacturing_PMI": ["50", "51", "52"]})
    original = ChallengerFeatures(temporal_frames).at("2022-12")
    changed = copy.deepcopy(temporal_frames)
    future = pd.to_datetime(changed["train"].Load_Timestamp, format="mixed").ge("2023-01")
    changed["train"].loc[future, ["Units_Sold", "Revenue_USD", "Customer_Name"]] = ["999999", "9999990", "Future"]
    macro = changed["macro_indicators"]
    if "ISM_Manufacturing_PMI" in macro:
        macro.loc[macro.Date.ge("2022-12"), "ISM_Manufacturing_PMI"] = "99999"
    pd.testing.assert_frame_equal(original, ChallengerFeatures(changed).at("2022-12"))


def test_augmented_examples_preserve_original_rows_labels_and_order(temporal_frames):
    temporal_frames["macro_indicators"] = pd.DataFrame({"Date": ["2022-05"], "ISM_Manufacturing_PMI": ["50"]})
    builder = TemporalExamples(temporal_frames)
    rows = builder.labelled_at("2022-06", "2022-12").sample(frac=1, random_state=5).reset_index(drop=True)
    result = ChallengerFeatures(temporal_frames).transform(rows)
    pd.testing.assert_frame_equal(rows, result[rows.columns])
    broken = rows.copy()
    broken.loc[0, "mean_12"] = 9999
    with pytest.raises(AssertionError):
        ChallengerFeatures(temporal_frames).transform(broken)


def test_nested_contract_rejects_later_labels_and_changed_weights(temporal_frames):
    builder = TemporalExamples(temporal_frames)
    roles = {"refit": builder.build("2022-12"), "inner_fit": builder.build("2022-06"),
             "inner_validation": builder.labelled_at("2022-06", "2022-12")}
    check_roles(roles, "2022-12")
    roles["inner_fit"].loc[0, "sample_weight"] = .25
    with pytest.raises(ValueError, match="Nested"):
        check_roles(roles, "2022-12")
    with pytest.raises(ValueError, match="development"):
        check_roles(roles, "2025-03")


def test_categories_fit_on_training_only():
    rows = pd.DataFrame({name: ["old", None] for name in CATEGORICAL_FEATURES})
    rows["value"] = [0., np.nan]
    _, categories = categorical_matrix(rows, ["value"])
    future = rows.copy()
    future.loc[0, "sku_id"] = "unseen"
    matrix, reused = categorical_matrix(future, ["value"], categories)
    assert pd.isna(matrix.sku_id.iloc[0])
    assert reused == categories
    assert matrix.value.iloc[0] == 0 and pd.isna(matrix.value.iloc[1])


@pytest.mark.parametrize("engine,objective", [("catboost", "MAE"), ("lightgbm", "regression_l1"), ("lightgbm", "tweedie")])
def test_model_saved_inference_and_later_band_rounds(tmp_path, engine, objective):
    if engine == "lightgbm":
        pytest.importorskip("lightgbm")
    n = 150
    rows = pd.DataFrame({name: ["a", "b", "c"]*(n//3) for name in CATEGORICAL_FEATURES})
    rows["value"] = np.arange(n)%11
    rows["horizon"] = np.arange(n)%19+1
    rows["target_value"] = rows.value*3
    rows["sample_weight"] = 1.
    roles = {"refit": rows, "inner_fit": rows.iloc[:100], "inner_validation": rows.iloc[100:]}
    settings = {"iterations": 3, "depth": 2, "learning_rate": .05, "early_stopping_rounds": 2,
        "objective": objective, "num_leaves": 5, "min_data_in_leaf": 5, "lambda_l2": 1., "tweedie_variance_power": 1.5}
    predictor, record, importance = fit_model(tmp_path, "tiny", roles, ["value", "horizon"], engine, settings, threads=1)
    restored = load_predictor(tmp_path, "tiny")
    probe = feature_matrix(rows, ["value", "horizon"])
    np.testing.assert_allclose(predictor.predict(probe), restored.predict(probe), rtol=0, atol=1e-9)
    assert record["selected_iterations"] <= 3 and len(importance) == 9
    if engine == "lightgbm":
        bands = {role: rows.loc[rows.horizon.ge(13)] for role, rows in roles.items()}
        bands["inner_validation"] = bands["inner_validation"].iloc[:0]
        _, record, _ = fit_model(tmp_path, "band", bands, ["value", "horizon"], engine, settings, threads=1, fixed_iterations=2)
        assert record["selected_iterations"] == 2


def test_blend_checks_masks_and_preserves_continuous_values(temporal_frames):
    tables, _ = evaluate_baselines(temporal_frames)
    base = tables["backtest_prediction"].query("model_id == 'B2'").copy()
    ml = base.assign(model_id="A", prediction=base.prediction*1.1)
    result = blend_predictions(base, ml, .25, "C_25")
    expected = base.sort_values(["origin_month", "target_month", "sku_id", "region"]).prediction.to_numpy()*1.025
    np.testing.assert_allclose(result.prediction, expected)
    assert result.forecast_integer.tolist() == np.floor(result.prediction+.5).astype(int).tolist()
    ml.loc[ml.index[0], "scoring_eligible"] = not ml.scoring_eligible.iloc[0]
    with pytest.raises(AssertionError):
        blend_predictions(base, ml, .25, "C_25")
    with pytest.raises(ValueError, match="weight"):
        blend_predictions(base, ml, .3, "C")


def test_selection_requires_both_folds_and_exact_population(temporal_frames):
    tables, _ = evaluate_baselines(temporal_frames)
    base = tables["backtest_prediction"].copy()
    # Controlled oracle-like fixtures are for gate tests only, never a fitted candidate.
    base["actual_value"] = 100.
    base["prediction"] = 110.
    base["fallback_reason"] = None
    candidate = base.loc[base.model_id.eq("B2")].assign(model_id="A", prediction=102.)
    protocol = load_protocol(Path("config/challenger_protocol.json"))
    selected, _, _, gates = select_challenger(pd.concat([base, candidate]), tables["origin_feature"], protocol)
    assert selected == "A" and gates.passed.all()
    candidate.loc[candidate.origin_month.eq("2023-08-01"), "prediction"] = 112.
    selected, _, _, gates = select_challenger(pd.concat([base, candidate]), tables["origin_feature"], protocol)
    assert selected is None and not gates.passed.all()
    with pytest.raises(ValueError, match="population"):
        select_challenger(pd.concat([base, candidate.iloc[1:]]), tables["origin_feature"], protocol)


def test_complete_bundle_replays_models_and_preserves_sources(temporal_frames, tmp_path, monkeypatch):
    """Tiny seven-file replay covers orchestration; reduced fit budget is fixture-only."""
    pytest.importorskip("lightgbm")
    import json
    from zipfile import ZipFile
    import celeris.challengers as experiments
    import celeris.finalization as finalization
    import celeris.training as training
    from celeris.challenger_review import verify_challengers
    from celeris.contracts import PipelineConfig
    from celeris.feature_benchmark import benchmark_features
    from celeris.pipeline import run_pipeline
    from celeris.storage import file_hash

    frames = copy.deepcopy(temporal_frames)
    identity = frames["train"].iloc[0].to_dict()
    frames["test"] = pd.DataFrame([{**{k: identity[k] for k in ["Product_Family", "Business_Unit", "SKU_ID", "SKU_Description", "Customer_Name", "Sales_Channel", "Region"]},
        "Date": d.strftime("%Y-%m"), "Year": str(d.year), "Month": str(d.month)} for d in pd.date_range("2026-11", "2028-05", freq="MS")])
    frames["sample_submission"] = frames["test"][["Date", "SKU_ID", "Region"]].head(1).assign(Units_Sold_Forecast=10)
    frames["macro_indicators"] = pd.DataFrame({"Date": ["2022-01"], "Year": ["2022"], "Month": ["1"], "ISM_Manufacturing_PMI": ["50"]})
    archive = tmp_path/"input.zip"
    with ZipFile(archive, "w") as zipped:
        for name, data in frames.items():
            zipped.writestr(name+".csv", data.to_csv(index=False))
    output = tmp_path/"outputs"
    source, _ = run_pipeline(archive, output, PipelineConfig(expected_test_rows=19, evaluate_baselines=True, evaluate_m1=True, model_iterations=3))
    enriched = benchmark_features(archive, output, source.name)
    protected = experiments.protected_hashes(output)
    def forbidden(*args, **kwargs):
        raise AssertionError("Final evaluation/refit forbidden in experiments")
    monkeypatch.setattr(finalization, "evaluate_final", forbidden)
    monkeypatch.setattr(finalization, "refit_final", forbidden)
    original_snapshot = training.snapshot
    def safe_snapshot(frames, origin, *args, **kwargs):
        assert pd.Timestamp(origin) <= pd.Timestamp("2023-08")
        return original_snapshot(frames, origin, *args, **kwargs)
    monkeypatch.setattr(training, "snapshot", safe_snapshot)
    original_fit = experiments.fit_model
    def tiny_fit(directory, stem, roles, numeric, engine, settings, **kwargs):
        return original_fit(directory, stem, roles, numeric, engine, settings | {"iterations": 3}, **kwargs)
    monkeypatch.setattr(experiments, "fit_model", tiny_fit)
    bundle = experiments.benchmark_challengers(archive, output, enriched.name)
    assert experiments.protected_hashes(output) == protected
    verified = verify_challengers(bundle)
    assert verified["status"] == "valid" and verified["activation"] == "none"
    assert {"A0", "A_LONG", "A_GROUP", "A_SEASON", "A_ALL", "A_MACRO", "B_L1_15", "B_TW_31", "C_25", "C_50", "C_75"}.issubset(verified["models"])
    # A rehashed fabricated selection still cannot pass semantic verification.
    summary_path = bundle/"summary.json"
    summary = json.loads(summary_path.read_text())
    summary["selected_challenger"] = "NOT_A_MODEL"
    summary_path.write_text(json.dumps(summary))
    manifest_path = bundle/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for artifact in manifest["artifacts"]:
        if artifact["relative_path"] == "summary.json":
            artifact["sha256"] = file_hash(summary_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="selection"):
        verify_challengers(bundle)
