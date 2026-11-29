import copy

import numpy as np
import pandas as pd
import pytest

from celeris.training import FEATURES, TemporalExamples, feature_matrix
from test_repairs_prices_backtest import temporal_frames


def test_nested_training_uses_origin_features_and_available_fit_labels(temporal_frames):
    builder = TemporalExamples(temporal_frames)
    rows = builder.build("2022-12")
    assert set(rows.horizon) == set(range(1, 20))
    assert rows.target_month.max() < pd.Timestamp("2022-12-01")  # December loads arrive in January.
    assert rows.feature_cutoff.eq(rows.origin_month).all()
    assert rows.target_month.gt(rows.origin_month).all()
    assert rows.target_month.le(rows.fit_cutoff).all()
    assert rows.origin_month.dt.month.isin([3, 6, 9, 12]).all()
    assert not rows.duplicated(["origin_month", "target_month", "sku_id", "region"]).any()
    assert rows.sample_weight.eq(1).all()
    assert rows.customer_name.eq("Acme").all()
    assert set(feature_matrix(rows)) == set(FEATURES)
    assert "target_value" not in FEATURES and "fit_cutoff" not in FEATURES
    changed = copy.deepcopy(temporal_frames)
    future = pd.to_datetime(changed["train"].Load_Timestamp, format="mixed").ge("2023-01-01")
    changed["train"].loc[future, ["Units_Sold", "Revenue_USD", "Customer_Name"]] = ["999999", "9999990", "Future"]
    pd.testing.assert_frame_equal(rows, TemporalExamples(changed).build("2022-12"))
    for value in builder.provenance().itertuples():
        assert value.latest_included_load < value.available_before
    with pytest.raises(ValueError, match="locked"):
        builder.build("2025-04")


def test_inner_fit_cannot_borrow_outer_label_revisions(temporal_frames):
    builder = TemporalExamples(temporal_frames)
    original = builder.build("2022-06")
    changed = copy.deepcopy(temporal_frames)
    revision = changed["train"].loc[changed["train"].Date.eq("2022-04")].iloc[0].copy()
    revision["Load_Timestamp"] = "2022-08-01"
    revision["Units_Sold"], revision["Revenue_USD"] = "30", "300"
    changed["train"] = pd.concat([changed["train"], revision.to_frame().T], ignore_index=True)
    revised = TemporalExamples(changed)
    pd.testing.assert_frame_equal(original, revised.build("2022-06"))
    outer = revised.build("2022-12")
    assert outer.loc[outer.target_month.eq("2022-04-01"), "target_value"].eq(30).all()
    # Features for March stay unchanged even though the later label can now be revised.
    pd.testing.assert_frame_equal(builder.features_at("2022-03"), revised.features_at("2022-03"))
    validation = revised.labelled_at("2022-06", "2022-12")
    assert original.target_month.max() < validation.target_month.min()
    assert validation.horizon.max() <= 6


def test_zero_labels_are_retained_and_unknown_labels_are_excluded(temporal_frames):
    changed = copy.deepcopy(temporal_frames)
    zero = changed["train"].Date.eq("2022-04")
    missing = changed["train"].Date.eq("2022-05")
    changed["train"].loc[zero, ["Units_Sold", "Revenue_USD"]] = ["0", "0"]
    changed["train"].loc[missing, ["Units_Sold", "Revenue_USD"]] = ["", ""]
    rows = TemporalExamples(changed).build("2022-12")
    assert rows.loc[rows.target_month.eq("2022-04-01"), "target_value"].eq(0).all()
    assert rows.target_month.eq("2022-04-01").any()
    assert not rows.target_month.eq("2022-05-01").any()
    assert np.isnan(feature_matrix(rows).lag_0).all()


def test_candidate_constraints_preserve_keys_lifecycle_and_short_history(temporal_frames):
    from celeris.backtest import evaluate_baselines
    from celeris.model import constrained_prediction

    class NegativeModel:
        def predict(self, rows):
            return np.full(len(rows), -5.)

    builder = TemporalExamples(temporal_frames)
    features = builder.features_at("2022-12").copy()
    _, master, _ = builder.at("2022-12")
    baseline, _ = evaluate_baselines(temporal_frames, origins=["2022-12"])
    baseline = baseline["backtest_prediction"].query("model_id == 'B1'").copy()
    features.loc[0, "observed_count_12"] = 0
    # EOL is supplied static metadata and is applied even to a model with unsupported history.
    master = master.assign(eol_month=pd.Timestamp("2023-11-01"))
    inactive = baseline.target_month.gt("2023-11-01")
    baseline.loc[inactive, ["prediction", "forecast_integer"]] = 0
    baseline.loc[inactive, "fallback_reason"] = "inactive_lifecycle"
    result = constrained_prediction(NegativeModel(), features, baseline, master)
    assert len(result) == 19 and result.prediction.ge(0).all()
    assert result.prediction.iloc[0] == baseline.prediction.iloc[0]
    assert result.fallback_reason.iloc[0] == "m1_short_history_b1"
    assert result.loc[inactive, "prediction"].eq(0).all()
    assert result.clipped.sum() == 10
    fallback = constrained_prediction(None, features, baseline, master)
    pd.testing.assert_series_equal(fallback.prediction, baseline.prediction)
    assert fallback.loc[inactive, "fallback_reason"].eq("inactive_lifecycle").all()

    class BrokenModel:
        def predict(self, rows):
            return np.full(len(rows), np.inf)

    with pytest.raises(ValueError, match="nonfinite"):
        constrained_prediction(BrokenModel(), features, baseline, master)


def test_unsupported_horizons_use_explicit_baseline_fallback(temporal_frames, tmp_path):
    from celeris.backtest import evaluate_baselines
    from celeris.contracts import PipelineConfig
    from celeris.model import evaluate_m1
    from celeris.storage import RunWriter

    frames = copy.deepcopy(temporal_frames)
    frames["train"] = frames["train"].loc[frames["train"].Date.ge("2022-03")].copy()
    baselines, _ = evaluate_baselines(frames)
    writer = RunWriter(tmp_path, "short_history")
    result, summary = evaluate_m1(frames, baselines, PipelineConfig(model_iterations=2, baseline="B2"), writer)
    assert summary["promotion"] == "none; submission uses configured B2 baseline"
    assert result["m1_fit"].status.eq("fallback").all()
    assert result["m1_fit"].fallback_reason.eq("insufficient_temporal_support").all()
    predictions = result["backtest_prediction"]
    pd.testing.assert_series_equal(predictions.loc[predictions.model_id.eq("B1"), "prediction"].reset_index(drop=True),
                                   predictions.loc[predictions.model_id.eq("M1"), "prediction"].reset_index(drop=True))
    assert not list(writer.stage.glob("*.cbm"))
