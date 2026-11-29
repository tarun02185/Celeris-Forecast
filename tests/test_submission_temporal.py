import copy

import numpy as np
import pandas as pd
import pytest

from celeris.training import FEATURES, TemporalExamples, feature_matrix
@pytest.fixture
def temporal_frames():
    common = {"Product_Family": "Parts", "Business_Unit": "Manufacturing", "SKU_ID": "PMP-001", "SKU_Description": "Part",
              "Customer_Name": "Acme", "Sales_Channel": "Direct OEM", "Region": "India"}
    rows = []
    for month in pd.date_range("2021-01-01", "2026-10-01", freq="MS"):
        rows.append({**common, "Record_ID": month.strftime("R%Y%m"), "Date": month.strftime("%Y-%m"), "Year": str(month.year),
                     "Month": str(month.month), "Units_Sold": "10", "Unit_Price_USD": "10", "Revenue_USD": "100",
                     "Load_Timestamp": str(month + pd.offsets.MonthBegin(1))})
    # A revision known only later must not replace the earlier value at the December 2022 origin.
    revised = dict(rows[22], Units_Sold="999", Revenue_USD="9990", Load_Timestamp="2023-02-01")
    rows.append(revised)
    master = pd.DataFrame([{k: common[k] for k in ["SKU_ID", "Product_Family", "Business_Unit", "SKU_Description"]}]).assign(
        Size_Class="Small", Powertrain_Application="Universal", Launch_Date="2020-01", EOL_Date="", Replaces_SKU="", Lifecycle_Status="Active")
    return {"train": pd.DataFrame(rows), "sku_master": master,
        "inventory_stockouts": pd.DataFrame({"Date": ["2022-11"], "SKU_ID": ["PMP-001"], "Region": ["India"],
            "Requested_Units": ["12"], "Carried_In_Units": ["0"], "Shipped_Units": ["10"], "Backordered_Units": ["0"], "Lost_Units": ["2"],
            "Fill_Rate_Pct": ["83.3"], "Stockout_Days": ["2"], "Reason": ["test"]}),
        "events_calendar": pd.DataFrame({"Event_ID": ["E1", "E2"], "Start_Date": ["2022-01", "2026-01"], "End_Date": ["2022-01", "2026-01"],
            "Scope_Type": "Global", "Scope_Value": "All", "Event_Type": "Holiday", "Description": "test"})}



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
    assert result.fallback_reason.iloc[0] == "tw15_production_short_history_b1"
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


