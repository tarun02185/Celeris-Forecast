import copy
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from celeris.backtest import aggregate_metrics, evaluate_baselines, prediction_keys, snapshot
from celeris.contracts import PipelineConfig
from celeris.features import horizon_features, origin_features
from celeris.ledger import Ledger
from celeris.api import create_app
from celeris.pipeline import run_pipeline, validate_run
from celeris.prices import attach_forecast_prices, build_price_schedule
from celeris.references import clean_events
from celeris.repairs import repair_financials, repair_keys, supported_months


def test_year_repair_requires_redundant_fields_and_load_evidence():
    raw = pd.DataFrame({"Date": ["2062-10"] * 4 + ["2026-10"], "Year": ["2026", "2025", "2026", "2026", "2025"],
                        "Month": ["10", "10", "9", "10", "10"],
                        "Load_Timestamp": ["2026-11-01", "2026-11-01", "2026-11-01", "2024-01-01", "2026-11-01"]})
    result, mask = supported_months(raw, "2026-10")
    assert mask.tolist() == [True, False, False, False, False]
    assert result.iloc[0] == pd.Timestamp("2026-10-01")
    assert result.iloc[-1] == pd.Timestamp("2026-10-01")  # Valid Date beats conflicting Year.


def test_region_repair_requires_matching_record_identity():
    raw = pd.DataFrame({"Record_ID": ["A", "A", "B"], "Date": ["2023-01"] * 3, "Year": ["2023"] * 3,
        "Month": ["1"] * 3, "Load_Timestamp": ["2023-02-01", "2023-02-02", "2023-02-01"], "SKU_ID": ["PMP-001"] * 3,
        "Region": ["India", "", ""], "Sales_Channel": ["Direct OEM"] * 3, "Customer_Name": ["Acme"] * 3})
    current = raw.loc[[1, 2]].assign(source_row=[2, 3], month=pd.Timestamp("2023-01-01"), sku_id="PMP-001",
                                    region=None, channel="Direct OEM", customer_name="Acme")
    ledger = Ledger()
    fixed = repair_keys(current, raw, ledger, PipelineConfig())
    assert fixed.loc[1, "region"] == "India" and pd.isna(fixed.loc[2, "region"])
    assert json.loads(ledger.corrections[0]["evidence_json"])["supporting_source_rows"] == [1]


def test_price_repair_has_independent_revenue_support_and_never_flips_negatives():
    frame = pd.DataFrame({"month": pd.Timestamp("2023-01-01"), "sku_id": "A", "source_row": range(1, 7),
        "region": ["India", "Europe", "North America", "Asia Pacific", "Latin America", "Middle East & Africa"],
        "unit_price_usd": [10., 10., 10., 100., 10., 10.], "Unit_Price_USD": ["10", "10", "10", "100", "10", "10"],
        "units_shipped_clean": [2., 3., 4., 5., np.nan, np.nan], "Units_Sold": ["2", "3", "4", "5", "-", "-7"],
        "observed_revenue_usd": [20., 30., 40., 50., 60., 70.]})
    ledger = Ledger()
    result = repair_financials(frame, ledger)
    assert result.unit_price_usd.iloc[3] == 10
    assert result.units_shipped_clean.iloc[4] == 6
    assert pd.isna(result.units_shipped_clean.iloc[5])
    assert {i["rule_id"] for i in ledger.corrections} == {"price_consensus_revenue", "missing_units_from_revenue"}
    frame.loc[3, "observed_revenue_usd"] = 500
    assert repair_financials(frame, Ledger()).unit_price_usd.iloc[3] == 100


def test_future_prices_compound_and_launches_borrow_predecessor():
    history = pd.DataFrame({"month": pd.Timestamp("2026-10-01"), "sku_id": "A", "region": ["India", "Europe", "North America"], "unit_price_usd": 100.})
    master = pd.DataFrame({"sku_id": ["A", "B", "C"], "replaces_sku": [None, "A", None], "family": "F", "size_class": "small", "application": "EV"})
    keys = pd.DataFrame({"month": pd.to_datetime(["2026-11-01", "2027-01-01", "2028-01-01", "2027-06-01", "2027-06-01"]), "sku_id": ["A", "A", "A", "B", "C"]})
    events = clean_events(pd.DataFrame({"Event_ID": ["E1", "E2"], "Start_Date": ["2027-01", "2028-01"], "End_Date": ["2027-01", "2028-01"],
        "Scope_Type": "Global", "Scope_Value": "All", "Event_Type": "Price Change",
        "Description": ["Annual list-price increase of about 4.5% effective 1 January", "Annual list-price increase of about 4.0% effective 1 January"]}))
    schedule = build_price_schedule(history, master, keys, events, "2026-10")
    future = schedule.loc[schedule.month.gt("2026-10-01")]
    assert future.unit_price_usd.iloc[:4].tolist() == pytest.approx([100., 104.5, 108.68, 104.5])
    assert future.price_basis.iloc[3] == "predecessor_estimate" and pd.isna(future.unit_price_usd.iloc[4])
    forecast = keys.assign(point=2.5, forecast_integer=3)
    priced = attach_forecast_prices(forecast, schedule)
    assert priced.revenue_estimate_usd.iloc[0] == 250
    assert priced.exported_units_revenue_estimate_usd.iloc[0] == 300
    assert pd.isna(priced.revenue_estimate_usd.iloc[-1])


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


def test_origin_snapshot_ignores_later_loads_and_preserves_source_ordinals(temporal_frames):
    history, _, provenance = snapshot(temporal_frames, "2022-12")
    november = history.loc[history.month.eq("2022-11-01")].iloc[0]
    assert november.units_shipped_clean == 10 and november.target_value == 12
    assert history.loc[history.month.eq("2022-12-01"), "target_value"].isna().all()
    assert provenance["latest_included_load"] < pd.Timestamp("2023-01-01")
    changed = copy.deepcopy(temporal_frames)
    future = pd.to_datetime(changed["train"].Load_Timestamp, format="mixed").ge("2023-01-01")
    changed["train"].loc[future, ["Units_Sold", "Revenue_USD", "Customer_Name"]] = ["100000", "1000000", "Future customer"]
    repeated, _, other = snapshot(changed, "2022-12")
    pd.testing.assert_frame_equal(history, repeated)
    assert provenance["source_prefix_hash"] == other["source_prefix_hash"]
    assert prediction_keys(repeated, "2022-12").customer_name.eq("Acme").all()


def test_calendar_features_never_compact_missing_months(temporal_frames):
    history, _, _ = snapshot(temporal_frames, "2022-12")
    history.loc[history.month.eq("2022-10-01"), "target_value"] = 0.
    features = origin_features(history, "2022-12")
    assert features.observed_count_3.iloc[0] == 2
    assert features.missing_count_3.iloc[0] == 1
    assert features.mean_3.iloc[0] == 6
    assert features.zero_share_3.iloc[0] == .5
    assert pd.isna(features.lag_0.iloc[0]) and features.lag_1.iloc[0] == 12
    expanded = horizon_features(features, prediction_keys(history, "2022-12"), "2022-12")
    assert expanded.horizon.tolist() == list(range(1, 20))


def test_metric_numerators_zero_denominator_and_missing_labels():
    predictions = pd.DataFrame({"model_id": "B1", "origin_month": pd.Timestamp("2022-12-01"), "sku_id": ["A", "B", "C"],
        "region": "India", "actual_value": [10., 30., np.nan], "prediction": [20., 20., 9999.], "scoring_eligible": [True, True, False]})
    result = aggregate_metrics(predictions).iloc[0]
    assert result.n == 2 and result.actual_sum == 40 and result.abs_error_sum == 20
    assert result.wape == .5 and result.mae == 10 and result.bias == 0
    predictions.loc[predictions.scoring_eligible, "actual_value"] = 0
    result = aggregate_metrics(predictions).iloc[0]
    assert pd.isna(result.wape) and pd.isna(result.bias)


def test_development_evaluation_masks_and_locked_period_isolation(temporal_frames):
    tables, summary = evaluate_baselines(temporal_frames)
    predictions = tables["backtest_prediction"]
    assert len(predictions) == 2 * 2 * 19
    assert predictions.target_month.max() == pd.Timestamp("2025-03-01")
    assert set(predictions.horizon) == set(range(1, 20))
    assert not summary["locked_evaluation_run"]
    changed = copy.deepcopy(temporal_frames)
    locked = changed["train"].Date.ge("2025-04")
    changed["train"].loc[locked, ["Units_Sold", "Revenue_USD", "Customer_Name"]] = ["9999999", "-5", "Locked future customer"]
    repeated, _ = evaluate_baselines(changed)
    pd.testing.assert_frame_equal(predictions, repeated["backtest_prediction"])
    with pytest.raises(ValueError, match="locked"):
        evaluate_baselines(temporal_frames, origins=["2023-12"])


@pytest.mark.parametrize("evaluate_m1", [False, True])
def test_pipeline_backtest_artifacts_and_filtered_accuracy_api(temporal_frames, tmp_path, evaluate_m1):
    from zipfile import ZipFile
    frames = copy.deepcopy(temporal_frames)
    identity = frames["train"].iloc[0].to_dict()
    keys = []
    for month in pd.date_range("2026-11-01", "2028-05-01", freq="MS"):
        keys.append({**{k: identity[k] for k in ["Product_Family", "Business_Unit", "SKU_ID", "SKU_Description", "Customer_Name", "Sales_Channel", "Region"]},
                     "Date": month.strftime("%Y-%m"), "Year": str(month.year), "Month": str(month.month)})
    frames["test"] = pd.DataFrame(keys)
    frames["sample_submission"] = frames["test"][["Date", "SKU_ID", "Region"]].head(1).assign(Units_Sold_Forecast=10)
    frames["macro_indicators"] = pd.DataFrame({"Date": ["2022-01"], "Year": ["2022"], "Month": ["1"], "ISM_Manufacturing_PMI": ["50"]})
    archive = tmp_path / "input.zip"
    with ZipFile(archive, "w") as zipped:
        for name, data in frames.items():
            zipped.writestr(name + ".csv", data.to_csv(index=False))
    output = tmp_path / "outputs"
    path, _ = run_pipeline(archive, output, PipelineConfig(expected_test_rows=19, evaluate_baselines=True,
                                                        evaluate_m1=evaluate_m1, model_iterations=12))
    assert validate_run(output)["status"] == "valid"
    saved = pd.read_parquet(path / "backtest_prediction.parquet")
    assert len(saved) == (114 if evaluate_m1 else 76)
    if evaluate_m1:
        fits = pd.read_parquet(path / "m1_fit.parquet")
        assert fits.status.eq("fitted").all()
        assert fits.reload_max_abs_error.eq(0).all()
        assert fits.selected_iterations.between(1, 12).all()
        assert fits.artifact_path.map(lambda name: (path / name).is_file()).all()
        assert set(pd.read_parquet(path / "model_run.parquet").model_id) == {"B1", "B2", "M1_2022_12", "M1_2023_08"}
        assert pd.read_parquet(path / "forecast.parquet").model_id.eq("B1").all()
        comparison = ["origin_month", "target_month", "sku_id", "region", "actual_value", "scoring_eligible"]
        pd.testing.assert_frame_equal(saved.loc[saved.model_id.eq("B1"), comparison].reset_index(drop=True),
                                      saved.loc[saved.model_id.eq("M1"), comparison].reset_index(drop=True))
    with TestClient(create_app(output)) as client:
        response = client.get("/api/accuracy?region=India&model_id=B1&origin=2022-12").json()
        assert len(response["metrics"]) == 1 and response["metrics"][0]["n"] == 19
        assert not response["locked_evaluation_run"]
        assert response["ratio_unit"] == "fraction"
        assert len(client.get("/api/accuracy?group_by=horizon&model_id=B2").json()["metrics"]) == 38
        assert client.get("/api/accuracy?region=Europe").json()["metrics"] == []
        assert client.get("/api/accuracy?origin=2023-99").status_code == 422
        assert client.get("/api/accuracy?group_by=arbitrary_sql").status_code == 422
        assert client.get("/api/backtests?region=India&limit=2").json()["total"] == len(saved)
        if evaluate_m1:
            assert len(client.get("/api/accuracy?model_id=M1").json()["metrics"]) == 2
        assert client.get("/api/export/metrics").content == (path / "metrics.csv").read_bytes()
    if evaluate_m1:
        from celeris.feature_benchmark import benchmark_features
        from celeris.storage import file_hash
        from celeris.diagnostics import diagnose_run
        original_hashes = {p.name: file_hash(p) for p in path.iterdir()}
        pointer = (output / "active_run.json").read_bytes()
        candidate = benchmark_features(archive, output, path.name)
        assert validate_run(output, candidate.name)["status"] == "valid"
        assert (output / "active_run.json").read_bytes() == pointer
        assert original_hashes == {p.name: file_hash(p) for p in path.iterdir()}
        assert (candidate / "submission.csv").read_bytes() == (path / "submission.csv").read_bytes()
        enriched = pd.read_parquet(candidate / "backtest_prediction.parquet")
        assert len(enriched) == 152 and enriched.run_id.eq(candidate.name).all()
        pd.testing.assert_frame_equal(saved.drop(columns="run_id"),
            enriched.loc[enriched.model_id.ne("M1F")].drop(columns="run_id").reset_index(drop=True))
        fit = pd.read_parquet(candidate / "m1f_fit.parquet")
        assert fit.status.eq("fitted").all() and fit.reload_max_abs_error.eq(0).all()
        assert fit.reference_reload_max_abs_error.eq(0).all()
        assert fit.selected_iterations.between(1, 12).all()
        for fold in ["2022_12", "2023_08"]:
            for role in ["refit", "inner_fit", "inner_validation"]:
                before = pd.read_parquet(path / f"m1_{fold}_{role}.parquet").drop(columns="run_id")
                after = pd.read_parquet(candidate / f"m1f_{fold}_{role}.parquet")
                pd.testing.assert_frame_equal(before, after[before.columns])
        provenance = pd.read_parquet(candidate / "m1f_macro_provenance.parquet")
        assert (provenance.measured_month_cutoff < provenance.origin_month).all()
        comparisons = pd.read_csv(candidate / "m1f_comparisons.csv")
        assert set(comparisons.loc[comparisons.model_id.eq("M1F"), "baseline_id"]) == {"B1", "B2", "M1"}
        with TestClient(create_app(output)) as client:
            response = client.get("/api/accuracy", params={"run_id": candidate.name, "model_id": "M1F"}).json()
            assert len(response["metrics"]) == 2
            assert client.get("/api/accuracy?model_id=M1F").json()["metrics"] == []
            assert client.get("/api/forecast", params={"run_id": candidate.name}).json()["total"] == 19
            assert client.get("/api/export/submission", params={"run_id": candidate.name}).content == (path / "submission.csv").read_bytes()
        candidate_hashes = {p.name: file_hash(p) for p in candidate.iterdir()}
        diagnostic = diagnose_run(output, candidate.name, archive)
        assert diagnostic.is_dir()
        context = pd.read_parquet(diagnostic / "origin_context.parquet")
        assert len(context) == 38 and context.feature_cutoff.eq(context.origin_month).all()
        metrics = pd.read_csv(diagnostic / "cohort_metrics.csv")
        assert {"customer_change", "event_outlook", "lifecycle_stage", "seasonal_support"}.issubset(set(metrics.slice_dimension))
        comparisons = pd.read_csv(diagnostic / "paired_comparisons.csv")
        assert set(comparisons.loc[comparisons.model_id.eq("M1F"), "baseline_id"]) == {"B1", "B2", "M1"}
        manifest = json.loads((diagnostic / "manifest.json").read_text())
        assert manifest["source_archive_sha256"] == file_hash(archive)
        for artifact in manifest["artifacts"]:
            assert file_hash(diagnostic / artifact["relative_path"]) == artifact["sha256"]
        assert candidate_hashes == {p.name: file_hash(p) for p in candidate.iterdir()}
        assert original_hashes == {p.name: file_hash(p) for p in path.iterdir()}
        assert (output / "active_run.json").read_bytes() == pointer
        from celeris.intermittent import benchmark_intermittent
        intermittent = benchmark_intermittent(archive, output, candidate.name)
        m2 = pd.read_parquet(intermittent / "backtest_prediction.parquet")
        assert set(m2.model_id) == {"B1", "B2", "M1", "M1F", "M2"}
        assert not m2.loc[m2.model_id.eq("M2"), "m2_applied"].any()
        pd.testing.assert_frame_equal(enriched.drop(columns="run_id"),
            m2.loc[m2.model_id.ne("M2"), enriched.columns.drop("run_id")].reset_index(drop=True))
        compared = pd.read_csv(intermittent / "paired_comparisons.csv")
        assert set(compared.baseline_id) == {"B1", "B2", "M1", "M1F"}
        assert candidate_hashes == {p.name: file_hash(p) for p in candidate.iterdir()}
        assert original_hashes == {p.name: file_hash(p) for p in path.iterdir()}
        assert (output / "active_run.json").read_bytes() == pointer
        with pytest.raises(ValueError, match="original M1"):
            benchmark_features(archive, output, candidate.name)
        bad_archive = tmp_path / "changed.zip"
        bad_archive.write_bytes(archive.read_bytes() + b"changed")
        with pytest.raises(ValueError, match="archive differs"):
            diagnose_run(output, candidate.name, bad_archive)
        with pytest.raises(ValueError, match="archive differs"):
            benchmark_features(bad_archive, output, path.name)
