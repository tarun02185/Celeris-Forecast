import json

import numpy as np
import pandas as pd
import pytest

from celeris.diagnostics import (attach_cohorts, diagnose_run, paired_comparisons,
                                 residual_metrics, temporal_feasibility)
from celeris.storage import RunWriter, file_hash


@pytest.fixture
def diagnostic_frames():
    rows, features = [], []
    for sku, known, positive in [("regular", 11, 11), ("intermittent", 8, 4), ("zero", 4, 0), ("short", 1, 0)]:
        features.append({"origin_month": pd.Timestamp("2022-12-01"), "sku_id": sku, "region": "India",
            "feature_cutoff": pd.Timestamp("2022-12-01"), "observed_count_12": known, "positive_count_12": positive})
        for model, forecast in [("B1", 8.), ("B2", 10.), ("M1", 6.)]:
            for horizon, actual in [(1, 0.), (2, 20.), (3, np.nan)]:
                rows.append({"origin_month": pd.Timestamp("2022-12-01"), "target_month": pd.Timestamp("2022-12-01") + pd.DateOffset(months=horizon),
                    "sku_id": sku, "region": "India", "family": "Parts", "channel": "OEM", "customer_name": "Acme",
                    "model_id": model, "prediction": forecast, "actual_value": actual, "horizon": horizon,
                    "actual_basis": "shipment_proxy" if horizon < 3 else "unavailable", "scoring_eligible": horizon < 3,
                    "fallback_reason": "m1_short_history_b1" if model == "M1" and sku == "short" else None,
                    "clipped": False})
    return pd.DataFrame(rows), pd.DataFrame(features)


def test_origin_cohorts_metrics_and_paired_errors(diagnostic_frames):
    predictions, features = diagnostic_frames
    rows = attach_cohorts(predictions.sample(frac=1, random_state=42), features)
    patterns = rows.drop_duplicates("sku_id").set_index("sku_id").demand_pattern.to_dict()
    assert patterns == {"regular": "observed_regular", "intermittent": "observed_intermittent",
                        "zero": "observed_all_zero", "short": "short_history"}
    metrics = residual_metrics(rows)
    overall = metrics.query("model_id == 'M1' and slice_dimension == 'overall'").iloc[0]
    assert overall.n == 8 and overall.unscored_rows == 4
    assert overall.actual_sum == 80 and overall.wape == 1
    assert overall.bias == -.4 and overall.mae == 10
    assert overall.underforecast_units == 56 and overall.overforecast_units == 24
    assert overall.fallback_rows == 3 and overall.fallback_share == .25
    assert not overall.supported_cohort
    zero_actual = metrics.query("slice_dimension == 'horizon' and slice_value == '1'")
    assert zero_actual.wape.isna().all() and zero_actual.bias.isna().all()
    paired = paired_comparisons(metrics).query("slice_dimension == 'overall' and baseline_id == 'B2'").iloc[0]
    assert paired.relative_wape_reduction == 0 and paired.absolute_bias_change == .4
    # Changing future actuals cannot change the origin-only demand-pattern classification.
    changed = predictions.copy()
    changed.loc[changed.scoring_eligible, "actual_value"] = 999.
    before = attach_cohorts(predictions, features)
    after = attach_cohorts(changed, features)
    pd.testing.assert_series_equal(before.demand_pattern, after.demand_pattern)


@pytest.mark.parametrize("mutation,match", [
    ("label", "Matched scoring"), ("mask", "Matched scoring"), ("missing_model_row", "Matched scoring"),
    ("duplicate", "Duplicate"), ("locked", "locked"), ("future_feature", "cut off"),
    ("missing_feature", "Missing origin"), ("estimated_truth", "measured"), ("infinite", "finite"),
])
def test_diagnostic_guards(diagnostic_frames, mutation, match):
    predictions, features = diagnostic_frames
    if mutation == "label":
        predictions.loc[0, "actual_value"] = 999
    elif mutation == "mask":
        predictions.loc[0, "scoring_eligible"] = False
    elif mutation == "missing_model_row":
        predictions = predictions.iloc[1:]
    elif mutation == "duplicate":
        predictions = pd.concat([predictions, predictions.iloc[:1]])
    elif mutation == "locked":
        predictions.loc[0, "target_month"] = pd.Timestamp("2025-04-01")
    elif mutation == "future_feature":
        features.loc[0, "feature_cutoff"] = pd.Timestamp("2023-01-01")
    elif mutation == "missing_feature":
        features = features.iloc[1:]
    elif mutation == "estimated_truth":
        predictions.loc[0, "actual_basis"] = "estimated"
    elif mutation == "infinite":
        predictions.loc[0, "prediction"] = np.inf
    with pytest.raises(ValueError, match=match):
        attach_cohorts(predictions, features)


def test_temporal_bound_rejects_early_fold_and_never_approves_later_fold():
    origins = pd.date_range("2019-03-01", "2023-06-01", freq="3MS")
    early = temporal_feasibility(origins, "2022-12")
    assert early["status"] == "no_go_calendar_support"
    assert early["oof_origins_upper_bound"] == 5
    assert early["f_origins_per_horizon_upper_bound"]["19"] == 0
    late = temporal_feasibility(origins, "2023-08")
    assert late["status"] == "requires_asof_label_audit"
    assert late["f_origins_per_horizon_upper_bound"]["19"] == 2
    assert next(b for b in late["blocks"] if b["oof_eligible_upper_bound"])["origin"] == "2021-09"
    assert temporal_feasibility([], "2022-12")["status"] == "no_go_calendar_support"
    # A G window ending in the OOF origin month is not yet available at an earlier cutoff.
    boundary = temporal_feasibility(pd.to_datetime(["2019-03", "2019-06", "2019-09", "2019-12", "2021-07"]), "2022-12")
    assert boundary["blocks"][-1]["mature_g_origins_upper_bound"] == 3
    with pytest.raises(ValueError, match="locked"):
        temporal_feasibility(origins, "2025-04")


def test_diagnostic_bundle_preserves_source_and_checks_hashes(diagnostic_frames, tmp_path):
    predictions, features = diagnostic_frames
    # A baseline-only run is supported; no M1 runtime or feasibility evidence is fabricated.
    writer = RunWriter(tmp_path, "fixture")
    writer.table("backtest_prediction", predictions.loc[predictions.model_id.ne("M1")])
    writer.table("origin_feature", features)
    writer.publish({"run_id": "fixture", "status": "complete"})
    originals = {p: file_hash(p) for p in writer.final.iterdir()}
    pointer = (tmp_path / "active_run.json").read_bytes()
    path = diagnose_run(tmp_path)
    assert path.parent == tmp_path / "diagnostics" / "fixture"
    summary = json.loads((path / "summary.json").read_text())
    assert summary["distribution_shift_feasibility"]["status"] == "not_assessed"
    assert summary["runtime"] == []
    assert pd.read_csv(path / "paired_comparisons.csv").empty
    assert originals == {p: file_hash(p) for p in writer.final.iterdir()}
    assert pointer == (tmp_path / "active_run.json").read_bytes()
    manifest = json.loads((path / "manifest.json").read_text())
    assert len(manifest["source_artifact_hashes"]) == 2
    for item in manifest["artifacts"]:
        assert file_hash(path / item["relative_path"]) == item["sha256"]
    second = diagnose_run(tmp_path, "fixture")
    assert second != path
    for name in ["summary.json", "cohort_metrics.csv", "paired_comparisons.csv"]:
        assert (path / name).read_bytes() == (second / name).read_bytes()
    with (writer.final / "origin_feature.parquet").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        diagnose_run(tmp_path)


def test_m1_bundle_includes_nested_support_and_saved_runtime(diagnostic_frames, tmp_path):
    predictions, features = diagnostic_frames
    writer = RunWriter(tmp_path, "m1_fixture")
    writer.table("backtest_prediction", predictions)
    writer.table("origin_feature", features)
    writer.table("m1_fit", pd.DataFrame([{"origin_month": pd.Timestamp("2022-12-01"),
        "inner_origin": pd.Timestamp("2022-06-01"), "status": "fitted", "train_rows": 100,
        "selected_iterations": 5, "fit_seconds": 2., "elapsed_seconds": 10., "frame_memory_bytes": 1000,
        "reload_max_abs_error": 0.}]))
    for role, end in [("refit", "2022-09-01"), ("inner_fit", "2022-03-01")]:
        writer.table(f"m1_2022_12_{role}", pd.DataFrame({"origin_month": pd.date_range("2019-03-01", end, freq="3MS")}))
    writer.publish({"run_id": "m1_fixture", "status": "complete", "elapsed_seconds": 12.})
    path = diagnose_run(tmp_path)
    summary = json.loads((path / "summary.json").read_text())
    assert summary["runtime"][0]["non_fit_seconds"] == 8
    assert summary["pipeline_elapsed_seconds"] == 12
    gate = summary["distribution_shift_feasibility"]
    assert gate["status"] == "no_go_current_quarterly_protocol" and gate["mode"] == "off"
    assert {row["role"] for row in gate["folds"]} == {"refit", "inner_fit"}
    assert gate["folds"][0]["f_origins_per_horizon_upper_bound"]["19"] == 0
    assert set(pd.read_csv(path / "paired_comparisons.csv").baseline_id) == {"B1", "B2"}
