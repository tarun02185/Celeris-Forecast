import copy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from celeris.backtest import evaluate_baselines, snapshot
from celeris.intermittent import (benchmark_intermittent, evaluate_m2, load_protocol,
                                  origin_states, predict_m2, tsb_state)
from celeris.storage import RunWriter, file_hash, validate_artifacts
from test_repairs_prices_backtest import temporal_frames

PROTOCOL = Path(__file__).resolve().parents[1] / "config" / "intermittent_protocol.json"


def test_tsb_recursion_initial_wait_and_no_synthetic_future_zeros():
    size, probability = tsb_state([0, 10, 0, 20])
    assert size == 11
    assert probability == pytest.approx(.505)
    assert size * probability == pytest.approx(5.555)
    assert tsb_state([0, 0, 0]) == (0, 0)
    assert tsb_state([10, 0, 0])[1] == pytest.approx(.81)
    for values in [[], [0, np.nan], [-1, 2], [np.inf]]:
        with pytest.raises(ValueError, match="finite"):
            tsb_state(values)


@pytest.fixture
def intermittent_frames(temporal_frames):
    frames = copy.deepcopy(temporal_frames)
    zero = pd.to_datetime(frames["train"].Date).dt.month.isin([2, 4, 6, 8, 10])
    frames["train"].loc[zero, ["Units_Sold", "Revenue_USD"]] = ["0", "0"]
    return frames


def test_origin_support_gaps_zeros_staleness_and_active_months(intermittent_frames):
    policy = load_protocol(PROTOCOL)
    history, master, _ = snapshot(intermittent_frames, "2022-12")
    states, inputs = origin_states(history, master, "2022-12", policy)
    assert states.supported.all() and states.age_months.eq(1).all()
    assert states.contiguous_months.eq(23).all()
    assert not inputs.loc[inputs.month.eq("2022-12"), "measured"].any()
    assert inputs.loc[inputs.used_by_tsb, "target_value"].eq(0).any()
    changed = history.copy()
    changed.loc[changed.month.eq("2022-02"), "training_eligible"] = False
    state, _ = origin_states(changed, master, "2022-12", policy)
    assert state.support_reason.iloc[0] == "short_contiguous_history"
    assert state.contiguous_months.iloc[0] == 9
    # An estimated positive cannot bridge an otherwise complete calendar.
    changed = history.copy()
    changed.loc[changed.month.eq("2022-02"), "target_basis"] = "estimated"
    assert origin_states(changed, master, "2022-12", policy)[0].contiguous_months.iloc[0] == 9
    changed = history.loc[history.month.lt("2022-11")]
    assert origin_states(changed, master, "2022-12", policy)[0].support_reason.iloc[0] == "stale_history"
    late_launch = master.assign(launch_month=pd.Timestamp("2022-03"))
    assert origin_states(history, late_launch, "2022-12", policy)[0].contiguous_months.iloc[0] == 9
    all_zero = history.assign(target_value=0.)
    state, _ = origin_states(all_zero, master, "2022-12", policy)
    assert state.support_reason.iloc[0] == "insufficient_positive_months"
    regular = history.assign(target_value=10.)
    assert origin_states(regular, master, "2022-12", policy)[0].support_reason.iloc[0] == "not_intermittent"
    with pytest.raises(ValueError, match="locked"):
        origin_states(history, master, "2025-04", policy)


def test_m2_lifecycle_boundaries_and_unsupported_fallback(intermittent_frames):
    tables, _ = evaluate_baselines(intermittent_frames)
    history, master, _ = snapshot(intermittent_frames, "2022-12")
    state, _ = origin_states(history, master, "2022-12", load_protocol(PROTOCOL))
    predictions = tables["backtest_prediction"]
    baseline = predictions.loc[predictions.model_id.eq("B1") & predictions.origin_month.eq(pd.Timestamp("2022-12"))]
    master = master.assign(launch_month=pd.Timestamp("2023-02"), eol_month=pd.Timestamp("2023-04"))
    result = predict_m2(baseline, state, master)
    assert result.m2_applied.sum() == 3  # Launch and EOL months remain active.
    assert result.loc[result.m2_applied, "prediction"].nunique() == 1
    assert result.loc[~result.m2_applied, "prediction"].eq(0).all()
    assert result.loc[~result.m2_applied, "fallback_reason"].eq("inactive_lifecycle").all()
    assert result.forecast_integer.ge(0).all()
    unsupported = state.assign(supported=False, support_reason="short_contiguous_history", tsb_prediction=np.nan)
    result = predict_m2(baseline, unsupported, master)
    active = result.target_month.between("2023-02", "2023-04")
    assert result.loc[active, "prediction"].tolist() == baseline.loc[active, "prediction"].tolist()
    assert result.loc[active, "fallback_reason"].eq("m2_short_contiguous_history_b1").all()


def test_m2_replays_frozen_populations_and_isolates_later_data(intermittent_frames):
    tables, _ = evaluate_baselines(intermittent_frames)
    args = [tables[name] for name in ["backtest_prediction", "origin_feature", "backtest_snapshot"]]
    original = evaluate_m2(intermittent_frames, *args, load_protocol(PROTOCOL))
    changed = copy.deepcopy(intermittent_frames)
    future = pd.to_datetime(changed["train"].Load_Timestamp, format="mixed").ge("2023-09-01")
    changed["train"].loc[future, ["Units_Sold", "Revenue_USD", "Customer_Name"]] = ["999999", "9999990", "Future"]
    changed["inventory_stockouts"] = pd.concat([changed["inventory_stockouts"],
        changed["inventory_stockouts"].assign(Date="2025-04", Requested_Units="999999")], ignore_index=True)
    repeated = evaluate_m2(changed, *args, load_protocol(PROTOCOL))
    for a, b in zip(original[:4], repeated[:4]):
        pd.testing.assert_frame_equal(a, b)
    combined = original[0]
    pd.testing.assert_frame_equal(args[0], combined.loc[combined.model_id.ne("M2"), args[0].columns].reset_index(drop=True))
    assert combined.loc[combined.model_id.eq("M2"), "m2_applied"].all()
    broken = args[1].copy()
    broken.loc[0, "mean_12"] += 1
    with pytest.raises(ValueError, match="features differ"):
        evaluate_m2(intermittent_frames, args[0], broken, args[2], load_protocol(PROTOCOL))
    broken = args[0].copy()
    broken.loc[0, "prediction"] += 1
    with pytest.raises(ValueError, match="predictions differ"):
        evaluate_m2(intermittent_frames, broken, args[1], args[2], load_protocol(PROTOCOL))
    broken = args[2].assign(source_prefix_hash="wrong")
    with pytest.raises(ValueError, match="source prefix"):
        evaluate_m2(intermittent_frames, args[0], args[1], broken, load_protocol(PROTOCOL))
    with pytest.raises(ValueError, match="both frozen"):
        evaluate_m2(intermittent_frames, args[0].loc[args[0].origin_month.eq("2022-12")], args[1], args[2], load_protocol(PROTOCOL))


def test_m2_bundle_immutability_reproduction_and_tamper_rejection(intermittent_frames, tmp_path):
    frames = intermittent_frames
    common = frames["train"].iloc[0].to_dict()
    frames["test"] = pd.DataFrame([{k: common[k] for k in ["SKU_ID", "Region"]} | {"Date": "2026-11"}])
    frames["sample_submission"] = frames["test"].assign(Units_Sold_Forecast=0)
    frames["macro_indicators"] = pd.DataFrame({"Date": ["2022-01"], "ISM_Manufacturing_PMI": ["50"]})
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as zipped:
        for name, frame in frames.items():
            zipped.writestr(name + ".csv", frame.to_csv(index=False))
    tables, _ = evaluate_baselines(frames)
    writer = RunWriter(tmp_path, "fixture")
    for name, frame in tables.items():
        writer.table(name, frame)
    writer.publish({"run_id": "fixture", "status": "complete", "archive_sha256": file_hash(archive)})
    before = {p.name: file_hash(p) for p in writer.final.iterdir()}
    pointer = (tmp_path / "active_run.json").read_bytes()
    bundle = benchmark_intermittent(archive, tmp_path, protocol=PROTOCOL)
    assert bundle.parent == tmp_path / "intermittent" / "fixture"
    manifest = json.loads((bundle / "manifest.json").read_text())
    validate_artifacts(bundle, manifest)
    assert manifest["source_manifest_sha256"] == file_hash(writer.final / "manifest.json")
    summary = json.loads((bundle / "summary.json").read_text())
    assert len(summary["applied_population_metrics"]) == 6
    assert len(summary["overall_metrics"]) == 6
    assert {r["n"] for r in summary["pooled_metrics"]} == {38}
    comparisons = pd.read_csv(bundle / "paired_comparisons.csv")
    assert set(comparisons.baseline_id) == {"B1", "B2"}
    assert comparisons.model_id.eq("M2").all()
    second = benchmark_intermittent(archive, tmp_path, protocol=PROTOCOL)
    for name in ["backtest_prediction.parquet", "m2_state.parquet", "m2_history_input.parquet", "cohort_metrics.csv"]:
        assert (bundle / name).read_bytes() == (second / name).read_bytes()
    assert before == {p.name: file_hash(p) for p in writer.final.iterdir()}
    assert pointer == (tmp_path / "active_run.json").read_bytes()
    wrong = tmp_path / "wrong.zip"
    wrong.write_bytes(archive.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="archive differs"):
        benchmark_intermittent(wrong, tmp_path, protocol=PROTOCOL)
    modified = load_protocol(PROTOCOL) | {"alpha_size": .2}
    altered_protocol = tmp_path / "protocol.json"
    altered_protocol.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="predeclared"):
        benchmark_intermittent(archive, tmp_path, protocol=altered_protocol)
    with (writer.final / "origin_feature.parquet").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="integrity"):
        benchmark_intermittent(archive, tmp_path, protocol=PROTOCOL)
