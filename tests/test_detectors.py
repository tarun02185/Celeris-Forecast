import json

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.detectors import (customer_switches, detect_run, driver_tables, early_buying,
                               holiday_effects, lost_account_signals, master_conflicts,
                               ordering_cycle_changes, structural_breaks, supply_constraints, series_frame)
from celeris.driver_analysis import macro_associations
from celeris.storage import RunWriter, file_hash


def monthly(sku, region, start, units, family="Parts", customer="Acme", channel="Direct OEM", **extra):
    rows = []
    for offset, value in enumerate(units):
        rows.append({"sku_id": sku, "region": region,
                     "month": pd.Timestamp(start) + pd.DateOffset(months=offset),
                     "units": float(value), "units_shipped_clean": float(value),
                     "demand_estimate": float(value), "demand_requested": float(value),
                     "observation_state": "observed", "training_eligible": True, "stockout_evidence": False,
                     "family": family, "business_unit": "Manufacturing", "customer_name": customer,
                     "channel": channel, **extra})
    return pd.DataFrame(rows)


def empty_index():
    return {}, {}


def test_structural_break_commits_to_the_departure_month():
    series = monthly("S1", "India", "2022-01", [10] * 24 + [30] * 12)
    found = structural_breaks(series, *empty_index())
    assert [row["month"] for row in found] == [pd.Timestamp("2024-01")]
    evidence = found[0]["evidence"]
    assert evidence["prior_median"] == 10 and evidence["later_median"] == 30
    assert evidence["relative_change"] == 2.0 and found[0]["classification"] == "uncertain"
    flat = monthly("S2", "India", "2022-01", [10] * 36)
    assert structural_breaks(flat, *empty_index()) == []


def test_structural_break_keeps_nearby_evidence_without_claiming_a_cause():
    series = monthly("S1", "India", "2022-01", [10] * 24 + [30] * 12)
    events = {("S1", "India"): [{"event_id": "E1", "event_type": "Promotion",
                                 "description": "Promo", "month": pd.Timestamp("2024-02")}]}
    finding = structural_breaks(series, events, {})[0]
    assert finding["classification"] == "uncertain" and finding["evidence"]["nearby_events"]
    corrections = {("S1", "India", pd.Timestamp("2024-01")): 2}
    assert structural_breaks(series, {}, corrections)[0]["classification"] == "uncertain"


def test_ordering_cycle_change_compares_recent_and_previous_windows():
    units = [10, 20] * 6 + list(np.linspace(10, 21, 12))
    series = monthly("S1", "India", "2022-01", units)
    found = ordering_cycle_changes(series)
    assert len(found) == 1
    changes = found[0]["evidence"]["changes"]
    assert changes[1] > .4 and found[0]["classification"] == "uncertain"


def test_customer_switch_requires_adjacent_observed_months():
    series = pd.concat([monthly("S1", "India", "2023-01", [5] * 2, customer="Acme"),
                        monthly("S1", "India", "2023-03", [6] * 2, customer="Beta")])
    found = customer_switches(series.sort_values("month"))
    assert len(found) == 1 and found[0]["evidence"]["after"]["customer_name"] == "Beta"
    assert found[0]["month"] == pd.Timestamp("2023-03")


def test_lost_account_checks_stockouts_and_lifecycle():
    series = monthly("S1", "India", "2022-01", [10] * 35 + [0] * 4)
    master = pd.DataFrame([{"sku_id": "S1", "eol_month": pd.NaT, "replaces_sku": None}])
    stockouts = pd.DataFrame(columns=["sku_id", "region", "month", "stockout_days"])
    found = lost_account_signals(series, master, stockouts)
    assert len(found) == 1 and found[0]["evidence"]["silent_months"] == 4
    blocked = pd.DataFrame([{"sku_id": "S1", "region": "India", "month": pd.Timestamp("2024-12"),
                             "stockout_days": 5}])
    assert lost_account_signals(series, master, blocked) == []
    ended = pd.DataFrame([{"sku_id": "S1", "eol_month": pd.Timestamp("2024-11"), "replaces_sku": None}])
    assert lost_account_signals(series, ended, stockouts) == []
    assert lost_account_signals(series.iloc[:35], master, stockouts) == []
    missing = series.copy()
    missing.loc[35:, "observation_state"] = "row_missing"
    assert lost_account_signals(missing, master, stockouts) == []


def test_master_conflicts_flag_lifecycle_and_mapping_disagreements():
    series = monthly("S1", "India", "2022-11", [5] * 10)
    master = pd.DataFrame([{"sku_id": "S1", "family": "Gaskets", "business_unit": "Aftermarket",
                            "launch_month": pd.Timestamp("2023-01"), "eol_month": pd.Timestamp("2023-06")}])
    found = master_conflicts(series, master)
    kinds = {(row["evidence"]["conflict"], row["month"]) for row in found}
    assert ("before_launch", pd.Timestamp("2022-11")) in kinds
    assert ("after_eol", pd.Timestamp("2023-07")) in kinds
    assert ("mapping", pd.Timestamp("2023-08")) in kinds


def test_supply_constraint_keeps_unconstrained_demand_estimate():
    stockouts = pd.DataFrame([{"sku_id": "S1", "region": "India", "month": pd.Timestamp("2024-02"),
                               "requested_units": 100, "shipped_units": 60, "lost_units": 40,
                               "backordered_units": 0, "fill_rate_pct": 60, "stockout_days": 4,
                               "reason": "capacity"}])
    master = pd.DataFrame([{"sku_id": "S1", "family": "Parts"}])
    found = supply_constraints(stockouts, master)
    assert len(found) == 1 and found[0]["classification"] == "real_event"
    assert found[0]["evidence"]["unconstrained_demand_estimate"] == 100


def test_holiday_effect_flags_a_ten_series_median_shift():
    series = pd.concat([monthly(f"S{n}", "India", "2022-08", [10] + [1] * 11 + [20]) for n in range(12)])
    events = pd.DataFrame([{"event_id": "E1", "event_type": "Holiday", "description": "Festival",
                            "start_date": pd.Timestamp("2023-08"), "end_date": pd.Timestamp("2023-08")}])
    exposures = pd.DataFrame([{"event_id": "E1", "sku_id": f"S{n}", "region": "India",
                               "month": pd.Timestamp("2023-08")} for n in range(12)])
    found = holiday_effects(series, events, exposures)
    assert len(found) == 1 and found[0]["evidence"]["median_index"] == 2.0
    assert found[0]["evidence"]["comparisons"] == 12


def test_early_buying_controls_trend_with_year_over_year_excess():
    units = [10] * 24
    units[16] = 15  # 2023-05, the month before the June rise
    series = pd.concat([monthly("P1", region, "2022-01", units) for region in ["India", "Europe", "USA"]])
    prices = pd.DataFrame([{"sku_id": "P1", "month": pd.Timestamp("2022-01") + pd.DateOffset(months=step),
                            "unit_price_usd": 10.0 if step < 17 else 12.0, "price_basis": "observed_consensus"}
                           for step in range(24)])
    events = pd.DataFrame(columns=["event_id", "event_type", "description", "start_date", "end_date"])
    found = early_buying(series, prices, events)
    assert len(found) == 1 and found[0]["month"] == pd.Timestamp("2023-06")
    assert found[0]["evidence"]["pre_month_excess_median"] == 1.5
    assert found[0]["classification"] == "uncertain"


def test_driver_tables_split_cohorts_into_early_and_late_windows():
    months = 48
    frame = [monthly("S1", "India", "2021-01", [10 + step for step in range(months)], family="Parts"),
             monthly("S2", "India", "2021-01", [5] * months, family="Gaskets")]
    series = pd.concat(frame)
    master = pd.DataFrame([{"sku_id": "S1", "application": "EV"}, {"sku_id": "S2", "application": "ICE"}])
    events = pd.DataFrame(columns=["event_id", "event_type"])
    exposures = pd.DataFrame({"event_id": pd.Series(dtype=object), "sku_id": pd.Series(dtype=object),
                              "region": pd.Series(dtype=object),
                              "month": pd.Series(dtype="datetime64[ns]")})
    stability, effects = driver_tables(series, master, events, exposures)
    assert set(stability.cohort_type) == {"family", "application"}
    assert set(stability.window) == {"early", "late"}
    assert set(stability.lag) == {1, 2, 3, 6}
    assert effects.empty
    parts = stability.loc[(stability.cohort == "Parts")]
    assert parts.correlation.notna().all()


@pytest.fixture
def detection_run(tmp_path):
    writer = RunWriter(tmp_path, "fixture")
    observation = pd.concat([monthly("S1", "India", "2022-01", [10] * 24 + [30] * 12),
                             monthly("S2", "India", "2022-01", [5] * 36, family="Gaskets")])
    writer.table("observation", observation)
    writer.table("inventory_stockout", pd.DataFrame([{"sku_id": "S2", "region": "India",
        "month": pd.Timestamp("2024-02"), "requested_units": 10, "carried_in_units": 0,
        "shipped_units": 6, "backordered_units": 0, "lost_units": 4, "fill_rate_pct": 60,
        "stockout_days": 3, "reason": "capacity"}]))
    writer.table("price_schedule", pd.DataFrame([{"sku_id": "S1", "month": pd.Timestamp("2022-01") + pd.DateOffset(months=step),
        "unit_price_usd": 10.0 if step < 18 else 11.0, "price_basis": "observed_consensus"} for step in range(36)]))
    writer.table("business_event", pd.DataFrame([{"event_id": "E1", "event_type": "Holiday",
        "description": "Festival", "start_date": pd.Timestamp("2022-12"), "end_date": pd.Timestamp("2022-12")}]))
    writer.table("event_exposure", pd.DataFrame([{"event_id": "E1", "sku_id": "S1", "region": "India",
        "month": pd.Timestamp("2022-12"), "overlap_fraction": 1.0}]))
    writer.table("dim_sku", pd.DataFrame([
        {"sku_id": "S1", "family": "Parts", "business_unit": "Manufacturing", "application": "EV",
         "launch_month": pd.Timestamp("2020-01"), "eol_month": pd.NaT, "replaces_sku": None},
        {"sku_id": "S2", "family": "Gaskets", "business_unit": "Manufacturing", "application": "ICE",
         "launch_month": pd.Timestamp("2020-01"), "eol_month": pd.NaT, "replaces_sku": None}]))
    writer.publish({"run_id": "fixture", "status": "complete"})
    return tmp_path, writer


def test_detection_bundle_is_hash_linked_and_deterministic(detection_run):
    root, writer = detection_run
    originals = {path: file_hash(path) for path in writer.final.iterdir()}
    pointer = (root / "active_run.json").read_bytes()
    path = detect_run(root)
    assert path.parent == root / "anomalies" / "fixture"
    register = pd.read_parquet(path / "anomaly_register.parquet")
    assert not register.empty
    assert set(register.detector) >= {"structural_break", "supply_constraint"}
    assert register.anomaly_id.is_unique and register.anomaly_id.is_monotonic_increasing
    assert originals == {item: file_hash(item) for item in writer.final.iterdir()}
    assert pointer == (root / "active_run.json").read_bytes()
    manifest = json.loads((path / "manifest.json").read_text())
    assert len(manifest["source_artifact_hashes"]) == 6
    assert manifest["source_run_id"] == "fixture"
    for item in manifest["artifacts"]:
        assert file_hash(path / item["relative_path"]) == item["sha256"]
    second = detect_run(root)
    assert second != path
    for name in ["anomaly_register.parquet", "detector_summary.csv", "driver_lag_stability.parquet",
                 "driver_event_effects.parquet", "summary.json"]:
        assert (path / name).read_bytes() == (second / name).read_bytes()
    with (writer.final / "observation.parquet").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        detect_run(root)


def test_api_serves_register_detail_and_drivers_after_detection(detection_run):
    root, _ = detection_run
    client = TestClient(create_app(root))
    assert client.get("/api/anomalies").status_code == 409
    detect_run(root)
    listing = client.get("/api/anomalies", params={"limit": 5})
    assert listing.status_code == 200
    body = listing.json()
    assert body["total"] >= 1 and len(body["anomalies"]) == min(5, body["total"])
    assert "evidence_json" not in body["anomalies"][0]
    anomaly_id = body["anomalies"][0]["anomaly_id"]
    detail = client.get(f"/api/anomalies/{anomaly_id}")
    assert detail.status_code == 200 and isinstance(detail.json()["anomaly"]["evidence"], dict)
    assert client.get("/api/anomalies/A9999999").status_code == 404
    uncertain = client.get("/api/anomalies", params={"classification": "uncertain"}).json()
    assert all(row["classification"] == "uncertain" for row in uncertain["anomalies"])
    drivers = client.get("/api/drivers")
    assert drivers.status_code == 200
    assert {"cohort_lags", "event_effects", "policy", "limitations"} <= set(drivers.json())


def test_missing_months_never_become_zero_or_cycle_support():
    observation = monthly("S1", "India", "2022-01", [10, 20] * 6 + list(np.linspace(10, 21, 12)))
    observation.loc[12:20, "observation_state"] = "row_missing"
    frame = series_frame(observation)
    assert frame.loc[12:20, "units"].isna().all()
    assert ordering_cycle_changes(frame) == []
    observation.loc[0, "units_shipped_clean"] = 0
    assert series_frame(observation).iloc[0].units == 0


def test_break_confirmation_uses_a_nonoverlapping_window():
    transient = monthly("S1", "India", "2022-01", [10] * 24 + [30] * 3 + [10] * 9)
    assert structural_breaks(transient, {}, {}) == []


def test_master_conflict_survives_inactive_cleaning_state():
    observation = monthly("S1", "India", "2022-01", [5] * 12, observation_state="inactive")
    master = pd.DataFrame([{"sku_id": "S1", "family": "Parts", "business_unit": "Manufacturing",
                            "launch_month": pd.Timestamp("2023-01"), "eol_month": pd.NaT}])
    result = master_conflicts(series_frame(observation), master)
    assert result[0]["evidence"]["conflict"] == "before_launch"
    assert result[0]["evidence"]["units"] == 60


def test_supply_constraints_exclude_locked_months_and_preserve_zero_requests():
    stockouts = pd.DataFrame([{"sku_id": "S1", "region": "India", "month": pd.Timestamp(month),
        "requested_units": 0, "shipped_units": 0, "lost_units": 0, "backordered_units": 0,
        "fill_rate_pct": 0, "stockout_days": 1, "reason": "capacity"} for month in ["2025-03", "2025-04"]])
    result = supply_constraints(stockouts, pd.DataFrame([{"sku_id": "S1", "family": "Parts"}]))
    assert len(result) == 1 and result[0]["month"] == pd.Timestamp("2025-03")
    assert result[0]["evidence"]["unconstrained_demand_estimate"] == 0
    assert result[0]["evidence"]["demand_basis"] == "known_requested"


def test_holiday_start_inside_final_development_month_is_included():
    series = monthly("S1", "India", "2024-03", [10] * 12 + [20])
    events = pd.DataFrame([{"event_id": "E", "event_type": "Holiday", "description": "Festival",
                            "start_date": pd.Timestamp("2025-03-15"), "end_date": pd.Timestamp("2025-03-16")}])
    exposure = pd.DataFrame([{"event_id": "E", "sku_id": "S1", "region": "India", "month": pd.Timestamp("2025-03")}])
    assert len(holiday_effects(series, events, exposure, minimum=1)) == 1


def test_detection_all_inputs_ignore_locked_rows(detection_run):
    root, writer = detection_run
    first = detect_run(root)
    # Change every date-bearing source only inside the locked interval, preserving valid hashes.
    manifest_path = writer.final / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["artifacts"]:
        path = writer.final / item["relative_path"]
        frame = pd.read_parquet(path)
        if "month" not in frame:
            continue
        extra = frame.iloc[[0]].copy()
        extra["month"] = pd.Timestamp("2025-04")
        if "units_shipped_clean" in extra:
            extra["units_shipped_clean"] = 999999
        if "requested_units" in extra:
            extra["requested_units"] = 999999
        pd.concat([frame, extra], ignore_index=True).to_parquet(path, index=False)
        item["sha256"] = file_hash(path)
    manifest_path.write_text(json.dumps(manifest))
    second = detect_run(root, "fixture")
    for name in ["anomaly_register.parquet", "anomaly_scope.parquet", "driver_lag_stability.parquet", "driver_event_effects.parquet"]:
        pd.testing.assert_frame_equal(pd.read_parquet(first / name), pd.read_parquet(second / name))
    register = pd.read_parquet(second / "anomaly_register.parquet")
    assert register.window_end.le(pd.Timestamp("2025-03")).all()
    for raw in register.evidence_json:
        json.loads(raw, parse_constant=lambda value: pytest.fail(f"Non-finite JSON: {value}"))


@pytest.mark.parametrize("dimension", ["family", "sku", "region", "channel", "customer"])
def test_anomaly_and_driver_apis_apply_every_scope(detection_run, dimension):
    root, _ = detection_run
    detect_run(root)
    client = TestClient(create_app(root))
    assert client.get("/api/anomalies", params={dimension: "nonexistent"}).json()["total"] == 0
    drivers = client.get("/api/drivers", params={dimension: "nonexistent"})
    assert drivers.status_code == 200
    assert drivers.json()["cohort_lags"] == drivers.json()["event_effects"] == drivers.json()["macro_associations"] == []
    detail_id = client.get("/api/anomalies").json()["anomalies"][0]["anomaly_id"]
    assert client.get(f"/api/anomalies/{detail_id}", params={dimension: "nonexistent"}).status_code == 404


def test_detection_detail_can_pin_bundle_and_rejects_legacy_or_changed_source(detection_run):
    root, writer = detection_run
    first, second = detect_run(root), detect_run(root)
    client = TestClient(create_app(root))
    listing = client.get("/api/anomalies", params={"detection_id": first.name}).json()
    assert listing["detection_id"] == first.name
    assert client.get("/api/anomalies", params={"detection_id": "../bad"}).status_code == 422
    path = second / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = 1
    path.write_text(json.dumps(manifest))
    assert client.get("/api/anomalies", params={"detection_id": second.name}).status_code == 409
    source = writer.final / "manifest.json"
    source.write_text(source.read_text() + " ")
    assert client.get("/api/anomalies", params={"run_id": "fixture", "detection_id": first.name}).status_code == 409


def test_macro_associations_use_actual_indicators_calendar_lags_and_quality():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2019-01", "2025-03", freq="MS")
    values = rng.normal(50, 5, len(dates))
    units = np.expm1(np.r_[3., values[:-1] / 10])
    series = monthly("S1", "India", "2019-01", units)
    master = pd.DataFrame([{"sku_id": "S1", "application": "EV"}])
    macro = pd.DataFrame({"month": dates, "indicator": "PMI", "clean_value": values, "quality_state": "observed"})
    result = macro_associations(series, master, macro)
    exact = result.loc[result.lag.eq(1)]
    assert exact.supported.all() and np.allclose(exact.correlation, 1)
    assert exact.sign_agreement.all() and exact.minimum_matched_series.eq(1).all()
    contaminated = pd.concat([macro, pd.DataFrame([{"month": pd.Timestamp("2025-04"), "indicator": "PMI", "clean_value": 1e9, "quality_state": "observed"}])])
    pd.testing.assert_frame_equal(result, macro_associations(series, master, contaminated))
    gaps = macro.copy()
    gaps.loc[[20, 21, 55], "quality_state"] = "provisional_duplicate_median"
    changed = macro_associations(series, master, gaps)
    assert changed.pairs.sum() < result.pairs.sum()
    assert np.allclose(changed.loc[changed.lag.eq(1) & changed.supported, "correlation"], 1)
