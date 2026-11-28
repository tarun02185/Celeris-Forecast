import json

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.detectors import (customer_switches, detect_run, driver_tables, early_buying,
                               holiday_effects, lost_account_signals, master_conflicts,
                               ordering_cycle_changes, structural_breaks, supply_constraints)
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


def test_structural_break_is_attributed_to_a_nearby_event_or_ledger_correction():
    series = monthly("S1", "India", "2022-01", [10] * 24 + [30] * 12)
    events = {("S1", "India"): [{"event_id": "E1", "event_type": "Promotion",
                                 "description": "Promo", "month": pd.Timestamp("2024-02")}]}
    assert structural_breaks(series, events, {})[0]["classification"] == "real_event"
    corrections = {("S1", "India", pd.Timestamp("2024-01")): 2}
    assert structural_breaks(series, {}, corrections)[0]["classification"] == "error"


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
    series = monthly("S1", "India", "2022-01", [10] * 35)
    master = pd.DataFrame([{"sku_id": "S1", "eol_month": pd.NaT, "replaces_sku": None}])
    stockouts = pd.DataFrame(columns=["sku_id", "region", "month", "stockout_days"])
    found = lost_account_signals(series, master, stockouts)
    assert len(found) == 1 and found[0]["evidence"]["silent_months"] == 4
    blocked = pd.DataFrame([{"sku_id": "S1", "region": "India", "month": pd.Timestamp("2024-12"),
                             "stockout_days": 5}])
    assert lost_account_signals(series, master, blocked) == []
    ended = pd.DataFrame([{"sku_id": "S1", "eol_month": pd.Timestamp("2024-11"), "replaces_sku": None}])
    assert lost_account_signals(series, ended, stockouts) == []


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
