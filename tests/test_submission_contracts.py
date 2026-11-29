import numpy as np
import pandas as pd
import pytest

from celeris.cleaning import resolve_loads
from celeris.contracts import PipelineConfig, months, normalize_label, normalize_sku, numeric
from celeris.forecast import baseline_forecast, submission, validate_submission
from celeris.ledger import Ledger
from celeris.references import clean_events, clean_inventory, event_exposure, recover_targets


def test_explicit_parsing_and_aliases():
    dates = months(pd.Series(["2026-10", "Oct 2026", "10/2026", "not-a-date", "2062-10"]))
    assert dates.iloc[:3].eq(pd.Timestamp("2026-10-01")).all()
    assert pd.isna(dates.iloc[3]) and dates.iloc[4].year == 2062
    assert normalize_sku(" pmp_4 ") == "PMP-004"
    assert normalize_label("NA", "region") == "North America"
    assert normalize_label("Atlantis", "region") is None
    parsed = numeric(pd.Series(["1,234", "-", "", "-2", "1,2", "3.5"]))
    assert parsed.iloc[0] == 1234 and parsed.iloc[3] == -2 and parsed.iloc[5] == 3.5
    assert parsed.iloc[[1, 2, 4]].isna().all()


def test_load_resolution_ties_and_invalid_timestamps():
    frame = pd.DataFrame({"Record_ID": ["a", "a", "b", "b", "c", "c", "d", "d"],
                          "Load_Timestamp": ["2026-01-01", "2026-02-01", "2026-01-01", "2026-01-01", "2026-01-01", "2026-01-01", "bad", "2026-01-01"],
                          "Units_Sold": ["1", "2", "3", "3", "4", "5", "6", "7"]})
    ledger = Ledger()
    clean = resolve_loads(frame, ledger)
    assert clean.source_row.tolist() == [2, 4]
    assert clean.Units_Sold.tolist() == ["2", "3"]
    assert ledger.dispositions[("train", 5)] == "quarantined"
    assert ledger.dispositions[("train", 8)] == "quarantined"


@pytest.fixture
def forecast_inputs():
    master = pd.DataFrame({"sku_id": ["A-001", "A-002"], "family": ["F", "F"], "application": ["EV", "EV"],
        "size_class": ["small", "small"], "launch_month": pd.to_datetime(["2020-01-01", "2027-03-01"]),
        "eol_month": pd.to_datetime(["2027-02-01", None]), "replaces_sku": [None, "A-001"]})
    history = pd.DataFrame({"month": pd.to_datetime(["2025-11-01", "2025-12-01", "2026-01-01", "2026-10-01", "2027-11-01"]),
        "sku_id": "A-001", "region": "India", "family": "F", "training_eligible": [True, True, False, True, True],
        "target_value": [10., 0., np.nan, 20., 99999.]})
    keys = pd.DataFrame({"test_row_index": range(5), "month": pd.to_datetime(["2026-11-01", "2027-11-01", "2027-02-01", "2027-03-01", "2027-03-01"]),
        "sku_id": ["A-001", "A-001", "A-002", "A-002", "A-001"], "region": "India"})
    return history, master, keys


def test_baselines_missing_zero_leakage_lifecycle_and_cold_start(forecast_inputs):
    history, master, keys = forecast_inputs
    b1 = baseline_forecast(history, master, keys, "2026-10", "B1")
    b2 = baseline_forecast(history, master, keys, "2026-10", "B2")
    assert b1.point.tolist() == [10., 0., 0., 10., 0.]
    assert b2.point.tolist() == [10., 0., 0., 10., 0.]
    assert b1.iloc[3].fallback_reason == "predecessor_recent_mean"
    history.loc[history.month > "2026-10-01", "target_value"] = 1e9
    pd.testing.assert_frame_equal(b1, baseline_forecast(history, master, keys, "2026-10", "B1"))


def test_seasonal_naive_never_reads_horizons_13_to_19(forecast_inputs):
    history, master, keys = forecast_inputs
    master["eol_month"] = pd.NaT
    forecast = baseline_forecast(history, master, keys, "2026-10", "B1")
    assert forecast.point.iloc[1] == 10


def test_submission_exact_order_and_invalid_values(forecast_inputs):
    history, master, keys = forecast_inputs
    predicted = baseline_forecast(history, master, keys, "2026-10")
    result = submission(predicted.sample(frac=1, random_state=42), keys)
    validate_submission(result, keys)
    with pytest.raises(ValueError, match="keys/order"):
        validate_submission(result.iloc[::-1], keys)
    for bad in [np.inf, -1, 1.5, np.nan]:
        changed = result.astype({"Units_Sold_Forecast": float})
        changed.loc[0, "Units_Sold_Forecast"] = bad
        with pytest.raises(ValueError):
            validate_submission(changed, keys)


def test_inventory_conservation():
    raw = pd.DataFrame({"Date": ["2026-01"], "SKU_ID": ["A-001"], "Region": ["India"], "Requested_Units": ["10"],
        "Carried_In_Units": ["5"], "Shipped_Units": ["8"], "Backordered_Units": ["4"], "Lost_Units": ["3"],
        "Fill_Rate_Pct": ["53.3"], "Stockout_Days": ["5"], "Reason": ["test"]})
    assert clean_inventory(raw).requested_units.iloc[0] == 10
    raw.loc[0, "Lost_Units"] = "2"
    with pytest.raises(ValueError, match="balance"):
        clean_inventory(raw)


def test_target_requests_do_not_include_carried_backlog():
    observations = pd.DataFrame({"month": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]),
        "sku_id": "A-001", "region": "India", "units_shipped_clean": [8., 20., 0.], "quantity_uncertain": False,
        "observation_state": "observed"})
    inventory = observations.iloc[:1][["month", "sku_id", "region"]].assign(requested_units=10., shipped_units=8., carried_in_units=5., backordered_units=4.)
    events = pd.DataFrame(columns=["event_id", "event_type"])
    exposures = pd.DataFrame(columns=["event_id", "month", "sku_id", "region"])
    lineage = observations[["month", "sku_id", "region"]].assign(source_row=[1, 2, 3])
    result = recover_targets(observations, inventory, events, exposures, lineage, Ledger())
    assert result.target_value.iloc[0] == 10
    assert pd.isna(result.target_value.iloc[1])
    assert result.target_value.iloc[2] == 0 and result.training_eligible.iloc[2]


def test_event_scope_conjunction_and_day_overlap():
    raw = pd.DataFrame({"Event_ID": ["E"], "Start_Date": ["2026-01-16"], "End_Date": ["2026-01-31"],
        "Scope_Type": ["Customer"], "Scope_Value": ["Acme | India"], "Event_Type": ["Customer Event"], "Description": ["test"]})
    events = clean_events(raw)
    rows = pd.DataFrame({"month": pd.Timestamp("2026-01-01"), "sku_id": ["A", "B", "C"], "region": ["India", "Europe", "India"],
                         "customer_name": ["Acme", "Acme", "Other"]})
    result = event_exposure(rows, events)
    assert result.sku_id.tolist() == ["A"]
    assert result.overlap_fraction.iloc[0] == pytest.approx(16 / 31)


def test_experiment_gate_is_closed():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        PipelineConfig(experiment_enabled=True)
