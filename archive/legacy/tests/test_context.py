import copy
import pandas as pd
import pytest

from celeris.backtest import evaluate_baselines, snapshot
from celeris.context import context_at, rebuild_context
from test_repairs_prices_backtest import temporal_frames


def event(event_id, start, end, scope="Global", value="All"):
    return {"Event_ID": event_id, "Start_Date": start, "End_Date": end, "Scope_Type": scope,
            "Scope_Value": value, "Event_Type": "Holiday", "Description": "fixture"}


def test_context_seasonal_zero_gaps_and_customer_adjacency(temporal_frames):
    history, master, _ = snapshot(temporal_frames, "2022-12")
    history.loc[history.month.dt.month.eq(1), "target_value"] = 0.
    history.loc[history.month.dt.month.eq(2), "training_eligible"] = False
    history.loc[history.month.eq("2022-10-01"), "customer_name"] = "Changed"
    rows, _, _ = context_at(history, master, temporal_frames["events_calendar"], "2022-12")
    january = rows.loc[rows.target_month.eq("2023-01-01")].iloc[0]
    assert january.seasonal_support == "repeated" and january.seasonal_last_value == 0
    february = rows.loc[rows.target_month.eq("2023-02-01")].iloc[0]
    assert february.seasonal_support == "none" and pd.isna(february.seasonal_last_value)
    assert rows.customer_change.eq("observed_change").all()
    assert rows.assignment_changes_12.eq(2).all()
    # The only two known assignments are separated by missing months.
    history.loc[~history.month.isin(pd.to_datetime(["2022-01-01", "2022-10-01"])), ["customer_name", "channel"]] = None
    rows, _, _ = context_at(history, master, temporal_frames["events_calendar"], "2022-12")
    assert rows.customer_change.eq("insufficient_history").all()
    assert rows.assignment_changes_12.eq(0).all()
    assert rows.adjacent_assignment_pairs_12.eq(0).all()


def test_context_event_scope_day_overlap_and_future_start_exclusion(temporal_frames):
    history, master, _ = snapshot(temporal_frames, "2022-12")
    events = pd.DataFrame([
        event("matched", "2022-12-20", "2023-01-15", "Customer", "Acme | India"),
        event("overlap", "2022-12-01", "2023-01-10"),
        event("wrong_region", "2022-12-01", "2023-02", "Customer", "Acme | Europe"),
        event("future", "2023-01-01", "2023-02"),
    ])
    rows, evidence, provenance = context_at(history, master, events, "2022-12")
    january = rows.loc[rows.target_month.eq("2023-01-01")].iloc[0]
    assert january.started_event_count == 2
    assert january.max_started_event_overlap == 15 / 31
    assert set(evidence.event_id) == {"matched", "overlap"}
    assert provenance["event_prefix_rows"] == 3
    assert rows.loc[rows.target_month.eq("2023-02-01"), "event_outlook"].eq("no_started_event_match").all()
    # Historical customer events use the month's assignment, not the origin's identity.
    history.loc[history.month.eq("2022-11-01"), "customer_name"] = "Former"
    old_event = pd.DataFrame([event("former", "2022-11", "2022-11", "Customer", "Former | India")])
    rows, evidence, _ = context_at(history, master, old_event, "2022-12")
    assert rows.historical_event_count_12.eq(1).all()
    assert set(evidence.role) == {"history"}
    empty, evidence, _ = context_at(history, master, events.iloc[3:], "2022-12")
    assert empty.started_event_count.eq(0).all() and evidence.empty


def test_context_lifecycle_inclusive_eol_and_launch_boundaries(temporal_frames):
    history, master, _ = snapshot(temporal_frames, "2022-12")
    master = master.assign(launch_month=pd.Timestamp("2023-02-01"), eol_month=pd.Timestamp("2024-03-01"))
    rows, _, _ = context_at(history, master, temporal_frames["events_calendar"], "2022-12")
    stage = rows.set_index("target_month").lifecycle_stage
    assert stage.loc["2023-01-01"] == "before_launch"
    assert stage.loc["2023-02-01"] == "launch_year"
    assert stage.loc["2023-03-01"] == "launch_year"
    assert stage.loc["2023-04-01"] == "eol_year"
    assert stage.loc["2024-03-01"] == "eol_year"
    assert stage.loc["2024-04-01"] == "after_eol"
    with pytest.raises(ValueError, match="frozen"):
        context_at(history, master, temporal_frames["events_calendar"], "2025-03")


def test_rebuild_rejects_changed_saved_inputs_and_ignores_future(temporal_frames):
    tables, _ = evaluate_baselines(temporal_frames)
    args = [tables["backtest_prediction"], tables["origin_feature"], tables["backtest_snapshot"]]
    before = rebuild_context(temporal_frames, *args)
    changed = copy.deepcopy(temporal_frames)
    future = pd.to_datetime(changed["train"].Load_Timestamp, format="mixed").ge("2023-09-01")
    changed["train"].loc[future, ["Units_Sold", "Revenue_USD", "Customer_Name"]] = ["999999", "9999990", "Future"]
    changed["events_calendar"] = pd.concat([changed["events_calendar"], pd.DataFrame([event("future", "2023-09", "2026-10")])], ignore_index=True)
    after = rebuild_context(changed, *args)
    for left, right in zip(before, after):
        pd.testing.assert_frame_equal(left, right)
    wrong = args[1].copy()
    wrong.loc[0, "mean_12"] += 1
    with pytest.raises(ValueError, match="features differ"):
        rebuild_context(temporal_frames, args[0], wrong, args[2])
    wrong = args[0].copy()
    wrong.loc[0, "customer_name"] = "Other"
    with pytest.raises(ValueError, match="commercial population"):
        rebuild_context(temporal_frames, wrong, args[1], args[2])
    wrong = args[2].copy()
    wrong.loc[0, "source_prefix_hash"] = "different"
    with pytest.raises(ValueError, match="source prefix"):
        rebuild_context(temporal_frames, args[0], args[1], wrong)
