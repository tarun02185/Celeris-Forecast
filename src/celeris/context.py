"""Descriptive development cohorts rebuilt from origin-local evidence."""
from hashlib import sha256

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS, prediction_keys, snapshot
from .features import origin_features
from .references import clean_events, event_exposure

KEYS = ["origin_month", "target_month", "sku_id", "region"]
CONTEXT_SLICES = ["seasonal_support", "customer_change", "lifecycle_stage", "event_history", "event_outlook"]
CONTEXT_POLICY = {
    "version": 1,
    "seasonal_support": "Eligible same-calendar-month observations at or before origin: none, one, or repeated; zeros are observations, gaps are not.",
    "customer_change": "Trailing 12 calendar months: compare customer/channel only across adjacent months with both assignments present. Any observed change takes precedence; otherwise no_change_observed requires at least one adjacent pair. Gaps never establish a switch or a lost account.",
    "lifecycle_stage": "Supplied static master, no publication vintage. Before launch, after EOL, final 12 active months, first 12 active months, established, or unknown; EOL month is active, EOL band takes precedence over launch band.",
    "event_history": "Any scoped exposure in trailing 12 calendar months using that month's commercial assignment; absence means no match in the supplied calendar, not proof of no disruption.",
    "event_outlook": "Target-month overlap only for events already started by origin month-end, with commercial assignments frozen at origin. Future-starting events excluded. Maximum per-event overlap is not a union or sum.",
    "availability": "Sales rebuilt from origin-available loads; inventory next-month assumption; static master and started events have no publication/revision vintages.",
    "use": "Descriptive review only; no fitting, model selection, promotion, causal effects or calibrated uncertainty.",
}


def month_distance(later, earlier):
    return (later.year - earlier.year) * 12 + later.month - earlier.month


def concat_evidence(parts):
    nonempty = [part for part in parts if not part.empty]
    return pd.concat(nonempty, ignore_index=True) if nonempty else parts[0].iloc[:0].copy()


def context_at(history, master, raw_events, origin):
    """Return one context row per forecast key and the event-level evidence."""
    origin = pd.Timestamp(origin)
    if origin not in pd.to_datetime(list(DEVELOPMENT_ORIGINS)):
        raise ValueError("Context only accepts frozen development origins")
    history = history.loc[history.month.le(origin)].copy()
    keys = prediction_keys(history, origin)
    starts = pd.to_datetime(raw_events.Start_Date, format="mixed", errors="coerce")
    prefix = raw_events.loc[starts.le(origin + pd.offsets.MonthEnd(0))].copy()
    events = clean_events(prefix)
    recent = history.loc[history.month.gt(origin - pd.DateOffset(months=12))]
    past_exposure = event_exposure(recent, events)
    future_exposure = event_exposure(keys, events)
    past_counts = past_exposure.groupby(["sku_id", "region"]).event_id.nunique()
    future_stats = future_exposure.groupby(["month", "sku_id", "region"]).agg(
        started_event_count=("event_id", "nunique"), max_started_event_overlap=("overlap_fraction", "max"))
    series = []
    seasonal = []
    for (sku, region), group in history.groupby(["sku_id", "region"], sort=True):
        group = group.sort_values("month")
        window = group.loc[group.month.gt(origin - pd.DateOffset(months=12))]
        valid = window.customer_name.notna() & window.channel.notna()
        valid &= window.customer_name.ne("") & window.channel.ne("")
        valid &= ~window.observation_state.isin(["inactive", "quarantined", "row_missing"])
        distance = window.month.dt.year * 12 + window.month.dt.month
        pairs = valid & valid.shift(1, fill_value=False) & distance.diff().eq(1)
        changed = pairs & (window.customer_name.ne(window.customer_name.shift()) | window.channel.ne(window.channel.shift()))
        count = int(changed.sum())
        series.append({"sku_id": sku, "region": region, "assignment_months_12": int(valid.sum()),
            "adjacent_assignment_pairs_12": int(pairs.sum()), "assignment_changes_12": count,
            "customer_change": "observed_change" if count else "no_change_observed" if pairs.any() else "insufficient_history",
            "historical_event_count_12": int(past_counts.get((sku, region), 0))})
        eligible = group.loc[group.training_eligible & group.target_value.notna()]
        for month in range(1, 13):
            known = eligible.loc[eligible.month.dt.month.eq(month)]
            last = known.iloc[-1] if len(known) else None
            seasonal.append({"sku_id": sku, "region": region, "calendar_month": month,
                "seasonal_observations": len(known), "seasonal_last_month": last.month if last is not None else pd.NaT,
                "seasonal_last_value": last.target_value if last is not None else np.nan,
                "seasonal_age_at_origin": month_distance(origin, last.month) if last is not None else np.nan,
                "seasonal_support": "repeated" if len(known) >= 2 else "one" if len(known) else "none"})
    result = keys.merge(pd.DataFrame(series), on=["sku_id", "region"], validate="many_to_one")
    result["calendar_month"] = result.month.dt.month
    result = result.merge(pd.DataFrame(seasonal), on=["sku_id", "region", "calendar_month"], validate="many_to_one")
    result = result.merge(master[["sku_id", "launch_month", "eol_month"]], on="sku_id", how="left", validate="many_to_one")
    result["months_since_launch"] = (result.month.dt.year - result.launch_month.dt.year) * 12 + result.month.dt.month - result.launch_month.dt.month
    result["months_until_eol"] = (result.eol_month.dt.year - result.month.dt.year) * 12 + result.eol_month.dt.month - result.month.dt.month
    result["lifecycle_stage"] = np.select([
        result.launch_month.isna(), result.months_since_launch.lt(0), result.months_until_eol.lt(0),
        result.months_until_eol.between(0, 11), result.months_since_launch.between(0, 11)],
        ["unknown", "before_launch", "after_eol", "eol_year", "launch_year"], default="established")
    result = result.merge(future_stats, on=["month", "sku_id", "region"], how="left", validate="one_to_one")
    result["started_event_count"] = result.started_event_count.fillna(0).astype(int)
    result["max_started_event_overlap"] = result.max_started_event_overlap.astype(float).fillna(0.)
    result["event_history"] = np.where(result.historical_event_count_12.gt(0), "exposed_in_calendar", "no_calendar_match")
    result["event_outlook"] = np.where(result.started_event_count.gt(0), "started_event_overlap", "no_started_event_match")
    result["origin_month"] = result["feature_cutoff"] = origin
    result = result.rename(columns={"month": "target_month"}).drop(columns=["test_row_index", "calendar_month"])
    evidence = concat_evidence([past_exposure.assign(role="history"), future_exposure.assign(role="outlook")])
    evidence = evidence.merge(events[["event_id", "event_type", "start_date", "end_date", "scope_json"]], on="event_id", how="left", validate="many_to_one")
    evidence["origin_month"] = origin
    provenance = {"origin_month": origin, "event_prefix_rows": len(prefix),
        "event_prefix_sha256": sha256(pd.util.hash_pandas_object(prefix, index=True).values.tobytes()).hexdigest(),
        "master_sha256": sha256(pd.util.hash_pandas_object(master, index=True).values.tobytes()).hexdigest()}
    return result, evidence, provenance


def rebuild_context(frames, predictions, saved_features, saved_snapshots):
    """Require reproduced source prefixes, features and commercial populations."""
    contexts, exposures, provenance = [], [], []
    for origin in sorted(predictions.origin_month.unique()):
        origin = pd.Timestamp(origin)
        history, master, source = snapshot(frames, origin.strftime("%Y-%m"))
        saved = saved_snapshots.loc[saved_snapshots.origin_month.eq(origin)]
        if len(saved) != 1 or saved.iloc[0].source_prefix_hash != source["source_prefix_hash"]:
            raise ValueError("Rebuilt source prefix differs from saved origin snapshot")
        rebuilt = origin_features(history, origin)
        expected = saved_features.loc[saved_features.origin_month.eq(origin), rebuilt.columns]
        sort = ["origin_month", "sku_id", "region"]
        try:
            pd.testing.assert_frame_equal(rebuilt.sort_values(sort).reset_index(drop=True),
                expected.sort_values(sort).reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError("Rebuilt origin features differ from saved inputs") from error
        context, evidence, details = context_at(history, master, frames["events_calendar"], origin)
        columns = KEYS + ["family", "channel", "customer_name"]
        expected = predictions.loc[predictions.model_id.eq("B1") & predictions.origin_month.eq(origin), columns]
        try:
            pd.testing.assert_frame_equal(context[columns].sort_values(KEYS).reset_index(drop=True),
                expected.sort_values(KEYS).reset_index(drop=True), check_dtype=False)
        except AssertionError as error:
            raise ValueError("Rebuilt commercial population differs from saved predictions") from error
        contexts.append(context)
        exposures.append(evidence)
        provenance.append(source | details)
    return pd.concat(contexts, ignore_index=True), concat_evidence(exposures), pd.DataFrame(provenance)
