"""Expert anomaly and driver detectors over a saved immutable run.

Derived bundles are read-only evidence. They never refit, activate or promote a run,
and the locked evaluation months are excluded from every detector window.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END
from .driver_analysis import MACRO_POLICY, macro_associations
from .storage import file_hash, resolve_run, write_json

ANALYSIS_END = DEVELOPMENT_END  # 2025-03: locked evaluation targets start 2025-04
MIN_OBSERVED_MONTHS = 12
BREAK_WINDOW = 3
BREAK_THRESHOLD = 1.0
CYCLE_MINIMUM = 18
CYCLE_WINDOW = 12
CYCLE_THRESHOLD = 0.4
PRICE_RISE = 0.02
EARLY_BUYING_RATIO = 1.3
MIN_SERIES_PER_EVENT = 3
HOLIDAY_MINIMUM = 10
HOLIDAY_INDEX = 0.3
SILENCE_MONTHS = 3
LOST_ACCOUNT_MINIMUM = 6
CONSUMED = ["observation", "inventory_stockout", "price_schedule", "business_event", "event_exposure", "dim_sku"]
DETECTORS = ["structural_break", "early_buying", "ordering_cycle_change", "customer_switch",
             "suspected_lost_account", "master_conflict", "supply_constraint", "holiday_effect"]
POLICY = {
    "version": 2,
    "analysis_window": "Observed months at or before 2025-03-01; months from April 2025 onward stay locked.",
    "units": "units_shipped_clean for observed months; inactive months are zero; row_missing and target_missing months are absent, never zero.",
    "structural_break": "Median of the three prior months against the three months from the candidate, requiring all six months observed and a 100% relative level change, confirmed when the following three-month window keeps at least the same shift.",
    "early_buying": "Month-over-month price rise of at least 2%; pre-month year-over-year growth is divided by median year-over-year growth at months -2, -3 and -4. At least three compared regions and a 1.3 excess are required. Scoped price-event coincidence is evidence, not proof of pull-forward.",
    "ordering_cycle_change": "Autocorrelation at lags 1, 2, 3 and 6 over the recent 12 months against the previous 12; at least 8 observed months per window and a 0.4 change at any lag.",
    "customer_switch": "Adjacent observed months within one series show a different customer or channel assignment; the change is observed, its cause is not.",
    "suspected_lost_account": "At least 6 observed months in the last 12 before at least 3 consecutive observed zero months through the analysis cutoff, with no stockout, EOL or active successor. Missing months never establish account loss.",
    "master_conflict": "Observed shipments before launch, after EOL, or a family/business-unit mapping that differs from the static master; no publication vintage exists.",
    "supply_constraint": "Inventory rows with stockout days above zero; requested units are the unconstrained demand estimate where supplied.",
    "holiday_effect": "Exposed series-months against the same calendar month in prior unexposed years; flagged only with at least 10 comparable series and a 30% median shift.",
    "drivers": "Demand autocorrelation is separate from macro-to-demand associations. Calendar lags 1, 2, 3 and 6 use observed macro values and year-over-year differences, split into early and late windows; no selected best lag or causal claim.",
    "use": "Descriptive retrospective review only, never model-selection input. Supply constraints are recorded real events; inferred breaks, buying, holiday effects and account signals remain uncertain. Confidence values are heuristic, not calibrated probabilities.",
}


def month_distance(later, earlier):
    return (later.year - earlier.year) * 12 + later.month - earlier.month


def series_frame(observation):
    """Observed shipment units per series-month; state is kept for gap handling."""
    frame = observation.copy()
    frame["month"] = pd.to_datetime(frame.month)
    frame = frame.loc[frame.month.le(ANALYSIS_END)].copy()
    units = pd.to_numeric(frame.units_shipped_clean, errors="coerce").astype(float)
    frame["units"] = np.where(frame.observation_state.eq("inactive"), 0., units)
    frame.loc[~frame.observation_state.isin(["observed", "inactive"]), "units"] = np.nan
    return frame.sort_values(["sku_id", "region", "month"], kind="mergesort").reset_index(drop=True)


def monthly_values(group):
    """Full monthly range for one series; absent months stay NaN."""
    values = group.set_index("month").units.astype(float)
    values = values[~values.index.duplicated(keep="last")].sort_index()
    if values.empty:
        return values
    return values.reindex(pd.date_range(values.index.min(), values.index.max(), freq="MS"))


def autocorrelation(values, lag):
    pairs = pd.concat([values, values.shift(lag)], axis=1).dropna()
    if len(pairs) < 6 or pairs.iloc[:, 0].nunique() < 2 or pairs.iloc[:, 1].nunique() < 2:
        return np.nan
    return float(pairs.iloc[:, 0].corr(pairs.iloc[:, 1]))


def exposure_index(exposures, events, series, event_ids=None):
    """Exposed series-months against the same calendar month in prior unexposed years."""
    selected = exposures.loc[exposures.month.le(ANALYSIS_END) & exposures.month.notna()].copy()
    if event_ids is not None:
        selected = selected.loc[selected.event_id.isin(event_ids)]
    observed = series.loc[series.observation_state.eq("observed")]
    lookup = observed.set_index(["sku_id", "region", "month"]).units
    # Avoid walking the full-run exposure table for an empty or narrow API scope.
    selected = selected.loc[pd.MultiIndex.from_frame(selected[["sku_id", "region", "month"]]).isin(lookup.index)]
    # A comparator exposed to another recorded event is not an unexposed control.
    exposed = set(zip(exposures.sku_id, exposures.region, exposures.month))
    rows = []
    for row in selected.itertuples():
        current = lookup.get((row.sku_id, row.region, row.month), np.nan)
        if not np.isfinite(current):
            continue
        prior = []
        for year in (1, 2, 3):
            month = pd.Timestamp(row.month) - pd.DateOffset(years=year)
            if (row.sku_id, row.region, month) in exposed:
                continue
            value = lookup.get((row.sku_id, row.region, month), np.nan)
            if np.isfinite(value) and value >= 1:
                prior.append(float(value))
        if len(prior) < 1:
            continue
        baseline = float(np.median(prior))
        rows.append({"event_id": row.event_id, "sku_id": row.sku_id, "region": row.region,
                     "month": row.month, "units": float(current), "baseline": baseline,
                     "index": float(current) / baseline, "prior_years": len(prior)})
    frame = pd.DataFrame(rows, columns=["event_id", "sku_id", "region", "month", "units", "baseline", "index", "prior_years"])
    if frame.empty:
        return frame
    return frame.merge(events[["event_id", "event_type"]], on="event_id", how="left", validate="many_to_one")


def severity_for(classification, detector, confidence):
    if classification == "real_event" and detector in {"supply_constraint", "holiday_effect"}:
        return "high"
    if detector in {"master_conflict", "structural_break"} and confidence >= .7:
        return "high"
    return "info"


def structural_breaks(series, event_index, issue_index, minimum=MIN_OBSERVED_MONTHS,
                      window=BREAK_WINDOW, threshold=BREAK_THRESHOLD):
    results = []
    for (sku, region), group in series.groupby(["sku_id", "region"], sort=True):
        observed = group.loc[group.observation_state.eq("observed")]
        if len(observed) < minimum:
            continue
        values = monthly_values(observed)
        prior = pd.concat([values.shift(step) for step in range(1, window + 1)], axis=1).median(axis=1)
        ahead = pd.concat([values.shift(-step) for step in range(window)], axis=1).median(axis=1)
        enough_prior = pd.concat([values.shift(step).notna() for step in range(1, window + 1)], axis=1).sum(axis=1)
        enough_ahead = pd.concat([values.shift(-step).notna() for step in range(window)], axis=1).sum(axis=1)
        relative = (ahead - prior) / prior.clip(lower=1.)
        persist_level = pd.concat([values.shift(-step) for step in range(window, 2 * window)], axis=1).median(axis=1)
        persist = (persist_level - prior) / prior.clip(lower=1.)
        enough_persist = pd.concat([values.shift(-step).notna() for step in range(window, 2 * window)], axis=1).sum(axis=1)
        candidate = (enough_prior.ge(window) & enough_ahead.ge(window) & relative.abs().ge(threshold)
                     & np.sign(values - prior).eq(np.sign(relative)) & values.ne(prior))
        confirmed = (candidate & enough_persist.ge(window) & persist.abs().ge(threshold)
                     & np.sign(persist).eq(np.sign(relative)))
        confirmed &= ~confirmed.shift(1, fill_value=False)
        for month in confirmed[confirmed].index:
            event = event_index.get((sku, region), [])
            nearby = [item for item in event if abs(month_distance(month, item["month"])) <= 2]
            issues = int(issue_index.get((sku, region, month), 0))
            # Temporal coincidence does not establish a cause, even with a ledger issue.
            classification = "uncertain"
            confidence = round(min(.95, .55 + (abs(float(relative[month])) - threshold) * .25), 3)
            results.append({"detector": "structural_break", "classification": classification,
                "month": month, "sku_id": sku, "region": region,
                "family": group.family.dropna().iloc[0] if group.family.notna().any() else None,
                "observed_months": int(len(observed)), "confidence": confidence,
                "window_start": values.index.min(), "window_end": values.index.max(),
                "evidence": {"prior_median": float(prior[month]), "later_median": float(ahead[month]),
                    "relative_change": float(relative[month]), "months_prior": int(enough_prior[month]),
                    "months_later": int(enough_ahead[month]), "confirmation_median": float(persist_level[month]),
                    "confirmation_months": int(enough_persist[month]), "nearby_events": nearby,
                    "ledger_issues_nearby": issues}})
    return results


def ordering_cycle_changes(series, minimum=CYCLE_MINIMUM, window=CYCLE_WINDOW, threshold=CYCLE_THRESHOLD):
    results = []
    for (sku, region), group in series.groupby(["sku_id", "region"], sort=True):
        if group.observation_state.eq("observed").sum() < minimum:
            continue
        values = monthly_values(group.assign(units=group.units.where(group.observation_state.eq("observed"))))
        end = values.index.max()
        recent = values.loc[end - pd.DateOffset(months=window - 1):end]
        previous = values.loc[end - pd.DateOffset(months=2 * window - 1):end - pd.DateOffset(months=window)]
        if recent.notna().sum() < 8 or previous.notna().sum() < 8:
            continue
        before = {lag: autocorrelation(previous, lag) for lag in (1, 2, 3, 6)}
        after = {lag: autocorrelation(recent, lag) for lag in (1, 2, 3, 6)}
        changes = {lag: after[lag] - before[lag] for lag in before
                   if np.isfinite(before[lag]) and np.isfinite(after[lag])}
        if not changes or max(abs(value) for value in changes.values()) < threshold:
            continue
        results.append({"detector": "ordering_cycle_change", "classification": "uncertain",
            "month": end, "sku_id": sku, "region": region,
            "family": group.family.dropna().iloc[0] if group.family.notna().any() else None,
            "observed_months": int(values.notna().sum()), "confidence": .6,
            "window_start": previous.index.min(), "window_end": end,
            "evidence": {"autocorrelation_before": before, "autocorrelation_after": after,
                "changes": changes, "recent_months": int(recent.notna().sum()),
                "previous_months": int(previous.notna().sum()),
                "lags": [1, 2, 3, 6]}})
    return results


def customer_switches(series):
    results = []
    valid = series.loc[series.observation_state.eq("observed")
                       & series.customer_name.notna() & series.channel.notna()
                       & series.customer_name.ne("") & series.channel.ne("")]
    for (sku, region), group in valid.groupby(["sku_id", "region"], sort=True):
        group = group.sort_values("month").reset_index(drop=True)
        if len(group) < 2:
            continue
        distance = group.month.dt.year * 12 + group.month.dt.month
        adjacent = distance.diff().eq(1)
        changed = adjacent & (group.customer_name.ne(group.customer_name.shift())
                              | group.channel.ne(group.channel.shift()))
        for index in group.index[changed.fillna(False)]:
            position = group.index.get_loc(index)
            row, before = group.loc[index], group.iloc[position - 1]
            results.append({"detector": "customer_switch", "classification": "uncertain",
                "month": row.month, "sku_id": sku, "region": region,
                "family": row.family if pd.notna(row.family) else None,
                "observed_months": int(len(group)), "confidence": .8,
                "window_start": group.month.min(), "window_end": group.month.max(),
                "evidence": {"before": {"month": before.month, "customer_name": before.customer_name,
                    "channel": before.channel}, "after": {"month": row.month, "customer_name": row.customer_name,
                    "channel": row.channel}}})
    return results


def lost_account_signals(series, master, stockouts, end=ANALYSIS_END,
                         silence=SILENCE_MONTHS, minimum=LOST_ACCOUNT_MINIMUM):
    results = []
    end = min(pd.Timestamp(end), ANALYSIS_END)
    constrained = stockouts.loc[stockouts.stockout_days.fillna(0).gt(0)]
    stockout_keys = set(zip(constrained.sku_id, constrained.region, constrained.month))
    successors = master.loc[master.replaces_sku.notna(), ["sku_id", "replaces_sku"]]
    observed = series.loc[series.observation_state.eq("observed")]
    for (sku, region), group in observed.groupby(["sku_id", "region"], sort=True):
        positive = group.loc[group.units.gt(0) & group.month.le(end)]
        if positive.empty:
            continue
        last = positive.month.max()
        quiet = month_distance(end, last)
        if quiet < silence:
            continue
        zero_months = pd.date_range(last + pd.offsets.MonthBegin(1), end, freq="MS")
        quiet_values = group.set_index("month").units.reindex(zero_months)
        if quiet_values.isna().any() or not quiet_values.eq(0).all():
            continue
        recent = group.loc[group.month.gt(last - pd.DateOffset(months=12)) & group.month.le(last)]
        if len(recent) < minimum:
            continue
        if any((sku, region, last + pd.DateOffset(months=step)) in stockout_keys for step in range(1, quiet + 1)):
            continue
        info = master.loc[master.sku_id.eq(sku)]
        eol = info.eol_month.iloc[0] if len(info) else pd.NaT
        if pd.notna(eol) and pd.Timestamp(eol) <= end:
            continue
        active = series.loc[series.sku_id.eq(sku) & series.region.eq(region) & series.month.gt(last)]
        replacements = successors.loc[successors.replaces_sku.eq(sku), "sku_id"].tolist()
        replacement_active = bool(observed.loc[observed.sku_id.isin(replacements) & observed.region.eq(region)
                                            & observed.month.gt(last) & observed.month.le(end) & observed.units.gt(0)].shape[0])
        if replacement_active:
            continue
        results.append({"detector": "suspected_lost_account", "classification": "uncertain",
            "month": last, "sku_id": sku, "region": region,
            "family": group.family.dropna().iloc[0] if group.family.notna().any() else None,
            "observed_months": int(len(group)),
            "confidence": .4 if replacement_active else .55,
            "window_start": group.month.min(), "window_end": end,
            "evidence": {"last_observed_month": last, "silent_months": quiet,
                "observed_months_last_12": int(len(recent)), "active_shipments_after_last": int(active.units.gt(0).sum()),
                "observed_zero_months": int(len(quiet_values)),
                "stockout_in_silence": False, "successor_skus": replacements,
                "successor_active": replacement_active,
                "master_eol_month": eol}})
    return results


def master_conflicts(series, master):
    results = []
    # Lifecycle violations are marked inactive by cleaning; inspect retained shipments.
    observed = series.loc[series.units_shipped_clean.gt(0)].copy()
    observed["units"] = observed.units_shipped_clean
    joined = observed.merge(master[["sku_id", "family", "business_unit", "launch_month", "eol_month"]],
                            on="sku_id", how="left", suffixes=("", "_master"), validate="many_to_one")
    for label, mask in [("before_launch", joined.month.lt(joined.launch_month)),
                        ("after_eol", joined.eol_month.notna() & joined.month.gt(joined.eol_month))]:
        selected = joined.loc[mask.fillna(False)]
        for sku, group in selected.groupby("sku_id", sort=True):
            row = group.iloc[0]
            results.append({"detector": "master_conflict", "classification": "uncertain",
                "month": group.month.min(), "sku_id": sku, "region": None,
                "family": row.family_master if pd.notna(row.family_master) else None,
                "observed_months": int(group.month.nunique()), "confidence": .8,
                "window_start": group.month.min(), "window_end": group.month.max(),
                "evidence": {"conflict": label, "transaction_months": int(group.month.nunique()),
                    "units": float(group.units.sum()), "first_month": group.month.min(),
                    "last_month": group.month.max(), "master_launch_month": row.launch_month,
                    "master_eol_month": row.eol_month}})
    mapping = joined.loc[(joined.family_master.notna() & joined.family.ne(joined.family_master))
                         | (joined.business_unit_master.notna() & joined.business_unit.ne(joined.business_unit_master))]
    for sku, group in mapping.groupby("sku_id", sort=True):
        row = group.iloc[0]
        results.append({"detector": "master_conflict", "classification": "uncertain",
            "month": group.month.max(), "sku_id": sku, "region": None,
            "family": row.family_master, "observed_months": int(group.month.nunique()),
            "confidence": .7, "window_start": group.month.min(), "window_end": group.month.max(),
            "evidence": {"conflict": "mapping", "transaction_rows": int(len(group)),
                "transaction_family": sorted(group.family.dropna().unique().tolist()),
                "master_family": row.family_master,
                "transaction_business_unit": sorted(group.business_unit.dropna().unique().tolist()),
                "master_business_unit": row.business_unit_master}})
    return results


def supply_constraints(stockouts, master):
    results = []
    constrained = stockouts.loc[stockouts.stockout_days.fillna(0).gt(0) & stockouts.month.le(ANALYSIS_END)]
    for (sku, region, month), group in constrained.groupby(["sku_id", "region", "month"], sort=True):
        row = group.iloc[0]
        info = master.loc[master.sku_id.eq(sku)]
        unconstrained = float(row.requested_units) if pd.notna(row.requested_units) and row.requested_units >= 0 else None
        results.append({"detector": "supply_constraint", "classification": "real_event",
            "month": month, "sku_id": sku, "region": region,
            "family": info.family.iloc[0] if len(info) else None,
            "observed_months": 1, "confidence": .9,
            "window_start": month, "window_end": month,
            "evidence": {"requested_units": row.requested_units, "shipped_units": row.shipped_units,
                "lost_units": row.lost_units, "backordered_units": row.backordered_units,
                "fill_rate_pct": row.fill_rate_pct, "stockout_days": row.stockout_days,
                "reason": row.reason, "unconstrained_demand_estimate": unconstrained,
                "demand_basis": "known_requested" if unconstrained is not None else "unavailable"}})
    return results


def holiday_effects(series, events, exposures, minimum=HOLIDAY_MINIMUM, threshold=HOLIDAY_INDEX):
    holiday = events.loc[events.event_type.eq("Holiday") & events.start_date.le(ANALYSIS_END + pd.offsets.MonthEnd(0))]
    if holiday.empty:
        return []
    indexed = exposure_index(exposures, events, series, set(holiday.event_id))
    results = []
    for event_id, group in indexed.groupby("event_id", sort=True):
        values = group.loc[np.isfinite(group["index"])]
        if len(values[["sku_id", "region"]].drop_duplicates()) < minimum:
            continue
        median = float(values["index"].median())
        if abs(median - 1) < threshold:
            continue
        info = holiday.loc[holiday.event_id.eq(event_id)].iloc[0]
        results.append({"detector": "holiday_effect", "classification": "uncertain",
            "month": group.month.min(), "sku_id": None, "region": None, "family": None,
            "observed_months": int(len(values)), "confidence": round(min(.9, .5 + abs(median - 1) * .2), 3),
            "window_start": group.month.min(), "window_end": group.month.max(),
            "evidence": {"event_id": event_id, "event_type": info.event_type,
                "description": info.description, "start_date": info.start_date, "end_date": info.end_date,
                "comparisons": int(len(values)), "median_index": median,
                "iqr_low": float(values["index"].quantile(.25)),
                "iqr_high": float(values["index"].quantile(.75)),
                "exposed_months": int(group.month.nunique())}})
    return results


def early_buying(series, prices, events):
    schedule = prices.loc[prices.unit_price_usd.notna() & pd.to_datetime(prices.month).le(ANALYSIS_END)].copy()
    schedule["month"] = pd.to_datetime(schedule.month)
    rises = []
    for sku, group in schedule.groupby("sku_id", sort=True):
        group = group.sort_values("month").drop_duplicates("month", keep="last")
        distance = group.month.dt.year * 12 + group.month.dt.month
        previous = group.unit_price_usd.shift()
        change = group.unit_price_usd / previous - 1
        mask = distance.diff().eq(1) & previous.gt(0) & change.ge(PRICE_RISE)
        for index in group.index[mask.fillna(False)]:
            position = group.index.get_loc(index)
            rises.append({"sku_id": sku, "month": group.month.loc[index],
                          "price_before": float(previous.loc[index]),
                          "price_after": float(group.unit_price_usd.loc[index]),
                          "price_change": float(change.loc[index]),
                          "basis": group.price_basis.loc[index]})
    if not rises:
        return []
    price_events = events.loc[events.event_type.eq("Price Change")]
    observed = series.loc[series.observation_state.eq("observed")]
    lookup = observed.set_index(["sku_id", "region", "month"]).units
    regions_by_sku = observed.groupby("sku_id").region.unique().to_dict()
    results = []
    for rise in rises:
        sku, month = rise["sku_id"], rise["month"]
        excesses, post_excesses, compared_regions = [], [], []
        for region in regions_by_sku.get(sku, []):
            def value(at):
                return lookup.get((sku, region, at), np.nan)
            neighbours = []
            for step in (2, 3, 4):
                current, baseline = value(month - pd.DateOffset(months=step)), value(month - pd.DateOffset(months=step + 12))
                if np.isfinite(current) and np.isfinite(baseline) and baseline >= 1 and current >= 0:
                    neighbours.append(float(current) / float(baseline))
            reference = float(np.median(neighbours)) if neighbours else np.nan
            pre_current, pre_baseline = value(month - pd.DateOffset(months=1)), value(month - pd.DateOffset(months=13))
            if np.isfinite(pre_current) and np.isfinite(pre_baseline) and pre_baseline >= 1 and np.isfinite(reference) and reference > 0:
                excesses.append(float(pre_current) / float(pre_baseline) / reference)
                compared_regions.append(region)
            post_current, post_baseline = value(month + pd.DateOffset(months=1)), value(month - pd.DateOffset(months=11))
            if np.isfinite(post_current) and np.isfinite(post_baseline) and post_baseline >= 1 and np.isfinite(reference) and reference > 0:
                post_excesses.append(float(post_current) / float(post_baseline) / reference)
        if len(excesses) < MIN_SERIES_PER_EVENT:
            continue
        median_excess = float(np.median(excesses))
        if median_excess < EARLY_BUYING_RATIO:
            continue
        nearby = price_events.loc[price_events.start_date.between(month - pd.DateOffset(months=1),
                                                                 month + pd.DateOffset(months=1))]
        matched_events = []
        for event in nearby.itertuples():
            scope = json.loads(getattr(event, "scope_json", "{}"))
            matching = observed.loc[observed.sku_id.eq(sku) & observed.region.isin(compared_regions)
                                    & observed.month.eq(month - pd.DateOffset(months=1))]
            for field, value in scope.items():
                matching = matching.loc[matching[field].isin(value if isinstance(value, list) else [value])]
            if len(matching):
                matched_events.append({"event_id": event.event_id, "description": event.description,
                                       "start_date": event.start_date})
        results.append({"detector": "early_buying", "classification": "uncertain",
            "month": month, "sku_id": sku, "region": None, "family": None,
            "observed_months": int(len(excesses)), "confidence": round(min(.9, .4 + (median_excess - 1) * .2), 3),
            "window_start": month - pd.DateOffset(months=16), "window_end": min(month + pd.DateOffset(months=1), ANALYSIS_END),
            "evidence": {"price_before": rise["price_before"], "price_after": rise["price_after"],
                "price_change": rise["price_change"], "price_basis": rise["basis"],
                "pre_month_excess_median": median_excess,
                "pre_month_excess_low": float(np.quantile(excesses, .25)),
                "pre_month_excess_high": float(np.quantile(excesses, .75)),
                "post_rise_excess_median": float(np.median(post_excesses)) if post_excesses else None,
                "series_compared": int(len(excesses)), "compared_regions": compared_regions,
                "announcement_events": matched_events}})
    return results


def driver_tables(series, master, events, exposures):
    observed = series.loc[series.observation_state.eq("observed") & series.units.notna()].copy()
    observed = observed.merge(master[["sku_id", "application"]], on="sku_id", how="left", validate="many_to_one")
    cohorts = [("family", "family"), ("application", "application")]
    rows = []
    for cohort_type, column in cohorts:
        for cohort, group in observed.loc[observed[column].notna()].groupby(column, sort=True):
            totals = group.groupby("month").units.sum().sort_index()
            totals = totals.reindex(pd.date_range(totals.index.min(), totals.index.max(), freq="MS"))
            if len(totals) < 24:
                continue
            logged = np.log1p(totals)
            controlled = logged - logged.rolling(12, min_periods=6).mean()
            midpoint = totals.index[len(totals) // 2]
            windows = {"early": controlled.loc[controlled.index < midpoint],
                       "late": controlled.loc[controlled.index >= midpoint]}
            for lag in (1, 2, 3, 6):
                for window, values in windows.items():
                    pairs = pd.concat([values, values.shift(lag)], axis=1).dropna()
                    correlation = (float(pairs.iloc[:, 0].corr(pairs.iloc[:, 1]))
                                   if len(pairs) >= 12 and pairs.iloc[:, 0].nunique() > 1
                                   and pairs.iloc[:, 1].nunique() > 1 else np.nan)
                    rows.append({"cohort_type": cohort_type, "cohort": cohort, "lag": lag,
                                 "window": window, "months": int(len(values)),
                                 "pairs": int(len(pairs)), "correlation": correlation})
    stability = pd.DataFrame(rows, columns=["cohort_type", "cohort", "lag", "window", "months", "pairs", "correlation"])
    indexed = exposure_index(exposures, events, observed)
    effects = []
    if not indexed.empty:
        indexed = indexed.merge(observed[["sku_id", "region", "month", "application"]].drop_duplicates(
            ["sku_id", "region", "month"]), on=["sku_id", "region", "month"], how="left", validate="many_to_one")
        for (application, event_type), group in indexed.loc[indexed.application.notna()].groupby(
                ["application", "event_type"], sort=True):
            values = group.loc[np.isfinite(group["index"])]["index"]
            effects.append({"application": application, "event_type": event_type,
                            "comparisons": int(len(values)),
                            "median_index": float(values.median()) if len(values) >= 5 else np.nan,
                            "iqr_low": float(values.quantile(.25)) if len(values) >= 5 else np.nan,
                            "iqr_high": float(values.quantile(.75)) if len(values) >= 5 else np.nan})
    return stability, pd.DataFrame(effects, columns=["application", "event_type", "comparisons",
                                                     "median_index", "iqr_low", "iqr_high"])


def event_index(events, exposures):
    """Nearest exposed events per series for break corroboration."""
    selected = exposures.loc[exposures.month.le(ANALYSIS_END) & exposures.event_id.notna()]
    merged = selected.merge(events[["event_id", "event_type", "description"]], on="event_id", how="left",
                            validate="many_to_one")
    index = {}
    for row in merged.itertuples():
        index.setdefault((row.sku_id, row.region), []).append({"event_id": row.event_id,
            "event_type": row.event_type, "description": row.description, "month": row.month})
    return index


def issue_index(ledger):
    substantive = ledger.loc[ledger.action.isin(["corrected", "quarantined"]) | ledger.severity.eq("high")]
    substantive = substantive.loc[substantive.month.notna() & substantive.sku_id.notna()]
    counts = substantive.groupby(["sku_id", "region", "month"]).size()
    return counts.to_dict()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def register_frame(findings):
    frame = pd.DataFrame(findings)
    if frame.empty:
        frame = pd.DataFrame(columns=["detector", "classification", "month", "sku_id", "region", "family",
                                      "observed_months", "confidence", "window_start", "window_end", "evidence"])
    frame = frame.sort_values(["detector", "month", "sku_id", "region"], na_position="last", kind="mergesort")
    frame = frame.reset_index(drop=True)
    frame["anomaly_id"] = [f"A{number:07d}" for number in range(1, len(frame) + 1)]
    frame["severity"] = [severity_for(row.classification, row.detector, row.confidence) for row in frame.itertuples()]
    frame["evidence_json"] = [json.dumps(json_safe(evidence), sort_keys=True, default=str, ensure_ascii=False, allow_nan=False)
                              for evidence in frame.evidence]
    frame["month"] = pd.to_datetime(frame.month)
    frame["window_start"] = pd.to_datetime(frame.window_start)
    frame["window_end"] = pd.to_datetime(frame.window_end)
    if (frame.month.gt(ANALYSIS_END) | frame.window_end.gt(ANALYSIS_END)).any():
        raise ValueError("Detection windows cannot enter locked evaluation months")
    return frame[["anomaly_id", "detector", "classification", "severity", "month", "sku_id", "region", "family",
                  "observed_months", "confidence", "window_start", "window_end", "evidence_json"]]


SCOPE_COLUMNS = ["family", "sku_id", "region", "channel", "customer_name"]


def anomaly_scope(register, series, exposures):
    """Membership in a finding's evidence window; totals remain full-finding evidence."""
    by_sku = {sku: group for sku, group in series.groupby("sku_id", sort=False)}
    event_keys = {event: group[["sku_id", "region", "month"]].drop_duplicates()
                  for event, group in exposures.groupby("event_id", sort=False)}
    parts = []
    for row in register.itertuples():
        candidates = by_sku.get(row.sku_id, series.iloc[:0]) if pd.notna(row.sku_id) else series
        candidates = candidates.loc[candidates.month.between(row.window_start, row.window_end)]
        if pd.notna(row.region):
            candidates = candidates.loc[candidates.region.eq(row.region)]
        evidence = json.loads(row.evidence_json)
        if row.detector == "holiday_effect":
            candidates = candidates.merge(event_keys.get(evidence["event_id"], exposures.iloc[:0][["sku_id", "region", "month"]]),
                                          on=["sku_id", "region", "month"], how="inner", validate="one_to_one")
        if row.detector == "early_buying":
            candidates = candidates.loc[candidates.region.isin(evidence["compared_regions"])]
        members = candidates[SCOPE_COLUMNS].drop_duplicates().copy()
        members.insert(0, "anomaly_id", row.anomaly_id)
        parts.append(members)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["anomaly_id", *SCOPE_COLUMNS])


def detection_manifest(output, run_id, detection_id=None):
    root = Path(output).resolve() / "anomalies" / run_id
    if detection_id is not None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", detection_id):
            raise ValueError("Invalid detection ID")
        target = root / detection_id
        return target if (target / "manifest.json").is_file() else None
    if not root.is_dir():
        return None
    candidates = sorted(item for item in root.iterdir()
                        if item.is_dir() and not item.name.startswith(".") and (item / "manifest.json").is_file())
    return candidates[-1] if candidates else None


def detect_run(output, run_id=None):
    source, manifest = resolve_run(output, run_id)
    artifacts = {item["artifact_kind"]: item for item in manifest["artifacts"]}
    consumed = {}

    def read(name):
        if name not in artifacts:
            raise ValueError(f"Run has no {name}; detectors need the saved analytical tables")
        item = artifacts[name]
        path = (source / item["relative_path"]).resolve()
        if path.parent != source.resolve() or file_hash(path) != item["sha256"]:
            raise ValueError(f"Artifact integrity failure: {name}")
        consumed[name] = item["sha256"]
        return pd.read_parquet(path)

    observation = read("observation")
    stockouts = read("inventory_stockout")
    prices = read("price_schedule")
    events = read("business_event")
    exposures = read("event_exposure")
    master = read("dim_sku")
    macro = read("macro_value") if "macro_value" in artifacts else pd.DataFrame(
        columns=["month", "indicator", "clean_value", "quality_state"])
    if "quality_issue" in artifacts:
        ledger = read("quality_issue")
    else:
        ledger = pd.DataFrame(columns=["action", "severity", "month", "sku_id", "region"])
    ledger["month"] = pd.to_datetime(ledger.month)
    exposures["month"] = pd.to_datetime(exposures.month)
    events["start_date"], events["end_date"] = pd.to_datetime(events.start_date), pd.to_datetime(events.end_date)
    stockouts["month"] = pd.to_datetime(stockouts.month)
    master["launch_month"], master["eol_month"] = pd.to_datetime(master.launch_month), pd.to_datetime(master.eol_month)
    # Apply one boundary to every analytical input, not just the shipment series.
    stockouts = stockouts.loc[stockouts.month.le(ANALYSIS_END)].copy()
    prices = prices.loc[pd.to_datetime(prices.month).le(ANALYSIS_END)].copy()
    events = events.loc[events.start_date.le(ANALYSIS_END + pd.offsets.MonthEnd(0))].copy()
    exposures = exposures.loc[exposures.month.le(ANALYSIS_END) & exposures.event_id.isin(events.event_id)].copy()
    ledger = ledger.loc[ledger.month.le(ANALYSIS_END)].copy()
    macro = macro.loc[pd.to_datetime(macro.month).le(ANALYSIS_END)].copy()
    series = series_frame(observation)
    findings = []
    findings += structural_breaks(series, event_index(events, exposures), issue_index(ledger))
    findings += ordering_cycle_changes(series)
    findings += customer_switches(series)
    findings += lost_account_signals(series, master, stockouts)
    findings += master_conflicts(series, master)
    findings += supply_constraints(stockouts, master)
    findings += holiday_effects(series, events, exposures)
    findings += early_buying(series, prices, events)
    register = register_frame(findings)
    stability, effects = driver_tables(series, master, events, exposures)
    associations = macro_associations(series, master, macro)
    members = anomaly_scope(register, series, exposures)
    counts = register.groupby(["detector", "classification"]).size().rename("anomalies").reset_index()
    summary = {"source_run_id": manifest["run_id"], "analysis_end": ANALYSIS_END,
        "anomaly_rows": len(register), "detectors": sorted(register.detector.unique().tolist()),
        "counts": counts.to_dict("records"), "policy": POLICY, "macro_policy": MACRO_POLICY,
        "limitations": [
            "Detectors are descriptive; classification is evidence-weighted, not a proven cause.",
            "April 2025 onward is excluded so locked evaluation months never enter a detector window.",
            "Only observed shipment units are used; absent months are gaps, inactive months are zeros.",
            "Master and event dates have no publication vintage; a conflict may be a late correction or a wrong transaction.",
            "Only a consecutive observed-zero run can suggest account loss; absent months provide no such evidence.",
            "Saved canonical inputs may include later revisions of pre-April-2025 records. This is retrospective review, not a training-vintage replay or model-selection input.",
            "Demand autocorrelation and macro associations are separate descriptive tables; neither establishes a causal effect."]}
    detection_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    root = Path(output).resolve() / "anomalies" / manifest["run_id"]
    stage, final = root / (".staging_" + detection_id), root / detection_id
    stage.mkdir(parents=True, exist_ok=False)
    register.to_parquet(stage / "anomaly_register.parquet", index=False)
    members.to_parquet(stage / "anomaly_scope.parquet", index=False)
    counts.to_csv(stage / "detector_summary.csv", index=False, lineterminator="\n")
    stability.to_parquet(stage / "driver_lag_stability.parquet", index=False)
    effects.to_parquet(stage / "driver_event_effects.parquet", index=False)
    associations.to_parquet(stage / "macro_associations.parquet", index=False)
    # Compact, frozen inputs allow all five filters to recompute descriptive driver tables.
    series[["month", *SCOPE_COLUMNS, "units", "observation_state"]].to_parquet(stage / "driver_observation.parquet", index=False)
    master[["sku_id", "application"]].to_parquet(stage / "driver_master.parquet", index=False)
    events[["event_id", "event_type"]].to_parquet(stage / "driver_events.parquet", index=False)
    exposures[["event_id", "sku_id", "region", "month"]].to_parquet(stage / "driver_exposure.parquet", index=False)
    macro.to_parquet(stage / "driver_macro.parquet", index=False)
    write_json(stage / "summary.json", summary)
    bundle = {"schema_version": 2, "detection_id": detection_id, "source_run_id": manifest["run_id"],
        "source_manifest_sha256": file_hash(source / "manifest.json"), "source_artifact_hashes": consumed,
        "implementation_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "policy_sha256": sha256(json.dumps(POLICY, sort_keys=True).encode()).hexdigest(),
        "artifacts": [{"relative_path": path.name, "sha256": file_hash(path)} for path in sorted(stage.iterdir())]}
    write_json(stage / "manifest.json", bundle)
    stage.rename(final)
    return final
