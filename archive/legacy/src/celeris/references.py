import json
import numpy as np
import pandas as pd

from .contracts import KEY, RENAME, months, numeric


def clean_inventory(raw):
    frame = raw.rename(columns=RENAME).copy()
    frame["month"] = months(frame.month)
    names = {"Requested_Units": "requested_units", "Carried_In_Units": "carried_in_units", "Shipped_Units": "shipped_units",
             "Backordered_Units": "backordered_units", "Lost_Units": "lost_units", "Fill_Rate_Pct": "fill_rate_pct",
             "Stockout_Days": "stockout_days", "Reason": "reason"}
    frame = frame.rename(columns=names)
    for column in names.values():
        if column != "reason":
            frame[column] = numeric(frame[column])
            if frame[column].isna().any() or frame[column].lt(0).any():
                raise ValueError(f"Invalid inventory value: {column}")
    balance = frame.requested_units + frame.carried_in_units - frame.shipped_units - frame.backordered_units - frame.lost_units
    if not np.allclose(balance, 0) or frame.duplicated(KEY).any() or frame.month.isna().any():
        raise ValueError("Invalid inventory balance or key")
    if frame.fill_rate_pct.gt(100).any() or frame.stockout_days.gt(frame.month.dt.days_in_month).any():
        raise ValueError("Invalid inventory rate/day range")
    return frame


def clean_events(raw):
    frame = raw.rename(columns={"Event_ID": "event_id", "Scope_Type": "scope_type", "Scope_Value": "scope_value",
                                "Event_Type": "event_type", "Description": "description"}).copy()
    frame["input_precision"] = np.where(frame.Start_Date.str.len().eq(10), "day", "month")
    frame["start_date"] = pd.to_datetime(frame.Start_Date, format="mixed", errors="coerce")
    frame["end_date"] = pd.to_datetime(frame.End_Date.replace("", None), format="mixed", errors="coerce")
    monthly_end = frame.End_Date.str.len().eq(7)
    frame.loc[monthly_end, "end_date"] += pd.offsets.MonthEnd(0)
    if frame.start_date.isna().any() or (frame.end_date < frame.start_date).any() or frame.event_id.duplicated().any():
        raise ValueError("Invalid event dates or identity")
    scopes = []
    for row in frame.itertuples():
        if row.scope_type == "Customer":
            parts = [x.strip() for x in row.scope_value.split("|")]
            scope = {"customer_name": parts[0]}
            if len(parts) == 2:
                scope["region"] = parts[1]
        else:
            field = {"Global": None, "Region": "region", "Product_Family": "family", "Channel": "channel", "SKU": "sku_id"}.get(row.scope_type)
            if row.scope_type != "Global" and field is None:
                raise ValueError(f"Unknown event scope: {row.scope_type}")
            scope = {} if field is None else {field: row.scope_value}
        if row.event_id == "EV-039":
            scope["region"] = ["Europe", "Middle East & Africa"]
        scopes.append(json.dumps(scope))
    frame["scope_json"] = scopes
    frame["known_from"] = pd.NaT
    frame["knowledge_policy"] = "supplied_calendar_no_publication_vintage"
    return frame.drop(columns=["Start_Date", "End_Date"])


def event_exposure(observations, events):
    parts = []
    for event in events.itertuples():
        end = event.end_date if pd.notna(event.end_date) else observations.month.max() + pd.offsets.MonthEnd(0)
        mask = (observations.month <= end) & ((observations.month + pd.offsets.MonthEnd(0)) >= event.start_date)
        for field, value in json.loads(event.scope_json).items():
            mask &= observations[field].isin(value if isinstance(value, list) else [value])
        selected = observations.loc[mask, KEY].copy()
        if selected.empty:
            continue
        start_overlap = selected.month.clip(lower=event.start_date)
        end_overlap = (selected.month + pd.offsets.MonthEnd(0)).clip(upper=end)
        selected["overlap_fraction"] = ((end_overlap - start_overlap).dt.days + 1) / selected.month.dt.days_in_month
        selected["event_id"] = event.event_id
        selected["knowledge_policy"] = event.knowledge_policy
        parts.append(selected)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEY + ["event_id", "overlap_fraction", "knowledge_policy"])


def recover_targets(observations, inventory, events, exposures, lineage, ledger):
    frame = observations.merge(inventory[KEY + ["requested_units", "shipped_units", "carried_in_units", "backordered_units"]],
                               on=KEY, how="left", validate="one_to_one")
    frame["stockout_evidence"] = frame.requested_units.notna()
    frame["demand_requested"] = frame.requested_units
    frame["demand_estimate"] = np.nan
    frame["target_value"] = frame.units_shipped_clean
    frame["target_basis"] = "shipment_proxy"
    frame.loc[frame.stockout_evidence, "target_value"] = frame.loc[frame.stockout_evidence, "requested_units"]
    frame.loc[frame.stockout_evidence, "target_basis"] = "known_requested"
    previous = inventory.loc[inventory.backordered_units.gt(0), KEY].copy()
    previous["month"] += pd.offsets.MonthBegin(1)
    previous["possible_backlog"] = True
    frame = frame.merge(previous, on=KEY, how="left", validate="one_to_one")
    constrained_ids = events.loc[events.event_type.isin(["Supply Constraint", "Logistics"]), "event_id"]
    constrained = exposures.loc[exposures.event_id.isin(constrained_ids), KEY].drop_duplicates()
    constrained["supply_event"] = True
    frame = frame.merge(constrained, on=KEY, how="left", validate="one_to_one")
    ambiguous = (frame.possible_backlog.eq(True) | frame.supply_event.eq(True) | frame.quantity_uncertain.eq(True)) & ~frame.stockout_evidence
    frame.loc[ambiguous, "target_value"] = np.nan
    frame.loc[ambiguous, "target_basis"] = "unresolved_supply_or_quantity"
    inactive = frame.observation_state.isin(["inactive", "quarantined"])
    frame.loc[inactive, "target_value"] = np.nan
    frame.loc[inactive, "target_basis"] = "unavailable"
    frame.loc[frame.target_value.isna() & ~ambiguous, "target_basis"] = "unavailable"
    frame["training_eligible"] = frame.target_value.notna() & ~inactive
    frame["quality_weight"] = frame.training_eligible.astype(float)
    mismatch = frame.stockout_evidence & frame.units_shipped_clean.notna() & frame.units_shipped_clean.ne(frame.shipped_units)
    for row in frame.loc[mismatch, KEY + ["units_shipped_clean", "shipped_units"]].merge(lineage, on=KEY).itertuples():
        ledger.log("train", row.source_row, "inventory_shipment_disagreement", "Inventory requests used directly; shipment discrepancy remains visible",
                   evidence={"sales_shipped": row.units_shipped_clean, "inventory_shipped": row.shipped_units},
                   month=row.month, sku_id=row.sku_id, region=row.region)
    return frame.drop(columns=["requested_units", "shipped_units", "carried_in_units", "backordered_units", "quantity_uncertain"])


def clean_macro(raw, ledger, cutoff):
    rows = []
    indicators = [c for c in raw if c not in ["Date", "Year", "Month"]]
    frame = raw.copy()
    frame["month"] = months(frame.Date)
    if frame.month.isna().any():
        raise ValueError("Invalid macro month")
    for month, group in frame.groupby("month"):
        for indicator in indicators:
            values = numeric(group[indicator])
            duplicate = len(group) > 1
            value = values.median() if values.notna().any() else np.nan
            state = "provisional_duplicate_median" if duplicate else "observed"
            # Mixed unit / scale candidates remain unknown until an evidenced rule is approved.
            suspicious = (indicator == "ISM_Manufacturing_PMI" and pd.notna(value) and not 20 <= value <= 80) or (
                indicator == "Auto_Production_YoY_Pct" and month.year == 2019)
            if suspicious or pd.isna(value):
                value = np.nan
                state = "unit_or_scale_uncertain" if suspicious else "missing"
            if state != "observed":
                for idx in group.index:
                    ledger.log("macro_indicators", idx + 1, "macro_" + state,
                               "Provisional duplicate median or unknown value; no temporal imputation", field=indicator,
                               before=group.at[idx, indicator], after=value, month=month,
                               evidence={"policy": state})
            rows.append({"month": month, "indicator": indicator, "raw_value": values.iloc[0],
                         "clean_value": value, "unit": "percent" if indicator.endswith("Pct") else "days" if indicator.endswith("Days") else "index",
                         "quality_state": state, "available_at": None,
                         "knowledge_policy": "supplied_future" if month > pd.Timestamp(cutoff) else "historical_no_publication_vintage",
                         "evidence_json": json.dumps({"source_rows": [int(i + 1) for i in group.index]})})
    return pd.DataFrame(rows)
