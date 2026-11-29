"""Read-only planner worklist with explicit dates, scope and comparable impact units."""
from hashlib import sha256

import pandas as pd

from .backtest import DEVELOPMENT_END
from .contracts import KEY
from .stockouts import filter_stockouts, stockout_frames
from .storage import validate_artifacts

COLUMNS = ["exception_id", "category", "severity", "month", "sku_id", "region", "family", "reason",
           "period_basis", "impact_value", "impact_unit", "evidence_id", "workspace", "tab",
           "supplied_lost_units", "backordered_units"]
POLICY = {
    "version": 1,
    "ranking": "High, review, info; then newest date and stable exception ID. Severity is a review heuristic, not a probability or expected loss.",
    "impact": "Impact sorting shows records with a positive supplied amount in the selected unit. A record with both losses and backlog can appear in either ranking, once per ranking. Amounts are never added together or mixed with money.",
    "history": "Supply, quality and signals stop at March 2025. Saved records may contain later revisions; this is retrospective evidence, not an as-of training replay.",
    "lifecycle": "Launch/EOL dates from the supplied static master within the forecast horizon; matching test assignments determine scope. Publication vintages are absent.",
    "counts": "Counts are evidence items, not unique affected SKUs, unresolved tickets or additive impacts. No resolve/approve workflow is implied.",
    "deduplication": "One supply item per monthly key combines its flags. Supply-constraint detector rows are omitted; matching inventory-shipment ledger issues are omitted when already represented by supply evidence. Other findings may overlap.",
    "coverage": "Missing inventory and missing detector bundles never imply absence of risk. Calibrated uncertainty, forecast-shift and procurement exceptions are not yet available.",
}


def item(source, category, severity, month, sku, region, family, reason, period, evidence=None,
         impact=None, unit=None, workspace=None, tab=None, lost_units=None, backordered_units=None):
    return dict(zip(COLUMNS, [sha256(source.encode()).hexdigest()[:24], category, severity, month, sku, region,
        family, reason, period, impact, unit, evidence, workspace, tab, lost_units, backordered_units]))


def lifecycle_items(master, test_keys, config, filters):
    cutoff, end = pd.Timestamp(config["cutoff_month"]), pd.Timestamp(config["forecast_end"])
    assignments = filter_stockouts(test_keys.loc[test_keys.month.gt(cutoff) & test_keys.month.le(end)], filters)
    selected = assignments[["sku_id", "region"]].drop_duplicates().merge(master, on="sku_id", validate="many_to_one")
    result = []
    for row in selected.itertuples():
        for field, label in [("launch_month", "Planned launch"), ("eol_month", "Last active month")]:
            date = getattr(row, field)
            if pd.notna(date) and cutoff < date <= end:
                reason = f"{label} {date:%Y-%m}; confirm the supplied lifecycle assumption."
                if field == "launch_month" and pd.notna(row.replaces_sku):
                    reason += f" Replaces {row.replaces_sku}; transfer ramp and cannibalization remain unvalidated."
                result.append(item(f"lifecycle:{row.sku_id}:{row.region}:{field}", "lifecycle", "review", date,
                    row.sku_id, row.region, row.family, reason, "planned_metadata", workspace="/demand", tab="lifecycle"))
    return result


def supply_items(rows):
    result, keys = [], set()
    for row in rows.itertuples():
        reasons = []
        if row.lost_units > 0:
            reasons.append(f"{row.lost_units:g} supplied lost units")
        if row.backordered_units > 0:
            reasons.append(f"{row.backordered_units:g} backordered units")
        if row.stockout_days > 0:
            reasons.append(f"{row.stockout_days:g} stockout days")
        mismatch = pd.notna(row.shipment_difference) and row.shipment_difference != 0
        if mismatch:
            reasons.append("inventory shipments disagree with cleaned sales")
        if abs(row.balance_residual) > 1e-8:
            reasons.append("supply balance does not reconcile")
        if not reasons:
            continue
        keys.add((row.month, row.sku_id, row.region))
        impact, unit = ((row.lost_units, "supplied_lost_units") if row.lost_units > 0 else
                        (row.backordered_units, "backordered_units") if row.backordered_units > 0 else (None, None))
        result.append(item("supply:" + row.evidence_id, "supply", "high" if mismatch or abs(row.balance_residual) > 1e-8 else "review",
            row.month, row.sku_id, row.region, row.family, "; ".join(reasons) + ". Historical supplied evidence; coverage is incomplete.",
            "historical_development", "stockout:" + row.evidence_id, impact, unit,
            lost_units=row.lost_units, backordered_units=row.backordered_units))
    return result, keys


def quality_items(issues, observations, filters, supply_keys):
    issues = issues.copy()
    issues["month"] = pd.to_datetime(issues.month)
    # Undated issues cannot be certified as development-only; leave them in Data health.
    selected = issues.loc[issues.month.le(DEVELOPMENT_END) & (issues.action.isin(["corrected", "quarantined"]) | issues.severity.eq("high"))]
    assignments = observations.loc[observations.month.le(DEVELOPMENT_END), KEY + ["family", "channel", "customer_name"]]
    selected = selected.merge(assignments, on=KEY, how="left", validate="many_to_one")
    selected = filter_stockouts(selected, filters)
    result = []
    for row in selected.itertuples():
        if row.issue_type == "inventory_shipment_disagreement" and (row.month, row.sku_id, row.region) in supply_keys:
            continue
        result.append(item("quality:" + row.issue_id, "data_quality", "high" if row.severity == "high" else "info",
            row.month, row.sku_id, row.region, row.family, f"{row.action}: {row.reason}", "historical_development", row.issue_id))
    return result


def signal_items(register):
    register = register.loc[register.month.le(DEVELOPMENT_END) & register.window_end.le(DEVELOPMENT_END)
                            & register.detector.ne("supply_constraint")]
    return [item("signal:" + row.anomaly_id, "signal", "high" if row.severity == "high" else "review", row.month,
        row.sku_id, row.region, row.family, f"{row.detector.replace('_', ' ')} ({row.classification}); inspect the saved evidence before acting.",
        "historical_development", "anomaly:" + row.anomaly_id) for row in register.itertuples()]


def base_exceptions(source, manifest, filters):
    artifacts = {a["artifact_kind"]: a for a in manifest["artifacts"]}
    frames, states, rows, supply_keys = {}, {}, [], set()

    def read(name):
        if name not in frames:
            artifact = artifacts[name]
            validate_artifacts(source, {"artifacts": [artifact]})
            frames[name] = pd.read_parquet(source / artifact["relative_path"]).drop(columns="run_id", errors="ignore")
        return frames[name]

    for category, required in {"lifecycle": {"dim_sku", "test_key"}, "supply": {"inventory_stockout", "observation", "dim_sku"},
                               "data_quality": {"quality_issue", "observation"}}.items():
        if not required.issubset(artifacts):
            states[category] = {"status": "unavailable", "reason": "Missing saved artifacts: " + ", ".join(sorted(required - artifacts.keys()))}
            continue
        states[category] = {"status": "available"}
        if category == "lifecycle":
            rows += lifecycle_items(read("dim_sku"), read("test_key"), manifest["config"], filters)
        elif category == "supply":
            balances, _ = stockout_frames(read("inventory_stockout"), read("observation"), read("dim_sku"))
            supply, supply_keys = supply_items(filter_stockouts(balances, filters))
            rows += supply
        else:
            rows += quality_items(read("quality_issue"), read("observation"), filters, supply_keys)
    return rows, states


def rank_exceptions(rows, category=None, severity=None, sort="priority", impact_unit=None):
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["month"] = pd.to_datetime(frame.month)
    frame["impact_value"] = pd.to_numeric(frame.impact_value)
    counts = frame.groupby(["category", "severity"]).size().rename("count").reset_index()
    scope_total = len(frame)
    if category:
        frame = frame.loc[frame.category.eq(category)]
    if severity:
        frame = frame.loc[frame.severity.eq(severity)]
    if sort == "impact":
        if impact_unit not in {"supplied_lost_units", "backordered_units"}:
            raise ValueError("Impact sorting requires one explicit comparable unit")
        # A monthly record can contain both losses and backlog. Rank it by the
        # requested amount without losing the other amount or duplicating rows.
        frame = frame.assign(impact_value=pd.to_numeric(frame[impact_unit]), impact_unit=impact_unit)
        frame = frame.loc[frame.impact_value.gt(0)]
        order, ascending = ["impact_value", "month", "exception_id"], [False, False, True]
    elif sort == "newest":
        order, ascending = ["month", "exception_id"], [False, True]
    elif sort == "priority":
        frame = frame.assign(priority=frame.severity.map({"high": 0, "review": 1, "info": 2}))
        order, ascending = ["priority", "month", "exception_id"], [True, False, True]
    else:
        raise ValueError("Invalid planner exception sort")
    return frame.sort_values(order, ascending=ascending)[COLUMNS], counts, scope_total
