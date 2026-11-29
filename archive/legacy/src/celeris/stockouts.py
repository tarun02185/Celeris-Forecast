"""Retrospective supplied supply balances, bounded to the development period."""
from hashlib import sha256

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END
from .contracts import KEY
from .storage import validate_artifacts

SCOPE = {"family": "family", "sku": "sku_id", "region": "region", "channel": "channel", "customer": "customer_name"}
AMOUNTS = ["requested_units", "carried_in_units", "shipped_units", "backordered_units", "lost_units"]


def stockout_frames(inventory, observations, master):
    inventory = inventory.loc[inventory.month.le(DEVELOPMENT_END)].copy()
    observations = observations.loc[observations.month.le(DEVELOPMENT_END)].copy()
    if inventory.duplicated(KEY).any() or observations.duplicated(KEY).any():
        raise ValueError("Stockout evidence requires unique monthly keys")
    assignments = observations[KEY + ["channel", "customer_name", "units_shipped_clean", "target_basis",
                                      "training_eligible", "observation_state"]]
    rows = inventory.merge(assignments, on=KEY, how="left", validate="one_to_one", indicator=True)
    rows["assignment_state"] = np.where(rows._merge.eq("both"), "canonical_month", "no_canonical_month")
    rows = rows.drop(columns="_merge").merge(master[["sku_id", "family"]], on="sku_id", how="left", validate="many_to_one")
    rows["workload_units"] = rows.requested_units + rows.carried_in_units
    rows["balance_residual"] = rows.workload_units - rows.shipped_units - rows.backordered_units - rows.lost_units
    rows["shipment_difference"] = rows.shipped_units - rows.units_shipped_clean
    rows["workload_fill_fraction"] = rows.shipped_units / rows.workload_units.where(rows.workload_units.ne(0))
    rows["evidence_id"] = [sha256(f"{r.month:%Y-%m}|{r.sku_id}|{r.region}".encode()).hexdigest()[:24] for r in rows.itertuples()]
    return rows.sort_values(KEY).reset_index(drop=True), observations


def load_stockouts(source, manifest):
    kinds = {"inventory_stockout", "observation", "dim_sku"}
    artifacts = {a["artifact_kind"]: a for a in manifest["artifacts"] if a["artifact_kind"] in kinds}
    if set(artifacts) != kinds:
        raise ValueError("Saved stockout evidence is unavailable for this run")
    validate_artifacts(source, {"artifacts": list(artifacts.values())})
    frames = [pd.read_parquet(source / artifacts[k]["relative_path"]).drop(columns="run_id", errors="ignore")
              for k in ["inventory_stockout", "observation", "dim_sku"]]
    return stockout_frames(*frames)


def filter_stockouts(frame, filters):
    for field, column in SCOPE.items():
        values = getattr(filters, field)
        if values:
            frame = frame.loc[frame[column].isin(values if isinstance(values, list) else [values])]
    return frame


def stockout_summary(rows, observations):
    covered = observations.merge(rows[KEY], on=KEY, how="inner", validate="one_to_one")
    amounts = {name: float(rows[name].sum()) if len(rows) else None for name in AMOUNTS}
    workload = float(rows.workload_units.sum()) if len(rows) else None
    return {**amounts, "workload_units": workload,
        "inventory_rows": len(rows), "canonical_calendar_rows": len(observations),
        "covered_calendar_rows": len(covered), "unknown_inventory_calendar_rows": len(observations) - len(covered),
        "inventory_only_rows": int(rows.assignment_state.eq("no_canonical_month").sum()),
        "calendar_coverage": len(covered) / len(observations) if len(observations) else None,
        "workload_fill_fraction": amounts["shipped_units"] / workload if workload else None,
        "stockout_series_days": float(rows.stockout_days.sum()) if len(rows) else None,
        "shipment_disagreement_rows": int(rows.shipment_difference.notna().mul(rows.shipment_difference.ne(0)).sum()),
        "balance_failure_rows": int((~np.isclose(rows.balance_residual, 0)).sum()),
        "unresolved_target_rows": int(observations.target_basis.eq("unresolved_supply_or_quantity").sum())}


def stockout_timeline(rows, observations):
    months = sorted(set(rows.month) | set(observations.month))
    return [{"month": month, **stockout_summary(rows.loc[rows.month.eq(month)], observations.loc[observations.month.eq(month)])}
            for month in months]
