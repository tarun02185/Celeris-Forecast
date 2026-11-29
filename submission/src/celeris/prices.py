"""SKU-wide prices and explicitly conditional future sales-value estimates."""
import json
import re

import numpy as np
import pandas as pd

from .repairs import price_consensus


def build_price_schedule(history, master, keys, events, cutoff):
    origin = pd.Timestamp(cutoff)
    observed = history.loc[history.month.le(origin)]
    consensus = price_consensus(observed)
    historical = observed[["month", "sku_id"]].drop_duplicates().merge(consensus, on=["month", "sku_id"], how="left", validate="one_to_one")
    records = []
    for row in historical.itertuples():
        known = pd.notna(row.consensus_price)
        records.append({"month": row.month, "sku_id": row.sku_id, "unit_price_usd": row.consensus_price,
                        "price_basis": "observed_consensus" if known else "unknown", "confidence": 0.95 if known else 0.,
                        "evidence_json": json.dumps({"regional_support": int(row.support) if known else 0,
                                                     "policy": "at_least_three_regions_and_two_thirds_majority"})})
    latest = consensus.sort_values("month").drop_duplicates("sku_id", keep="last").set_index("sku_id")
    metadata = master.set_index("sku_id")
    peer_prices = latest.reset_index().merge(master[["sku_id", "family", "size_class", "application"]], on="sku_id")
    annual_changes = []
    surcharges = []
    for event in events.loc[events.event_type.eq("Price Change") & events.scope_type.eq("Global")].itertuples():
        match = re.search(r"Annual list-price increase of about ([0-9.]+)%", event.description)
        if match:
            annual_changes.append((event.start_date, float(match[1]) / 100, event.event_id))
        surcharge = re.search(r"Temporary ([0-9.]+)% .*surcharge", event.description)
        if surcharge and pd.notna(event.end_date):
            surcharges.append((event.start_date, event.end_date, float(surcharge[1]) / 100, event.event_id))

    def surcharge_factor(month):
        return float(np.prod([1 + rate for start, end, rate, _ in surcharges if start <= month <= end]))
    for row in keys[["month", "sku_id"]].drop_duplicates().itertuples():
        if row.month <= origin:
            raise ValueError("Projected price keys must be after cutoff")
        info = metadata.loc[row.sku_id]
        base_sku, basis = row.sku_id, "calendar_projection"
        if base_sku not in latest.index:
            base_sku, basis = info.replaces_sku, "predecessor_estimate"
        if base_sku in latest.index:
            base = latest.loc[base_sku]
            price, base_month = float(base.consensus_price), base.month
            evidence = {"base_sku": base_sku, "base_month": base_month.strftime("%Y-%m")}
            confidence = 0.8 if basis == "calendar_projection" else 0.5
        else:
            peers = peer_prices.loc[(peer_prices.family == info.family) & (peer_prices.size_class == info.size_class)
                                   & (peer_prices.application == info.application)]
            # Rebase each peer to origin using the same calendar before pooling.
            values = []
            for peer in peers.itertuples():
                factor = np.prod([1 + rate for date, rate, _ in annual_changes if peer.month < date <= origin])
                values.append(peer.consensus_price * factor * surcharge_factor(origin) / surcharge_factor(peer.month))
            price = float(np.median(values)) if len(values) >= 3 else np.nan
            base_month, basis, confidence = origin, "family_size_estimate" if len(values) >= 3 else "unknown", 0.3 if len(values) >= 3 else 0.
            evidence = {"comparable_skus": peers.sku_id.tolist(), "base_month": cutoff}
        changes = [(date, rate, event_id) for date, rate, event_id in annual_changes if base_month < date <= row.month]
        price *= float(np.prod([1 + rate for _, rate, _ in changes]))
        price *= surcharge_factor(row.month) / surcharge_factor(base_month)
        evidence.update({"annual_events": [{"event_id": event_id, "rate": rate} for _, rate, event_id in changes],
                         "knowledge_policy": "supplied_future_calendar_conditional",
                         "surcharge_base_factor": surcharge_factor(base_month), "surcharge_target_factor": surcharge_factor(row.month),
                         "assumption": "Approximate stated annual changes; no unlisted future surcharge or currency conversion"})
        records.append({"month": row.month, "sku_id": row.sku_id, "unit_price_usd": price,
                        "price_basis": basis, "confidence": confidence, "evidence_json": json.dumps(evidence)})
    result = pd.DataFrame(records)
    if result.duplicated(["month", "sku_id"]).any() or result.unit_price_usd.dropna().le(0).any():
        raise ValueError("Invalid price schedule")
    return result


def attach_forecast_prices(forecast, schedule):
    prices = schedule.rename(columns={"unit_price_usd": "price_estimate_usd", "evidence_json": "price_assumptions_json",
                                      "confidence": "price_confidence"})
    result = forecast.merge(prices, on=["month", "sku_id"], how="left", validate="many_to_one")
    result["revenue_estimate_usd"] = result.point * result.price_estimate_usd
    result["exported_units_revenue_estimate_usd"] = result.forecast_integer * result.price_estimate_usd
    result.loc[result.point.eq(0), "revenue_estimate_usd"] = 0.
    result.loc[result.forecast_integer.eq(0), "exported_units_revenue_estimate_usd"] = 0.
    return result
