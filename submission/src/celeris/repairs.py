"""Evidence-based repairs. Every decision uses only the supplied source prefix."""
import numpy as np
import pandas as pd

from .contracts import months, normalize_label, normalize_sku


def supported_months(raw, cutoff):
    """Year/month plus next-month load can corroborate a transposed future year."""
    parsed = months(raw.Date)
    redundant = pd.to_datetime(raw.Year + "-" + raw.Month.str.zfill(2) + "-01", errors="coerce")
    loaded = pd.to_datetime(raw.Load_Timestamp, format="mixed", errors="coerce")
    candidate_year = redundant.dt.year.astype("Int64").astype(str)
    parsed_year = parsed.dt.year.astype("Int64").astype(str)
    transposed = pd.Series([a[:2] == b[:2] and a[2:] == b[2:][::-1] and a != b
                           for a, b in zip(parsed_year, candidate_year)], index=raw.index)
    supported = (parsed.dt.year.gt(pd.Timestamp(cutoff).year + 5) & transposed
                 & parsed.dt.month.eq(redundant.dt.month) & redundant.le(pd.Timestamp(cutoff))
                 & loaded.ge(redundant + pd.offsets.MonthBegin(1))
                 & loaded.lt(redundant + pd.offsets.MonthBegin(3)))
    return parsed.mask(supported, redundant), supported


def repair_keys(frame, raw, ledger, config):
    corrected, supported = supported_months(frame, config.cutoff_month)
    for idx in frame.index[supported]:
        ledger.log("train", frame.at[idx, "source_row"], "corroborated_year_transposition",
                   "Transposed future year corroborated by Year/Month and following-month load",
                   "corrected", "error", "Date", frame.at[idx, "Date"], corrected.at[idx].strftime("%Y-%m"),
                   {"year": frame.at[idx, "Year"], "month": frame.at[idx, "Month"],
                    "load_timestamp": frame.at[idx, "Load_Timestamp"]}, confidence=0.95)
    frame["month"] = corrected
    # A missing region may reuse prior versions of the same logical record, never future versions.
    evidence = raw.loc[raw.Record_ID.isin(frame.loc[frame.region.isna(), "Record_ID"])].copy()
    evidence["region"] = evidence.Region.map(lambda v: normalize_label(v, "region"))
    evidence["sku_id"] = evidence.SKU_ID.map(normalize_sku)
    evidence["month"] = supported_months(evidence, config.cutoff_month)[0]
    evidence["channel"] = evidence.Sales_Channel.map(lambda v: normalize_label(v, "channel"))
    evidence["customer_name"] = evidence.Customer_Name.str.strip()
    for idx in frame.index[frame.region.isna() & frame.Region.str.strip().eq("")]:
        row = frame.loc[idx]
        prior = evidence.loc[(evidence.Record_ID == row.Record_ID) & evidence.region.notna()
                             & (evidence.month == row.month) & (evidence.sku_id == row.sku_id)
                             & (evidence.customer_name == row.customer_name) & (evidence.channel == row.channel)]
        regions = prior.region.unique()
        if len(regions) != 1:
            continue
        frame.at[idx, "region"] = regions[0]
        ledger.log("train", row.source_row, "region_from_record_versions", "Prior loads of identical commercial record agree on one region",
                   "corrected", "error", "Region", row.Region, regions[0],
                   {"record_id": row.Record_ID, "supporting_source_rows": (prior.index + 1).tolist()})
    return frame


def price_consensus(frame):
    """At least three regions and a 2/3 majority; no median across conflicting modes."""
    valid = frame.loc[frame.unit_price_usd.gt(0)].copy()
    valid["price_cents"] = (valid.unit_price_usd * 100).round().astype("int64")
    counts = valid.groupby(["month", "sku_id", "price_cents"]).region.nunique().rename("support").reset_index()
    counts = counts.merge(valid.groupby(["month", "sku_id"]).region.nunique().rename("regions"), on=["month", "sku_id"])
    counts = counts.loc[counts.support.ge(3) & (counts.support * 3 >= counts.regions * 2)]
    counts["consensus_price"] = counts.price_cents / 100
    return counts[["month", "sku_id", "consensus_price", "support", "regions"]]


def repair_financials(frame, ledger):
    consensus = price_consensus(frame)
    result = frame.merge(consensus, on=["month", "sku_id"], how="left", validate="many_to_one")
    tolerance = np.maximum(0.02, 0.0001 * result.observed_revenue_usd.abs())
    corroborated = (result.units_shipped_clean.gt(0) & result.consensus_price.notna()
                    & (result.observed_revenue_usd - result.units_shipped_clean * result.consensus_price).abs().le(tolerance))
    price_bad = result.unit_price_usd.isna() | (result.unit_price_usd - result.consensus_price).abs().gt(0.02)
    for idx in result.index[corroborated & price_bad]:
        row = result.loc[idx]
        ledger.log("train", row.source_row, "price_consensus_revenue", "Regional majority price independently corroborated by quantity and revenue",
                   "corrected", "error", "Unit_Price_USD", row.Unit_Price_USD, row.consensus_price,
                   {"supporting_regions": int(row.support), "regions": int(row.regions),
                    "units": row.units_shipped_clean, "revenue": row.observed_revenue_usd},
                   month=row.month, sku_id=row.sku_id, region=row.region)
        result.at[idx, "unit_price_usd"] = row.consensus_price
    # Recover genuinely missing quantities only. A negative or finite conflicting quantity stays unresolved.
    missing = result.Units_Sold.str.strip().isin(["", "-"])
    implied = result.observed_revenue_usd / result.consensus_price
    price_agrees = (result.unit_price_usd - result.consensus_price).abs().le(0.02)
    supported = missing & price_agrees & implied.ge(0) & np.isfinite(implied) & (implied - implied.round()).abs().le(0.0001)
    for idx in result.index[supported]:
        row = result.loc[idx]
        value = float(round(implied.at[idx]))
        ledger.log("train", row.source_row, "missing_units_from_revenue", "Missing quantity reconstructed from revenue and corroborated regional price",
                   "corrected", "error", "Units_Sold", row.Units_Sold, value,
                   {"unit_price": row.consensus_price, "revenue": row.observed_revenue_usd,
                    "supporting_regions": int(row.support)}, confidence=0.95,
                   month=row.month, sku_id=row.sku_id, region=row.region)
        result.at[idx, "units_shipped_clean"] = value
    return result.drop(columns=["consensus_price", "support", "regions"])
