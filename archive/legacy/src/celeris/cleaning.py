"""Deterministic, conservative cleaning; unresolved evidence stays visible."""
import numpy as np
import pandas as pd

from .contracts import KEY, RENAME, months, normalize_label, normalize_sku, numeric
from .repairs import repair_financials, repair_keys


def clean_master(raw, train, ledger):
    master = raw.rename(columns=RENAME).copy()
    if master.sku_id.duplicated().any():
        raise ValueError("Master SKU IDs must be unique")
    for family, group in master.groupby("family"):
        counts = group.business_unit.value_counts()
        if len(counts) <= 1:
            continue
        winner = counts.index[0]
        if counts.iloc[0] <= len(group) / 2:
            raise ValueError(f"Unresolved family/BU mapping: {family}")
        for idx in group.index[group.business_unit != winner]:
            sku = master.at[idx, "sku_id"]
            corroboration = train.loc[train.SKU_ID.map(normalize_sku).eq(sku), "Business_Unit"].value_counts()
            if corroboration.empty or corroboration.index[0] != winner:
                raise ValueError(f"No independent transaction support for master correction: {sku}")
            ledger.log("sku_master", idx + 1, "master_family_bu", "Family majority and SKU transactions agree",
                       "corrected", "error", "Business_Unit", master.at[idx, "business_unit"], winner,
                       {"family_votes": counts.to_dict(), "transaction_votes": corroboration.to_dict()}, sku_id=sku)
            master.at[idx, "business_unit"] = winner
    master["launch_month"] = months(master.Launch_Date)
    master["eol_month"] = months(master.EOL_Date)
    master["replaces_sku"] = master.Replaces_SKU.replace("", None)
    master["application"] = master.Powertrain_Application
    master["size_class"] = master.Size_Class
    master["lifecycle_status"] = master.Lifecycle_Status
    if master.launch_month.isna().any() or (master.eol_month < master.launch_month).any():
        raise ValueError("Invalid lifecycle dates")
    links = master.set_index("sku_id").replaces_sku.to_dict()
    for sku in links:
        seen, current = set(), sku
        while current is not None:
            if current in seen or current not in links:
                raise ValueError("Invalid or cyclic predecessor mapping")
            seen.add(current)
            current = links[current]
    return master[["sku_id", "family", "business_unit", "description", "size_class", "application",
                   "launch_month", "eol_month", "replaces_sku", "lifecycle_status"]]


def resolve_loads(raw, ledger):
    frame = raw.copy()
    frame["source_row"] = frame.index.to_numpy(dtype=int) + 1
    frame["loaded_at"] = pd.to_datetime(frame.Load_Timestamp, format="mixed", errors="coerce")
    # An invalid timestamp within a duplicate ID prevents choosing a defensible latest load.
    invalid_ids = set(frame.loc[frame.loaded_at.isna() | frame.Record_ID.eq(""), "Record_ID"])
    for idx in frame.index[frame.Record_ID.isin(invalid_ids)]:
        ledger.log("train", idx + 1, "invalid_load_identity", "Missing identity or unparseable load timestamp",
                   "quarantined", "error")
    frame = frame.loc[~frame.Record_ID.isin(invalid_ids)].copy()
    latest = frame.groupby("Record_ID").loaded_at.transform("max")
    old = frame.loaded_at < latest
    for row in frame.loc[old].itertuples():
        ledger.log("train", row.source_row, "older_record_load", "A later load of this Record_ID exists",
                   "superseded", "error", evidence={"record_id": row.Record_ID})
    frame = frame.loc[~old].copy()
    removed = []
    for _, group in frame.loc[frame.Record_ID.duplicated(False)].groupby("Record_ID"):
        identical = len(group[list(raw.columns)].drop_duplicates()) == 1
        discard = group.iloc[:-1] if identical else group
        for row in discard.itertuples():
            ledger.log("train", row.source_row, "latest_load_tie", "Identical latest tie" if identical else "Conflicting latest tie",
                       "superseded" if identical else "quarantined", "error")
        removed.extend(discard.index)
    return frame.drop(index=removed)


def clean_history(raw, master, ledger, config):
    frame = resolve_loads(raw, ledger)
    frame["month"] = months(frame.Date)
    frame["sku_id"] = frame.SKU_ID.map(normalize_sku)
    frame["region"] = frame.Region.map(lambda v: normalize_label(v, "region"))
    frame["channel"] = frame.Sales_Channel.map(lambda v: normalize_label(v, "channel"))
    frame["customer_name"] = frame.Customer_Name.str.strip()
    frame = repair_keys(frame, raw, ledger, config)
    for old, new in [("Date", "month"), ("SKU_ID", "sku_id"), ("Region", "region"), ("Sales_Channel", "channel"), ("Customer_Name", "customer_name")]:
        rendered = frame[new].dt.strftime("%Y-%m") if new == "month" else frame[new]
        changed = rendered.notna() & frame[old].ne(rendered)
        if new == "month":
            changed &= months(frame.Date).eq(frame.month)  # Corroborated year repairs have their own rule.
        for idx in frame.index[changed]:
            ledger.log("train", frame.at[idx, "source_row"], "normalize_" + new,
                       "Explicit format or allowlisted alias", "corrected", "error", old,
                       frame.at[idx, old], rendered.at[idx])
    valid = (frame.month.between(pd.Timestamp(config.history_start), pd.Timestamp(config.cutoff_month))
             & frame.sku_id.isin(master.sku_id) & frame.region.notna() & frame.channel.notna())
    for row in frame.loc[~valid].itertuples():
        ledger.log("train", row.source_row, "unresolved_key", "Invalid date, region, channel or SKU; no speculative key repair",
                   "quarantined", "error", evidence={"date": row.Date, "sku": row.SKU_ID, "region": row.Region})
    frame = frame.loc[valid].copy()
    for field, expected in [("Year", frame.month.dt.year), ("Month", frame.month.dt.month)]:
        for idx in frame.index[pd.to_numeric(frame[field], errors="coerce").ne(expected)]:
            ledger.log("train", frame.at[idx, "source_row"], "calendar_derivation", "Valid Date is authoritative",
                       "corrected", "error", field, frame.at[idx, field], int(expected.at[idx]))
    collisions = frame.duplicated(KEY, keep=False)
    for row in frame.loc[collisions].itertuples():
        ledger.log("train", row.source_row, "business_key_collision", "Distinct records share a monthly key; additive evidence not established",
                   "quarantined", "uncertain", month=row.month, sku_id=row.sku_id, region=row.region)
    # Keep one null placeholder for a conflicting key; never choose its quantity or identity.
    collision_keys = frame.loc[collisions, KEY].drop_duplicates()
    frame = frame.loc[~collisions].copy()
    frame = frame.merge(master, on="sku_id", validate="many_to_one")
    for raw_field, clean_field in [("Product_Family", "family"), ("Business_Unit", "business_unit"), ("SKU_Description", "description")]:
        for idx in frame.index[frame[raw_field].ne(frame[clean_field])]:
            ledger.log("train", frame.at[idx, "source_row"], "master_dimension", "Use audited master dimension",
                       "corrected", "error", raw_field, frame.at[idx, raw_field], frame.at[idx, clean_field])
    for raw_field, clean_field in [("Units_Sold", "units_shipped_clean"), ("Unit_Price_USD", "unit_price_usd"), ("Revenue_USD", "observed_revenue_usd")]:
        parsed = numeric(frame[raw_field])
        invalid = parsed.isna() | parsed.lt(0)
        frame[clean_field] = parsed.mask(invalid)
        for idx in frame.index[invalid]:
            ledger.log("train", frame.at[idx, "source_row"], "invalid_" + clean_field,
                       "Missing, malformed or negative value retained in raw evidence; analytical value unknown",
                       "retained", "uncertain", raw_field, frame.at[idx, raw_field], None,
                       month=frame.at[idx, "month"], sku_id=frame.at[idx, "sku_id"], region=frame.at[idx, "region"])
    frame = repair_financials(frame, ledger)
    frame["reconciled_revenue_usd"] = frame.units_shipped_clean * frame.unit_price_usd
    tolerance = np.maximum(0.02, 0.0001 * frame.observed_revenue_usd.abs())
    mismatch = (frame.reconciled_revenue_usd - frame.observed_revenue_usd).abs() > tolerance
    # Cross-region consensus is evidence, not an automatic unit/currency conversion.
    price_group = frame.groupby(["month", "sku_id"]).unit_price_usd
    consensus = price_group.transform("median")
    price_conflict = price_group.transform("count").ge(3) & (frame.unit_price_usd - consensus).abs().gt(0.02)
    frame["quantity_uncertain"] = mismatch | price_conflict
    for idx in frame.index[frame.quantity_uncertain]:
        ledger.log("train", frame.at[idx, "source_row"], "financial_reconciliation",
                   "Units, revenue or cross-region price disagree; exclude shipment proxy pending investigation",
                   evidence={"units": frame.at[idx, "units_shipped_clean"], "price": frame.at[idx, "unit_price_usd"],
                             "observed_revenue": frame.at[idx, "observed_revenue_usd"], "price_median": consensus.at[idx]},
                   month=frame.at[idx, "month"], sku_id=frame.at[idx, "sku_id"], region=frame.at[idx, "region"])
    frame["observation_state"] = np.where(frame.units_shipped_clean.notna(), "observed", "target_missing")
    inactive = (frame.month < frame.launch_month) | (frame.eol_month.notna() & (frame.month > frame.eol_month))
    frame.loc[inactive, "observation_state"] = "inactive"
    for row in frame.loc[inactive].itertuples():
        ledger.log("train", row.source_row, "lifecycle_conflict", "Historical row outside master lifecycle; retained but excluded from training",
                   month=row.month, sku_id=row.sku_id, region=row.region)
    lineage = frame[KEY + ["source_row"]].copy()
    lineage["source_file_id"] = "train"
    lineage["contribution_role"] = "canonical_observation"
    keep = KEY + ["family", "business_unit", "customer_name", "channel", "units_shipped_clean", "observed_revenue_usd",
                  "reconciled_revenue_usd", "unit_price_usd", "quantity_uncertain", "observation_state"]
    result = frame[keep]
    if len(collision_keys):
        collision_keys["observation_state"] = "quarantined"
        result = pd.concat([result, collision_keys], ignore_index=True)
    # Only existing commercial relationships, only from their first observed month.
    grids = []
    for (sku, region), group in result.groupby(["sku_id", "region"]):
        grids.append(pd.DataFrame({"month": pd.date_range(group.month.min(), config.cutoff_month, freq="MS"),
                                   "sku_id": sku, "region": region}))
    calendar = pd.concat(grids, ignore_index=True)
    result = calendar.merge(result.drop(columns=["family", "business_unit"]), on=KEY, how="left", validate="one_to_one")
    result = result.merge(master[["sku_id", "family", "business_unit", "launch_month", "eol_month"]], on="sku_id", validate="many_to_one")
    result["observation_state"] = result.observation_state.fillna("row_missing")
    inactive = (result.month < result.launch_month) | (result.eol_month.notna() & (result.month > result.eol_month))
    result.loc[inactive & result.observation_state.eq("row_missing"), "observation_state"] = "inactive"
    return result.drop(columns=["launch_month", "eol_month"]), lineage
