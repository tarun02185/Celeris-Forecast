"""Origin-local features on calendar windows, with unknowns distinct from zeros."""
import numpy as np
import pandas as pd


def origin_features(history, origin):
    cutoff = pd.Timestamp(origin)
    rows = []
    for (sku, region), group in history.loc[history.month.le(cutoff)].groupby(["sku_id", "region"], sort=True):
        values = group.set_index("month").target_value.where(group.set_index("month").training_eligible)
        row = {"origin_month": cutoff, "sku_id": sku, "region": region}
        for lag in [0, 1, 2, 5, 11]:
            row[f"lag_{lag}"] = values.get(cutoff - pd.DateOffset(months=lag), np.nan)
        for window in [3, 6, 12]:
            calendar = pd.date_range(cutoff - pd.DateOffset(months=window - 1), cutoff, freq="MS")
            selected = values.reindex(calendar)
            known = selected.dropna()
            row[f"observed_count_{window}"] = len(known)
            row[f"missing_count_{window}"] = int(selected.isna().sum())
            row[f"mean_{window}"] = float(known.mean()) if len(known) else np.nan
            row[f"std_{window}"] = float(known.std(ddof=0)) if len(known) else np.nan
            row[f"zero_share_{window}"] = float(known.eq(0).mean()) if len(known) else np.nan
        positive = values.loc[values.gt(0)]
        last = positive.index.max() if len(positive) else None
        row["months_since_nonzero"] = (cutoff.year - last.year) * 12 + cutoff.month - last.month if last is not None else np.nan
        recent = values.loc[values.index > cutoff - pd.DateOffset(months=12)].dropna()
        nonzero = recent.loc[recent.gt(0)]
        row["positive_count_12"] = len(nonzero)
        row["average_demand_interval_12"] = len(recent) / len(nonzero) if len(nonzero) else np.nan
        row["nonzero_cv_squared_12"] = float((nonzero.std(ddof=0) / nonzero.mean()) ** 2) if len(nonzero) else np.nan
        row["feature_cutoff"] = cutoff
        rows.append(row)
    return pd.DataFrame(rows)


def horizon_features(features, keys, origin):
    cutoff = pd.Timestamp(origin)
    result = keys.merge(features, on=["sku_id", "region"], how="left", validate="many_to_one")
    result["horizon"] = (result.month.dt.year - cutoff.year) * 12 + result.month.dt.month - cutoff.month
    if not result.horizon.between(1, 19).all():
        raise ValueError("Only the frozen 19-month horizon is supported")
    result["month_sin"] = np.sin(2 * np.pi * result.month.dt.month / 12)
    result["month_cos"] = np.cos(2 * np.pi * result.month.dt.month / 12)
    return result
