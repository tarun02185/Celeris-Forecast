import json
import numpy as np
import pandas as pd

from .contracts import CHANNELS, KEY, REGIONS, RENAME, SUBMISSION_COLUMNS, months


def test_keys(raw, master, config):
    frame = raw.rename(columns=RENAME).copy()
    frame["month"] = months(frame.month)
    frame["test_row_index"] = np.arange(len(frame))
    expected_months = pd.date_range(pd.Timestamp(config.cutoff_month) + pd.offsets.MonthBegin(1), config.forecast_end, freq="MS")
    if len(frame) != config.expected_test_rows or frame.duplicated(KEY).any() or not frame.sku_id.isin(master.sku_id).all():
        raise ValueError("Invalid test row count, duplicate key or unknown SKU")
    if frame.isna().any().any() or (frame.select_dtypes("object") == "").any().any() or set(frame.month) != set(expected_months):
        raise ValueError("Incomplete test keys or unexpected forecast months")
    if not frame.region.isin(REGIONS).all() or not frame.channel.isin(CHANNELS).all():
        raise ValueError("Unknown test region or channel")
    return frame.drop(columns=["Year", "Month"])


def baseline_forecast(observations, master, keys, cutoff, model="B1"):
    origin = pd.Timestamp(cutoff)
    history = observations.loc[observations.month.le(origin) & observations.training_eligible].sort_values("month")
    recent = history.loc[history.month > origin - pd.DateOffset(months=12)]
    means = recent.groupby(["sku_id", "region"]).target_value.mean().to_dict()
    seasonal = history.assign(calendar_month=history.month.dt.month).drop_duplicates(["sku_id", "region", "calendar_month"], keep="last")
    seasons = seasonal.set_index(["sku_id", "region", "calendar_month"]).target_value.to_dict()
    metadata = master.set_index("sku_id").to_dict("index")
    # Equal weight to comparable series, rather than over-weighting dense histories.
    peers = recent.groupby(["sku_id", "region", "family"]).target_value.mean().reset_index()
    peers = peers.merge(master[["sku_id", "application", "size_class", "launch_month", "eol_month"]], on="sku_id")
    records = []
    for row in keys.itertuples():
        info = metadata[row.sku_id]
        fallback = None
        value = seasons.get((row.sku_id, row.region, row.month.month)) if model == "B1" else None
        if value is None:
            value = means.get((row.sku_id, row.region))
            fallback = "recent_12_month_mean" if model == "B1" else None
        if value is None:
            predecessor = info["replaces_sku"]
            value = means.get((predecessor, row.region))
            fallback = "predecessor_recent_mean" if value is not None else None
        if value is None:
            compatible = peers.loc[(peers.family == info["family"]) & (peers.region == row.region)
                                   & (peers.application == info["application"]) & (peers.size_class == info["size_class"])
                                   & (peers.launch_month <= row.month) & (peers.eol_month.isna() | (peers.eol_month >= row.month))]
            value = compatible.target_value.mean() if len(compatible) else 0.0
            fallback = "comparable_family_region_mean" if len(compatible) else "no_supported_comparable_zero"
        if row.month < info["launch_month"] or (pd.notna(info["eol_month"]) and row.month > info["eol_month"]):
            value, fallback = 0.0, "inactive_lifecycle"
        records.append({"test_row_index": row.test_row_index, "month": row.month, "sku_id": row.sku_id, "region": row.region,
                        "model_id": model, "point": float(value), "forecast_integer": int(np.floor(value + 0.5)),
                        "forecast_basis": "provisional_unconstrained_demand_baseline", "fallback_reason": fallback,
                        "interval_method": None, "assumptions_json": json.dumps({"origin": cutoff, "rounding": "half_up",
                         "label_policy": "known_requests_else_trusted_shipment_proxy", "launch_ramp": "not_yet_estimated"})})
    return pd.DataFrame(records)


def submission(forecast, keys):
    if len(forecast) != len(keys) or forecast.duplicated(KEY).any() or forecast.test_row_index.duplicated().any():
        raise ValueError("Forecast must have exactly one row per test key")
    ordered = keys[["test_row_index"] + KEY].merge(forecast[["test_row_index"] + KEY + ["forecast_integer"]],
                on=["test_row_index"] + KEY, how="left", validate="one_to_one").sort_values("test_row_index")
    result = ordered[KEY + ["forecast_integer"]].rename(columns=dict(zip(KEY + ["forecast_integer"], SUBMISSION_COLUMNS)))
    result["Date"] = result.Date.dt.strftime("%Y-%m")
    validate_submission(result, keys)
    return result


def validate_lifecycle(forecast, master):
    joined = forecast.merge(master[["sku_id", "launch_month", "eol_month"]], on="sku_id", validate="many_to_one")
    inactive = (joined.month < joined.launch_month) | (joined.eol_month.notna() & (joined.month > joined.eol_month))
    if not joined.loc[inactive, ["point", "forecast_integer"]].eq(0).all().all():
        raise ValueError("Nonzero forecast outside lifecycle")


def validate_submission(frame, keys):
    if list(frame.columns) != SUBMISSION_COLUMNS or len(frame) != len(keys) or frame.isna().any().any():
        raise ValueError("Submission schema, count or null check failed")
    expected = keys.sort_values("test_row_index")[KEY].copy()
    expected["month"] = expected.month.dt.strftime("%Y-%m")
    if not np.array_equal(frame[SUBMISSION_COLUMNS[:3]].to_numpy(), expected.to_numpy()):
        raise ValueError("Submission keys/order do not match test")
    values = frame.Units_Sold_Forecast.to_numpy(dtype=float)
    if not (np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all()):
        raise ValueError("Forecasts must be finite non-negative integers")
