"""Additional development features; never mutate the frozen M1 feature implementation."""
import numpy as np
import pandas as pd

from .enrichment import HISTORY_FEATURES, MACRO_FEATURES, OriginEnrichment
from .training import NUMERIC_FEATURES, TemporalExamples, development_cutoff

LONG = ["lag_17", "lag_23"] + [f"{stat}_{w}" for w in (18, 24)
    for stat in ("observed_count", "missing_count", "mean", "std", "zero_share", "slope")]
GROUP = [f"{g}_{s}" for g in ("family_region", "region")
    for s in ("observed_monthly_sum_12", "known_fraction_12", "series_count", "own_level_share")]
SEASON = ["season_mean", "season_std", "season_count", "season_last", "season_age"]
GROUPS = {"long": LONG, "group": GROUP, "season": SEASON, "macro": MACRO_FEATURES}
BASE = NUMERIC_FEATURES + HISTORY_FEATURES
ALL_NUMERIC = BASE + LONG + GROUP + SEASON + MACRO_FEATURES
JOIN = ["origin_month", "target_month", "sku_id", "region"]


def numeric_features(groups):
    return BASE + [name for group in groups for name in GROUPS[group]]


def extra_at(history, keys, origin):
    """History is an as-of snapshot. Aggregates describe observed components only."""
    origin = development_cutoff(origin)
    return _extra_at_snapshot(history, keys, origin)


def _extra_at_snapshot(history, keys, origin):
    """Shared arithmetic; callers must enforce their declared admission cutoff."""
    origin = pd.Timestamp(origin)
    history = history.loc[history.month.le(origin)].copy()
    if history.duplicated(["month", "sku_id", "region"]).any():
        raise ValueError("Duplicate historical feature keys")
    history["known_value"] = history.target_value.where(history.training_eligible)
    series_rows, seasonal_rows = [], []
    for (sku, region), part in history.groupby(["sku_id", "region"], sort=True):
        values = part.set_index("month").known_value.sort_index()
        row = {"sku_id": sku, "region": region}
        for lag in (17, 23):
            row[f"lag_{lag}"] = values.get(origin - pd.DateOffset(months=lag), np.nan)
        for w in (18, 24):
            selected = values.reindex(pd.date_range(origin - pd.DateOffset(months=w-1), origin, freq="MS"))
            known = selected.dropna()
            row.update({f"observed_count_{w}": len(known), f"missing_count_{w}": w-len(known),
                f"mean_{w}": known.mean(), f"std_{w}": known.std(ddof=0),
                f"zero_share_{w}": known.eq(0).mean() if len(known) else np.nan})
            x = np.arange(w)[selected.notna().to_numpy()]
            row[f"slope_{w}"] = float(np.polyfit(x, known.to_numpy(), 1)[0]) if len(known) >= 6 else np.nan
        series_rows.append(row)
        for month in range(1, 13):
            known = values.loc[values.index.month == month].dropna()
            last = known.index[-1] if len(known) else None
            seasonal_rows.append({"sku_id": sku, "region": region, "calendar_month": month,
                "season_mean": known.mean(), "season_std": known.std(ddof=0), "season_count": len(known),
                "season_last": known.iloc[-1] if len(known) else np.nan,
                "season_age": (origin.year-last.year)*12+origin.month-last.month if last is not None else np.nan})
    result = keys.copy()
    result["calendar_month"] = result.month.dt.month
    result = result.merge(pd.DataFrame(series_rows), on=["sku_id", "region"], how="left", validate="many_to_one")
    result = result.merge(pd.DataFrame(seasonal_rows), on=["sku_id", "region", "calendar_month"], how="left", validate="many_to_one")
    # Freeze group membership at origin, not at future delivery-month assignments.
    members = keys[["sku_id", "region", "family"]].drop_duplicates()
    if members.duplicated(["sku_id", "region"]).any():
        raise ValueError("Ambiguous origin group membership")
    recent = history.loc[history.month.gt(origin-pd.DateOffset(months=12)),
                         ["month", "sku_id", "region", "known_value"]].merge(members, on=["sku_id", "region"], validate="many_to_one")
    for name, cols in (("family_region", ["family", "region"]), ("region", ["region"])):
        sizes = members.groupby(cols, dropna=False).size().rename(f"{name}_series_count")
        counts = recent.groupby(cols, dropna=False).known_value.count().rename("known")
        monthly = recent.groupby(cols+["month"], dropna=False).known_value.sum(min_count=1)
        totals = monthly.groupby(level=list(range(len(cols)))).mean().rename(f"{name}_observed_monthly_sum_12")
        table = pd.concat([sizes, counts, totals], axis=1).reset_index()
        table[f"{name}_known_fraction_12"] = table.known.fillna(0)/(12*table[f"{name}_series_count"])
        result = result.merge(table.drop(columns="known"), on=cols, how="left", validate="many_to_one")
    return result.drop(columns="calendar_month")


class ChallengerFeatures:
    def __init__(self, frames):
        self.builder = TemporalExamples(frames)
        self.enrichment = OriginEnrichment(frames["macro_indicators"])
        self.cache = {}

    def at(self, origin):
        origin = development_cutoff(origin)
        if origin not in self.cache:
            original = self.builder.features_at(origin)
            history, _, _ = self.builder.at(origin)
            extras = extra_at(history, original[["month", "sku_id", "region", "family"]], origin)
            extras = extras.drop(columns="family")
            result = self.enrichment.transform(original).merge(extras, on=["month", "sku_id", "region"], validate="one_to_one")
            for group in ("family_region", "region"):
                denominator = result[f"{group}_observed_monthly_sum_12"]
                result[f"{group}_own_level_share"] = result.mean_12/denominator.where(denominator.gt(0))
            self.cache[origin] = result.rename(columns={"month": "target_month"})
        return self.cache[origin]

    def transform(self, rows):
        """Check rebuilt original inputs before adding columns to saved nested examples."""
        parts = []
        for origin, saved in rows.groupby("origin_month", sort=False):
            full = self.at(origin)
            probe = saved[JOIN].merge(full, on=JOIN, how="left", validate="one_to_one", indicator=True)
            if not probe._merge.eq("both").all():
                raise ValueError("Missing rebuilt feature keys")
            from .training import feature_matrix
            pd.testing.assert_frame_equal(feature_matrix(saved).reset_index(drop=True),
                                          feature_matrix(probe).reset_index(drop=True))
            new = [name for name in ALL_NUMERIC if name not in saved]
            part = saved.merge(full[JOIN+new], on=JOIN, how="left", validate="one_to_one")
            part.index = saved.index
            parts.append(part)
        return pd.concat(parts).sort_index() if parts else rows.copy()
