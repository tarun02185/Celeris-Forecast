"""Predeclared M1F features derived only from saved origin inputs and macro prefixes."""
from hashlib import sha256

import numpy as np
import pandas as pd

from .contracts import months
from .ledger import Ledger
from .references import clean_macro
from .training import NUMERIC_FEATURES, development_cutoff, feature_dictionary

INDICATORS = {
    "ISM_Manufacturing_PMI": "pmi", "Auto_Production_YoY_Pct": "auto_yoy",
    "Vehicle_Inventory_Days": "inventory_days", "Raw_Material_Cost_Index": "materials",
    "New_Vehicle_Orders_Index": "orders", "Industrial_Util_Rate_Pct": "utilization",
    "Fuel_Price_Index": "fuel", "EV_Adoption_Index": "ev",
}
HISTORY_FEATURES = ["mean_3_minus_12", "mean_6_minus_12", "mean_3_minus_6",
    "mean_3_ratio_12", "mean_6_ratio_12", "cv_12", "positive_mean_12",
    "horizon_level_change", "zero_share_3_minus_12", "lag_1_minus_mean_12"]
MACRO_STATS = ["lag_1", "lag_3", "change_3", "hold_last", "age_months"]
MACRO_FEATURES = [f"macro_{name}_{stat}" for name in INDICATORS.values() for stat in MACRO_STATS]
ENRICHED_NUMERIC_FEATURES = NUMERIC_FEATURES + HISTORY_FEATURES + MACRO_FEATURES
FEATURE_POLICY = {
    "model_id": "M1F", "version": 1, "objective": "MAE; unchanged unit weights",
    "history": "Deterministic differences/ratios of saved origin-local summaries; missing and zero denominators stay unknown.",
    "macro_availability": "Measured month <= origin minus one month; assumed one-month release delay, no publication or revision vintages supplied.",
    "macro_quality": "Only observed quality state; provisional duplicate medians and uncertain scales excluded.",
    "macro_path": "Hold latest observed value across all 19 horizons if at most three months old at origin; otherwise unknown. Age remains explicit.",
    "macro_lags": "Exact calendar origin-1 and origin-3; change is origin-1 minus origin-4; gaps stay unknown.",
    "selection": "One fixed feature bundle, same M1 settings and nested cutoffs; no automatic promotion.",
    "distribution_shift_mode": "off",
}


class OriginEnrichment:
    def __init__(self, raw_macro):
        self.raw_macro = raw_macro.copy()
        self.dates = months(raw_macro.Date)
        self.cache = {}
        self.evidence = []

    def macro_at(self, origin):
        origin = development_cutoff(origin)
        if origin in self.cache:
            return self.cache[origin]
        cutoff = origin - pd.DateOffset(months=1)
        prefix = self.raw_macro.loc[self.dates.le(cutoff)].copy()
        source_hash = sha256(pd.util.hash_pandas_object(prefix, index=True).values.tobytes()).hexdigest()
        clean = clean_macro(prefix, Ledger(), cutoff) if len(prefix) else pd.DataFrame()
        result = {"origin_month": origin}
        for indicator, name in INDICATORS.items():
            if len(clean):
                selected = clean.loc[clean.indicator.eq(indicator) & clean.quality_state.eq("observed")]
                values = selected.set_index("month").clean_value.dropna().sort_index()
            else:
                values = pd.Series(dtype=float)
            latest = values.index.max() if len(values) else pd.NaT
            age = (origin.year - latest.year) * 12 + origin.month - latest.month if pd.notna(latest) else np.nan
            recent = values.get(origin - pd.DateOffset(months=1), np.nan)
            stats = {"lag_1": recent, "lag_3": values.get(origin - pd.DateOffset(months=3), np.nan),
                "change_3": recent - values.get(origin - pd.DateOffset(months=4), np.nan),
                "hold_last": float(values.iloc[-1]) if len(values) and age <= 3 else np.nan,
                "age_months": age}
            result.update({f"macro_{name}_{stat}": value for stat, value in stats.items()})
            self.evidence.append({"origin_month": origin, "indicator": indicator, "measured_month_cutoff": cutoff,
                "latest_observed_month": latest, "age_months": age, "observed_months": len(values),
                "source_prefix_rows": len(prefix), "source_prefix_sha256": source_hash,
                "hold_last_value": stats["hold_last"], "knowledge_policy": FEATURE_POLICY["macro_availability"]})
        self.cache[origin] = result
        return result

    def transform(self, rows):
        if rows.empty:
            result = rows.copy()
            for name in HISTORY_FEATURES + MACRO_FEATURES:
                result[name] = pd.Series(dtype=float)
            return result
        result = history_interactions(rows)
        macro = pd.DataFrame([self.macro_at(origin) for origin in sorted(result.origin_month.unique())])
        return result.merge(macro, on="origin_month", how="left", sort=False, validate="many_to_one")

    def provenance(self):
        return pd.DataFrame(self.evidence)


def history_interactions(rows):
    """Origin-local arithmetic shared with the approved macro-free production recipe."""
    if not rows.feature_cutoff.eq(rows.origin_month).all():
        raise ValueError("Enrichment requires origin-local features")
    result = rows.copy()
    for window in [3, 6]:
        result[f"mean_{window}_minus_12"] = result[f"mean_{window}"] - result.mean_12
        result[f"mean_{window}_ratio_12"] = result[f"mean_{window}"] / result.mean_12.where(result.mean_12.gt(0))
    result["mean_3_minus_6"] = result.mean_3 - result.mean_6
    result["cv_12"] = result.std_12 / result.mean_12.where(result.mean_12.gt(0))
    result["positive_mean_12"] = result.mean_12 * result.observed_count_12 / result.positive_count_12.where(result.positive_count_12.gt(0))
    result["horizon_level_change"] = result.mean_3_minus_12 * result.horizon / 12
    result["zero_share_3_minus_12"] = result.zero_share_3 - result.zero_share_12
    result["lag_1_minus_mean_12"] = result.lag_1 - result.mean_12
    return result


def enriched_dictionary():
    return feature_dictionary() + [
        {"name": name, "dtype": "float32", "source": "saved_origin_history" if name in HISTORY_FEATURES else "origin_macro_prefix",
         "missing_policy": "native NaN; never zero-filled", "policy_version": 1}
        for name in HISTORY_FEATURES + MACRO_FEATURES]
