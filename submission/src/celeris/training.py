"""Nested temporal examples. Features and labels have separate availability cutoffs."""
from hashlib import sha256
import logging

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END, prediction_keys, snapshot
from .contracts import KEY
from .features import horizon_features, origin_features

CATEGORICAL_FEATURES = ["sku_id", "region", "family", "channel", "customer_name", "size_class", "application"]
NUMERIC_FEATURES = (
    [f"lag_{lag}" for lag in (0, 1, 2, 5, 11)]
    + [f"{stat}_{window}" for window in (3, 6, 12)
       for stat in ("observed_count", "missing_count", "mean", "std", "zero_share")]
    + ["months_since_nonzero", "positive_count_12", "average_demand_interval_12", "nonzero_cv_squared_12",
       "horizon", "month_sin", "month_cos", "year_trend", "months_since_launch", "months_to_eol"]
)
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
LABEL_POLICY = "eligible_known_requests_or_trusted_shipment_proxy; unit_weights; unknowns_excluded"
LOGGER = logging.getLogger(__name__)


def development_cutoff(value):
    cutoff = pd.Timestamp(value)
    if cutoff.day != 1 or cutoff > DEVELOPMENT_END:
        raise ValueError("Development training cannot use locked April 2025+ labels")
    return cutoff


def model_features(history, master, keys, origin):
    result = horizon_features(origin_features(history, origin), keys, origin)
    result = result.merge(master[["sku_id", "size_class", "application", "launch_month", "eol_month"]],
                          on="sku_id", how="left", validate="many_to_one")
    result["year_trend"] = (result.month.dt.year - 2019) * 12 + result.month.dt.month - 1
    result["months_since_launch"] = (result.month.dt.year - result.launch_month.dt.year) * 12 + result.month.dt.month - result.launch_month.dt.month
    result["months_to_eol"] = (result.eol_month.dt.year - result.month.dt.year) * 12 + result.eol_month.dt.month - result.month.dt.month
    return result.drop(columns=["launch_month", "eol_month"])


def feature_matrix(rows, numeric_features=None):
    """Explicit allowlist keeps labels, provenance and future identities out of X."""
    numeric_features = NUMERIC_FEATURES if numeric_features is None else numeric_features
    result = rows[CATEGORICAL_FEATURES + numeric_features].copy()
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].fillna("__UNKNOWN__").astype(str)
    for column in numeric_features:
        result[column] = pd.to_numeric(result[column], errors="raise").astype("float32")
    if np.isinf(result[numeric_features].to_numpy()).any():
        raise ValueError("Infinite model feature")
    return result


def frame_hash(rows):
    return sha256(pd.util.hash_pandas_object(rows, index=False).values.tobytes()).hexdigest()


class TemporalExamples:
    cutoff = staticmethod(development_cutoff)

    def __init__(self, frames):
        self.frames = frames
        self.snapshots = {}
        self.expanded = {}

    def at(self, origin):
        origin = self.cutoff(origin).strftime("%Y-%m")
        if origin not in self.snapshots:
            self.snapshots[origin] = snapshot(self.frames, origin)
            LOGGER.info("Rebuilt training snapshot at %s: %s eligible labels", origin,
                        self.snapshots[origin][2]["eligible_labels"])
        return self.snapshots[origin]

    def features_at(self, origin):
        origin = self.cutoff(origin).strftime("%Y-%m")
        if origin not in self.expanded:
            history, master, _ = self.at(origin)
            self.expanded[origin] = model_features(history, master, prediction_keys(history, origin), origin)
        return self.expanded[origin]

    def labelled_at(self, origin, fit_cutoff):
        cutoff = self.cutoff(fit_cutoff)
        if pd.Timestamp(origin) >= cutoff:
            raise ValueError("Training origin must precede label cutoff")
        labels, _, _ = self.at(cutoff)
        labels = labels.loc[labels.training_eligible & labels.target_value.notna(), KEY + ["target_value", "target_basis"]]
        features = self.features_at(origin)
        result = features.loc[features.month.le(cutoff)].merge(labels, on=KEY, how="inner", validate="one_to_one")
        result = result.rename(columns={"month": "target_month"})
        result["fit_cutoff"] = cutoff
        result["sample_weight"] = 1.0
        if not result.target_value.ge(0).all() or not np.isfinite(result.target_value).all():
            raise ValueError("Training labels must be finite and nonnegative")
        return result

    def build(self, fit_cutoff):
        cutoff = self.cutoff(fit_cutoff)
        history, _, _ = self.at(cutoff)
        known = history.loc[history.training_eligible]
        if known.empty:
            return pd.DataFrame()
        # Calendar quarter ends, with at least three calendar months before the first origin.
        first = known.month.min() + pd.DateOffset(months=2)
        origins = [month for month in pd.date_range(first, cutoff - pd.DateOffset(months=1), freq="MS")
                   if month.month in (3, 6, 9, 12)]
        parts = [self.labelled_at(origin, cutoff) for origin in origins]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def provenance(self):
        return pd.DataFrame([self.snapshots[key][2] for key in sorted(self.snapshots)])


def feature_dictionary():
    return [{"name": name, "dtype": "categorical" if name in CATEGORICAL_FEATURES else "float32",
             "source": "static_supplied_master" if name in {"size_class", "application", "months_since_launch", "months_to_eol"}
             else "target_calendar" if name in {"horizon", "month_sin", "month_cos", "year_trend"}
             else "origin_available_history",
             "missing_policy": "__UNKNOWN__ category" if name in CATEGORICAL_FEATURES else "native NaN; never zero-filled"}
            for name in FEATURES]
