"""Shared lifecycle and short-history constraints for the retained models."""
import json
import logging
import time

import numpy as np
import pandas as pd

from .forecast import validate_lifecycle
from .training import (CATEGORICAL_FEATURES, FEATURES, LABEL_POLICY, TemporalExamples,
                       feature_dictionary, feature_matrix, frame_hash)

LOGGER = logging.getLogger(__name__)






def constrained_prediction(model, features, baseline, master, model_id="TW15_PRODUCTION", numeric_features=None):
    """Keep the full baseline population and apply the common lifecycle/fallback policy."""
    result = baseline.copy()
    result["model_id"] = model_id
    if model is None:
        result.loc[~result.fallback_reason.eq("inactive_lifecycle"), "fallback_reason"] = model_id.lower() + "_insufficient_temporal_support_b1"
        return result
    raw = model.predict(feature_matrix(features, numeric_features))
    if not np.isfinite(raw).all():
        raise ValueError("M1 emitted nonfinite predictions")
    values = features[["month", "sku_id", "region", "observed_count_12"]].copy()
    values["raw_prediction"] = raw
    values = values.rename(columns={"month": "target_month"})
    result = result.merge(values, on=["target_month", "sku_id", "region"], how="left", validate="one_to_one")
    supported = result.observed_count_12.fillna(0).ge(3)
    active = ~result.fallback_reason.eq("inactive_lifecycle")
    use_model = supported & active
    result.loc[use_model, "prediction"] = result.loc[use_model, "raw_prediction"].clip(lower=0)
    result.loc[use_model, "fallback_reason"] = None
    result.loc[~supported & active, "fallback_reason"] = model_id.lower() + "_short_history_b1"
    result["forecast_integer"] = np.floor(result.prediction + .5).astype("int64")
    result["forecast_basis"] = "development_candidate_unconstrained_demand"
    result["assumptions_json"] = json.dumps({"model": model_id, "features": "origin_history_calendar_static_master" if numeric_features is None else "origin_history_calendar_static_master_macro_prefix",
        "label_policy": LABEL_POLICY, "short_history": "B1 if fewer than 3 eligible months in trailing 12"})
    result["clipped"] = use_model & result.raw_prediction.lt(0)
    validate_lifecycle(result.rename(columns={"target_month": "month", "prediction": "point"}), master)
    return result.drop(columns=["observed_count_12"])


