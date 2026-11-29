"""Explicitly approved, one-time production refit. No evaluation or activation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .challenger_features import _extra_at_snapshot, numeric_features
from .contracts import KEY, PipelineConfig
from .enrichment import history_interactions
from .forecast import baseline_forecast, submission, test_keys
from .ingest import read_inputs
from .model import constrained_prediction
from .objective_models import PARAMETERS, fit_fixed, load_objective_predictor, target_contract
from .prices import attach_forecast_prices, build_price_schedule
from .references import clean_events
from .storage import RunWriter, atomic_json, file_hash, resolve_run, validate_artifacts, write_json
from .training import TemporalExamples, feature_matrix, frame_hash

MODEL_ID = "TW15_PRODUCTION"
CUTOFF = "2026-10"
NUMERIC = numeric_features(["long", "group", "season"])






class ProductionExamples(TemporalExamples):
    """Separate admission boundary; development callers retain their original guard."""
    def __init__(self, frames, policy):
        assert policy["origin"] == CUTOFF
        super().__init__(frames)

    @staticmethod
    def cutoff(value):
        value = pd.Timestamp(value)
        if pd.isna(value) or value != value.to_period("M").to_timestamp() or value > pd.Timestamp(CUTOFF):
            raise ValueError("Production examples exceed the approved October 2026 boundary")
        return value

    def features_at(self, origin):
        original = super().features_at(origin)
        history, _, _ = self.at(origin)
        extras = _extra_at_snapshot(history, original[["month", "sku_id", "region", "family"]], origin)
        result = history_interactions(original).merge(extras.drop(columns="family"), on=KEY, validate="one_to_one")
        for group in ("family_region", "region"):
            denominator = result[f"{group}_observed_monthly_sum_12"]
            result[f"{group}_own_level_share"] = result.mean_12 / denominator.where(denominator.gt(0))
        return result








def production_forecast(model, features, history, master, keys):
    baseline = baseline_forecast(history, master, keys, CUTOFF, "B1").rename(
        columns={"month": "target_month", "point": "prediction"})
    forecast = constrained_prediction(model, features, baseline, master, MODEL_ID, NUMERIC).rename(
        columns={"target_month": "month", "prediction": "point"})
    forecast["forecast_basis"] = "approved_tweedie_production_refit_development_validation_only"
    forecast["assumptions_json"] = json.dumps({"origin": CUTOFF, "model": MODEL_ID,
        "features": "A_ALL history/calendar/static-master/long/group/season; no macro",
        "short_history": "B1 if fewer than 3 eligible months in trailing 12",
        "rounding": "half_up", "validation": "development_only"})
    return forecast






