from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from .cleaning import clean_history, clean_master
from .contracts import KEY, PipelineConfig
from .forecast import baseline_forecast, submission, test_keys, validate_lifecycle, validate_submission
from .ingest import raw_records, read_inputs
from .ledger import Ledger
from .prices import attach_forecast_prices, build_price_schedule
from .references import clean_events, clean_inventory, clean_macro, event_exposure, recover_targets
from .storage import RunWriter, file_hash, resolve_run, validate_artifacts, write_json


LIMITATIONS = [
    "Provisional CPU baseline submission; candidate evaluation does not automatically promote a champion.",
    "Unresolved keys, unit/currency errors and monthly collisions are excluded conservatively.",
    "Mixed macro scales remain unknown; duplicate month medians are provisional, not verified truth.",
    "Shipment proxies are not independently verified unconstrained demand.",
    "No launch-ramp, cannibalization or calibrated uncertainty yet.",
    "Forecast sales value uses estimated prices and approximate supplied future annual changes.",
    "Development snapshots respect load timestamps; reference publication vintages remain assumptions.",
]




def validate_run(output, run_id=None):
    path, manifest = resolve_run(output, run_id)
    validate_artifacts(path, manifest)
    return validate_saved_contract(path, manifest)


def validate_saved_contract(path, manifest):
    """Validate saved forecast semantics without decoding historical target tables."""
    keys = pd.read_parquet(path / "test_key.parquet")
    exported = pd.read_csv(path / "submission.csv", keep_default_na=False)
    validate_submission(exported, keys)
    forecast = pd.read_parquet(path / "forecast.parquet")
    expected = submission(forecast, keys)
    if not np.array_equal(exported.to_numpy(), expected.to_numpy()):
        raise ValueError("Submission values do not match saved forecast")
    points = forecast.point.to_numpy(dtype=float)
    if not (np.isfinite(points).all() and (points >= 0).all()
            and np.array_equal(np.floor(points + 0.5), forecast.forecast_integer.to_numpy())):
        raise ValueError("Saved forecast points must be finite, nonnegative and rounded half up")
    master = pd.read_parquet(path / "dim_sku.parquet")
    if master.sku_id.duplicated().any() or not forecast.sku_id.isin(master.sku_id).all():
        raise ValueError("Saved forecast lifecycle membership is incomplete or ambiguous")
    if len(keys) != manifest["config"]["expected_test_rows"]:
        raise ValueError("Saved test population differs from configured row count")
    validate_lifecycle(forecast, master)
    return {"run_id": manifest["run_id"], "status": "valid", "submission_rows": len(keys), "artifacts": len(manifest["artifacts"])}
