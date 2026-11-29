import json
import shutil

import pandas as pd
import pytest

from celeris.pipeline import validate_run
from celeris.storage import file_hash, write_json
from test_pipeline_api import tiny_run


@pytest.mark.parametrize("change,message", [
    ("csv", "Submission values"),
    ("rounding", "rounded half up"),
    ("negative", "finite, nonnegative"),
    ("infinite", "finite, nonnegative"),
    ("missing_master", "lifecycle membership"),
    ("duplicate_master", "lifecycle membership"),
    ("count", "configured row count"),
])
def test_valid_hashes_cannot_hide_inconsistent_saved_contract(tiny_run, tmp_path, change, message):
    _, original, _, _, _ = tiny_run
    run = tmp_path / "runs" / original.name
    shutil.copytree(original, run)
    manifest = json.loads((run / "manifest.json").read_text())
    if change == "csv":
        frame = pd.read_csv(run / "submission.csv")
        frame.loc[0, "Units_Sold_Forecast"] += 1
        frame.to_csv(run / "submission.csv", index=False)
    elif change in {"rounding", "negative", "infinite"}:
        frame = pd.read_parquet(run / "forecast.parquet")
        frame.loc[0, "point"] = {"rounding": 1.5, "negative": -0.1, "infinite": float("inf")}[change]
        frame.to_parquet(run / "forecast.parquet", index=False)
    elif change in {"missing_master", "duplicate_master"}:
        frame = pd.read_parquet(run / "dim_sku.parquet")
        frame = frame.iloc[:0] if change == "missing_master" else pd.concat([frame, frame])
        frame.to_parquet(run / "dim_sku.parquet", index=False)
    else:
        manifest["config"]["expected_test_rows"] += 1
    # Rehash deliberately: this checks semantic consistency beyond file integrity.
    for artifact in manifest["artifacts"]:
        artifact["sha256"] = file_hash(run / artifact["relative_path"])
    write_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match=message):
        validate_run(tmp_path, run.name)
