"""Read-only verification of completed experimental bundles and saved inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .challenger_models import load_predictor
from .challengers import KEYS, blend_predictions, load_protocol, select_challenger
from .storage import file_hash, validate_artifacts
from .training import feature_matrix


def verify_challengers(path):
    path = Path(path).resolve()
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("kind") != "development_challengers" or manifest.get("status") != "complete" or manifest.get("activation") != "none":
        raise ValueError("Not a completed inactive challenger bundle")
    validate_artifacts(path, manifest)
    artifacts = {item["artifact_kind"]: item for item in manifest["artifacts"]}
    if len(artifacts) != len(manifest["artifacts"]):
        raise ValueError("Duplicate registered artifact")
    registered = {item["relative_path"] for item in manifest["artifacts"]}
    if registered != {p.name for p in path.iterdir() if p.is_file() and p.name != "manifest.json"}:
        raise ValueError("Unregistered or missing bundle payload")
    def table(name):
        return pd.read_parquet(path/artifacts[name]["relative_path"]).drop(columns="run_id", errors="ignore")
    policy = load_protocol(path/"protocol.json")
    predictions = table("predictions")
    summary = json.loads((path/"summary.json").read_text())
    fits = json.loads((path/"fits.json").read_text())
    probes = {origin: table(f"features_{origin.replace('-', '_')}_prediction") for origin in policy["development_origins"]}
    features = pd.concat([p[["origin_month", "feature_cutoff", "sku_id", "region", "observed_count_12", "positive_count_12"]].drop_duplicates() for p in probes.values()])
    selected, pooled, folds, gates = select_challenger(predictions, features, policy)
    if summary["selected_challenger"] != selected:
        raise ValueError("Saved selection does not match fixed gates")
    expected_gates = pd.read_csv(path/"selection_gates.csv")
    pd.testing.assert_frame_equal(gates, expected_gates, check_dtype=False, rtol=1e-9, atol=1e-9)
    for name, calculated in (("pooled_metrics", pooled), ("fold_metrics", folds)):
        saved = pd.read_csv(path/f"{name}.csv")
        if "origin_month" in saved:
            saved["origin_month"] = pd.to_datetime(saved.origin_month)
        for column in calculated:
            if calculated[column].isna().all():
                calculated[column] = np.nan
        pd.testing.assert_frame_equal(calculated, saved[calculated.columns], check_dtype=False, rtol=1e-9, atol=1e-9)
    for fit in fits:
        predictor = load_predictor(path, fit["stem"])
        probe = probes[fit["origin_month"]]
        probe = probe.loc[probe.horizon.between(fit["low"], fit["high"])].copy()
        raw = predictor.predict(feature_matrix(probe, predictor.numeric))
        evidence = probe[["origin_month", "month", "sku_id", "region", "observed_count_12"]].rename(columns={"month": "target_month"})
        evidence["raw"] = raw
        baseline = predictions.loc[predictions.model_id.eq("B1"), KEYS+["prediction", "fallback_reason"]]
        expected = evidence.merge(baseline, on=KEYS, validate="one_to_one")
        use_model = expected.observed_count_12.fillna(0).ge(3) & ~expected.fallback_reason.eq("inactive_lifecycle")
        expected.loc[use_model, "prediction"] = expected.loc[use_model, "raw"].clip(lower=0)
        actual = predictions.loc[predictions.model_id.eq(fit["model_id"]), KEYS+["prediction"]]
        compared = expected.merge(actual, on=KEYS, validate="one_to_one", suffixes=("_expected", "_saved"))
        if len(compared) != len(probe) or not np.allclose(compared.prediction_expected, compared.prediction_saved, rtol=0, atol=1e-9):
            raise ValueError("Saved model does not reproduce full outer predictions")
    for weight in policy["ensemble"]["ml_weights"]:
        name = f"C_{int(weight*100)}"
        expected = blend_predictions(predictions.loc[predictions.model_id.eq("B2")],
            predictions.loc[predictions.model_id.eq(summary["blend_ml_source"])], weight, name)
        actual = predictions.loc[predictions.model_id.eq(name)].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected[KEYS+["prediction", "forecast_integer"]], actual[KEYS+["prediction", "forecast_integer"]])
    return {"status": "valid", "bundle_id": manifest["run_id"], "files": len(artifacts),
        "prediction_rows": len(predictions), "models": sorted(predictions.model_id.unique()),
        "reloaded_models": len(fits), "selected_challenger": selected, "activation": "none",
        "manifest_sha256": file_hash(path/"manifest.json")}
