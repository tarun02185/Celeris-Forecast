"""Verified immutable experiment evidence; no fitting or activation in read paths."""
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from .backtest import aggregate_metrics
from .diagnostics import KEYS, SHARED, attach_cohorts
from .storage import file_hash, resolve_run, validate_artifacts, write_json

KINDS = {"challengers": "development_challengers", "objective_experiments": "objective_specialization_v2"}
GROUPS = ("overall", "horizon", "horizon_band", "family", "region", "demand_pattern")


def bundle_path(output, kind, identity):
    if kind not in KINDS or not re.fullmatch(r"[a-zA-Z0-9_-]+", identity):
        raise ValueError("Invalid experiment identity")
    return Path(output).resolve() / kind / identity


def register_experiment(output, kind, identity):
    """Explicit offline verification produces a new receipt; never rewrites evidence."""
    path = bundle_path(output, kind, identity)
    if kind == "challengers":
        from .challenger_review import verify_challengers
        verification = verify_challengers(path)
    else:
        from .objective_review import verify_objectives
        verification = verify_objectives(path, output)
    destination = Path(output).resolve() / "experiment_reviews" / f"{kind}__{identity}.json"
    receipt = {"schema_version": 1, "kind": kind, "bundle_id": identity,
        "manifest_sha256": file_hash(path / "manifest.json"), "verification": verification,
        "verified_utc": datetime.now(timezone.utc).isoformat(), "activation": "none"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        saved = json.loads(destination.read_text(encoding="utf-8"))
        if saved["manifest_sha256"] != receipt["manifest_sha256"]:
            raise ValueError("Registered experiment changed")
        return destination
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    return destination


def inventory(output):
    bundles, unavailable = [], []
    for path in sorted((Path(output) / "experiment_reviews").glob("*.json")):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
            kind, identity = receipt["kind"], receipt["bundle_id"]
            bundle = bundle_path(output, kind, identity)
            if (file_hash(bundle / "manifest.json") != receipt["manifest_sha256"]
                    or receipt["verification"]["status"] != "valid" or receipt["activation"] != "none"
                    or receipt["verification"].get("manifest_sha256") != receipt["manifest_sha256"]):
                raise ValueError("Verification identity differs")
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            bundles.append({"kind": kind, "bundle_id": identity, "manifest_sha256": receipt["manifest_sha256"],
                "source_run_id": manifest["source_run_id"], "verified_utc": receipt["verified_utc"],
                "label": "Objective and specialization experiments" if kind == "objective_experiments" else "Original 14-candidate experiments"})
        except (OSError, ValueError, KeyError, TypeError) as error:
            unavailable.append({"receipt": path.name, "reason": str(error)})
    return {"bundles": bundles, "unavailable": unavailable, "activation": "none"}


def _validated(output, kind, identity, digest):
    path = bundle_path(output, kind, identity)
    receipt_path = Path(output) / "experiment_reviews" / f"{kind}__{identity}.json"
    if not receipt_path.is_file():
        raise FileNotFoundError("Experiment has not been independently verified and registered")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("schema_version") != 1 or receipt["kind"] != kind or receipt["bundle_id"] != identity
            or receipt["manifest_sha256"] != digest or file_hash(path / "manifest.json") != digest
            or receipt["verification"].get("status") != "valid" or receipt.get("activation") != "none"
            or receipt["verification"].get("manifest_sha256") != digest):
        raise ValueError("Experiment manifest pin or verification differs")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != KINDS[kind] or manifest.get("status") != "complete" or manifest.get("activation") != "none":
        raise ValueError("Unsupported experiment schema or status")
    validate_artifacts(path, manifest)
    return path, manifest


@lru_cache(maxsize=3)
def _loaded(path_text, digest):
    path = Path(path_text)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    def read(name):
        return pd.read_parquet(path / (name + ".parquet")).drop(columns="run_id", errors="ignore")
    predictions = read("predictions")
    policy = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    fits = json.loads((path / "fits.json").read_text(encoding="utf-8"))
    if manifest["kind"] == "objective_specialization_v2":
        # Feature provenance stays with the explicitly pinned original source bundle.
        source = path.parent.parent / "challengers" / policy["source_bundle"]
        if file_hash(source / "manifest.json") != policy["source_manifest_sha256"]:
            raise ValueError("Original experiment source manifest changed")
        validate_artifacts(source, json.loads((source / "manifest.json").read_text()))
        origins = policy["origins"]
        gates = read("selection_gates")
        outcomes = json.loads((path / "outcomes.json").read_text())
        selected = summary["selected_development_candidate"]
        source_identity = json.loads((path / "freeze.json").read_text())["source"]
        protocol_digest = manifest["protocol_sha256"]
    else:
        source, origins = path, policy["development_origins"]
        gates = pd.read_csv(path / "selection_gates.csv")
        outcomes = [{"model_id": m, "status": "complete"} for m in sorted(set(predictions.model_id) - {"B1", "B2", "M1", "M1F"})]
        selected = summary["selected_challenger"]
        source_identity = {"implementation_files": json.loads((path / "implementation.json").read_text())}
        protocol_digest = file_hash(path / "protocol.json")
    features = []
    for origin in origins:
        probe = pd.read_parquet(source / f"features_{origin.replace('-', '_')}_prediction.parquet")
        features.append(probe[["origin_month", "feature_cutoff", "sku_id", "region", "observed_count_12", "positive_count_12"]].drop_duplicates())
    rows = attach_cohorts(predictions, pd.concat(features, ignore_index=True))
    statuses = []
    for outcome in outcomes:
        item = dict(outcome)
        checks = gates.loc[gates.model_id.eq(item["model_id"])]
        if item["status"] == "complete":
            item["status"] = "passing" if len(checks) and checks.passed.all() else "rejected"
        item["failed_gates"] = checks.loc[~checks.passed].gate.tolist()
        item["passed_gates"], item["total_gates"] = int(checks.passed.sum()), len(checks)
        statuses.append(item)
    return rows, gates, statuses, selected, source_identity, protocol_digest, fits


def evidence(output, selected_run, kind, identity, digest, filters, *, model=None, origin=None, group="overall"):
    path, manifest = _validated(output, kind, identity, digest)
    rows, gates, outcomes, winner, implementation, protocol_digest, fits = _loaded(str(path), digest)
    # Revalidate the input dependencies even when decoded tables are cached.
    source, source_manifest = resolve_run(output, manifest["source_run_id"])
    source_digest = manifest.get("source_manifest_sha256")
    if kind == "objective_experiments":
        policy = json.loads((path / "protocol.json").read_text())
        source_digest = policy["inputs"]["source_manifest_sha256"]
        parent = bundle_path(output, "challengers", policy["source_bundle"])
        if file_hash(parent / "manifest.json") != policy["source_manifest_sha256"]:
            raise ValueError("Original experiment dependency changed")
        validate_artifacts(parent, json.loads((parent / "manifest.json").read_text()))
    if file_hash(source / "manifest.json") != source_digest:
        raise ValueError("Experiment source run identity differs")
    run_path, run = selected_run
    if run.get("archive_sha256") != source_manifest.get("archive_sha256"):
        raise ValueError("Viewed run and experiment have incompatible source archives")
    artifact = next((a for a in run["artifacts"] if a["artifact_kind"] == "backtest_prediction"), None)
    if artifact is None:
        raise ValueError("Viewed run has no comparable development population")
    validate_artifacts(run_path, {"artifacts": [artifact]})
    saved = pd.read_parquet(run_path / artifact["relative_path"])
    comparison = ["model_id", *KEYS, *SHARED, "prediction"]
    left = rows.loc[rows.model_id.isin(["B1", "B2"]), comparison].sort_values(["model_id", *KEYS]).reset_index(drop=True)
    right = saved.loc[saved.model_id.isin(["B1", "B2"]), comparison].sort_values(["model_id", *KEYS]).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    if group not in GROUPS or origin not in {None, "2022-12", "2023-08"}:
        raise ValueError("Unsupported experiment grouping or origin")
    available = set(rows.model_id) | {o["model_id"] for o in outcomes}
    if model and model not in available:
        raise ValueError("Unknown experiment candidate")
    subset = rows
    normalized = {}
    for key, column in {"family": "family", "sku": "sku_id", "region": "region", "channel": "channel", "customer": "customer_name"}.items():
        value = getattr(filters, key, None)
        if value:
            value = value if isinstance(value, list) else [value]
            normalized[key] = value
            subset = subset.loc[subset[column].isin(value)]
    if model:
        subset = subset.loc[subset.model_id.eq(model)]
    if origin:
        subset = subset.loc[subset.origin_month.eq(pd.Timestamp(origin))]
    dimensions = ["model_id"] + ([group] if group != "overall" else [])
    metrics = aggregate_metrics(subset, dimensions) if len(subset) else pd.DataFrame(columns=[*dimensions, "n", "predicted_rows", "unscored_rows", "series_n", "abs_error_sum", "error_sum", "actual_sum", "mae", "wape", "bias"])
    metrics["ratio_status"] = np.select([metrics.n.eq(0), metrics.actual_sum.eq(0)],
        ["undefined_no_scored_labels", "undefined_zero_actual_sum"], default="available")
    metadata = {"schema_version": 1, "run_id": run["run_id"], "kind": kind, "bundle_id": identity,
        "manifest_sha256": digest, "source_run_id": manifest["source_run_id"], "source_manifest_sha256": source_digest,
        "protocol_sha256": protocol_digest, "implementation": implementation,
        "selected_development_candidate": winner, "activation": "none", "independent_final_evaluation": False,
        "compatibility": "Same archive and exact B1/B2 development keys, labels, masks and continuous predictions",
        "scope": normalized, "view": {"model_id": model, "origin": origin, "group_by": group},
        "selection_scope": "Frozen full development population; display filters do not change selection",
        "population_note": "Eligible measured development labels only; overlapping reused folds are not independent final validation",
        "prediction_rows": len(subset), "scored_rows": int(subset.scoring_eligible.sum()),
        "unscored_rows": int((~subset.scoring_eligible).sum()), "global_outcomes": outcomes,
        "available_models": sorted(available), "fit_records": fits,
        "recipe": json.loads((path / "protocol.json").read_text(encoding="utf-8"))}
    return metadata, metrics, subset, gates


def evidence_zip(metadata, metrics, predictions, gates):
    buffer = BytesIO()
    files = {"metrics.csv": metrics.to_csv(index=False), "predictions.csv": predictions.to_csv(index=False),
        "global_selection_gates.csv": gates.to_csv(index=False)}
    payload = dict(metadata)
    payload["files"] = {name: {"sha256": sha256(content.encode()).hexdigest(), "bytes": len(content.encode())} for name, content in files.items()}
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("metadata.json", json.dumps(payload, indent=2, allow_nan=False, default=str))
    return buffer.getvalue()
