"""Read-only development input/support audit. No fitting, freeze, or activation."""
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess

import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS
from .challenger_features import numeric_features
from .challenger_review import verify_challengers
from .challengers import ROLES
from .diagnostics import KEYS, SHARED, attach_cohorts
from .specialization import audit_support
from .storage import file_hash, resolve_run, validate_artifacts
from .training import CATEGORICAL_FEATURES, feature_matrix, frame_hash

SOURCE_BUNDLE = "20261129T061645430894Z_e217ee20"
SOURCE_MANIFEST = "79253584a9c167bba0d50d973afdbf20351a33c42cd6c38ac3a0c66a165bb2c3"
PROTECTED_DIRECTORIES = (
    "runs", "finalization", "packages", "challengers", "diagnostics", "anomalies",
    "intermittent", "interval_comparisons", "joint_path_comparisons", "launch_support",
    "procurement_reviews", "reconciliations", "residual_banks", "uncertainty_support",
    "event_calendars", "scenarios", "objective_experiments", "objective_freezes", "objective_audits",
)


def protected_inventory(output):
    """Hash opaque holdout artifacts without decoding their labels."""
    output = Path(output).resolve()
    paths = [output / "active_run.json"]
    for name in PROTECTED_DIRECTORIES:
        paths.extend(p for p in (output / name).rglob("*") if p.is_file())
    return {p.relative_to(output).as_posix(): file_hash(p)
        for p in sorted(paths) if p.is_file()}


def correction_inventory(output):
    """Inspect metadata only; B1 banks cannot establish C_25 correction support."""
    found = []
    unresolved = []
    for path in sorted((Path(output) / "residual_banks").rglob("manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        model = manifest.get("model_id", manifest.get("model"))
        if model is None:
            # Existing banks declare their model in the registered frozen protocol.
            for artifact in manifest.get("artifacts", []):
                if artifact["artifact_kind"] == "protocol":
                    policy_path = (path.parent / artifact["relative_path"]).resolve()
                    if policy_path.parent != path.parent.resolve() or file_hash(policy_path) != artifact["sha256"]:
                        raise ValueError("Invalid residual-bank protocol integrity")
                    policy = json.loads(policy_path.read_text(encoding="utf-8"))
                    model = policy.get("model_id", policy.get("model"))
        record = {"bundle_id": manifest.get("run_id", path.parent.name),
            "manifest_sha256": file_hash(path), "model": model}
        found.append(record)
        if model != "B1":
            unresolved.append(record["bundle_id"])
    return {"status": "requires_prior_lineage_review" if unresolved else "skipped_insufficient_prior_c25_oof_support",
        "candidate": "V2_D_C25_GLOBAL", "correction_enabled": False,
        "banks": found, "unresolved_lineage": unresolved,
        "reason": "No admitted earlier C_25 OOF bank; reused outer folds cannot calibrate themselves",
        "new_bank_fitting_allowed": False}


def source_identity():
    root = Path(__file__).resolve().parents[2]
    prefix = ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root)]
    def git(*args):
        return subprocess.check_output([*prefix, *args], text=True, encoding="utf-8").strip()
    return {"commit": git("rev-parse", "HEAD"), "working_tree_status": git("status", "--porcelain"),
        "source_hashes": {p.relative_to(root).as_posix(): file_hash(p)
            for p in sorted((root / "src" / "celeris").glob("*.py"))},
        "lockfile_hashes": {name: file_hash(root / name) for name in ("uv.lock", "ui/package-lock.json")}}


def inspect_inputs(bundle, expected_manifest):
    bundle = Path(bundle).resolve()
    if file_hash(bundle / "manifest.json") != expected_manifest:
        raise ValueError("Development source manifest differs from the explicit pin")
    verification = verify_challengers(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    artifacts = {a["artifact_kind"]: a for a in manifest["artifacts"]}
    def read(name):
        return pd.read_parquet(bundle / artifacts[name]["relative_path"]).drop(columns="run_id", errors="ignore")
    all_predictions = read("predictions")
    reference = all_predictions.loc[all_predictions.model_id.isin(["B1", "B2", "A_ALL", "C_25"])].copy()
    if set(reference.model_id.unique()) != {"B1", "B2", "A_ALL", "C_25"}:
        raise ValueError("Missing frozen development references")
    numeric = numeric_features(["long", "group", "season"])
    fits = json.loads((bundle / "fits.json").read_text(encoding="utf-8"))
    folds, cohort_features = [], []
    for origin in DEVELOPMENT_ORIGINS:
        prefix = f"features_{origin.replace('-', '_')}_"
        roles = {role: read(prefix + role) for role in ROLES}
        support = audit_support(roles, origin)
        probe = read(prefix + "prediction")
        base = reference.loc[reference.model_id.eq("B1") & reference.origin_month.eq(pd.Timestamp(origin))]
        if not probe.feature_cutoff.eq(pd.Timestamp(origin)).all():
            raise ValueError("Prediction feature cutoff differs from origin")
        pd.testing.assert_frame_equal(probe.rename(columns={"month": "target_month"})[KEYS + ["horizon"]].reset_index(drop=True),
            base[KEYS + ["horizon"]].reset_index(drop=True), check_dtype=False, check_exact=True)
        for name in ("family", "channel", "customer_name"):
            if not probe[name].reset_index(drop=True).equals(base[name].reset_index(drop=True)):
                raise ValueError("Origin-known commercial routing differs from saved reference")
        saved_fit = [f for f in fits if f["model_id"] == "A_ALL" and f["origin_month"] == origin]
        if len(saved_fit) != 1:
            raise ValueError("Missing unique inherited A_ALL fit")
        spec = json.loads((bundle / f"{saved_fit[0]['stem']}.json").read_text(encoding="utf-8"))
        if (spec["numeric"] != numeric or spec["engine"] != "catboost"
                or spec["parameters"]["loss_function"] != "MAE"
                or spec["iterations"] != saved_fit[0]["selected_iterations"]):
            raise ValueError("A_ALL feature/iteration recipe differs")
        role_records = {}
        for role, rows in {**roles, "prediction": probe}.items():
            matrix = feature_matrix(rows, numeric)
            role_records[role] = {"rows": len(rows), "frame_sha256": frame_hash(rows),
                "matrix_sha256": frame_hash(matrix), "artifact_sha256": artifacts[prefix + role]["sha256"],
                "horizons": sorted(map(int, rows.horizon.unique()))}
        folds.append({"origin": origin, "inherited_iterations": saved_fit[0]["selected_iterations"],
            "roles": role_records, "support": support})
        cohort_features.append(probe[["origin_month", "feature_cutoff", "sku_id", "region",
            "observed_count_12", "positive_count_12"]].drop_duplicates())
    attach_cohorts(reference, pd.concat(cohort_features, ignore_index=True))
    counts = []
    for model, rows in reference.groupby("model_id"):
        counts.append({"model_id": model, "predicted_rows": len(rows),
            "scored_rows": int(rows.scoring_eligible.sum()), "unscored_rows": int((~rows.scoring_eligible).sum()),
            "population_sha256": frame_hash(rows[KEYS + SHARED].sort_values(KEYS).reset_index(drop=True))})
    if manifest["run_id"] == SOURCE_BUNDLE and any(
            (r["predicted_rows"], r["scored_rows"], r["unscored_rows"]) != (108452, 87447, 21005) for r in counts):
        raise ValueError("Original development population counts differ")
    return {"verification": verification, "source_run_id": manifest["source_run_id"],
        "source_manifest_sha256": manifest["source_manifest_sha256"], "populations": counts,
        "numeric_features": numeric, "categorical_features": CATEGORICAL_FEATURES, "folds": folds}


def audit_objective_inputs(output, destination, *, bundle_id=SOURCE_BUNDLE, expected_manifest=SOURCE_MANIFEST):
    """Write a new audit receipt, preserving all existing evidence and the pointer."""
    output, destination = Path(output).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Audit receipts are immutable")
    if destination.parent != output / "objective_audits":
        raise ValueError("Audit receipts must be under output/objective_audits")
    if Path(bundle_id).name != bundle_id or bundle_id in {".", ".."} or "\\" in bundle_id:
        raise ValueError("Invalid source bundle ID")
    before = protected_inventory(output)
    active_path, active = resolve_run(output)
    validate_artifacts(active_path, active)
    inputs = inspect_inputs(output / "challengers" / bundle_id, expected_manifest)
    correction = correction_inventory(output)
    after = protected_inventory(output)
    if before != after:
        raise ValueError("Protected artifacts changed during the input audit")
    receipt = {"schema_version": 2, "status": "audited_not_frozen",
        "created_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
        "active_run_id": active["run_id"], "active_manifest_sha256": file_hash(active_path / "manifest.json"),
        "active_model_id": active["config"]["baseline"], "source": source_identity(),
        "protected_inventory": before, "protected_files_unchanged": len(before),
        "correction": correction,
        "environment": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "catboost")},
        "candidate_fitting": "none", "holdout_decoding": "none", "activation": "none",
        "next_gate": "Complete experiment orchestration and freeze protocol/source before real candidate fits"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return destination
