"""Local immutable v2 freezes. The old challenger protocol is never modified."""
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from .backtest import DEVELOPMENT_ORIGINS
from .challengers import load_protocol
from .objective_models import MATRIX_POLICY, OBJECTIVES, PARAMETERS
from .objective_preflight import (SOURCE_BUNDLE, SOURCE_MANIFEST, correction_inventory,
    inspect_inputs, protected_inventory, source_identity)
from .objective_selection import IMPROVEMENT
from .specialization import BANDS, BAND_SUPPORT, FAMILY_SUPPORT
from .storage import file_hash, validate_artifacts, write_json

CANDIDATES = [*OBJECTIVES, "V2_B_FAMILY", "V2_B_GLOBAL50", "V2_C_BANDS"]


def environment():
    return {"python": sys.version, "versions": {name: importlib.metadata.version(name)
        for name in ("catboost", "numpy", "pandas", "pyarrow")}}


def recipe():
    old_path = Path(__file__).resolve().parents[2] / "config/challenger_protocol.json"
    return {"version": 2, "protocol_id": "objective_specialization_v2",
        "source_bundle": SOURCE_BUNDLE, "source_manifest_sha256": SOURCE_MANIFEST,
        "origins": list(DEVELOPMENT_ORIGINS), "horizons": 19,
        "candidates": CANDIDATES, "objectives": OBJECTIVES, "parameters": PARAMETERS,
        "matrix_policy": MATRIX_POLICY, "selector_maximum": 300,
        "selector": "all stages on inner_fit; minimum original-unit MAE on inner_validation; earliest exact tie",
        "transforms": {"RMSE": "RawFormulaVal", "Poisson": "Exponent",
            "Tweedie": "s * Exponent; s=max(1,max(training_role_labels)/1000)"},
        "family_support": FAMILY_SUPPORT, "band_support": BAND_SUPPORT, "bands": [list(b) for b in BANDS],
        "specialization_objective": "MAE", "specialization_iterations": "inherited A_ALL count per fold",
        "family_blend_weight": .5, "specialization_fallback": "saved A_ALL",
        "constraints": "B1 if observed_count_12<3; preserve B1 lifecycle zeros; clip model values at zero; half-up round last",
        "old_policy": load_protocol(old_path), "improvement": IMPROVEMENT,
        "ranking": ["pooled_wape", "absolute_pooled_bias", "model_id"], "fallback_winner": "C_25",
        "limits": {"saved_refit_models": 28, "temporary_selectors": 8, "threads": 4, "parallel_fits": 1},
        "failure_policy": "retain every error and partial model; candidate requires both folds; no retries or replacement candidate",
        "correction": "disabled: no admitted earlier C_25 OOF lineage; never create a bank to bypass support",
        "holdout": "no April 2025-October 2026 labels read, tuned, fitted or evaluated",
        "activation": "none", "features": "saved A_ALL; no new features or macro inputs"}


def check_protected(output, inventory):
    current = protected_inventory(output)
    differences = [name for name, digest in inventory.items() if current.get(name) != digest]
    if differences:
        raise ValueError(f"Protected files changed: {differences[:5]}")
    return len(inventory)


def freeze_objectives(output):
    output = Path(output).resolve()
    source = source_identity()
    if source["working_tree_status"]:
        raise ValueError("Commit implementation before freezing experiments")
    if environment()["versions"]["catboost"] != "1.2.10":
        raise ValueError("The frozen experiment requires locked CatBoost 1.2.10")
    protected = protected_inventory(output)
    inputs = inspect_inputs(output / "challengers" / SOURCE_BUNDLE, SOURCE_MANIFEST)
    correction = correction_inventory(output)
    if correction["status"] != "skipped_insufficient_prior_c25_oof_support":
        raise ValueError("Unresolved correction lineage requires a separate review before freeze")
    if source_identity() != source:
        raise ValueError("Source changed during freeze")
    check_protected(output, protected)
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    destination = output / "objective_freezes" / identity
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "protocol.json", recipe() | {"inputs": inputs, "correction_audit": correction})
    receipt = {"freeze_id": identity, "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_hash(destination / "protocol.json"), "source": source,
        "environment": environment(), "protected_inventory": protected,
        "activation": "none", "candidate_fits_before_freeze": 0}
    write_json(destination / "freeze.json", receipt)
    return destination


def read_freeze(path, *, require_current_source=False):
    path = Path(path).resolve()
    receipt = json.loads((path / "freeze.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", receipt["freeze_id"]):
        raise ValueError("Invalid freeze identity")
    if file_hash(path / "protocol.json") != receipt["protocol_sha256"]:
        raise ValueError("Frozen protocol bytes changed")
    policy = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
    expected = recipe()
    if set(policy) != set(expected) | {"inputs", "correction_audit"} or any(policy[k] != v for k, v in expected.items()):
        raise ValueError("Unsupported objective protocol; declare a new version")
    if require_current_source:
        if receipt["source"] != source_identity() or receipt["environment"] != environment():
            raise ValueError("Frozen source, lockfiles or environment changed; new freeze required")
    return receipt, policy


def source_bundle(output, policy):
    path = Path(output).resolve() / "challengers" / policy["source_bundle"]
    if file_hash(path / "manifest.json") != policy["source_manifest_sha256"]:
        raise ValueError("Frozen input manifest changed")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    validate_artifacts(path, manifest)
    return path
