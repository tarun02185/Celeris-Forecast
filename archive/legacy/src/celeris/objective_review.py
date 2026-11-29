"""Independent full-population model reconstruction and v2 bundle verification."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .diagnostics import KEYS, SHARED
from .objective_benchmark import REFERENCES, load_inputs
from .objective_models import OBJECTIVES, PARAMETERS, load_objective_predictor, target_contract
from .objective_protocol import CANDIDATES, read_freeze, source_bundle
from .objective_selection import select_objectives
from .specialization import horizon_band
from .storage import file_hash, validate_artifacts
from .training import feature_matrix, frame_hash


def verify_objectives(bundle, output=None):
    started = time.perf_counter()
    bundle = Path(bundle).resolve()
    output = Path(output).resolve() if output else bundle.parent.parent
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("kind") != "objective_specialization_v2" or manifest.get("status") != "complete"
            or manifest.get("activation") != "none"):
        raise ValueError("Not a completed inactive v2 bundle")
    validate_artifacts(bundle, manifest)
    artifacts = manifest["artifacts"]
    if len({a["artifact_kind"] for a in artifacts}) != len(artifacts):
        raise ValueError("Duplicate artifact kinds")
    if {a["relative_path"] for a in artifacts} != {p.name for p in bundle.iterdir() if p.name != "manifest.json"}:
        raise ValueError("Unregistered or missing payload")
    receipt, policy = read_freeze(bundle)
    if (manifest["run_id"] != receipt["freeze_id"] or manifest["protocol_sha256"] != receipt["protocol_sha256"]
            or manifest["freeze_sha256"] != file_hash(bundle / "freeze.json")
            or manifest["source_bundle"] != policy["source_bundle"]
            or manifest["source_run_id"] != policy["inputs"]["source_run_id"]
            or manifest["source_manifest_sha256"] != policy["source_manifest_sha256"]):
        raise ValueError("Bundle/freeze provenance mismatch")
    source = source_bundle(output, policy)
    references, prepared, features = load_inputs(source, policy)
    def table(name):
        return pd.read_parquet(bundle / f"{name}.parquet").drop(columns="run_id", errors="ignore")
    predictions = table("predictions")
    fits = json.loads((bundle / "fits.json").read_text(encoding="utf-8"))
    outcomes = json.loads((bundle / "outcomes.json").read_text(encoding="utf-8"))
    summary = json.loads((bundle / "summary.json").read_text(encoding="utf-8"))
    if sorted(o["model_id"] for o in outcomes) != sorted([*CANDIDATES, "V2_D_C25_GLOBAL"]):
        raise ValueError("Outcome matrix changed")
    for outcome in outcomes:
        if outcome["model_id"] == "V2_D_C25_GLOBAL":
            if outcome["status"] != "skipped" or outcome["reason"] != "skipped_insufficient_prior_c25_oof_support":
                raise ValueError("Correction cannot be enabled by this freeze")
        elif outcome["status"] not in {"complete", "failed"}:
            raise ValueError("Invalid candidate status")
        elif outcome["status"] == "failed" and not outcome.get("reason"):
            raise ValueError("Missing failure reason")
    complete = [o["model_id"] for o in outcomes if o["status"] == "complete"]
    if set(predictions.model_id) != set(REFERENCES + complete):
        raise ValueError("Failed, missing or extra prediction candidate")
    for model in REFERENCES:
        saved = predictions.loc[predictions.model_id.eq(model)].sort_values(KEYS).reset_index(drop=True)
        expected = references.loc[references.model_id.eq(model)].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(saved[expected.columns], expected, check_dtype=False)
    if len(fits) > policy["limits"]["saved_refit_models"] or len({f["stem"] for f in fits}) != len(fits):
        raise ValueError("Fit budget or uniqueness changed")
    if {p.stem for p in bundle.glob("*.cbm")} - {f["stem"] for f in fits}:
        raise ValueError("Unaccounted saved models")
    for outcome in outcomes:
        if outcome["status"] == "complete" and outcome["prediction_rows"] != int(predictions.model_id.eq(outcome["model_id"]).sum()):
            raise ValueError("Candidate coverage record differs")
    raw_predictions, replay_records = {}, []
    numeric = policy["inputs"]["numeric_features"]
    for fit in fits:
        if fit["origin"] not in prepared or fit["kind"] not in {"objective", "family", "band"}:
            raise ValueError("Undeclared fit role")
        if fit["status"] == "failed":
            if not fit.get("error"):
                raise ValueError("Missing fit error")
            continue
        if fit["status"] != "complete":
            raise ValueError("Unfinished fit in completed bundle")
        roles, probe, base, global_points, audit = prepared[fit["origin"]]
        train = roles["refit"]
        if fit["kind"] == "objective":
            if fit["group"] not in OBJECTIVES or fit["objective"] != OBJECTIVES[fit["group"]]:
                raise ValueError("Undeclared objective")
            selector = fit["selector"]
            curve = np.asarray(selector["original_unit_mae_by_tree"], dtype=float)
            if (len(curve) != policy["selector_maximum"] or not np.isfinite(curve).all()
                    or (curve < 0).any() or int(np.argmin(curve)) + 1 != fit["iterations"]
                    or selector["selected_iterations"] != fit["iterations"]
                    or selector["contract"] != target_contract(roles["inner_fit"], fit["objective"])
                    or selector["inner_fit_hash"] != frame_hash(roles["inner_fit"])
                    or selector["inner_validation_hash"] != frame_hash(roles["inner_validation"])):
                raise ValueError("Inner selector scale, lineage or tree selection changed")
            if json.loads((bundle / (fit["stem"] + "_selector.json")).read_text()) != selector:
                raise ValueError("Selector artifacts disagree")
        else:
            support = [s for s in audit["support"] if s["kind"] == fit["kind"] and s["value"] == fit["group"] and s["supported"]]
            if len(support) != 1 or fit["objective"] != "MAE" or fit["iterations"] != audit["inherited_iterations"]:
                raise ValueError("Specialist support or inherited iteration policy changed")
            if fit["kind"] == "family":
                train = train.loc[train.family.eq(fit["group"])]
                probe = probe.loc[probe.family.eq(fit["group"])]
            else:
                train = train.loc[horizon_band(train.horizon).eq(fit["group"])]
                probe = probe.loc[horizon_band(probe.horizon).eq(fit["group"])]
        predictor = load_objective_predictor(bundle, fit["stem"])
        spec = predictor.spec
        if (spec != fit["spec"] or spec["contract"] != target_contract(train, fit["objective"])
                or spec["training_frame_sha256"] != frame_hash(train) or spec["numeric"] != numeric
                or spec["iterations"] != fit["iterations"] or spec["training_rows"] != len(train)):
            raise ValueError("Saved model training contract differs")
        resolved = predictor.model.get_all_params()
        for parameter in ("depth", "learning_rate", "random_seed", "boosting_type", "border_count", "max_ctr_complexity", "l2_leaf_reg"):
            expected = PARAMETERS[parameter]
            actual = resolved[parameter]
            matches = np.isclose(actual, expected, rtol=1e-7, atol=1e-10) if isinstance(expected, (int, float)) else actual == expected
            if not matches:
                raise ValueError("Saved model parameters differ from frozen recipe")
        # Read the raw formula and reconstruct separately, not via the training wrapper.
        if len(probe):
            raw = predictor.model.predict(feature_matrix(probe, numeric), prediction_type="RawFormulaVal", thread_count=4)
            with np.errstate(over="ignore", invalid="ignore"):
                units = raw if fit["objective"] in {"MAE", "RMSE"} else np.exp(raw) * spec["contract"]["target_scale"]
            if not np.isfinite(units).all():
                affected = ([fit["group"]] if fit["kind"] == "objective" else
                    ["V2_B_FAMILY", "V2_B_GLOBAL50"] if fit["kind"] == "family" else ["V2_C_BANDS"])
                failures = [o for o in outcomes if o["model_id"] in affected and o["status"] == "failed"
                    and "nonfinite" in o["reason"].lower()]
                if len(failures) != len(affected):
                    raise ValueError("Nonfinite independent model reconstruction")
                replay_records.append({"stem": fit["stem"], "rows": len(probe),
                    "status": "recorded_nonfinite_failure_reproduced"})
                continue
            difference = float(np.max(np.abs(units - predictor.predict(probe))))
            if difference > 1e-9:
                raise ValueError("Explicit inference link does not match raw-formula reconstruction")
        else:
            units, difference = np.array([]), 0.
        key = (fit["origin"], fit["kind"], fit["group"])
        if key in raw_predictions:
            raise ValueError("Duplicate model role")
        part = probe.rename(columns={"month": "target_month"})[KEYS].copy()
        part["raw"] = units
        raw_predictions[key] = part
        replay_records.append({"stem": fit["stem"], "rows": len(probe), "maximum_link_error": difference})
    maximum_prediction_error = 0.
    for model in complete:
        for origin, (_, probe, base, global_points, audit) in prepared.items():
            saved = predictions.loc[predictions.model_id.eq(model) & predictions.origin_month.eq(pd.Timestamp(origin))].sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(saved[KEYS + SHARED], base[KEYS + SHARED], check_dtype=False, check_exact=True)
            inactive = base.fallback_reason.eq("inactive_lifecycle").to_numpy()
            short = probe.observed_count_12.fillna(0).lt(3).to_numpy() & ~inactive
            use = ~(inactive | short)
            if model in OBJECTIVES:
                output_rows = raw_predictions[(origin, "objective", model)]
                pd.testing.assert_frame_equal(base[KEYS], output_rows[KEYS], check_dtype=False, check_exact=True)
                expected = base.prediction.to_numpy().copy()
                expected[use] = np.maximum(output_rows.raw.to_numpy()[use], 0)
                np.testing.assert_allclose(saved.raw_prediction, output_rows.raw, rtol=0, atol=1e-9)
            else:
                kind = "band" if model == "V2_C_BANDS" else "family"
                groups = horizon_band(probe.horizon) if kind == "band" else probe.family
                expected = global_points.prediction.to_numpy().copy()
                supported = np.zeros(len(probe), dtype=bool)
                for support in audit["support"]:
                    if support["kind"] != kind or not support["supported"]:
                        continue
                    mask = groups.eq(support["value"]).fillna(False).to_numpy()
                    output_rows = raw_predictions[(origin, kind, support["value"])]
                    pd.testing.assert_frame_equal(base.loc[mask, KEYS].reset_index(drop=True), output_rows[KEYS].reset_index(drop=True), check_dtype=False, check_exact=True)
                    specialist = base.loc[mask, "prediction"].to_numpy().copy()
                    specialist[use[mask]] = np.maximum(output_rows.raw.to_numpy()[use[mask]], 0)
                    expected[mask] = (.5 * expected[mask] + .5 * specialist) if model == "V2_B_GLOBAL50" else specialist
                    supported[mask] = True
                    np.testing.assert_allclose(saved.loc[mask, "specialist_raw_prediction"], output_rows.raw, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(saved.loc[mask, "specialist_component_prediction"], specialist, rtol=0, atol=1e-9)
                np.testing.assert_array_equal(saved.specialization_supported, supported)
                np.testing.assert_allclose(saved.global_component_prediction, global_points.prediction, rtol=0, atol=1e-9)
            expected[short | inactive] = base.loc[short | inactive, "prediction"]
            if not np.allclose(saved.prediction, expected, rtol=0, atol=1e-9):
                raise ValueError("Full prediction population does not reproduce")
            np.testing.assert_array_equal(saved.forecast_integer, np.floor(expected + .5).astype("int64"))
            maximum_prediction_error = max(maximum_prediction_error, float(np.max(np.abs(saved.prediction - expected))))
        individual = table("predictions_" + model.lower())
        actual = predictions.loc[predictions.model_id.eq(model)]
        pd.testing.assert_frame_equal(individual, actual[individual.columns].reset_index(drop=True), check_dtype=False)
    selected, metrics = select_objectives(predictions, features, policy["old_policy"], complete)
    if (selected != summary["selected_development_candidate"] or summary["completed_candidates"] != complete
            or summary["activation"] != "none" or summary["independent_final_evaluation"] is not False):
        raise ValueError("Selection or no-promotion status differs")
    for name, expected in metrics.items():
        pd.testing.assert_frame_equal(table(name), expected, check_dtype=False, rtol=1e-10, atol=1e-10)
        csv = pd.read_csv(bundle / (name + ".csv"))
        # Compare serialized CSV values as well as the binary metric table.
        from io import StringIO
        replay = pd.read_csv(StringIO(expected.to_csv(index=False)))
        pd.testing.assert_frame_equal(csv, replay, check_dtype=False, rtol=1e-10, atol=1e-10)
    return {"status": "valid", "bundle_id": manifest["run_id"], "manifest_sha256": file_hash(bundle / "manifest.json"),
        "selected_development_candidate": selected, "reloaded_models": len(replay_records),
        "model_replays": replay_records, "prediction_rows": len(predictions),
        "maximum_prediction_error": maximum_prediction_error, "activation": "none",
        "verification_seconds": time.perf_counter() - started}
