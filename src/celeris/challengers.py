"""Development-only controlled challengers. Never activate, refit final, or score holdout."""
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS, aggregate_metrics
from .challenger_features import ALL_NUMERIC, ChallengerFeatures, numeric_features
from .challenger_models import fit_model
from .diagnostics import KEYS, SHARED, SLICES, attach_cohorts, records, residual_metrics
from .enrichment import ENRICHED_NUMERIC_FEATURES
from .ingest import read_inputs
from .model import constrained_prediction
from .storage import RunWriter, file_hash, resolve_run, validate_artifacts, write_json
from .training import NUMERIC_FEATURES, feature_matrix

LOGGER = logging.getLogger(__name__)
ROLES = ("refit", "inner_fit", "inner_validation")
PROTOCOL_DIGEST = "cbb730c380cbb3cfe847b2b9ab38a12044ed4664f1a457c4e6b18ad035ad5d9f"


def load_protocol(path):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != PROTOCOL_DIGEST or policy["version"] != 1:
        raise ValueError("Unsupported challenger protocol; declare changes separately")
    return policy


def check_roles(roles, origin):
    origin = pd.Timestamp(origin)
    if origin.strftime("%Y-%m") not in DEVELOPMENT_ORIGINS:
        raise ValueError("Only declared development origins allowed")
    inner = origin-pd.DateOffset(months=6)
    for role, rows in roles.items():
        cutoff = inner if role == "inner_fit" else origin
        if rows.empty or rows.duplicated(KEYS).any():
            raise ValueError("Missing or duplicate nested examples")
        if (not rows.fit_cutoff.eq(cutoff).all() or not rows.target_month.le(cutoff).all()
                or not rows.target_month.gt(rows.origin_month).all()
                or not rows.feature_cutoff.eq(rows.origin_month).all()
                or not rows.target_basis.isin(["known_requested", "shipment_proxy"]).all()
                or not rows.sample_weight.eq(1).all()
                or not np.isfinite(rows.target_value).all() or not rows.target_value.ge(0).all()):
            raise ValueError("Nested labels, weights or knowledge cutoffs changed")
        if role == "inner_validation" and not rows.origin_month.eq(inner).all():
            raise ValueError("Inner validation must use the fixed six-month origin")
    if set(roles["refit"].horizon) != set(range(1, 20)):
        raise ValueError("Missing refit horizon support")


def blend_predictions(baseline, ml, weight, model_id):
    if weight not in (.25, .5, .75):
        raise ValueError("Undeclared blend weight")
    b = baseline.sort_values(KEYS).reset_index(drop=True)
    m = ml.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(b[KEYS+SHARED], m[KEYS+SHARED])
    result = b.copy()
    result["model_id"] = model_id
    result["prediction"] = (1-weight)*b.prediction+weight*m.prediction
    if not np.isfinite(result.prediction).all() or not result.prediction.ge(0).all():
        raise ValueError("Invalid blend prediction")
    inactive = b.fallback_reason.eq("inactive_lifecycle")
    if not result.loc[inactive, "prediction"].eq(0).all():
        raise ValueError("Blend changed lifecycle zeros")
    result["forecast_integer"] = np.floor(result.prediction+.5).astype("int64")
    result.loc[~inactive, "fallback_reason"] = None
    result["clipped"] = False
    result["raw_prediction"] = result.prediction
    result["forecast_basis"] = "development_only_fixed_blend"
    result["assumptions_json"] = json.dumps({"b2_weight": 1-weight, "ml_weight": weight,
        "ml_model": str(m.model_id.iloc[0]), "promotion": "none", "selection": "development_selected_ml_source"})
    return result


def select_challenger(predictions, features, policy):
    """Predeclared engineering screens; never a promotion action."""
    rows = attach_cohorts(predictions, features)
    pooled = aggregate_metrics(rows, ("model_id",))
    folds = aggregate_metrics(rows)
    s = policy["selection"]
    reference = pooled.set_index("model_id").loc["B2"]
    base_folds = folds.loc[folds.model_id.eq("B2")].set_index("origin_month")
    gates = []
    def gate(model, name, passed, value=None, limit=None):
        gates.append({"model_id": model, "gate": name, "passed": bool(passed), "value": value, "limit": limit})
    for row in pooled.loc[~pooled.model_id.isin(["B1", "B2"])].itertuples():
        gain = 1-row.wape/reference.wape
        gate(row.model_id, "pooled_relative_gain", gain >= s["minimum_relative_pooled_gain"], gain, s["minimum_relative_pooled_gain"])
        limit = min(s["maximum_pooled_abs_bias"], abs(reference.bias)+s["maximum_pooled_abs_bias_increase"])
        gate(row.model_id, "pooled_absolute_bias", abs(row.bias) <= limit, abs(row.bias), limit)
        for fold in folds.loc[folds.model_id.eq(row.model_id)].itertuples():
            base = base_folds.loc[fold.origin_month]
            limit = base.wape*(1+s["maximum_relative_origin_regression"])
            gate(row.model_id, f"{fold.origin_month:%Y-%m}:wape", fold.wape <= limit, fold.wape, limit)
            limit = max(s["origin_abs_bias_floor"], abs(base.bias)+s["maximum_origin_abs_bias_increase"])
            gate(row.model_id, f"{fold.origin_month:%Y-%m}:bias", abs(fold.bias) <= limit, abs(fold.bias), limit)
    for dimension in s["cohort_dimensions"]:
        table = aggregate_metrics(rows, ("model_id", "origin_month", dimension))
        reference_rows = table.loc[table.model_id.eq("B2")]
        for row in table.loc[~table.model_id.isin(["B1", "B2"])].itertuples(index=False, name=None):
            record = dict(zip(table.columns, row))
            base = reference_rows.loc[reference_rows.origin_month.eq(record["origin_month"]) & reference_rows[dimension].eq(record[dimension])].iloc[0]
            total = base_folds.loc[record["origin_month"], "actual_sum"]
            supported = base.n >= s["cohort_minimum_labels"] and base.series_n >= s["cohort_minimum_series"] and base.actual_sum >= total*s["cohort_minimum_actual_share"] and base.actual_sum > 0
            if supported:
                limit = base.wape*(1+s["maximum_relative_cohort_regression"])
                gate(record["model_id"], f"{record['origin_month']:%Y-%m}:{dimension}:{record[dimension]}", record["wape"] <= limit, record["wape"], limit)
    for model, part in rows.groupby("model_id"):
        if model in {"B1", "B2"}:
            continue
        inactive = rows.loc[rows.model_id.eq("B1") & rows.fallback_reason.eq("inactive_lifecycle"), KEYS]
        check = part.merge(inactive, on=KEYS, how="inner", validate="one_to_one")
        gate(model, "lifecycle_zeros", check.prediction.eq(0).all())
        gate(model, "full_prediction_population", len(part) == int(reference.predicted_rows))
    gate_table = pd.DataFrame(gates)
    passes = gate_table.groupby("model_id").passed.all()
    eligible = pooled.loc[pooled.model_id.isin(passes.loc[passes].index)].copy()
    eligible["absolute_bias"] = eligible.bias.abs()
    eligible = eligible.sort_values(["wape", "absolute_bias", "model_id"])
    return (eligible.model_id.iloc[0] if len(eligible) else None), pooled, folds, gate_table


def protected_hashes(output):
    paths = [output / "active_run.json"]
    for folder in ("runs", "finalization", "packages"):
        paths.extend(p for p in (output/folder).rglob("*") if p.is_file())
    return {str(p.relative_to(output)): file_hash(p) for p in paths if p.is_file()}


def benchmark_challengers(archive, output, run_id=None, protocol=Path("config/challenger_protocol.json")):
    started = time.perf_counter()
    output = Path(output).resolve()
    policy = load_protocol(protocol)
    source, manifest = resolve_run(output, run_id or policy["source_run_id"])
    validate_artifacts(source, manifest)
    if file_hash(archive) != manifest["archive_sha256"]:
        raise ValueError("Archive differs from source benchmark")
    artifacts = {a["artifact_kind"]: a for a in manifest["artifacts"]}
    if not {"m1_fit", "m1f_fit", "origin_feature", "backtest_prediction"}.issubset(artifacts):
        raise ValueError("Select a completed original M1F comparison")
    def read(name):
        return pd.read_parquet(source/artifacts[name]["relative_path"]).drop(columns="run_id", errors="ignore")
    original = read("backtest_prediction")
    features = read("origin_feature")
    attach_cohorts(original, features)
    if set(original.model_id) != {"B1", "B2", "M1", "M1F"}:
        raise ValueError("Original four-model comparison required")
    before = protected_hashes(output)
    bundle_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid4().hex[:8]
    writer = RunWriter(output, bundle_id)
    writer.final = output / "challengers" / bundle_id
    writer.json("protocol", policy)
    writer.json("source", {"run_id": manifest["run_id"], "manifest_sha256": file_hash(source/"manifest.json"),
        "archive_sha256": manifest["archive_sha256"], "protocol_sha256": file_hash(protocol)})
    writer.json("protected_before", before)
    implementations = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
    writer.json("implementation", implementations)
    results, fits, importances, prepared = [], [], [], {}
    try:
        frames, _, _ = read_inputs(archive)
        builder = ChallengerFeatures(frames)
        for origin_text in DEVELOPMENT_ORIGINS:
            origin = pd.Timestamp(origin_text)
            slug = origin.strftime("%Y_%m")
            roles = {role: read(f"m1_{slug}_{role}") for role in ROLES}
            check_roles(roles, origin)
            LOGGER.info("Preparing verified feature groups for %s", origin_text)
            roles = {role: builder.transform(rows) for role, rows in roles.items()}
            probe = builder.at(origin).rename(columns={"target_month": "month"})
            _, master, _ = builder.builder.at(origin)
            baseline = original.loc[original.model_id.eq("B1") & original.origin_month.eq(origin)].drop(columns=["raw_prediction", "clipped"], errors="ignore").copy()
            from catboost import CatBoostRegressor
            for name, numeric in (("M1", NUMERIC_FEATURES), ("M1F", ENRICHED_NUMERIC_FEATURES)):
                fit = read(name.lower()+"_fit").set_index("origin_month").loc[origin]
                if fit.status != "fitted":
                    raise ValueError("This controlled comparison requires fitted original references")
                model = CatBoostRegressor()
                model.load_model(str(source/fit.artifact_path))
                reproduced = constrained_prediction(model, probe, baseline, master, name, numeric)
                expected = original.loc[original.model_id.eq(name) & original.origin_month.eq(origin)]
                pd.testing.assert_frame_equal(reproduced[KEYS].reset_index(drop=True), expected[KEYS].reset_index(drop=True))
                if not np.allclose(reproduced.prediction, expected.prediction, rtol=0, atol=1e-9):
                    raise ValueError("Original model predictions do not reproduce")
                importances.append(pd.DataFrame({"feature": model.feature_names_, "importance": model.get_feature_importance(),
                    "kind": "PredictionValuesChange; descriptive, not causal", "model_id": name, "origin_month": origin}))
            for role, rows in roles.items():
                writer.table(f"features_{slug}_{role}", rows)
            writer.table(f"features_{slug}_prediction", probe)
            prepared[origin_text] = (roles, probe, baseline, master)
            # Persist each fold preparation before training; never edit completed artifacts.
            LOGGER.info("Prepared %s: refit=%s inner=%s validation=%s", origin_text, *[len(roles[r]) for r in ROLES])
        writer.table("snapshot_provenance", builder.builder.provenance())
        writer.table("macro_provenance", builder.enrichment.provenance())
        del builder, frames

        def train_candidate(model_id, engine, groups, settings, bands=False, inherited_iterations=None):
            numeric = numeric_features(groups)
            candidate_parts = []
            for origin_text, (roles, probe, baseline, master) in prepared.items():
                slug = origin_text.replace("-", "_")
                ranges = policy["horizon_bands"] if bands else [[1, 19]]
                fold_parts = []
                for low, high in ranges:
                    stem = f"{model_id.lower()}_{slug}_{low}_{high}"
                    selected_roles = {role: rows.loc[rows.horizon.between(low, high)] for role, rows in roles.items()}
                    LOGGER.info("Fit %s origin=%s horizons=%s-%s", model_id, origin_text, low, high)
                    predictor, fit, importance = fit_model(writer.stage, stem, selected_roles, numeric, engine, settings,
                        seed=policy["seed"], threads=policy["threads"],
                        fixed_iterations=inherited_iterations[origin_text] if bands else None)
                    for path in sorted(writer.stage.glob(stem+".*")):
                        writer.register(path.stem+path.suffix.replace(".", "_"), path)
                    part = constrained_prediction(predictor, probe.loc[probe.horizon.between(low, high)],
                        baseline.loc[baseline.horizon.between(low, high)], master, model_id, numeric)
                    # Test the persisted model across every outer input, not only a training probe.
                    from .challenger_models import load_predictor
                    restored = load_predictor(writer.stage, stem)
                    matrix = feature_matrix(probe.loc[probe.horizon.between(low, high)], numeric)
                    if not np.allclose(predictor.predict(matrix), restored.predict(matrix), rtol=0, atol=1e-9):
                        raise ValueError("Outer save/load inference differs")
                    fit.update(model_id=model_id, origin_month=origin_text, low=low, high=high)
                    fits.append(fit)
                    importances.append(importance.assign(model_id=model_id, origin_month=pd.Timestamp(origin_text)))
                    fold_parts.append(part)
                candidate_parts.append(pd.concat(fold_parts).sort_values(KEYS))
            candidate = pd.concat(candidate_parts, ignore_index=True)
            attach_cohorts(pd.concat([original, candidate], ignore_index=True), features)
            writer.table(f"predictions_{model_id.lower()}", candidate)
            results.append(candidate)
            LOGGER.info("Completed %s: %s", model_id, records(aggregate_metrics(candidate, ("model_id",))))
            write_json(writer.stage / "progress.json", {"completed": [str(r.model_id.iloc[0]) for r in results], "fits": fits})

        for model_id, groups in policy["catboost_candidates"].items():
            train_candidate(model_id, "catboost", groups, policy["catboost"])
        lgb_settings = policy["lightgbm"]
        settings_by_model = {}
        for objective in lgb_settings["objectives"]:
            for leaves in lgb_settings["num_leaves"]:
                model_id = f"B_{'L1' if objective == 'regression_l1' else 'TW'}_{leaves}"
                settings = lgb_settings | {"objective": objective, "num_leaves": leaves}
                settings_by_model[model_id] = settings
                train_candidate(model_id, "lightgbm", ["long", "group", "season"], settings)
        current = pd.concat([original, *results], ignore_index=True)
        pooled = aggregate_metrics(current, ("model_id",)).set_index("model_id")
        fold_metrics = aggregate_metrics(current).set_index(["model_id", "origin_month"])
        candidates = []
        screen = policy["band_followup"]
        for model in settings_by_model:
            promising = 1-pooled.loc[model, "wape"]/pooled.loc["B2", "wape"] >= screen["minimum_relative_pooled_gain"]
            promising &= all(fold_metrics.loc[(model, pd.Timestamp(o)), "wape"] <= fold_metrics.loc[("B2", pd.Timestamp(o)), "wape"]*(1+screen["maximum_relative_origin_regression"]) for o in DEVELOPMENT_ORIGINS)
            if promising:
                candidates.append(model)
        band_source = min(candidates, key=lambda m: (pooled.loc[m, "wape"], m)) if candidates else None
        if band_source:
            iterations = {fit["origin_month"]: fit["selected_iterations"] for fit in fits if fit["model_id"] == band_source}
            train_candidate("B_BANDS", "lightgbm", ["long", "group", "season"], settings_by_model[band_source], True, iterations)
        current = pd.concat([original, *results], ignore_index=True)
        pooled = aggregate_metrics(current, ("model_id",))
        ml_source = pooled.loc[~pooled.model_id.isin(["B1", "B2"])].sort_values(["wape", "model_id"]).model_id.iloc[0]
        for weight in policy["ensemble"]["ml_weights"]:
            result = blend_predictions(current.loc[current.model_id.eq("B2")], current.loc[current.model_id.eq(ml_source)], weight, f"C_{int(weight*100)}")
            results.append(result)
            writer.table(f"predictions_c_{int(weight*100)}", result)
        current = pd.concat([original, *results], ignore_index=True)
        selected, pooled, folds, gates = select_challenger(current, features, policy)
        cohorts = residual_metrics(attach_cohorts(current, features))
        # Each slice's additive contribution identifies error concentration without averaging WAPE.
        totals = folds.set_index(["model_id", "origin_month"])
        cohorts["fraction_of_fold_absolute_error"] = [r.abs_error_sum/totals.loc[(r.model_id, r.origin_month), "abs_error_sum"] if totals.loc[(r.model_id, r.origin_month), "abs_error_sum"] else np.nan for r in cohorts.itertuples()]
        for baseline_id in ("B2", "M1", "M1F"):
            base = pooled.set_index("model_id").loc[baseline_id, "wape"]
            pooled[f"wape_pp_change_vs_{baseline_id}"] = 100*(pooled.wape-base)
            pooled[f"relative_gain_vs_{baseline_id}"] = (base-pooled.wape)/base
        writer.table("predictions", current)
        writer.csv("pooled_metrics", pooled)
        writer.csv("fold_metrics", folds)
        writer.csv("cohort_metrics", cohorts)
        writer.csv("selection_gates", gates)
        writer.csv("feature_importance", pd.concat(importances, ignore_index=True))
        writer.json("fits", fits)
        after = {name: file_hash(output/name) for name in before}
        if before != after:
            raise ValueError("Protected original artifacts changed")
        summary = {"status": "development_complete", "selected_challenger": selected,
            "selection_meaning": "Passed engineering screens on reused development data; no independent final score or promotion",
            "best_wape_model": pooled.sort_values(["wape", "model_id"]).model_id.iloc[0],
            "blend_ml_source": ml_source, "band_source": band_source, "band_status": "completed" if band_source else "skipped: declared promise screen failed",
            "pooled_metrics": records(pooled), "elapsed_seconds": time.perf_counter()-started,
            "protected_files_unchanged": len(before), "activation": "none", "holdout_access": "none: only saved development labels scored",
            "on_hold": policy["safety"]["data_blocked_features"],
            "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "catboost", "lightgbm")},
            "limitations": ["Development folds overlap and are reused for feature/ensemble selection; gains are exploratory.",
                "The six-month inner holdout cannot directly tune later horizons; band refits reuse pooled iterations.",
                "Known-component group summaries are not complete aggregate truth.",
                "Static master and macro vintages remain assumptions.", "No final challenger refit or new submission was created."]}
        writer.json("summary", summary)
        report = ["# Development challenger comparison", "", "No holdout reuse or model activation. WAPE/bias below are percentages.", "",
            "| Model | WAPE | MAE | Bias | Relative gain vs B2 |", "| --- | ---: | ---: | ---: | ---: |"]
        for r in pooled.sort_values("wape").itertuples():
            report.append(f"| {r.model_id} | {100*r.wape:.4f}% | {r.mae:.4f} | {100*r.bias:+.4f}% | {100*r.relative_gain_vs_B2:+.3f}% |")
        report += ["", f"Qualifying challenger: {selected or 'none'}. Blend ML source: {ml_source}. Horizon-band source: {band_source or 'screen failed'}. Keep B2 final submission unchanged.", "", *summary["limitations"]]
        report_path = writer.stage / "REPORT.md"
        report_path.write_text("\n".join(report)+"\n", encoding="utf-8")
        writer.register("report", report_path)
        writer.register("progress", writer.stage / "progress.json")
        validate_artifacts(writer.stage, {"artifacts": writer.artifacts})
        writer.publish({"run_id": bundle_id, "status": "complete", "kind": "development_challengers",
            "source_run_id": manifest["run_id"], "source_manifest_sha256": file_hash(source/"manifest.json"),
            "protocol_sha256": file_hash(protocol), "activation": "none"}, activate=False)
        return writer.final
    except Exception as error:
        write_json(writer.stage / "failure.json", {"status": "failed", "error": str(error),
            "completed_models": [str(r.model_id.iloc[0]) for r in results]})
        raise
