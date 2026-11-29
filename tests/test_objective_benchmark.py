import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import celeris.objective_protocol as protocol
from celeris.challenger_features import numeric_features
from celeris.diagnostics import KEYS, SHARED
from celeris.objective_benchmark import benchmark_objectives
from celeris.objective_review import verify_objectives
from celeris.objective_selection import select_objectives
from celeris.specialization import BAND_SUPPORT, FAMILY_SUPPORT, audit_support
from celeris.storage import file_hash, write_json
from celeris.training import CATEGORICAL_FEATURES, frame_hash


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """Small, explicit synthetic source; production entry points keep fixed limits."""
    output = tmp_path / "outputs"
    source = output / "challengers" / "synthetic"
    source.mkdir(parents=True)
    for key in FAMILY_SUPPORT:
        monkeypatch.setitem(FAMILY_SUPPORT, key, {"rows": 10, "pairs": 2}.get(key, 1))
    for key in BAND_SUPPORT:
        monkeypatch.setitem(BAND_SUPPORT, key, {"rows": 10, "pairs": 2}.get(key, 1))
    numeric = numeric_features(["long", "group", "season"])
    artifacts, folds, predictions = [], [], []
    def table(name, rows):
        path = source / (name + ".parquet")
        rows.to_parquet(path, index=False)
        artifacts.append({"artifact_kind": name, "relative_path": path.name, "sha256": file_hash(path)})
    def examples(origin, cutoff, horizons):
        rows = []
        for horizon in horizons:
            for number, sku in enumerate(["A", "B", "C"]):
                row = {name: float(number + 1) for name in numeric}
                row.update({name: "category" for name in CATEGORICAL_FEATURES})
                row.update(sku_id=sku, family="F" if sku != "C" else "G", region="R", horizon=horizon,
                    origin_month=origin, target_month=origin + pd.DateOffset(months=horizon),
                    feature_cutoff=origin, fit_cutoff=cutoff, target_basis="shipment_proxy",
                    sample_weight=1., target_value=float(18 + number + horizon % 3),
                    observed_count_12=2 if sku == "A" else 12, positive_count_12=1 if sku == "A" else 6)
                rows.append(row)
        return pd.DataFrame(rows)
    for origin in protocol.DEVELOPMENT_ORIGINS:
        outer = pd.Timestamp(origin)
        inner = outer - pd.DateOffset(months=6)
        roles = {"refit": examples(outer - pd.DateOffset(months=19), outer, range(1, 20)),
            "inner_fit": examples(inner - pd.DateOffset(months=19), inner, range(1, 20)),
            "inner_validation": examples(inner, outer, range(1, 6))}
        probe = examples(outer, outer, range(1, 20)).drop(columns=["fit_cutoff", "target_basis", "sample_weight", "target_value"]).rename(columns={"target_month": "month"})
        prefix = "features_" + origin.replace("-", "_") + "_"
        role_audits = {}
        for name, rows in {**roles, "prediction": probe}.items():
            table(prefix + name, rows)
            role_audits[name] = {"frame_sha256": frame_hash(rows)}
        folds.append({"origin": origin, "roles": role_audits, "support": audit_support(roles, origin), "inherited_iterations": 2})
        base = probe.rename(columns={"month": "target_month"})[KEYS + ["family", "horizon", "channel", "customer_name"]].copy()
        base["actual_value"], base["actual_basis"], base["scoring_eligible"] = 20., "shipment_proxy", True
        base.loc[1, ["actual_value", "actual_basis", "scoring_eligible"]] = [np.nan, "unavailable", False]
        base["fallback_reason"], base["prediction"], base["clipped"] = None, 12., False
        base.loc[2, ["actual_value", "prediction", "fallback_reason"]] = [0., 0., "inactive_lifecycle"]
        for model, point in (("B1", 12.), ("B2", 18.), ("A_ALL", 17.), ("C_25", 17.75)):
            rows = base.assign(model_id=model, prediction=point)
            if model == "A_ALL":
                rows.loc[rows.sku_id.eq("A"), "prediction"] = 12.
            if model == "C_25":
                rows.loc[rows.sku_id.eq("A"), "prediction"] = .75 * 18 + .25 * 12
            rows.loc[rows.fallback_reason.eq("inactive_lifecycle"), "prediction"] = 0.
            rows["forecast_integer"] = np.floor(rows.prediction + .5).astype("int64")
            rows["raw_prediction"] = rows.prediction
            predictions.append(rows)
    reference = pd.concat(predictions, ignore_index=True)
    table("predictions", reference)
    write_json(source / "fits.json", [{"model_id": "A_ALL", "origin_month": origin, "selected_iterations": 2}
        for origin in protocol.DEVELOPMENT_ORIGINS])
    artifacts.append({"artifact_kind": "fits", "relative_path": "fits.json", "sha256": file_hash(source / "fits.json")})
    write_json(source / "manifest.json", {"run_id": "synthetic", "artifacts": artifacts})
    inputs = {"source_run_id": "synthetic-run", "numeric_features": numeric, "folds": folds, "populations": [
        {"model_id": model, "predicted_rows": len(rows), "scored_rows": int(rows.scoring_eligible.sum()),
            "population_sha256": frame_hash(rows[KEYS + SHARED].sort_values(KEYS).reset_index(drop=True))}
        for model, rows in reference.groupby("model_id")]}
    monkeypatch.setattr(protocol, "SOURCE_BUNDLE", "synthetic")
    monkeypatch.setattr(protocol, "SOURCE_MANIFEST", file_hash(source / "manifest.json"))
    monkeypatch.setattr(protocol, "inspect_inputs", lambda *args: inputs)
    monkeypatch.setattr(protocol, "source_identity", lambda: {"commit": "synthetic-source", "working_tree_status": "", "source_hashes": {"fixture": "unchanged"}})
    production_recipe = protocol.recipe
    monkeypatch.setattr(protocol, "recipe", lambda: production_recipe() | {"selector_maximum": 3})
    freeze = protocol.freeze_objectives(output)
    return output, freeze


def test_production_protocol_has_fixed_matrix_and_full_selector_budget():
    policy = protocol.recipe()
    assert policy["selector_maximum"] == 300
    assert len(policy["candidates"]) == 7
    assert policy["limits"] == {"saved_refit_models": 28, "temporary_selectors": 8, "threads": 4, "parallel_fits": 1}


def test_bounded_matrix_replays_every_model_and_blend_and_rejects_retry(frozen):
    output, freeze = frozen
    bundle = benchmark_objectives(output, freeze)
    report = verify_objectives(bundle, output)
    assert report["status"] == "valid" and report["reloaded_models"] == 16  # 8 objectives + 2 families + 6 bands
    assert report["prediction_rows"] == 114 * 11
    assert report["maximum_prediction_error"] < 1e-9
    with pytest.raises(FileExistsError):
        benchmark_objectives(output, freeze)
    manifest = json.loads((bundle / "manifest.json").read_text())
    # Rehash maliciously changed component points; semantic replay must still fail.
    path = bundle / "predictions.parquet"
    rows = pd.read_parquet(path)
    index = rows.index[rows.model_id.eq("V2_B_GLOBAL50") & rows.prediction.gt(0)][0]
    rows.loc[index, "prediction"] += 1.
    rows.to_parquet(path, index=False)
    next(a for a in manifest["artifacts"] if a["relative_path"] == path.name)["sha256"] = file_hash(path)
    write_json(bundle / "manifest.json", manifest)
    with pytest.raises(ValueError, match="reproduce"):
        verify_objectives(bundle, output)


def test_freeze_rejects_changed_protocol_source_and_input_before_fit(frozen, monkeypatch):
    output, freeze = frozen
    monkeypatch.setattr("celeris.objective_benchmark.fit_fixed", lambda *a, **k: pytest.fail("must not fit"))
    original = (freeze / "protocol.json").read_bytes()
    (freeze / "protocol.json").write_bytes(original + b" ")
    with pytest.raises(ValueError, match="bytes changed"):
        benchmark_objectives(output, freeze)
    (freeze / "protocol.json").write_bytes(original)
    monkeypatch.setattr(protocol, "source_identity", lambda: {"commit": "changed"})
    with pytest.raises(ValueError, match="source"):
        benchmark_objectives(output, freeze)


def test_rehashed_policy_changes_and_modified_input_fail_closed(frozen, monkeypatch):
    output, freeze = frozen
    monkeypatch.setattr("celeris.objective_benchmark.fit_fixed", lambda *a, **k: pytest.fail("must not fit"))
    receipt, policy = protocol.read_freeze(freeze)
    original_policy, original_receipt = copy.deepcopy(policy), copy.deepcopy(receipt)
    policy["improvement"]["pooled_wape_ratio"] = 1.5
    write_json(freeze / "protocol.json", policy)
    receipt["protocol_sha256"] = file_hash(freeze / "protocol.json")
    write_json(freeze / "freeze.json", receipt)
    with pytest.raises(ValueError, match="Unsupported"):
        benchmark_objectives(output, freeze)
    write_json(freeze / "protocol.json", original_policy)
    write_json(freeze / "freeze.json", original_receipt)
    source = protocol.source_bundle(output, original_policy)
    with (source / "features_2022_12_inner_fit.parquet").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        benchmark_objectives(output, freeze)


def test_selector_failure_is_retained_without_retry_or_population_shrinkage(frozen, monkeypatch):
    output, freeze = frozen
    import celeris.objective_benchmark as runner
    real = runner.select_iterations
    calls = []
    def fail_poisson(inner, validation, numeric, objective, **kwargs):
        calls.append(objective)
        if objective == "Poisson":
            raise ValueError("synthetic numerical failure")
        return real(inner, validation, numeric, objective, **kwargs)
    monkeypatch.setattr(runner, "select_iterations", fail_poisson)
    bundle = benchmark_objectives(output, freeze)
    outcomes = json.loads((bundle / "outcomes.json").read_text())
    failed = next(r for r in outcomes if r["model_id"] == "V2_A_POISSON")
    assert failed["status"] == "failed" and "numerical" in failed["reason"]
    assert calls.count("Poisson") == 1
    assert verify_objectives(bundle, output)["prediction_rows"] == 114 * 10


def test_selection_keeps_old_screens_and_requires_material_c25_improvement(frozen):
    output, freeze = frozen
    receipt, policy = protocol.read_freeze(freeze)
    from celeris.objective_benchmark import load_inputs
    reference, _, features = load_inputs(protocol.source_bundle(output, policy), policy)
    base = reference.loc[reference.model_id.eq("C_25")].copy()
    near = base.assign(model_id="V2_TEST", prediction=base.prediction * 1.00001)
    selected, tables = select_objectives(pd.concat([reference, near]), features, policy["old_policy"], ["V2_TEST"])
    assert selected == "C_25"
    assert not tables["selection_gates"].query("gate == 'c25:pooled_wape'").passed.iloc[0]
    better = base.assign(model_id="V2_TEST", prediction=19.8)
    better.loc[better.fallback_reason.eq("inactive_lifecycle"), "prediction"] = 0.
    selected, _ = select_objectives(pd.concat([reference, better]), features, policy["old_policy"], ["V2_TEST"])
    assert selected == "V2_TEST"
    broken = better.copy()
    broken.loc[broken.index[0], "scoring_eligible"] = False
    with pytest.raises(ValueError, match="population"):
        select_objectives(pd.concat([reference, broken]), features, policy["old_policy"], ["V2_TEST"])


def test_zero_reference_error_and_zero_mass_cohorts_are_explicit(frozen):
    output, freeze = frozen
    _, policy = protocol.read_freeze(freeze)
    from celeris.objective_benchmark import load_inputs
    reference, _, features = load_inputs(protocol.source_bundle(output, policy), policy)
    inactive = reference.fallback_reason.eq("inactive_lifecycle")
    reference.loc[inactive, "actual_basis"] = "known_requested"
    c25 = reference.model_id.eq("C_25")
    reference.loc[c25, "prediction"] = reference.loc[c25, "actual_value"].fillna(20.)
    candidate = reference.loc[c25].assign(model_id="V2_TEST")
    selected, tables = select_objectives(pd.concat([reference, candidate]), features, policy["old_policy"], ["V2_TEST"])
    assert selected == "C_25"  # Zero bias cannot improve by another 0.25 percentage point.
    gates = tables["selection_gates"].set_index("gate")
    assert gates.loc["c25:pooled_wape", "passed"]
    assert not gates.loc["c25:pooled_absolute_bias", "passed"]
    assert tables["pooled_metrics"].relative_wape_gain_vs_C_25.isna().all()
    zero_mass = tables["cohort_metrics"].query("slice_dimension == 'actual_basis' and slice_value == 'known_requested'")
    assert len(zero_mass) and zero_mass.wape.isna().all()
    assert zero_mass.ratio_status.eq("undefined_zero_actual_sum").all()


def test_rehashed_inherited_tree_count_change_is_rejected(frozen):
    output, freeze = frozen
    receipt, policy = protocol.read_freeze(freeze)
    policy["inputs"]["folds"][0]["inherited_iterations"] = 4
    write_json(freeze / "protocol.json", policy)
    receipt["protocol_sha256"] = file_hash(freeze / "protocol.json")
    write_json(freeze / "freeze.json", receipt)
    with pytest.raises(ValueError, match="Inherited"):
        benchmark_objectives(output, freeze)
