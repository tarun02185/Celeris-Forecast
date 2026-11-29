"""Frozen v2 improvement screens, retaining the original B2 selection screens."""
import numpy as np
import pandas as pd

from .backtest import aggregate_metrics
from .challengers import select_challenger
from .diagnostics import attach_cohorts, residual_metrics

IMPROVEMENT = {"pooled_wape_ratio": .99, "pooled_abs_bias_reduction": .0025,
    "fold_wape_ratio": 1.01, "fold_abs_bias_increase": .005, "cohort_wape_ratio": 1.05}


def select_objectives(predictions, features, old_policy, candidates):
    _, pooled, folds, old_gates = select_challenger(predictions, features, old_policy)
    rows = attach_cohorts(predictions, features)
    pooled_index = pooled.set_index("model_id")
    fold_index = folds.set_index(["model_id", "origin_month"])
    gates = old_gates.loc[old_gates.model_id.isin(candidates)].copy()
    gates["reference"] = "B2"
    gates["assessable"] = True
    additions = []
    def gate(model, name, value, limit):
        assessable = value is not None and limit is not None and np.isfinite(value) and np.isfinite(limit)
        additions.append({"model_id": model, "gate": name, "passed": bool(assessable and value <= limit),
            "value": value, "limit": limit, "reference": "C_25", "assessable": bool(assessable)})
    ref = pooled_index.loc["C_25"]
    for model in candidates:
        candidate = pooled_index.loc[model]
        gate(model, "c25:pooled_wape", candidate.wape, ref.wape * IMPROVEMENT["pooled_wape_ratio"])
        gate(model, "c25:pooled_absolute_bias", abs(candidate.bias), abs(ref.bias) - IMPROVEMENT["pooled_abs_bias_reduction"])
        for origin in folds.origin_month.unique():
            value, base = fold_index.loc[(model, origin)], fold_index.loc[("C_25", origin)]
            gate(model, f"c25:{origin:%Y-%m}:wape", value.wape, base.wape * IMPROVEMENT["fold_wape_ratio"])
            gate(model, f"c25:{origin:%Y-%m}:bias", abs(value.bias), abs(base.bias) + IMPROVEMENT["fold_abs_bias_increase"])
    support = old_policy["selection"]
    for dimension in support["cohort_dimensions"]:
        metrics = aggregate_metrics(rows, ("model_id", "origin_month", dimension))
        indexed = metrics.set_index(["model_id", "origin_month", dimension])
        for base in metrics.loc[metrics.model_id.eq("B2")].to_dict("records"):
            origin, value = base["origin_month"], base[dimension]
            total = fold_index.loc[("B2", origin), "actual_sum"]
            supported = (base["n"] >= support["cohort_minimum_labels"]
                and base["series_n"] >= support["cohort_minimum_series"]
                and base["actual_sum"] > 0
                and base["actual_sum"] >= total * support["cohort_minimum_actual_share"])
            if not supported:
                continue
            reference = indexed.loc[("C_25", origin, value)]
            for model in candidates:
                candidate = indexed.loc[(model, origin, value)]
                gate(model, f"c25:{origin:%Y-%m}:{dimension}:{value}", candidate.wape,
                    reference.wape * IMPROVEMENT["cohort_wape_ratio"])
    gates = pd.concat([gates, pd.DataFrame(additions)], ignore_index=True)
    passing = gates.groupby("model_id").passed.all() if len(gates) else pd.Series(dtype=bool)
    eligible = pooled.loc[pooled.model_id.isin(passing.loc[passing].index)].assign(absolute_bias=lambda r: r.bias.abs())
    eligible = eligible.sort_values(["wape", "absolute_bias", "model_id"])
    selected = str(eligible.iloc[0].model_id) if len(eligible) else "C_25"
    for reference in ("B2", "A_ALL", "C_25"):
        reference_wape = pooled_index.loc[reference, "wape"]
        assessable = pd.notna(reference_wape) and reference_wape > 0
        pooled[f"relative_wape_gain_vs_{reference}"] = 1 - pooled.wape / reference_wape if assessable else np.nan
        pooled[f"relative_wape_gain_status_vs_{reference}"] = "available" if assessable else "undefined_reference_wape"
        pooled[f"absolute_bias_change_vs_{reference}"] = pooled.bias.abs() - abs(pooled_index.loc[reference, "bias"])
    cohorts = residual_metrics(rows)
    # Report original B2 support separately from descriptive >=100-label cohorts.
    keys = ["origin_month", "slice_dimension", "slice_value"]
    baseline = cohorts.loc[cohorts.model_id.eq("B2"), keys + ["n", "series_n", "actual_sum"]].copy()
    baseline["selection_supported"] = [
        r.n >= support["cohort_minimum_labels"] and r.series_n >= support["cohort_minimum_series"]
        and r.actual_sum > 0 and r.actual_sum >= fold_index.loc[("B2", r.origin_month), "actual_sum"] * support["cohort_minimum_actual_share"]
        and r.slice_dimension in support["cohort_dimensions"] for r in baseline.itertuples()]
    cohorts = cohorts.merge(baseline[keys + ["selection_supported"]], on=keys, validate="many_to_one")
    for table in (pooled, folds, cohorts):
        table["ratio_status"] = np.select([table.n.eq(0), table.actual_sum.eq(0)],
            ["undefined_no_scored_labels", "undefined_zero_actual_sum"], default="available")
    return selected, {"pooled_metrics": pooled, "fold_metrics": folds, "selection_gates": gates, "cohort_metrics": cohorts}
