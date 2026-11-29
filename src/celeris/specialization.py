"""Training-only support gates and exact, full-population specialization routing."""
import json

import numpy as np
import pandas as pd

from .challengers import ROLES, check_roles
from .diagnostics import KEYS, SHARED

BANDS = ((1, 6), (7, 12), (13, 19))
FAMILY_SUPPORT = {"rows": 5000, "pairs": 50, "origins": 6,
    "horizon_rows": 100, "horizon_pairs": 10}
BAND_SUPPORT = {"rows": 5000, "pairs": 50, "horizon_rows": 100}


def validate_roles(roles, origin):
    if set(roles) != set(ROLES):
        raise ValueError("Exactly the three declared training roles are required")
    origin = pd.Timestamp(origin)
    if origin.day != 1 or origin != origin.normalize():
        raise ValueError("Development origins must be month starts")
    check_roles(roles, origin)
    inner = origin - pd.DateOffset(months=6)
    for role, rows in roles.items():
        delta = (rows.target_month.dt.year - rows.origin_month.dt.year) * 12 + rows.target_month.dt.month - rows.origin_month.dt.month
        if (not rows.horizon.between(1, 19).all() or not delta.eq(rows.horizon).all()
                or not rows.target_month.dt.day.eq(1).all() or not rows.origin_month.dt.day.eq(1).all()
                or rows[KEYS].isna().any().any()):
            raise ValueError("Invalid development example keys or horizons")
        if role != "inner_validation" and not rows.origin_month.lt(inner if role == "inner_fit" else origin).all():
            raise ValueError("Training example origin must precede its fit cutoff")
    if not roles["inner_validation"].target_month.gt(inner).all():
        raise ValueError("Inner training and validation outcomes overlap")


def horizon_band(horizons):
    values = pd.Series(horizons, copy=False)
    if not values.isin(range(1, 20)).all():
        raise ValueError("Invalid specialization horizon")
    return pd.Series(np.select([values.le(6), values.le(12)], ["1-6", "7-12"],
        default="13-19"), index=values.index)


def support_counts(rows, horizons, *, family):
    limits = FAMILY_SUPPORT if family else BAND_SUPPORT
    per_horizon = []
    failures = []
    pairs = len(rows[["sku_id", "region"]].drop_duplicates())
    origins = rows.origin_month.nunique()
    mass = float(rows.target_value.sum())
    if len(rows) < limits["rows"]:
        failures.append("insufficient_rows")
    if pairs < limits["pairs"]:
        failures.append("insufficient_pairs")
    if family and origins < limits["origins"]:
        failures.append("insufficient_origins")
    if family and mass <= 0:
        failures.append("nonpositive_target_mass")
    for horizon in horizons:
        part = rows.loc[rows.horizon.eq(horizon)]
        count = len(part[["sku_id", "region"]].drop_duplicates())
        per_horizon.append({"horizon": horizon, "rows": len(part), "pairs": count})
        if len(part) < limits["horizon_rows"]:
            failures.append(f"horizon_{horizon}_rows")
        if family and count < limits["horizon_pairs"]:
            failures.append(f"horizon_{horizon}_pairs")
    return {"supported": not failures, "failures": failures, "rows": len(rows),
        "pairs": pairs, "origins": int(origins), "target_sum": mass, "horizons": per_horizon}


def audit_support(roles, origin):
    validate_roles(roles, origin)
    # Family values come only from permitted training roles, never outer truth.
    families = sorted((set(roles["inner_fit"].family.dropna()) | set(roles["refit"].family.dropna())) - {"__UNKNOWN__"})
    records = []
    for family in families:
        counts = {role: support_counts(rows.loc[rows.family.eq(family)], range(1, 20), family=True)
            for role, rows in roles.items() if role in {"inner_fit", "refit"}}
        records.append({"kind": "family", "value": family,
            "supported": all(c["supported"] for c in counts.values()), "roles": counts})
    for low, high in BANDS:
        train = roles["refit"].loc[roles["refit"].horizon.between(low, high)]
        counts = support_counts(train, range(low, high + 1), family=False)
        records.append({"kind": "band", "value": f"{low}-{high}",
            "supported": counts["supported"], "roles": {"refit": counts}})
    return records


def route_predictions(baseline, global_predictions, probe, replacements, *, kind, model_id, weight=1.):
    """Route raw specialized points by saved origin features, then apply B1 masks.

    Replacements map supported family/band to a frame containing KEYS and raw_prediction.
    Their keys must exactly partition each selected group's prediction population.
    All other keys use saved global A_ALL. A 50% blend operates on continuous points.
    """
    if kind not in {"family", "band"} or weight not in {0.5, 1.}:
        raise ValueError("Undeclared specialization routing")
    b = baseline.sort_values(KEYS).reset_index(drop=True)
    g = global_predictions.sort_values(KEYS).reset_index(drop=True)
    p = probe.rename(columns={"month": "target_month"}).sort_values(KEYS).reset_index(drop=True)
    for rows in (b, g, p):
        if rows.duplicated(KEYS).any() or rows[KEYS].isna().any().any():
            raise ValueError("Invalid routing keys")
    pd.testing.assert_frame_equal(b[KEYS + SHARED], g[KEYS + SHARED])
    pd.testing.assert_frame_equal(b[KEYS], p[KEYS], check_dtype=False, check_exact=True)
    if not b.family.equals(p.family):
        raise ValueError("Family routing differs from saved origin assignments")
    if not p.feature_cutoff.eq(p.origin_month).all() or not p.horizon.eq(b.horizon).all():
        raise ValueError("Routing features must match origin and horizon")
    if not np.isfinite(g.prediction).all() or not g.prediction.ge(0).all():
        raise ValueError("Invalid global fallback predictions")
    band = horizon_band(p.horizon)
    route = p.family if kind == "family" else band
    result = g.copy()
    result["model_id"] = model_id
    result["specialization_group"] = route
    result["specialization_supported"] = False
    result["prediction_source"] = "A_ALL"
    result["global_component_prediction"] = g.prediction
    result["specialist_raw_prediction"] = np.nan
    result["specialist_component_prediction"] = np.nan
    for name, predictions in replacements.items():
        mask = route.eq(name).fillna(False)
        expected_keys = p.loc[mask, KEYS].reset_index(drop=True)
        actual = predictions.sort_values(KEYS).reset_index(drop=True)
        if actual.duplicated(KEYS).any():
            raise ValueError("Duplicate replacement keys")
        pd.testing.assert_frame_equal(expected_keys, actual[KEYS], check_dtype=False, check_exact=True)
        raw = actual.raw_prediction.to_numpy(dtype=float)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite specialized predictions")
        specialized = b.loc[mask, "prediction"].to_numpy(dtype=float).copy()
        use = (p.loc[mask, "observed_count_12"].fillna(0).ge(3)
            & ~b.loc[mask, "fallback_reason"].eq("inactive_lifecycle")).to_numpy()
        specialized[use] = np.maximum(raw[use], 0)
        result.loc[mask, "prediction"] = (1 - weight) * g.loc[mask, "prediction"] + weight * specialized
        result.loc[mask, "specialist_raw_prediction"] = raw
        result.loc[mask, "specialist_component_prediction"] = specialized
        result.loc[mask, "specialization_supported"] = True
        used = mask & p.observed_count_12.fillna(0).ge(3) & ~b.fallback_reason.eq("inactive_lifecycle")
        result.loc[used, "prediction_source"] = "specialist" if weight == 1 else "A_ALL50_specialist50"
        result.loc[used, "clipped"] = raw[use] < 0
    inactive = b.fallback_reason.eq("inactive_lifecycle")
    short = p.observed_count_12.fillna(0).lt(3) & ~inactive
    result.loc[short | inactive, "prediction"] = b.loc[short | inactive, "prediction"]
    result.loc[inactive, "prediction_source"] = "inactive_lifecycle"
    result.loc[short, "prediction_source"] = "short_history_B1"
    result.loc[inactive, "fallback_reason"] = "inactive_lifecycle"
    result.loc[short, "fallback_reason"] = model_id.lower() + "_short_history_b1"
    result.loc[~(short | inactive), "fallback_reason"] = None
    result["forecast_integer"] = np.floor(result.prediction + .5).astype("int64")
    result["raw_prediction"] = result.prediction
    result["forecast_basis"] = "development_only_fixed_specialization"
    result["assumptions_json"] = json.dumps({"global": "A_ALL", "specialist_weight": weight,
        "routing": kind, "activation": "none", "constraints": "B1 short history and lifecycle"})
    if not result.loc[inactive, "prediction"].eq(0).all():
        raise ValueError("Specialization changed lifecycle zeros")
    return result
