import copy

import numpy as np
import pandas as pd
import pytest

from celeris.backtest import evaluate_baselines
from celeris.diagnostics import KEYS
from celeris.specialization import audit_support, horizon_band, route_predictions, support_counts, validate_roles
from celeris.training import TemporalExamples
from test_repairs_prices_backtest import temporal_frames


@pytest.fixture
def roles(temporal_frames):
    builder = TemporalExamples(temporal_frames)
    return {"refit": builder.build("2022-12"), "inner_fit": builder.build("2022-06"),
        "inner_validation": builder.labelled_at("2022-06", "2022-12")}


@pytest.mark.parametrize("mutation", ["role", "future", "weight", "horizon", "cutoff", "inner_origin", "duplicate"])
def test_role_guard_rejects_leakage_and_malformed_populations(roles, mutation):
    validate_roles(roles, "2022-12")
    rows = roles["inner_fit"]
    if mutation == "role":
        roles["outer"] = roles["refit"]
    elif mutation == "future":
        rows.loc[0, "target_month"] = pd.Timestamp("2025-04")
    elif mutation == "weight":
        rows.loc[0, "sample_weight"] = 0.5
    elif mutation == "horizon":
        rows.loc[0, "horizon"] = 0
    elif mutation == "cutoff":
        rows.loc[0, "fit_cutoff"] = pd.Timestamp("2022-12")
    elif mutation == "inner_origin":
        roles["inner_validation"].loc[0, "origin_month"] = pd.Timestamp("2022-07")
    else:
        roles["inner_fit"] = pd.concat([rows, rows.iloc[:1]])
    with pytest.raises(ValueError):
        validate_roles(roles, "2022-12")


def test_only_month_start_development_origins_allowed(roles):
    for origin in ("2025-03", "2022-12-02", "2022-12-01 12:00"):
        with pytest.raises(ValueError):
            validate_roles(roles, origin)


def test_support_does_not_consult_inner_validation_labels(roles):
    before = audit_support(roles, "2022-12")
    roles["inner_validation"]["target_value"] = 100000.
    assert audit_support(roles, "2022-12") == before
    assert all(not row["supported"] for row in before)


def test_family_and_band_support_boundaries():
    rows = pd.DataFrame([{"horizon": h, "sku_id": str(pair), "region": "R",
        "origin_month": pd.Timestamp("2020-01") + pd.DateOffset(months=origin), "target_value": 1.}
        for h in range(1, 20) for pair in range(50) for origin in range(6)])
    counts = support_counts(rows, range(1, 20), family=True)
    assert counts["supported"] and counts["rows"] == 5700 and counts["pairs"] == 50
    without_pair = rows.loc[rows.sku_id.ne("49")]
    assert "insufficient_pairs" in support_counts(without_pair, range(1, 20), family=True)["failures"]
    no_mass = rows.assign(target_value=0.)
    assert "nonpositive_target_mass" in support_counts(no_mass, range(1, 20), family=True)["failures"]
    broken = rows.loc[~(rows.horizon.eq(19) & rows.sku_id.ge("2"))]
    assert "horizon_19_rows" in support_counts(broken, range(1, 20), family=True)["failures"]
    band = pd.concat([rows.loc[rows.horizon.ge(13)]] * 3, ignore_index=True)
    assert support_counts(band, range(13, 20), family=False)["supported"]
    assert not support_counts(band.iloc[:4999], range(13, 20), family=False)["supported"]


def test_horizon_partition_boundaries_and_invalid_values():
    assert horizon_band(pd.Series([1, 6, 7, 12, 13, 19])).tolist() == ["1-6", "1-6", "7-12", "7-12", "13-19", "13-19"]
    for value in (0, 20, 1.5, np.nan):
        with pytest.raises(ValueError, match="horizon"):
            horizon_band([value])


@pytest.fixture
def routing(temporal_frames):
    tables, _ = evaluate_baselines(temporal_frames)
    base = tables["backtest_prediction"].query("model_id == 'B1'").sort_values(KEYS).reset_index(drop=True)
    base["fallback_reason"] = None
    base["prediction"] = 10.
    base.loc[0, ["prediction", "fallback_reason"]] = [0., "inactive_lifecycle"]
    global_points = base.assign(model_id="A_ALL", prediction=20.)
    global_points.loc[0, "prediction"] = 0.
    global_points.loc[1, "prediction"] = 10.
    probe = base[KEYS + ["horizon", "family"]].rename(columns={"target_month": "month"}).copy()
    probe["feature_cutoff"] = probe.origin_month
    probe["observed_count_12"] = 12
    probe.loc[1, "observed_count_12"] = 2
    return base, global_points, probe


@pytest.mark.parametrize("weight", [0.5, 1.])
def test_exact_routing_preserves_fallbacks_lifecycle_and_continuous_blend(routing, weight):
    base, global_points, probe = routing
    family = probe.family.iloc[0]
    raw = base.loc[probe.family.eq(family), KEYS].assign(raw_prediction=30.5)
    result = route_predictions(base, global_points, probe, {family: raw}, kind="family", model_id="test", weight=weight)
    pd.testing.assert_frame_equal(result[KEYS], base[KEYS])
    assert result.prediction.iloc[:2].tolist() == [0., 10.]
    assert result.prediction_source.iloc[:2].tolist() == ["inactive_lifecycle", "short_history_B1"]
    expected = 30.5 if weight == 1 else 25.25
    selected = result.specialization_supported & result.prediction_source.str.contains("specialist")
    assert result.loc[selected, "prediction"].eq(expected).all()
    assert result.loc[selected, "forecast_integer"].eq(np.floor(expected + .5)).all()
    assert result.loc[~result.specialization_supported, "prediction"].equals(global_points.loc[~result.specialization_supported, "prediction"])


def test_routing_handles_unknown_family_without_losing_rows(routing):
    base, global_points, probe = routing
    base.loc[2, "family"] = None
    global_points.loc[2, "family"] = None
    probe.loc[2, "family"] = None
    result = route_predictions(base, global_points, probe, {}, kind="family", model_id="test")
    assert len(result) == len(base)
    assert result.prediction.iloc[2] == global_points.prediction.iloc[2]
    assert not result.specialization_supported.any()


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "nonfinite", "mask", "cutoff"])
def test_routing_fails_on_incomplete_changed_or_invalid_population(routing, mutation):
    base, global_points, probe = copy.deepcopy(routing)
    raw = base.loc[probe.horizon.le(6), KEYS].assign(raw_prediction=30.)
    if mutation == "missing":
        raw = raw.iloc[1:]
    elif mutation == "duplicate":
        raw = pd.concat([raw, raw.iloc[:1]])
    elif mutation == "nonfinite":
        raw.iloc[0, raw.columns.get_loc("raw_prediction")] = np.inf
    elif mutation == "mask":
        global_points.loc[0, "scoring_eligible"] = not global_points.scoring_eligible.iloc[0]
    else:
        probe.loc[0, "feature_cutoff"] = pd.Timestamp("2025-04")
    with pytest.raises((ValueError, AssertionError)):
        route_predictions(base, global_points, probe, {"1-6": raw}, kind="band", model_id="test")
