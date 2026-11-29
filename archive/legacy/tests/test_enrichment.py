import numpy as np
import pandas as pd
import pytest

from celeris.enrichment import OriginEnrichment, HISTORY_FEATURES, MACRO_FEATURES


def macro_rows():
    return pd.DataFrame({"Date": pd.date_range("2021-01-01", periods=36, freq="MS").strftime("%Y-%m"),
        "ISM_Manufacturing_PMI": [str(40 + i) for i in range(36)]})


def history_rows():
    return pd.DataFrame({"origin_month": pd.to_datetime(["2022-12"] * 3), "feature_cutoff": pd.to_datetime(["2022-12"] * 3),
        "horizon": [1, 2, 19], "mean_3": [20., 0., np.nan], "mean_6": [15., 0., 2.], "mean_12": [10., 0., 4.],
        "std_12": [5., 0., 1.], "positive_count_12": [6, 0, 3], "observed_count_12": [12, 12, 3],
        "zero_share_3": [0., 1., np.nan], "zero_share_12": [.5, 1., 0.], "lag_1": [30., 0., np.nan]})


def test_history_features_preserve_unknowns_zeros_and_horizon():
    result = OriginEnrichment(macro_rows()).transform(history_rows())
    assert result.mean_3_ratio_12.iloc[0] == 2
    assert result.positive_mean_12.iloc[0] == 20
    assert result.horizon_level_change.iloc[0] == pytest.approx(10 / 12)
    assert result.mean_3_minus_12.iloc[1] == 0
    assert np.isnan(result.mean_3_ratio_12.iloc[1]) and np.isnan(result.cv_12.iloc[1])
    assert np.isnan(result.positive_mean_12.iloc[1])
    assert np.isnan(result.mean_3_minus_12.iloc[2])
    assert not np.isinf(result[HISTORY_FEATURES + MACRO_FEATURES].to_numpy()).any()


def test_macro_release_policy_future_isolation_and_provenance():
    raw = macro_rows()
    builder = OriginEnrichment(raw)
    original = builder.transform(history_rows())
    assert original.macro_pmi_lag_1.eq(62).all()  # November 2022, not December.
    assert original.macro_pmi_lag_3.eq(60).all()
    assert original.macro_pmi_change_3.eq(3).all()
    assert original.macro_pmi_hold_last.eq(62).all()
    assert original.macro_pmi_age_months.eq(1).all()
    changed = raw.copy()
    changed.loc[changed.Date.ge("2022-12"), "ISM_Manufacturing_PMI"] = "99999"
    revised = OriginEnrichment(changed)
    pd.testing.assert_frame_equal(original, revised.transform(history_rows()))
    pd.testing.assert_frame_equal(builder.provenance(), revised.provenance())
    assert len(builder.provenance()) == 8
    assert builder.provenance().measured_month_cutoff.eq("2022-11-01").all()
    assert original.macro_ev_hold_last.isna().all()  # Absent indicator is not fabricated.
    with pytest.raises(ValueError, match="locked"):
        builder.macro_at("2025-04")


def test_macro_gaps_staleness_duplicates_and_uncertain_scales():
    raw = macro_rows()
    raw.loc[raw.Date.ge("2022-09"), "ISM_Manufacturing_PMI"] = ""
    result = OriginEnrichment(raw).transform(history_rows())
    assert result.macro_pmi_hold_last.isna().all()  # August is four months old.
    assert result.macro_pmi_age_months.eq(4).all()
    raw = macro_rows()
    duplicate = raw.loc[raw.Date.eq("2022-11")].assign(ISM_Manufacturing_PMI="70")
    raw = pd.concat([raw, duplicate], ignore_index=True)
    result = OriginEnrichment(raw).transform(history_rows())
    assert result.macro_pmi_lag_1.isna().all()  # A provisional median is not measured truth.
    assert result.macro_pmi_hold_last.eq(61).all() and result.macro_pmi_age_months.eq(2).all()
    raw.loc[raw.Date.eq("2022-10"), "ISM_Manufacturing_PMI"] = "999"
    result = OriginEnrichment(raw).transform(history_rows())
    assert result.macro_pmi_hold_last.eq(60).all()
    old = OriginEnrichment(pd.DataFrame({"Date": ["2019-01"], "Auto_Production_YoY_Pct": ["-.015"]}))
    assert np.isnan(old.macro_at("2019-02")["macro_auto_yoy_hold_last"])


def test_enrichment_requires_origin_features_and_handles_empty_prefix():
    builder = OriginEnrichment(macro_rows())
    assert np.isnan(builder.macro_at("2019-03")["macro_pmi_hold_last"])
    rows = history_rows()
    rows.loc[0, "feature_cutoff"] = pd.Timestamp("2023-01")
    with pytest.raises(ValueError, match="origin-local"):
        builder.transform(rows)
    assert set(HISTORY_FEATURES + MACRO_FEATURES).issubset(builder.transform(rows.iloc[:0]).columns)
