import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from celeris.intervals import (apply_intervals, benchmark_intervals, evaluate_gates, fit_pools,
                               interval_metrics, load_interval_protocol, validate_residuals)
from celeris.residual_bank import build_residual_bank, load_bank_protocol
from celeris.storage import file_hash, validate_artifacts, write_json
from celeris.uncertainty import FORECAST_KEY, PREDICTION_COLUMNS
from test_repairs_prices_backtest import temporal_frames
from test_uncertainty import forecasts, uncertainty_run

CONFIG = Path(__file__).resolve().parents[1] / 'config'
POLICY = load_interval_protocol(CONFIG / 'interval_protocol.json')
DECLARED = pd.to_datetime(load_bank_protocol(CONFIG / 'residual_bank_protocol.json')['forecast_origins'])
CUTOFF = pd.Timestamp('2022-12')


def residual_fixture():
    # A large first origin has zero error; four small origins have error 100.
    # Equal-origin weighting must not collapse to the unweighted zero quantile.
    parts = []
    for i, origin in enumerate(DECLARED[:5]):
        n = 500 if i == 0 else 20
        frame = forecasts((origin,), tuple(f'S{j}' for j in range(n)))
        frame = frame.loc[frame.horizon.eq(1)].copy()
        frame['calibration_cutoff'] = CUTOFF
        frame['eligible'] = True
        frame['exclusion_reason'] = 'eligible'
        frame['available_target'] = 10. if i == 0 else 110.
        frame['residual'] = frame.available_target - frame.prediction
        frame['target_basis'] = 'shipment_proxy'
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def test_equal_origin_weighting_exact_horizon_support_and_repeatability():
    residuals = residual_fixture()
    fitted = fit_pools(residuals, CUTOFF, POLICY, DECLARED)
    first = fitted.loc[fitted.horizon.eq(1)]
    assert first.supported.all() and first.radius.eq(100).all()
    assert first.rows.eq(580).all() and first.prior_origins.eq(5).all()
    assert np.quantile(residuals.residual.abs(), .8) == 0
    assert not fitted.loc[fitted.horizon.gt(1), 'supported'].any()
    assert fitted.loc[fitted.horizon.gt(1), 'radius'].isna().all()
    shuffled = residuals.sample(frac=1, random_state=42)
    pd.testing.assert_frame_equal(fitted, fit_pools(shuffled, CUTOFF, POLICY, DECLARED))
    # Many rows from four origins cannot pass the five-origin support gate.
    short = fit_pools(residuals.loc[residuals.origin_month.ne(DECLARED[4])], CUTOFF, POLICY, DECLARED)
    assert not short.supported.any()


def test_family_global_fallback_null_support_and_structural_lifecycle():
    residuals = residual_fixture()
    pools = fit_pools(residuals, CUTOFF, POLICY, DECLARED)
    current = forecasts(('2022-12',), ('A', 'B'))
    current.loc[current.sku_id.eq('B'), 'family'] = 'New family'
    current.loc[current.horizon.eq(3), ['prediction', 'fallback_reason']] = [0., 'inactive_lifecycle']
    result = apply_intervals(current, pools, POLICY)
    assert result.loc[result.horizon.eq(1), 'interval_status'].tolist() == ['family_pool', 'global_pool']
    assert result.loc[result.horizon.eq(1), 'lower_80'].eq(0).all()
    assert result.loc[result.horizon.eq(1), 'upper_80'].eq(110).all()
    assert result.loc[result.horizon.eq(2), 'interval_status'].eq('unsupported').all()
    assert result.loc[result.horizon.eq(2), ['radius', 'lower_80', 'upper_80']].isna().all().all()
    assert result.loc[result.horizon.eq(3), ['radius', 'lower_80', 'upper_80']].eq(0).all().all()
    pd.testing.assert_frame_equal(result[current.columns], current.reset_index(drop=True))
    bad = pools.assign(calibration_cutoff=pd.Timestamp('2023-08'))
    with pytest.raises(ValueError, match='match the forecast origin'):
        apply_intervals(current, bad, POLICY)
    with pytest.raises(ValueError, match='Duplicate'):
        apply_intervals(current, pd.concat([pools, pools.iloc[[0]]]), POLICY)
    current.loc[current.horizon.eq(3), 'prediction'] = 1
    with pytest.raises(ValueError, match='Inactive'):
        apply_intervals(current, pools, POLICY)


@pytest.mark.parametrize('mutation', ['future_origin', 'future_label', 'wrong_cutoff', 'wrong_model', 'estimated',
                                      'inactive', 'residual', 'excluded_value', 'duplicate', 'horizon', 'locked'])
def test_residual_leakage_and_contract_guards(mutation):
    rows = residual_fixture()
    if mutation == 'future_origin': rows.loc[0, 'origin_month'] = CUTOFF
    elif mutation == 'future_label':
        rows.loc[0, 'origin_month'] = pd.Timestamp('2022-09')
        rows.loc[0, 'target_month'] = pd.Timestamp('2023-01')
        rows.loc[0, 'horizon'] = 4
    elif mutation == 'wrong_cutoff': rows.loc[0, 'calibration_cutoff'] = pd.Timestamp('2023-08')
    elif mutation == 'wrong_model': rows.loc[0, 'model_id'] = 'M1'
    elif mutation == 'estimated': rows.loc[0, 'target_basis'] = 'estimated'
    elif mutation == 'inactive': rows.loc[0, 'fallback_reason'] = 'inactive_lifecycle'
    elif mutation == 'residual': rows.loc[0, 'residual'] = 99
    elif mutation == 'excluded_value': rows.loc[0, ['eligible', 'exclusion_reason']] = [False, 'ineligible_label']
    elif mutation == 'duplicate': rows = pd.concat([rows, rows.iloc[[0]]])
    elif mutation == 'horizon': rows.loc[0, 'horizon'] = 19
    elif mutation == 'locked': rows.loc[0, 'target_month'] = pd.Timestamp('2025-04')
    with pytest.raises(ValueError):
        validate_residuals(rows, CUTOFF, DECLARED)


def test_zero_residuals_missing_labels_and_empty_pools_are_distinct():
    rows = residual_fixture()
    rows['available_target'] = 0.
    rows['residual'] = -rows.prediction
    pools = fit_pools(rows, CUTOFF, POLICY, DECLARED)
    assert pools.loc[pools.supported, 'radius'].eq(10).all()
    rows['eligible'], rows['exclusion_reason'] = False, 'missing_label'
    rows[['available_target', 'residual']] = np.nan
    pools = fit_pools(rows, CUTOFF, POLICY, DECLARED)
    assert not pools.supported.any() and pools.radius.isna().all()
    current = forecasts(('2022-12',), ('A',))
    result = apply_intervals(current, pools, POLICY)
    assert not result.interval_available.any()
    empty = fit_pools(rows.iloc[:0], CUTOFF, POLICY, DECLARED)
    assert len(empty) == 19 and not empty.supported.any()


def test_metrics_keep_original_masks_null_denominators_and_inclusive_bounds():
    rows = forecasts(skus=('A',)).groupby('origin_month').head(4).copy()
    rows['actual_value'] = [0., 2., 9., 1e12] * 2
    rows['actual_basis'] = ['shipment_proxy', 'known_requested', 'shipment_proxy', 'estimated'] * 2
    rows['scoring_eligible'] = [True, True, True, False] * 2
    rows['lower_80'], rows['upper_80'] = [0., 0., np.nan, 0.] * 2, [2., 2., np.nan, 2.] * 2
    rows['interval_available'] = rows.lower_80.notna()
    metrics = interval_metrics(rows, POLICY)
    overall = metrics.loc[metrics.dimension.eq('overall')].set_index('origin')
    assert overall.loc['pooled', 'scored_rows'] == 6
    assert overall.loc['pooled', 'interval_scored_rows'] == 4
    assert overall.loc['pooled', 'coverage'] == 4 / 6
    assert overall.loc['pooled', 'coverage_on_available'] == 1
    assert overall.loc['pooled', 'actual_sum'] == 22
    assert overall.loc['pooled', 'interval_score'] == 2
    assert not evaluate_gates(metrics, POLICY).passed.all()
    rows['actual_value'] = 0.
    metrics = interval_metrics(rows, POLICY)
    assert metrics.width_to_actual.isna().all()
    rows['scoring_eligible'] = False
    metrics = interval_metrics(rows, POLICY)
    assert metrics.coverage.isna().all() and not evaluate_gates(metrics, POLICY).passed.all()
    # Known lower and upper misses receive the declared interval-score penalty.
    rows['scoring_eligible'] = True
    rows['actual_value'] = [0., 3., 1., 1.] * 2
    rows['lower_80'], rows['upper_80'], rows['interval_available'] = 1., 2., True
    scored = interval_metrics(rows, POLICY).query("origin == 'pooled' and dimension == 'overall'").iloc[0]
    assert scored.lower_misses == 2 and scored.upper_misses == 2
    assert scored.coverage == .5 and scored.interval_score == pytest.approx(6)


def test_each_fixed_gate_and_supported_cohort_gate_can_reject():
    base = pd.DataFrame([{'origin': origin, 'dimension': 'overall', 'value': 'all', 'availability': 1.,
                         'scored_rows': 100, 'coverage': .8, 'width_to_actual': 1., 'supported_cohort': True}
                        for origin in POLICY['development_origins']])
    assert evaluate_gates(base, POLICY).passed.all()
    for field, value in [('availability', .99), ('scored_rows', 0), ('coverage', .74), ('coverage', .91),
                         ('width_to_actual', 2.01), ('width_to_actual', np.nan)]:
        changed = base.copy()
        changed.loc[0, field] = value
        assert not evaluate_gates(changed, POLICY).passed.all()
    cohort = base.iloc[[0]].assign(dimension='family', value='Parts', coverage=.64)
    assert not evaluate_gates(pd.concat([base, cohort]), POLICY).passed.all()
    cohort['supported_cohort'] = False
    assert evaluate_gates(pd.concat([base, cohort]), POLICY).passed.all()


def test_protocol_is_frozen(tmp_path):
    changed = dict(POLICY, minimum_prior_origins=4)
    path = tmp_path / 'changed.json'
    write_json(path, changed)
    with pytest.raises(ValueError, match='predeclared'):
        load_interval_protocol(path)


def test_comparison_immutability_repeatability_and_truth_read_barrier(uncertainty_run, monkeypatch):
    root, archive, source = uncertainty_run
    bank = build_residual_bank(archive, root, protocol=CONFIG / 'residual_bank_protocol.json')
    before = {path: file_hash(path) for folder in [source, bank] for path in folder.iterdir()}
    active = (root / 'active_run.json').read_bytes()
    original_read = pd.read_parquet
    original_apply = apply_intervals
    fits = []

    def apply_and_record(predictions, pools, policy):
        assert not {'actual_value', 'scoring_eligible'} & set(predictions)
        fits.append(predictions.origin_month.iloc[0])
        return original_apply(predictions, pools, policy)

    def guarded_read(path, *args, **kwargs):
        columns = kwargs.get('columns', [])
        if Path(path) == source / 'backtest_prediction.parquet':
            assert columns
            if 'actual_value' in columns:
                assert fits[-2:] == [pd.Timestamp('2022-12'), pd.Timestamp('2023-08')]
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr('celeris.intervals.apply_intervals', apply_and_record)
    monkeypatch.setattr(pd, 'read_parquet', guarded_read)
    first = benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
    second = benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
    assert first != second
    manifest = json.loads((first / 'manifest.json').read_text())
    validate_artifacts(first, manifest)
    assert len(manifest['artifacts']) == 6
    for artifact in manifest['artifacts']:
        assert (first / artifact['relative_path']).read_bytes() == (second / artifact['relative_path']).read_bytes()
    summary = json.loads((first / 'summary.json').read_text())
    assert summary['decision'] == 'rejected_development_gates' and not summary['activated']
    assert summary['interval_rows'] == 0  # One fixture series cannot meet support.
    intervals = original_read(first / 'interval_prediction.parquet')
    saved = original_read(source / 'backtest_prediction.parquet').query("model_id == 'B1'")
    columns = [*PREDICTION_COLUMNS, 'actual_value', 'actual_basis', 'scoring_eligible']
    pd.testing.assert_frame_equal(intervals[columns].sort_values(FORECAST_KEY).reset_index(drop=True),
                                  saved[columns].sort_values(FORECAST_KEY).reset_index(drop=True))

    def changed_truth(path, *args, **kwargs):
        frame = guarded_read(path, *args, **kwargs)
        if Path(path) == source / 'backtest_prediction.parquet' and 'actual_value' in kwargs.get('columns', []):
            frame['actual_value'] = 1e12
        return frame

    monkeypatch.setattr(pd, 'read_parquet', changed_truth)
    third = benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
    pd.testing.assert_frame_equal(original_read(first / 'interval_pool.parquet'), original_read(third / 'interval_pool.parquet'))
    bounds = [*PREDICTION_COLUMNS, 'lower_80', 'upper_80', 'radius', 'interval_status']
    pd.testing.assert_frame_equal(intervals[bounds], original_read(third / 'interval_prediction.parquet')[bounds])
    assert before == {path: file_hash(path) for path in before}
    assert active == (root / 'active_run.json').read_bytes()


def test_bank_lineage_required_artifacts_and_integrity_fail_closed(uncertainty_run):
    root, archive, source = uncertainty_run
    bank = build_residual_bank(archive, root, protocol=CONFIG / 'residual_bank_protocol.json')
    original = json.loads((bank / 'manifest.json').read_text())
    for field, value in [('source_manifest_sha256', 'bad'), ('source_run_id', 'other'), ('policy_sha256', 'bad')]:
        write_json(bank / 'manifest.json', original | {field: value})
        with pytest.raises(ValueError, match='lineage or protocol'):
            benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
    bad = dict(original, artifacts=[a for a in original['artifacts'] if a['artifact_kind'] != 'residual_input_2022_12'])
    write_json(bank / 'manifest.json', bad)
    with pytest.raises(ValueError, match='registered'):
        benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
    write_json(bank / 'manifest.json', original)
    with pytest.raises(ValueError, match='Invalid residual bank ID'):
        benchmark_intervals(root, '../escape', protocol=CONFIG / 'interval_protocol.json')
    with (bank / 'residual_input_2022_12.parquet').open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='integrity'):
        benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
