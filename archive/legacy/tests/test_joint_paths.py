import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from celeris.joint_paths import (RESIDUAL_COLUMNS, aggregate_evidence, benchmark_paths, empirical_quantiles,
    fit_paths, load_path_protocol, path_gates, sum_metrics, window_evidence)
from celeris.residual_bank import build_residual_bank, load_bank_protocol
from celeris.storage import file_hash, validate_artifacts, write_json
from celeris.uncertainty import FORECAST_KEY, PREDICTION_COLUMNS
from test_uncertainty import forecasts, uncertainty_run
from test_repairs_prices_backtest import temporal_frames

CONFIG = Path(__file__).resolve().parents[1] / 'config'
POLICY = load_path_protocol(CONFIG / 'joint_path_protocol.json')
DECLARED = pd.to_datetime(load_bank_protocol(CONFIG / 'residual_bank_protocol.json')['forecast_origins'])
CUTOFF = pd.Timestamp('2022-12')


def residual_fixture(cutoff=CUTOFF):
    parts = []
    for i, origin in enumerate(DECLARED[:5]):
        rows = forecasts((origin,), tuple(f'D{j:02}' for j in range(20)))
        rows['calibration_cutoff'] = cutoff
        rows['eligible'], rows['exclusion_reason'] = True, 'eligible'
        rows['residual'] = rows.sku_id.str[1:].astype(int).mod(5) * 2 - 4 + rows.horizon.mod(3) + i
        rows['available_target'] = rows.prediction + rows.residual
        rows['target_basis'] = 'shipment_proxy'
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def current_fixture():
    rows = forecasts(('2022-12',), ('A', 'B'))
    rows.loc[rows.sku_id.eq('B'), 'family'] = 'New family'
    rows.loc[rows.horizon.eq(19), ['prediction', 'fallback_reason']] = [0., 'inactive_lifecycle']
    return rows


def test_complete_donors_shared_origins_family_fallback_and_lifecycle():
    fit = fit_paths(residual_fixture(), current_fixture(), CUTOFF, POLICY, DECLARED)
    assert len(fit.donors) == 100 and len(fit.samples) == 160
    assert fit.samples.groupby('prior_origin').size().eq(32).all()
    assert fit.donor_index.shape == (160, 2) and fit.demand.shape == (160, 38)
    catalogue = fit.donors.set_index('donor_index')
    for sample in fit.samples.itertuples():
        assert catalogue.loc[fit.donor_index[sample.sample_id], 'origin_month'].eq(sample.prior_origin).all()
    raw = catalogue[RESIDUAL_COLUMNS].to_numpy()[fit.donor_index].reshape(160, 38) + fit.rows.prediction.to_numpy()
    expected = np.maximum(0, raw)
    expected[:, fit.rows.fallback_reason.eq('inactive_lifecycle')] = 0
    np.testing.assert_array_equal(fit.demand, expected)
    assert fit.rows.loc[fit.rows.sku_id.eq('A'), 'global_pool_samples'].eq(0).all()
    assert fit.rows.loc[fit.rows.sku_id.eq('B'), 'global_pool_samples'].eq(160).all()
    assert fit.rows.loc[fit.rows.horizon.eq(19), ['p10', 'sample_p50', 'p90']].eq(0).all().all()
    assert (fit.rows.p10 <= fit.rows.sample_p50).all() and (fit.rows.sample_p50 <= fit.rows.p90).all()
    pd.testing.assert_frame_equal(fit.rows[PREDICTION_COLUMNS], current_fixture()[PREDICTION_COLUMNS])


def test_draws_are_reproducible_order_invariant_and_do_not_depend_on_other_targets():
    residuals, current = residual_fixture(), current_fixture()
    first = fit_paths(residuals, current, CUTOFF, POLICY, DECLARED)
    shuffled = fit_paths(residuals.sample(frac=1, random_state=9), current.sample(frac=1, random_state=7), CUTOFF, POLICY, DECLARED)
    np.testing.assert_array_equal(first.donor_index, shuffled.donor_index)
    np.testing.assert_array_equal(first.demand, shuffled.demand)
    only_a = fit_paths(residuals, current.loc[current.sku_id.eq('A')], CUTOFF, POLICY, DECLARED)
    np.testing.assert_array_equal(first.demand[:, :19], only_a.demand)
    # Repeated donor rows cannot be used to increase support.
    with pytest.raises(ValueError, match='unique'):
        fit_paths(pd.concat([residuals, residuals.iloc[[0]]]), current, CUTOFF, POLICY, DECLARED)


def test_missing_component_disqualifies_whole_donor_and_insufficient_origins_stay_unavailable():
    residuals = residual_fixture()
    missing = residuals.origin_month.eq(DECLARED[0]) & residuals.sku_id.eq('D00') & residuals.horizon.eq(7)
    residuals.loc[missing, ['eligible', 'exclusion_reason', 'available_target', 'residual']] = [False, 'missing_label', np.nan, np.nan]
    fit = fit_paths(residuals, current_fixture(), CUTOFF, POLICY, DECLARED)
    assert len(fit.donors) == 99 and not len(fit.samples)
    assert fit.demand.shape == (0, 38) and fit.donor_index.shape == (0, 2)
    assert fit.rows.loc[fit.rows.horizon.lt(19), 'p90'].isna().all()
    assert fit.rows.loc[fit.rows.horizon.eq(19), 'p90'].eq(0).all()
    assert not (fit.donors.origin_month.eq(DECLARED[0]) & fit.donors.sku_id.eq('D00')).any()
    empty = fit_paths(residuals.iloc[:0], current_fixture(), CUTOFF, POLICY, DECLARED)
    assert empty.donors.empty and empty.samples.empty


def test_negative_reconstructions_clip_once_and_do_not_change_points():
    current = current_fixture()
    current['prediction'] = 0.
    fit = fit_paths(residual_fixture(), current, CUTOFF, POLICY, DECLARED)
    assert fit.clipped_components > 0 and np.isfinite(fit.demand).all() and (fit.demand >= 0).all()
    assert fit.rows.prediction.eq(0).all()


@pytest.mark.parametrize('damage', ['future_label', 'model', 'residual', 'estimated', 'partial', 'family', 'lifecycle', 'date'])
def test_fit_rejects_invalid_residuals_and_forecast_contract(damage):
    residuals, current = residual_fixture(), current_fixture()
    if damage == 'future_label':
        residuals.loc[0, ['origin_month', 'target_month', 'horizon']] = [pd.Timestamp('2022-09'), pd.Timestamp('2023-01'), 4]
    elif damage == 'model': residuals.loc[0, 'model_id'] = 'M1'
    elif damage == 'residual': residuals.loc[0, 'residual'] = 999.
    elif damage == 'estimated': residuals.loc[0, 'target_basis'] = 'estimated'
    elif damage == 'partial': current = current.iloc[1:]
    elif damage == 'family': current.loc[0, 'family'] = 'Different'
    elif damage == 'lifecycle': current.loc[0, 'fallback_reason'] = 'inactive_lifecycle'
    else: current.loc[0, 'target_month'] += pd.Timedelta(days=1)
    with pytest.raises(ValueError):
        fit_paths(residuals, current, CUTOFF, POLICY, DECLARED)


def evaluation_fixture():
    rows = forecasts(('2022-12',), ('A', 'B'))
    rows['path_row_index'] = np.arange(len(rows))
    rows['actual_value'], rows['actual_basis'], rows['scoring_eligible'] = 10., 'shipment_proxy', True
    # The missing B/h2 component must not become zero or a partial total.
    rows.loc[20, ['actual_value', 'actual_basis', 'scoring_eligible']] = [10000., 'estimated', False]
    demand = np.zeros((2, 38))
    demand[0, [0, 20]] = 20.
    demand[1, [1, 19]] = 20.
    return rows, demand


def test_window_quantiles_sum_samples_first_and_preserve_missing_truth():
    rows, demand = evaluation_fixture()
    result = window_evidence(rows, demand, POLICY)
    assert len(result) == 2 * sum(20 - length for length in POLICY['window_lengths'])
    first = result.query('window_length == 3 and start_horizon == 1').set_index('sku_id')
    assert first.loc['A', 'p90'] == 20.
    assert empirical_quantiles(demand[:, :3])[2].sum() == 40.
    assert first.loc['A', 'actual_value'] == 30.
    assert pd.isna(first.loc['B', 'actual_value']) and not first.loc['B', 'truth_available']
    assert first.loc['B', 'scored_components'] == 2
    assert result.query('start_horizon == 2 and window_length == 19').empty
    no_paths = window_evidence(rows, np.empty((0, len(rows))), POLICY)
    assert no_paths.p90.isna().all() and not no_paths.path_available.any()


def test_cross_series_quantiles_and_full_population_vs_scored_component_truth():
    rows, demand = evaluation_fixture()
    result = aggregate_evidence(rows, demand, POLICY)
    january = result.query("dimension == 'total' and population == 'full'").iloc[0]
    assert january.p90 == 20. and january.actual_value == 20.
    assert empirical_quantiles(demand[:, [0, 19]])[2].sum() == 40.
    february = result.loc[result.target_month.eq(pd.Timestamp('2023-02')) & result.dimension.eq('total')].set_index('population')
    assert pd.isna(february.loc['full', 'actual_value'])
    assert february.loc['scored_components', 'actual_value'] == 10.
    assert february.loc['full', 'selected_components'] == 2
    assert february.loc['scored_components', 'selected_components'] == 1
    metrics = sum_metrics(result, 'aggregate')
    assert metrics.loc[metrics.population.eq('full'), 'truth_groups'].eq(18).all()
    assert metrics.loc[metrics.population.eq('scored_components'), 'truth_groups'].eq(19).all()
    assert metrics.loc[metrics.population.eq('full') & metrics.dimension.eq('total'), 'pinball_90'].iloc[0] == 17.


def test_inverse_cdf_ties_zero_denominators_and_pinball():
    assert empirical_quantiles(np.arange(10.))[2] == 8.
    np.testing.assert_array_equal(empirical_quantiles(np.array([0.])), [0., 0., 0.])
    for bad in [np.array([]), np.array([-1.]), np.array([np.inf])]:
        with pytest.raises(ValueError): empirical_quantiles(bad)
    rows, demand = evaluation_fixture()
    rows['actual_value'], rows['scoring_eligible'] = 0., True
    metrics = sum_metrics(window_evidence(rows, demand, POLICY), 'window')
    assert metrics.width_to_actual.isna().all() and metrics.p90_coverage.eq(1).all()
    rows['scoring_eligible'] = False
    metrics = sum_metrics(window_evidence(rows, demand, POLICY), 'window')
    assert metrics.p90_coverage.isna().all() and metrics.truth_groups.eq(0).all()


def test_protocol_cannot_be_relaxed(tmp_path):
    target = tmp_path / 'protocol.json'
    write_json(target, dict(POLICY, minimum_prior_origins=4))
    with pytest.raises(ValueError, match='predeclared'):
        load_path_protocol(target)


def test_all_required_sum_gates_fail_closed_and_diagnostics_cannot_replace_full_truth():
    marginal = pd.DataFrame([{'origin': origin, 'dimension': 'overall', 'value': 'all', 'availability': 1.,
        'scored_rows': 100, 'coverage': .8, 'width_to_actual': 1., 'supported_cohort': True}
        for origin in POLICY['development_origins']])
    fits = [SimpleNamespace(rows=pd.DataFrame({'origin_month': [pd.Timestamp(origin)]}), samples=range(160))
            for origin in POLICY['development_origins']]
    rows = []
    for origin in POLICY['development_origins']:
        for kind, dimension, value in ([('window', 'window_length', str(n)) for n in POLICY['window_lengths']]
                                       + [('aggregate', d, 'all') for d in POLICY['aggregate_dimensions']]):
            rows.append({'origin': origin, 'kind': kind, 'dimension': dimension, 'value': value,
                         'population': 'full', 'truth_groups': 100, 'series': 10, 'p90_coverage': .9, 'width_to_actual': 1.})
    sums = pd.DataFrame(rows)
    assert path_gates(marginal, sums, fits, POLICY).passed.all()
    for field, value in [('truth_groups', 0), ('series', 9), ('p90_coverage', .79), ('p90_coverage', .99),
                         ('width_to_actual', 2.01), ('width_to_actual', np.nan)]:
        changed = sums.copy()
        changed.loc[0, field] = value
        assert not path_gates(marginal, changed, fits, POLICY).passed.all()
    for damaged in [sums.iloc[1:], pd.concat([sums, sums.iloc[[0]]]), sums.assign(population='scored_components')]:
        with pytest.raises(ValueError, match='required'):
            path_gates(marginal, damaged, fits, POLICY)
    fits[0].samples = []
    assert not path_gates(marginal, sums, fits, POLICY).passed.all()


def test_comparison_truth_read_barrier_lineage_immutability_and_repeatability(uncertainty_run, monkeypatch):
    root, archive, source = uncertainty_run
    bank = build_residual_bank(archive, root, protocol=CONFIG / 'residual_bank_protocol.json')
    # This synthetic bank supplies 20 complete donors per origin so integration
    # exercises actual matrices, not only the unsupported path.
    manifest = json.loads((bank / 'manifest.json').read_text())
    for origin in POLICY['development_origins']:
        name = 'residual_input_' + origin.replace('-', '_')
        rows = residual_fixture(pd.Timestamp(origin))
        rows.to_parquet(bank / f'{name}.parquet', index=False)
        item = next(a for a in manifest['artifacts'] if a['artifact_kind'] == name)
        item.update(sha256=file_hash(bank / f'{name}.parquet'), row_count=len(rows))
    write_json(bank / 'manifest.json', manifest)
    before = {path: file_hash(path) for folder in [source, bank] for path in folder.iterdir()}
    active = (root / 'active_run.json').read_bytes()
    original_read, original_fit = pd.read_parquet, fit_paths
    fits = []

    def fitting(residuals, current, *args):
        assert not {'actual_value', 'scoring_eligible', 'actual_basis'} & set(current)
        fit = original_fit(residuals, current, *args)
        assert len(fit.samples) == 160
        fits.append(fit)
        return fit

    def reading(path, *args, **kwargs):
        if Path(path) == source / 'backtest_prediction.parquet':
            assert kwargs.get('columns')
            if 'actual_value' in kwargs['columns']:
                assert len(fits) % 2 == 0 and len(fits) > 0
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr('celeris.joint_paths.fit_paths', fitting)
    monkeypatch.setattr(pd, 'read_parquet', reading)
    first = benchmark_paths(root, bank.name, protocol=CONFIG / 'joint_path_protocol.json')
    second = benchmark_paths(root, bank.name, protocol=CONFIG / 'joint_path_protocol.json')
    assert first != second
    validate_artifacts(first, json.loads((first / 'manifest.json').read_text()))
    summary = json.loads((first / 'summary.json').read_text())
    assert summary['decision'] == 'rejected_development_gates'
    assert not summary['planning_available'] and not summary['future_paths_available'] and not summary['activated']
    expected = original_read(source / 'backtest_prediction.parquet').query("model_id == 'B1'")
    saved = original_read(first / 'path_prediction.parquet')
    columns = [*PREDICTION_COLUMNS, 'actual_value', 'actual_basis', 'scoring_eligible']
    pd.testing.assert_frame_equal(saved[columns].sort_values(FORECAST_KEY).reset_index(drop=True),
                                  expected[columns].sort_values(FORECAST_KEY).reset_index(drop=True))
    for origin in POLICY['development_origins']:
        name = 'paths_' + origin.replace('-', '_') + '.npz'
        with np.load(first / name, allow_pickle=False) as a, np.load(second / name, allow_pickle=False) as b:
            np.testing.assert_array_equal(a['demand'], b['demand'])
            np.testing.assert_array_equal(a['donor_index'], b['donor_index'])
    def changed_truth(path, *args, **kwargs):
        frame = reading(path, *args, **kwargs)
        if Path(path) == source / 'backtest_prediction.parquet' and 'actual_value' in kwargs.get('columns', []):
            frame['actual_value'] += 1000.
        return frame
    monkeypatch.setattr(pd, 'read_parquet', changed_truth)
    third = benchmark_paths(root, bank.name, protocol=CONFIG / 'joint_path_protocol.json')
    for index in range(2):
        np.testing.assert_array_equal(fits[index].demand, fits[index + 4].demand)
    assert (first / 'path_marginal_metric.parquet').read_bytes() != (third / 'path_marginal_metric.parquet').read_bytes()
    assert before == {path: file_hash(path) for path in before}
    assert active == (root / 'active_run.json').read_bytes()
    manifest['source_manifest_sha256'] = 'bad'
    write_json(bank / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='lineage'):
        benchmark_paths(root, bank.name, protocol=CONFIG / 'joint_path_protocol.json')
