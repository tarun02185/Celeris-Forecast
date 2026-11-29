"""Fixed B1 whole-residual-path experiment; never a production path provider."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END
from .diagnostics import records
from .intervals import evaluate_gates, interval_metrics, validate_residuals
from .residual_bank import POLICY_HASH as BANK_POLICY_HASH, load_bank_protocol
from .storage import file_hash, resolve_run, validate_artifacts, write_json
from .uncertainty import FORECAST_KEY, PAIR, PREDICTION_COLUMNS, validate_predictions

POLICY_HASH = '456a0c6e0842f56be4e795849ec5cf9cb42323ac3f57c9e86e17efb771b6c7c9'
RESIDUAL_COLUMNS = [f'residual_h{h:02}' for h in range(1, 20)]


def load_path_protocol(path):
    policy = json.loads(Path(path).read_text(encoding='utf-8'))
    if sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest() != POLICY_HASH:
        raise ValueError('Joint-path comparison requires the predeclared protocol')
    return policy


def empirical_quantiles(values):
    """Sample axis first; retain all remaining axes. No interpolation."""
    values = np.asarray(values, dtype=float)
    if values.ndim < 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Quantiles require finite nonnegative complete samples')
    positions = np.ceil(np.array([.1, .5, .9]) * len(values)).astype(int) - 1
    return np.partition(values, positions, axis=0)[positions]


@dataclass
class PathFit:
    rows: pd.DataFrame
    donors: pd.DataFrame
    pools: pd.DataFrame
    samples: pd.DataFrame
    demand: np.ndarray
    donor_index: np.ndarray
    clipped_components: int


def fit_paths(residuals, predictions, cutoff, policy, declared_origins):
    """No finalized outer truth or scoring mask is consumed here."""
    cutoff = pd.Timestamp(cutoff)
    validate_residuals(residuals, cutoff, declared_origins)
    current = predictions[PREDICTION_COLUMNS].copy().sort_values(PAIR + ['horizon']).reset_index(drop=True)
    if (cutoff not in pd.to_datetime(policy['development_origins']) or current.empty
            or not current.origin_month.eq(cutoff).all() or not current.model_id.eq('B1').all()
            or current.duplicated(FORECAST_KEY).any()
            or current.drop(columns='fallback_reason').isna().any().any()
            or not current.groupby(PAIR).size().eq(19).all()
            or not current.groupby(PAIR).family.nunique().eq(1).all()
            or not np.isfinite(current.prediction).all() or current.prediction.lt(0).any()):
        raise ValueError('Joint paths require one complete original B1 development population')
    expected = (current.target_month.dt.year - cutoff.year) * 12 + current.target_month.dt.month - cutoff.month
    if (not current.horizon.eq(expected).all() or not current.horizon.between(1, 19).all()
            or not current.target_month.dt.day.eq(1).all() or current.target_month.gt(DEVELOPMENT_END).any()):
        raise ValueError('Joint-path forecast dates violate the development horizon')
    inactive = current.fallback_reason.eq('inactive_lifecycle').to_numpy()
    if current.loc[inactive, 'prediction'].ne(0).any():
        raise ValueError('Inactive lifecycle points must be zero')
    eligible = residuals.loc[residuals.eligible]
    identity = ['origin_month', *PAIR]
    sizes = eligible.groupby(identity).agg(components=('horizon', 'size'), families=('family', 'nunique'))
    complete = sizes.loc[sizes.components.eq(19) & sizes.families.eq(1)].reset_index()[identity]
    whole = eligible.merge(complete, on=identity, how='inner', validate='many_to_one')
    if len(whole):
        donors = whole.pivot(index=identity + ['family'], columns='horizon', values='residual').reset_index()
        donors = donors.rename(columns=dict(zip(range(1, 20), RESIDUAL_COLUMNS))).sort_values(identity).reset_index(drop=True)
        donors.columns.name = None
    else:
        donors = pd.DataFrame(columns=[*identity, 'family', *RESIDUAL_COLUMNS])
    donors.insert(0, 'donor_index', np.arange(len(donors), dtype=np.int64))
    donors.insert(0, 'calibration_cutoff', cutoff)
    pools = []
    for origin in sorted(pd.to_datetime(declared_origins)):
        block = donors.loc[donors.origin_month.eq(origin)]
        for pool_type, family in [('global', None), *[('family', f) for f in sorted(current.family.unique())]]:
            pool = block if pool_type == 'global' else block.loc[block.family.eq(family)]
            pools.append({'calibration_cutoff': cutoff, 'prior_origin': origin, 'pool_type': pool_type,
                          'family': family, 'donor_series': len(pool),
                          'supported': len(pool) >= policy['minimum_pool_series']})
    pools = pd.DataFrame(pools)
    supported_origins = pools.loc[pools.pool_type.eq('global') & pools.supported, 'prior_origin'].tolist()
    samples = []
    if len(supported_origins) >= policy['minimum_prior_origins']:
        for origin in supported_origins:
            for replicate in range(policy['samples_per_prior_origin']):
                samples.append({'calibration_cutoff': cutoff, 'sample_id': len(samples),
                                'prior_origin': origin, 'replicate': replicate})
    samples = pd.DataFrame(samples, columns=['calibration_cutoff', 'sample_id', 'prior_origin', 'replicate'])
    current['path_row_index'] = np.arange(len(current))
    current['series_index'] = np.arange(len(current)) // 19
    series = current.iloc[::19]
    donor_index = np.full((len(samples), len(series)), -1, dtype=np.int64)
    global_draws = np.zeros(len(series), dtype=np.int64)
    # Draw one donor per target series/sample, then retain its complete time vector.
    for origin in supported_origins if len(samples) else []:
        block = donors.loc[donors.origin_month.eq(origin)]
        for index, row in enumerate(series.itertuples()):
            family = block.loc[block.family.eq(row.family)]
            pool = family if len(family) >= policy['minimum_pool_series'] else block
            choices = pool.donor_index.to_numpy()
            for sample in samples.loc[samples.prior_origin.eq(origin)].itertuples():
                key = [policy['seed'], cutoff.strftime('%Y-%m'), origin.strftime('%Y-%m'),
                       sample.replicate, row.sku_id, row.region]
                seed = int.from_bytes(sha256(json.dumps(key, separators=(',', ':')).encode()).digest()[:16], 'big')
                generator = np.random.Generator(np.random.PCG64(seed))
                donor_index[sample.sample_id, index] = choices[generator.integers(len(choices))]
            if len(family) < policy['minimum_pool_series']:
                global_draws[index] += policy['samples_per_prior_origin']
    current['global_pool_samples'] = np.repeat(global_draws, 19)
    demand = np.empty((0, len(current)), dtype=float)
    clipped = 0
    if len(samples):
        residual_values = donors[RESIDUAL_COLUMNS].to_numpy(dtype=float)
        demand = residual_values[donor_index].reshape(len(samples), len(current)) + current.prediction.to_numpy()
        clipped = int((demand[:, ~inactive] < 0).sum())
        demand = np.maximum(0, demand)
        demand[:, inactive] = 0
        if not np.isfinite(demand).all():
            raise ValueError('Joint-path reconstruction overflow')
        quantiles = empirical_quantiles(demand)
    else:
        quantiles = np.full((3, len(current)), np.nan)
        quantiles[:, inactive] = 0
    current[['p10', 'sample_p50', 'p90']] = quantiles.T
    current['lower_80'], current['upper_80'] = current.p10, current.p90
    current['interval_available'] = current.p10.notna() & current.p90.notna()
    current['interval_status'] = np.where(inactive, 'structural_lifecycle_zero',
                                          'pooled_whole_path' if len(samples) else 'unsupported')
    current['candidate_id'] = policy['candidate_id']
    return PathFit(current, donors, pools, samples, demand, donor_index, clipped)


def window_evidence(rows, demand, policy):
    """Every calendar window is retained; partial actuals stay unknown."""
    series = rows.iloc[::19]
    actuals = rows.actual_value.to_numpy().reshape(-1, 19)
    eligible = rows.scoring_eligible.to_numpy().reshape(-1, 19)
    points = rows.prediction.to_numpy().reshape(-1, 19)
    cube = demand.reshape(len(demand), len(series), 19)
    result = []
    for length in policy['window_lengths']:
        for start in range(20 - length):
            end = start + length
            block = series[['origin_month', *PAIR]].copy().reset_index(drop=True)
            block['start_horizon'], block['window_length'] = start + 1, length
            block['forecast_components'] = length
            block['scored_components'] = eligible[:, start:end].sum(axis=1)
            block['truth_available'] = block.scored_components.eq(length)
            block['actual_value'] = np.where(block.truth_available,
                np.where(eligible[:, start:end], actuals[:, start:end], 0).sum(axis=1), np.nan)
            block['point_sum'] = points[:, start:end].sum(axis=1)
            q = empirical_quantiles(cube[:, :, start:end].sum(axis=2)) if len(demand) else np.full((3, len(series)), np.nan)
            block[['p10', 'sample_p50', 'p90']] = q.T
            block['path_available'] = bool(len(demand))
            result.append(block)
    return pd.concat(result, ignore_index=True)


def aggregate_evidence(rows, demand, policy):
    """Full populations and measured-component diagnostics remain separate."""
    result = []
    for month, monthly in rows.groupby('target_month', sort=True):
        for dimension in policy['aggregate_dimensions']:
            groups = [('all', monthly)] if dimension == 'total' else monthly.groupby(dimension, sort=True)
            grouped_totals = []
            for value, group in groups:
                full_totals = demand[:, group.path_row_index.to_numpy()].sum(axis=1)
                grouped_totals.append(full_totals)
                for population in ['full', 'scored_components']:
                    selected = group if population == 'full' else group.loc[group.scoring_eligible]
                    truth_available = len(selected) > 0 and bool(selected.scoring_eligible.all())
                    totals = full_totals if population == 'full' else demand[:, selected.path_row_index.to_numpy()].sum(axis=1)
                    available = len(demand) > 0 and len(selected) > 0
                    q = empirical_quantiles(totals) if available else [np.nan] * 3
                    result.append({'origin_month': group.origin_month.iloc[0], 'target_month': month,
                        'dimension': dimension, 'value': str(value), 'population': population,
                        'forecast_components': len(group), 'selected_components': len(selected),
                        'scored_components': int(group.scoring_eligible.sum()), 'truth_available': truth_available,
                        'actual_value': float(selected.actual_value.sum()) if truth_available else np.nan,
                        'point_sum': float(selected.prediction.sum()), 'path_available': available,
                        'p10': q[0], 'sample_p50': q[1], 'p90': q[2]})
            if len(demand):
                direct = demand[:, monthly.path_row_index.to_numpy()].sum(axis=1)
                combined = np.sum(grouped_totals, axis=0)
                if not np.isfinite(combined).all() or not np.allclose(direct, combined, rtol=1e-12, atol=1e-8):
                    raise ValueError('Sample-wise hierarchy coherence failed')
    return pd.DataFrame(result)


def sum_metrics(rows, kind):
    dimensions = ['window_length'] if kind == 'window' else ['dimension', 'population']
    result = []
    for identity, block in rows.groupby(['origin_month', *dimensions], sort=True):
        origin, *values = identity
        scored = block.loc[block.truth_available]
        available = scored.loc[scored.path_available]
        count, n = len(scored), len(available)
        actual = available.actual_value.to_numpy()
        lower, upper = available.p10.to_numpy(), available.p90.to_numpy()
        width = upper - lower
        error = actual - upper
        total = float(actual.sum())
        result.append({'origin': origin.strftime('%Y-%m'), 'kind': kind,
            'dimension': 'window_length' if kind == 'window' else values[0],
            'value': str(values[0]) if kind == 'window' else 'all',
            'population': 'full' if kind == 'window' else values[1],
            'forecast_groups': len(block), 'truth_groups': count, 'unavailable_truth_groups': len(block) - count,
            'series': len(scored[PAIR].drop_duplicates()) if kind == 'window' else None,
            'path_groups': int(block.path_available.sum()), 'compared_groups': n,
            'p90_coverage': float((actual <= upper).sum() / count) if count else None,
            'coverage_80': float(((actual >= lower) & (actual <= upper)).sum() / count) if count else None,
            'mean_width': float(width.mean()) if n else None,
            'width_to_actual': float(width.sum() / total) if total > 0 else None,
            'pinball_90': float(np.maximum(.9 * error, -.1 * error).mean()) if n else None})
    return pd.DataFrame(result)


def path_gates(marginal_metrics, sums, fits, policy):
    gates = evaluate_gates(marginal_metrics, policy).to_dict('records')
    if len(fits) != len(policy['development_origins']):
        raise ValueError('Joint-path gates require both frozen folds')
    for origin, fit in zip(policy['development_origins'], fits):
        if not fit.rows.origin_month.eq(pd.Timestamp(origin)).all():
            raise ValueError('Joint-path gate fold mismatch')
        gates.append({'origin': origin, 'gate': 'supported_joint_samples', 'dimension': 'overall',
                      'value': 'all', 'passed': len(fit.samples) > 0})
        expected = [('window', 'window_length', str(length)) for length in policy['window_lengths']]
        expected += [('aggregate', dimension, 'all') for dimension in policy['aggregate_dimensions']]
        for kind, dimension, value in expected:
            selected = sums.loc[sums.origin.eq(origin) & sums.population.eq('full') & sums.kind.eq(kind)
                                & sums.dimension.eq(dimension) & sums.value.eq(value)]
            if len(selected) != 1:
                raise ValueError('Missing or duplicate required joint-path validation cohort')
            row = next(selected.itertuples())
            supported = (row.truth_groups >= policy['gate_minimum_aggregate_labels'] if row.kind == 'aggregate'
                         else row.truth_groups >= policy['gate_minimum_window_labels']
                         and row.series >= policy['gate_minimum_window_series'])
            checks = {'sum_truth_support': supported,
                      'p90_coverage': pd.notna(row.p90_coverage) and policy['gate_p90_coverage_min'] <= row.p90_coverage <= policy['gate_p90_coverage_max'],
                      'sum_width_to_actual': pd.notna(row.width_to_actual) and row.width_to_actual <= policy['gate_sum_width_to_actual_max']}
            for name, passed in checks.items():
                gates.append({'origin': origin, 'gate': name, 'dimension': row.dimension,
                              'value': row.value, 'passed': bool(passed)})
    return pd.DataFrame(gates)


def _bank_inputs(output, source, parent, bank_id, policy):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', bank_id):
        raise ValueError('Invalid residual bank ID')
    bank = Path(output).resolve() / 'residual_banks' / parent['run_id'] / bank_id
    manifest = json.loads((bank / 'manifest.json').read_text(encoding='utf-8'))
    source_artifacts = {a['artifact_kind']: a for a in parent['artifacts']}
    required_source = {'backtest_prediction', 'origin_feature', 'backtest_snapshot'}
    if (manifest.get('bank_id') != bank_id or manifest.get('source_run_id') != parent['run_id']
            or manifest.get('source_manifest_sha256') != file_hash(source / 'manifest.json')
            or manifest.get('source_archive_sha256') != parent.get('archive_sha256')
            or manifest.get('policy_sha256') != BANK_POLICY_HASH
            or set(manifest.get('source_artifact_hashes', {})) != required_source
            or not required_source.issubset(source_artifacts)
            or any(source_artifacts[name]['sha256'] != digest for name, digest in manifest['source_artifact_hashes'].items())):
        raise ValueError('Residual bank source lineage or policy mismatch')
    registered = {a['artifact_kind']: a for a in manifest['artifacts']}
    required = {'protocol', *[name + origin.replace('-', '_') for origin in policy['development_origins']
                              for name in ['forecast_', 'residual_input_']]}
    if (len(registered) != len(manifest['artifacts']) or not required.issubset(registered)
            or any(registered[name]['relative_path'] != name + ('.json' if name == 'protocol' else '.parquet') for name in required)):
        raise ValueError('Residual bank input registration mismatch')
    validate_artifacts(bank, manifest)
    validate_artifacts(source, {'artifacts': [source_artifacts[name] for name in required_source]})
    bank_policy = load_bank_protocol(bank / 'protocol.json')
    return bank, manifest, pd.to_datetime(bank_policy['forecast_origins']), source / source_artifacts['backtest_prediction']['relative_path']


def benchmark_paths(output, bank_id, run_id=None, protocol=Path('config/joint_path_protocol.json')):
    policy = load_path_protocol(protocol)
    source, parent = resolve_run(output, run_id)
    bank, bank_manifest, declared, prediction_path = _bank_inputs(output, source, parent, bank_id, policy)
    predictions = pd.read_parquet(prediction_path, columns=PREDICTION_COLUMNS)
    validate_predictions(predictions)
    predictions = predictions.loc[predictions.model_id.eq('B1')]
    fits = []
    for origin in pd.to_datetime(policy['development_origins']):
        suffix = origin.strftime('%Y_%m')
        current = predictions.loc[predictions.origin_month.eq(origin)]
        reference = pd.read_parquet(bank / f'forecast_{suffix}.parquet')
        try:
            pd.testing.assert_frame_equal(current[PREDICTION_COLUMNS].sort_values(FORECAST_KEY).reset_index(drop=True),
                reference[PREDICTION_COLUMNS].sort_values(FORECAST_KEY).reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError('Residual bank outer B1 forecasts differ from saved source') from error
        residuals = pd.read_parquet(bank / f'residual_input_{suffix}.parquet')
        fits.append(fit_paths(residuals, current, origin, policy, declared))
    # Both folds' complete sample matrices are fixed before this truth-read barrier.
    truth = pd.read_parquet(prediction_path, columns=['model_id', *FORECAST_KEY, 'actual_value', 'actual_basis', 'scoring_eligible'])
    truth = truth.loc[truth.model_id.eq('B1')]
    if (truth.duplicated(FORECAST_KEY).any() or len(truth) != len(predictions) or truth.scoring_eligible.dtype != bool):
        raise ValueError('Invalid original B1 scoring population')
    scored = truth.loc[truth.scoring_eligible]
    if (not scored.actual_basis.isin(['known_requested', 'shipment_proxy']).all()
            or not np.isfinite(scored.actual_value).all() or scored.actual_value.lt(0).any()):
        raise ValueError('Joint-path scoring labels must be original measured finite values')
    rows, windows, aggregates = [], [], []
    for fit in fits:
        joined = fit.rows.merge(truth.drop(columns='model_id'), on=FORECAST_KEY, how='left', validate='one_to_one', indicator=True)
        if not joined._merge.eq('both').all() or not np.array_equal(joined.path_row_index, np.arange(len(joined))):
            raise ValueError('Joint-path truth population or matrix order mismatch')
        joined = joined.drop(columns='_merge')
        rows.append(joined)
        windows.append(window_evidence(joined, fit.demand, policy))
        aggregates.append(aggregate_evidence(joined, fit.demand, policy))
    rows, windows, aggregates = [pd.concat(parts, ignore_index=True) for parts in [rows, windows, aggregates]]
    marginal = interval_metrics(rows, policy)
    sums = pd.concat([sum_metrics(windows, 'window'), sum_metrics(aggregates, 'aggregate')], ignore_index=True)
    gates = path_gates(marginal, sums, fits, policy)
    summary = {'candidate_id': policy['candidate_id'], 'source_run_id': parent['run_id'], 'bank_id': bank_id,
        'decision': 'passes_development_screens_not_activated' if gates.passed.all() else 'rejected_development_gates',
        'forecast_rows': len(rows), 'gates': len(gates), 'failed_gates': int((~gates.passed).sum()),
        'folds': [{'origin': origin, 'complete_donors': len(fit.donors), 'samples': len(fit.samples),
                   'supported_prior_origins': int(fit.pools.loc[fit.pools.pool_type.eq('global') & fit.pools.supported, 'prior_origin'].nunique()),
                   'global_pool_series_samples': int(fit.rows.iloc[::19].global_pool_samples.sum()),
                   'clipped_active_components': fit.clipped_components}
                  for origin, fit in zip(policy['development_origins'], fits)],
        'marginal_overall': records(marginal.loc[marginal.dimension.eq('overall')]),
        'sum_metrics': records(sums), 'policy': policy, 'activated': False, 'planning_available': False,
        'future_paths_available': False, 'locked_evaluation_run': False, 'numpy_version': np.__version__}
    comparison_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
    root = Path(output).resolve() / 'joint_path_comparisons' / parent['run_id']
    stage, final = root / ('.staging_' + comparison_id), root / comparison_id
    stage.mkdir(parents=True, exist_ok=False)
    written = []
    for name, frame in [('path_prediction', rows), ('path_window', windows), ('path_aggregate', aggregates),
                        ('path_marginal_metric', marginal), ('path_sum_metric', sums), ('path_gate', gates),
                        ('path_donor', pd.concat([fit.donors for fit in fits], ignore_index=True)),
                        ('path_pool', pd.concat([fit.pools for fit in fits], ignore_index=True)),
                        ('path_sample', pd.concat([fit.samples for fit in fits], ignore_index=True))]:
        target = stage / f'{name}.parquet'
        frame.to_parquet(target, index=False)
        written.append({'artifact_kind': name, 'relative_path': target.name, 'sha256': file_hash(target), 'row_count': len(frame)})
    for origin, fit in zip(policy['development_origins'], fits):
        name = 'paths_' + origin.replace('-', '_')
        target = stage / f'{name}.npz'
        np.savez_compressed(target, demand=fit.demand, donor_index=fit.donor_index)
        written.append({'artifact_kind': name, 'relative_path': target.name, 'sha256': file_hash(target),
                        'sample_count': len(fit.samples), 'leaf_count': len(fit.rows)})
    for name, value in [('protocol', policy), ('summary', summary)]:
        target = stage / f'{name}.json'
        write_json(target, value)
        written.append({'artifact_kind': name, 'relative_path': target.name, 'sha256': file_hash(target)})
    manifest = {'schema_version': 1, 'comparison_id': comparison_id, 'source_run_id': parent['run_id'],
        'source_manifest_sha256': file_hash(source / 'manifest.json'), 'bank_id': bank_id,
        'bank_manifest_sha256': file_hash(bank / 'manifest.json'), 'source_artifact_hashes': bank_manifest['source_artifact_hashes'],
        'policy_sha256': POLICY_HASH, 'implementation_sha256': file_hash(Path(__file__)), 'artifacts': written}
    write_json(stage / 'manifest.json', manifest)
    validate_artifacts(stage, manifest)
    stage.rename(final)
    return final
