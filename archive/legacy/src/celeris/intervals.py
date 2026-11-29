"""Predeclared marginal B1 interval comparison, separate from active forecasts."""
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
from .residual_bank import POLICY_HASH as BANK_POLICY_HASH, load_bank_protocol
from .storage import file_hash, resolve_run, validate_artifacts, write_json
from .uncertainty import FORECAST_KEY, PAIR, PREDICTION_COLUMNS, validate_predictions

POLICY_HASH = 'a3c6d303e45dfb9ea6be7a64ac89d9c05aa72f8f084f0c342138cac3f48f51ba'


def load_interval_protocol(path):
    policy = json.loads(Path(path).read_text(encoding='utf-8'))
    if sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest() != POLICY_HASH:
        raise ValueError('Interval comparison requires the predeclared protocol')
    return policy


def validate_residuals(rows, cutoff, declared_origins):
    required = [*PREDICTION_COLUMNS, 'calibration_cutoff', 'eligible', 'exclusion_reason',
                'available_target', 'residual', 'target_basis']
    if not set(required).issubset(rows) or rows.duplicated(FORECAST_KEY).any():
        raise ValueError('Residual bank lacks unique complete forecast identities')
    if (rows[PREDICTION_COLUMNS].drop(columns='fallback_reason').isna().any().any()
            or not rows.calibration_cutoff.eq(cutoff).all() or not rows.model_id.eq('B1').all()
            or not rows.origin_month.lt(cutoff).all() or not rows.origin_month.isin(declared_origins).all()
            or rows.target_month.gt(DEVELOPMENT_END).any()):
        raise ValueError('Residual bank violates the fixed cutoff, model or development split')
    expected = (rows.target_month.dt.year - rows.origin_month.dt.year) * 12 + rows.target_month.dt.month - rows.origin_month.dt.month
    if (not rows.horizon.eq(expected).all() or not rows.horizon.between(1, 19).all()
            or not rows.target_month.dt.day.eq(1).all() or not np.isfinite(rows.prediction).all()
            or rows.prediction.lt(0).any() or rows.eligible.dtype != bool
            or not rows.eligible.eq(rows.exclusion_reason.eq('eligible')).all()):
        raise ValueError('Invalid residual eligibility, prediction or horizon')
    eligible = rows.loc[rows.eligible]
    if (eligible.target_month.gt(cutoff).any() or eligible.fallback_reason.eq('inactive_lifecycle').any()
            or not eligible.target_basis.isin(['known_requested', 'shipment_proxy']).all()
            or not np.isfinite(eligible[['available_target', 'residual']].to_numpy(dtype=float)).all()
            or eligible.available_target.lt(0).any()
            or not np.array_equal((eligible.available_target - eligible.prediction).to_numpy(), eligible.residual.to_numpy())
            or rows.loc[~rows.eligible, ['available_target', 'residual']].notna().any().any()):
        raise ValueError('Residual labels are not measured cutoff-vintage eligible values')


def fit_pools(rows, cutoff, policy, declared_origins):
    """Only cutoff-vintage residual inputs enter this function; no outer truth."""
    validate_residuals(rows, cutoff, declared_origins)
    eligible = rows.loc[rows.eligible]
    result = []
    for horizon in range(1, policy['horizons'] + 1):
        horizon_rows = eligible.loc[eligible.horizon.eq(horizon)]
        groups = [('global', None, horizon_rows)] + [('family', family, block)
            for family, block in horizon_rows.groupby('family', sort=True)]
        for pool_type, family, block in groups:
            origins, series = block.origin_month.nunique(), len(block[PAIR].drop_duplicates())
            supported = (len(block) >= policy['minimum_rows'] and series >= policy['minimum_series']
                         and origins >= policy['minimum_prior_origins'])
            radius = None
            if supported:
                scores = block.residual.abs().to_numpy()
                weights = 1 / (origins * block.groupby('origin_month').origin_month.transform('size').to_numpy())
                order = np.argsort(scores, kind='stable')
                cumulative = np.cumsum(weights[order]) / weights.sum()
                index = min(int(np.searchsorted(cumulative, policy['nominal_coverage'], side='left')), len(scores) - 1)
                radius = float(scores[order[index]])
            result.append({'calibration_cutoff': cutoff, 'pool_type': pool_type, 'family': family, 'horizon': horizon,
                'rows': len(block), 'series': series, 'prior_origins': int(origins), 'supported': supported, 'radius': radius})
    return pd.DataFrame(result)


def apply_intervals(predictions, pools, policy):
    """Preserve all points and identities; unsupported active rows stay null."""
    if len(predictions.origin_month.unique()) != 1 or not pools.calibration_cutoff.eq(predictions.origin_month.iloc[0]).all():
        raise ValueError('Interval pools must match the forecast origin')
    if pools.duplicated(['pool_type', 'family', 'horizon']).any():
        raise ValueError('Duplicate interval pools')
    rows = predictions.copy()
    for pool_type in ['family', 'global']:
        keys = ['family', 'horizon'] if pool_type == 'family' else ['horizon']
        selected = pools.loc[pools.pool_type.eq(pool_type) & pools.supported, keys + ['radius']]
        rows = rows.merge(selected.rename(columns={'radius': pool_type + '_radius'}), on=keys, how='left', validate='many_to_one')
    rows['radius'] = pd.to_numeric(rows.family_radius.combine_first(rows.global_radius))
    rows['interval_status'] = np.select([rows.family_radius.notna(), rows.global_radius.notna()],
                                       ['family_pool', 'global_pool'], default='unsupported')
    rows['lower_80'] = (rows.prediction - rows.radius).clip(lower=0)
    rows['upper_80'] = rows.prediction + rows.radius
    inactive = rows.fallback_reason.eq('inactive_lifecycle')
    if not rows.loc[inactive, 'prediction'].eq(0).all():
        raise ValueError('Inactive lifecycle point must be zero')
    rows.loc[inactive, ['radius', 'lower_80', 'upper_80']] = 0
    rows.loc[inactive, 'interval_status'] = 'structural_lifecycle_zero'
    rows['interval_available'] = rows.lower_80.notna() & rows.upper_80.notna()
    bounds = rows.loc[rows.interval_available]
    if (not np.isfinite(bounds[['lower_80', 'upper_80']].to_numpy()).all()
            or bounds.lower_80.lt(0).any() or bounds.lower_80.gt(bounds.prediction).any()
            or bounds.upper_80.lt(bounds.prediction).any()):
        raise ValueError('Invalid fitted interval bounds')
    rows['candidate_id'] = policy['candidate_id']
    return rows.drop(columns=['family_radius', 'global_radius'])


def interval_metrics(rows, policy):
    metrics = []
    for origin, fold in [('pooled', rows), *[(value.strftime('%Y-%m'), group) for value, group in rows.groupby('origin_month')]]:
        slices = [('overall', 'all', fold)]
        for dimension in ['horizon', 'family', 'region', 'actual_basis']:
            slices += [(dimension, str(value), group) for value, group in fold.groupby(dimension, dropna=False, sort=True)]
        for dimension, value, block in slices:
            scored = block.loc[block.scoring_eligible]
            available = scored.loc[scored.interval_available]
            n, m = len(scored), len(available)
            actual = available.actual_value.to_numpy()
            lower, upper = available.lower_80.to_numpy(), available.upper_80.to_numpy()
            width = upper - lower
            low, high = actual < lower, actual > upper
            covered = int((~low & ~high).sum())
            actual_sum = float(available.actual_value.sum())
            series = len(scored[PAIR].drop_duplicates())
            metrics.append({'origin': origin, 'dimension': dimension, 'value': value, 'forecast_rows': len(block),
                'interval_rows': int(block.interval_available.sum()), 'scored_rows': n, 'interval_scored_rows': m,
                'series': series, 'covered_rows': covered, 'lower_misses': int(low.sum()), 'upper_misses': int(high.sum()),
                'availability': float(block.interval_available.mean()) if len(block) else None,
                'coverage': covered / n if n else None, 'coverage_on_available': covered / m if m else None,
                'mean_width': float(width.mean()) if m else None, 'actual_sum': float(scored.actual_value.sum()),
                'available_actual_sum': actual_sum, 'width_to_actual': float(width.sum() / actual_sum) if actual_sum > 0 else None,
                'interval_score': float((width + 2 / (1 - policy['nominal_coverage']) *
                    (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0))).mean()) if m else None,
                'supported_cohort': n >= policy['cohort_minimum_labels'] and series >= policy['cohort_minimum_series']})
    return pd.DataFrame(metrics)


def evaluate_gates(metrics, policy):
    gates = []
    for origin in policy['development_origins']:
        fold = metrics.loc[metrics.origin.eq(origin)]
        overall = fold.loc[fold.dimension.eq('overall')].iloc[0]
        criteria = {
            'full_interval_availability': overall.availability == policy['gate_interval_availability'],
            'original_scored_labels': overall.scored_rows > 0,
            'coverage': pd.notna(overall.coverage) and policy['gate_origin_coverage_min'] <= overall.coverage <= policy['gate_origin_coverage_max'],
            'width_to_actual': pd.notna(overall.width_to_actual) and overall.width_to_actual <= policy['gate_origin_width_to_actual_max'],
        }
        for name, passed in criteria.items():
            gates.append({'origin': origin, 'gate': name, 'dimension': 'overall', 'value': 'all', 'passed': bool(passed)})
        for row in fold.loc[fold.dimension.ne('overall') & fold.supported_cohort].itertuples():
            gates.append({'origin': origin, 'gate': 'supported_cohort_coverage', 'dimension': row.dimension,
                'value': row.value, 'passed': bool(row.coverage >= policy['gate_supported_cohort_coverage_min'])})
    return pd.DataFrame(gates)


def benchmark_intervals(output, bank_id, run_id=None, protocol=Path('config/interval_protocol.json')):
    policy = load_interval_protocol(protocol)
    source, parent = resolve_run(output, run_id)
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', bank_id):
        raise ValueError('Invalid residual bank ID')
    bank = Path(output).resolve() / 'residual_banks' / parent['run_id'] / bank_id
    bank_manifest = json.loads((bank / 'manifest.json').read_text(encoding='utf-8'))
    if (bank_manifest['bank_id'] != bank_id or bank_manifest['source_run_id'] != parent['run_id']
            or bank_manifest['source_manifest_sha256'] != file_hash(source / 'manifest.json')
            or bank_manifest.get('source_archive_sha256') != parent.get('archive_sha256')
            or bank_manifest['policy_sha256'] != BANK_POLICY_HASH):
        raise ValueError('Residual bank lineage or protocol differs from the saved source')
    validate_artifacts(bank, bank_manifest)
    required_bank = {'protocol', *['forecast_' + origin.replace('-', '_') for origin in policy['development_origins']],
                     *['residual_input_' + origin.replace('-', '_') for origin in policy['development_origins']]}
    registered = {a['artifact_kind']: a for a in bank_manifest['artifacts']}
    if not required_bank.issubset(registered) or any(registered[name]['relative_path'] != name + ('.json' if name == 'protocol' else '.parquet') for name in required_bank):
        raise ValueError('Residual bank is missing registered interval inputs')
    bank_policy = load_bank_protocol(bank / 'protocol.json')
    declared = pd.to_datetime(bank_policy['forecast_origins'])
    artifacts = {a['artifact_kind']: a for a in parent['artifacts']}
    if not {'backtest_prediction', 'origin_feature', 'backtest_snapshot'}.issubset(bank_manifest['source_artifact_hashes']):
        raise ValueError('Residual bank is missing source lineage')
    for name, digest in bank_manifest['source_artifact_hashes'].items():
        if name not in artifacts or artifacts[name]['sha256'] != digest:
            raise ValueError('Residual bank source artifact differs')
        validate_artifacts(source, {'artifacts': [artifacts[name]]})
    # Load prediction-only columns until every outer interval has been fitted.
    path = source / artifacts['backtest_prediction']['relative_path']
    predictions = pd.read_parquet(path, columns=PREDICTION_COLUMNS)
    validate_predictions(predictions)
    predictions = predictions.loc[predictions.model_id.eq('B1')].copy()
    if predictions.empty:
        raise ValueError('Interval comparison requires the original B1 forecast')
    pools, intervals = [], []
    for origin in pd.to_datetime(policy['development_origins']):
        suffix = origin.strftime('%Y_%m')
        current = predictions.loc[predictions.origin_month.eq(origin)]
        reference = pd.read_parquet(bank / ('forecast_' + suffix + '.parquet'))
        try:
            pd.testing.assert_frame_equal(current[PREDICTION_COLUMNS].sort_values(FORECAST_KEY).reset_index(drop=True),
                reference[PREDICTION_COLUMNS].sort_values(FORECAST_KEY).reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError('Residual bank outer B1 forecasts differ from the saved source') from error
        residuals = pd.read_parquet(bank / ('residual_input_' + suffix + '.parquet'))
        fitted = fit_pools(residuals, origin, policy, declared)
        pools.append(fitted)
        intervals.append(apply_intervals(current, fitted, policy))
    fitted_rows = pd.concat(intervals, ignore_index=True)
    # Finalized development truth is evaluation-only, attached after fitting.
    truth = pd.read_parquet(path, columns=['model_id', *FORECAST_KEY, 'actual_value', 'actual_basis', 'scoring_eligible'])
    truth = truth.loc[truth.model_id.eq('B1')]
    if (truth.duplicated(FORECAST_KEY).any() or len(truth) != len(fitted_rows)
            or truth.scoring_eligible.dtype != bool):
        raise ValueError('Invalid original B1 scoring population')
    scored = truth.loc[truth.scoring_eligible]
    if (not scored.actual_basis.isin(['known_requested', 'shipment_proxy']).all()
            or not np.isfinite(scored.actual_value).all() or scored.actual_value.lt(0).any()):
        raise ValueError('Original interval scoring labels must be measured finite values')
    rows = fitted_rows.merge(truth.drop(columns='model_id'), on=FORECAST_KEY, how='left', validate='one_to_one', indicator=True)
    if not rows._merge.eq('both').all():
        raise ValueError('Interval truth keys differ from the original forecast population')
    rows = rows.drop(columns='_merge')
    metrics = interval_metrics(rows, policy)
    gates = evaluate_gates(metrics, policy)
    summary = {'candidate_id': policy['candidate_id'], 'source_run_id': parent['run_id'], 'bank_id': bank_id,
        'decision': 'passes_development_screens_not_activated' if gates.passed.all() else 'rejected_development_gates',
        'forecast_rows': len(rows), 'interval_rows': int(rows.interval_available.sum()),
        'gates': len(gates), 'failed_gates': int((~gates.passed).sum()),
        'overall_metrics': records(metrics.loc[metrics.dimension.eq('overall')]),
        'policy': policy, 'activated': False, 'joint_paths': False, 'locked_evaluation_run': False}
    comparison_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
    root = Path(output).resolve() / 'interval_comparisons' / parent['run_id']
    stage, final = root / ('.staging_' + comparison_id), root / comparison_id
    stage.mkdir(parents=True, exist_ok=False)
    written = []
    for name, frame in [('interval_pool', pd.concat(pools, ignore_index=True)), ('interval_prediction', rows),
                        ('interval_metric', metrics), ('interval_gate', gates)]:
        target = stage / (name + '.parquet')
        frame.to_parquet(target, index=False)
        written.append({'artifact_kind': name, 'relative_path': target.name, 'sha256': file_hash(target), 'row_count': len(frame)})
    for name, value in [('summary', summary), ('protocol', policy)]:
        target = stage / (name + '.json')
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


def resolve_interval_comparison(output, source, parent, comparison_id=None):
    from .launch import audit_order

    root = Path(output).resolve() / 'interval_comparisons' / parent['run_id']
    if comparison_id is not None and not re.fullmatch(r'[a-zA-Z0-9_-]+', comparison_id):
        raise ValueError('Invalid interval comparison ID')
    choices = sorted((p for p in root.glob('*') if p.is_dir() and not p.name.startswith('.')
                      and (p / 'manifest.json').is_file()), key=audit_order)
    bundle = root / comparison_id if comparison_id else choices[-1] if choices else None
    if bundle is None or not (bundle / 'manifest.json').is_file():
        raise FileNotFoundError('No saved B1 interval comparison for this run.')
    info = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
    hashes = {a['artifact_kind']: a['sha256'] for a in parent['artifacts']}
    required = {'interval_pool', 'interval_prediction', 'interval_metric', 'interval_gate', 'protocol', 'summary'}
    artifacts = {a['artifact_kind']: a for a in info.get('artifacts', [])}
    if (info.get('schema_version') != 1 or info.get('comparison_id') != bundle.name
            or info.get('source_run_id') != parent['run_id'] or info.get('policy_sha256') != POLICY_HASH
            or info.get('source_manifest_sha256') != file_hash(source / 'manifest.json')
            or set(info.get('source_artifact_hashes', {})) != {'backtest_prediction', 'origin_feature', 'backtest_snapshot'}
            or any(hashes.get(name) != digest for name, digest in info.get('source_artifact_hashes', {}).items())
            or set(artifacts) != required or len(info['artifacts']) != len(required)
            or any(a['relative_path'] != name + ('.json' if name in {'protocol', 'summary'} else '.parquet')
                   for name, a in artifacts.items())):
        raise ValueError('Interval comparison lineage, policy or artifact registration mismatch')
    bank_id = info.get('bank_id', '')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', bank_id):
        raise ValueError('Interval comparison has invalid residual bank lineage')
    bank = Path(output).resolve() / 'residual_banks' / parent['run_id'] / bank_id
    if not (bank / 'manifest.json').is_file() or file_hash(bank / 'manifest.json') != info.get('bank_manifest_sha256'):
        raise ValueError('Interval comparison residual bank manifest mismatch')
    validate_artifacts(source, {'artifacts': [a for a in parent['artifacts'] if a['artifact_kind'] in info['source_artifact_hashes']]})
    validate_artifacts(bundle, info)
    load_interval_protocol(bundle / 'protocol.json')
    return bundle, info


def load_interval_evidence(output, source, parent, comparison_id=None):
    bundle, info = resolve_interval_comparison(output, source, parent, comparison_id)
    rows = pd.read_parquet(bundle / 'interval_prediction.parquet')
    validate_predictions(rows)
    if not rows.model_id.eq('B1').all() or not rows.candidate_id.eq('B1_ABS80').all():
        raise ValueError('Interval comparison contains another model or candidate')
    summary = json.loads((bundle / 'summary.json').read_text(encoding='utf-8'))
    if (summary.get('candidate_id') != 'B1_ABS80' or summary.get('source_run_id') != parent['run_id']
            or summary.get('activated') is not False or summary.get('joint_paths') is not False
            or summary.get('locked_evaluation_run') is not False):
        raise ValueError('Interval comparison summary scope mismatch')
    return rows, summary, bundle, info
