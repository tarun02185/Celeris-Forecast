"""Read-only access to frozen development path comparisons, never serving paths."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .intervals import interval_metrics
from .joint_paths import POLICY_HASH, load_path_protocol, sum_metrics
from .launch import audit_order
from .stockouts import filter_stockouts
from .storage import file_hash, validate_artifacts
from .uncertainty import FORECAST_KEY, PAIR, PREDICTION_COLUMNS, validate_predictions


def load_path_evidence(output, source, parent, comparison_id=None):
    if comparison_id is not None and not re.fullmatch(r'[a-zA-Z0-9_-]+', comparison_id):
        raise ValueError('Invalid joint-path comparison ID')
    root = Path(output).resolve() / 'joint_path_comparisons' / parent['run_id']
    choices = sorted((p for p in root.glob('*') if p.is_dir() and not p.name.startswith('.')
                      and (p / 'manifest.json').is_file()), key=audit_order)
    bundle = root / comparison_id if comparison_id else choices[-1] if choices else None
    if bundle is None or not (bundle / 'manifest.json').is_file():
        raise FileNotFoundError('No saved B1 joint-path comparison for this run.')
    info = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
    required = {'path_prediction', 'path_window', 'path_aggregate', 'path_marginal_metric', 'path_sum_metric',
                'path_gate', 'path_donor', 'path_pool', 'path_sample', 'paths_2022_12', 'paths_2023_08', 'protocol', 'summary'}
    artifacts = {a['artifact_kind']: a for a in info.get('artifacts', [])}
    hashes = {a['artifact_kind']: a['sha256'] for a in parent['artifacts']}
    if (info.get('schema_version') != 1 or info.get('comparison_id') != bundle.name
            or info.get('source_run_id') != parent['run_id'] or info.get('policy_sha256') != POLICY_HASH
            or info.get('source_manifest_sha256') != file_hash(source / 'manifest.json')
            or set(info.get('source_artifact_hashes', {})) != {'backtest_prediction', 'origin_feature', 'backtest_snapshot'}
            or any(hashes.get(name) != digest for name, digest in info.get('source_artifact_hashes', {}).items())
            or set(artifacts) != required or len(info['artifacts']) != len(required)
            or any(a['relative_path'] != name + ('.json' if name in {'protocol', 'summary'} else '.npz' if name.startswith('paths_') else '.parquet')
                   for name, a in artifacts.items())):
        raise ValueError('Joint-path comparison lineage, policy or artifact registration mismatch')
    bank_id = info.get('bank_id', '')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', bank_id):
        raise ValueError('Joint-path comparison bank ID mismatch')
    bank = Path(output).resolve() / 'residual_banks' / parent['run_id'] / bank_id
    if not (bank / 'manifest.json').is_file() or file_hash(bank / 'manifest.json') != info.get('bank_manifest_sha256'):
        raise ValueError('Joint-path comparison bank manifest mismatch')
    validate_artifacts(source, {'artifacts': [a for a in parent['artifacts'] if a['artifact_kind'] in info['source_artifact_hashes']]})
    validate_artifacts(bundle, info)
    policy = load_path_protocol(bundle / 'protocol.json')
    summary = json.loads((bundle / 'summary.json').read_text(encoding='utf-8'))
    gates = pd.read_parquet(bundle / 'path_gate.parquet')
    decision = 'passes_development_screens_not_activated' if gates.passed.all() else 'rejected_development_gates'
    if (summary.get('candidate_id') != policy['candidate_id'] or summary.get('source_run_id') != parent['run_id']
            or summary.get('bank_id') != bank_id or summary.get('policy') != policy
            or any(summary.get(flag) is not False for flag in ['activated', 'planning_available', 'future_paths_available', 'locked_evaluation_run'])
            or gates.passed.dtype != bool or summary.get('decision') != decision
            or summary.get('gates') != len(gates) or summary.get('failed_gates') != int((~gates.passed).sum())):
        raise ValueError('Joint-path comparison summary or decision mismatch')
    rows = pd.read_parquet(bundle / 'path_prediction.parquet')
    validate_predictions(rows)
    if not rows.model_id.eq('B1').all() or not rows.candidate_id.eq(policy['candidate_id']).all():
        raise ValueError('Joint-path comparison model mismatch')
    source_artifact = next(a for a in parent['artifacts'] if a['artifact_kind'] == 'backtest_prediction')
    columns = [*PREDICTION_COLUMNS, 'actual_value', 'actual_basis', 'scoring_eligible']
    original = pd.read_parquet(source / source_artifact['relative_path'], columns=columns)
    original = original.loc[original.model_id.eq('B1')]
    try:
        pd.testing.assert_frame_equal(rows[columns].sort_values(FORECAST_KEY).reset_index(drop=True),
            original[columns].sort_values(FORECAST_KEY).reset_index(drop=True), check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError('Joint-path original forecast or scoring population mismatch') from error
    return rows, summary, gates, bundle, info


def select_path_evidence(rows, bundle, filters, origin=None, window_length=None):
    rows = filter_stockouts(rows, filters)
    if origin:
        rows = rows.loc[rows.origin_month.eq(pd.Timestamp(origin))]
    rows = rows.sort_values(FORECAST_KEY).reset_index(drop=True)
    windows = pd.read_parquet(bundle / 'path_window.parquet')
    if window_length is not None:
        windows = windows.loc[windows.window_length.eq(window_length)]
    # Include a saved window only when every one of its leaves matches scope.
    # A month with another commercial assignment cannot be silently included.
    membership = rows[['origin_month', *PAIR, 'horizon']].copy()
    membership['selected_bits'] = np.left_shift(1, membership.horizon.to_numpy(dtype=np.int64) - 1)
    bits = membership.groupby(['origin_month', *PAIR], as_index=False).selected_bits.sum()
    windows = windows.merge(bits, on=['origin_month', *PAIR], how='inner', validate='many_to_one')
    wanted = np.left_shift(np.left_shift(1, windows.window_length.to_numpy(dtype=np.int64)) - 1,
                           windows.start_horizon.to_numpy(dtype=np.int64) - 1)
    windows = windows.loc[(windows.selected_bits.to_numpy(dtype=np.int64) & wanted) == wanted].drop(columns='selected_bits')
    return rows, windows.sort_values(['origin_month', *PAIR, 'window_length', 'start_horizon']).reset_index(drop=True)


def selected_path_metrics(rows, windows, policy, group_by='overall'):
    marginal = interval_metrics(rows, policy)
    marginal = marginal.loc[marginal.dimension.eq(group_by) & marginal.origin.ne('pooled')]
    sums = sum_metrics(windows, 'window') if len(windows) else pd.DataFrame(columns=[
        'origin', 'kind', 'dimension', 'value', 'population', 'forecast_groups', 'truth_groups',
        'unavailable_truth_groups', 'series', 'path_groups', 'compared_groups', 'p90_coverage',
        'coverage_80', 'mean_width', 'width_to_actual', 'pinball_90'])
    return marginal, sums
