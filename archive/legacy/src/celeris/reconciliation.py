"""Coherent point totals from immutable test-row forecasts; no uncertainty fit."""
from datetime import datetime, timezone
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import pandas as pd

from .contracts import KEY
from .stockouts import filter_stockouts
from .storage import file_hash, resolve_run, validate_artifacts, write_json

Level = Literal['total', 'business_unit', 'family', 'sku', 'region', 'family_region', 'channel', 'customer', 'region_channel']
LEVELS = {
    'total': [], 'business_unit': ['business_unit'], 'family': ['business_unit', 'family'],
    'sku': ['business_unit', 'family', 'sku_id'], 'region': ['region'],
    'family_region': ['business_unit', 'family', 'region'], 'channel': ['channel'],
    'customer': ['customer_name'], 'region_channel': ['region', 'channel'],
}
DIMENSIONS = ['business_unit', 'family', 'sku_id', 'region', 'channel', 'customer_name']
COLUMNS = ['level', 'month', *DIMENSIONS, 'leaf_rows', 'point_units', 'exported_units',
           'rounding_difference', 'priced_leaf_rows', 'estimated_revenue_usd']
POLICY = {
    'method': 'bottom_up_unchanged_saved_leaves', 'levels': LEVELS,
    'membership': 'Each original test row belongs once to each level in its own month. Levels are alternative views, never additive to one another.',
    'product_hierarchy': 'SKU within supplied test-row family within business unit; commercial assignments are month-specific.',
    'missing_dimensions': 'Retain null as an explicit unassigned group; never drop or duplicate leaves.',
    'rounding': 'Sum continuous points and saved rounded leaf units separately; do not round a parent point to obtain export totals.',
    'revenue': 'A parent estimate is unknown if any contributing leaf has unknown estimated revenue.',
    'tolerance': {'absolute': 1e-8, 'relative': 1e-12},
    'intervals': 'Unavailable. Point totals are not aggregate medians; marginal quantiles are never summed.',
}


def finite_sum(values):
    try:
        result = fsum(values)
    except OverflowError as error:
        raise ValueError('Reconciled aggregate exceeds finite numeric range') from error
    if not isfinite(result):
        raise ValueError('Nonfinite reconciled aggregate')
    return result


def load_leaves(source, manifest):
    artifacts = {a['artifact_kind']: a for a in manifest['artifacts']}
    required = ['forecast', 'test_key']
    if not set(required).issubset(artifacts):
        raise ValueError('Reconciliation requires saved forecasts and test keys')
    validate_artifacts(source, {'artifacts': [artifacts[name] for name in required]})
    forecast, keys = [pd.read_parquet(source / artifacts[name]['relative_path']) for name in required]
    identity = ['test_row_index', *KEY]
    for frame in [forecast, keys]:
        if not set(identity + ['run_id']).issubset(frame):
            raise ValueError('Reconciliation source lacks forecast identity')
        if (frame[identity].isna().any().any() or frame.test_row_index.duplicated().any()
                or frame.duplicated(KEY).any() or not frame.run_id.eq(manifest['run_id']).all()):
            raise ValueError('Reconciliation requires unique complete leaves from one saved run')
    try:
        pd.testing.assert_frame_equal(forecast[identity].sort_values('test_row_index').reset_index(drop=True),
            keys[identity].sort_values('test_row_index').reset_index(drop=True), check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError('Reconciliation forecast differs from exact saved test keys') from error
    if not set(DIMENSIONS).issubset(keys) or not {'point', 'forecast_integer', 'model_id'}.issubset(forecast):
        raise ValueError('Reconciliation source lacks product/commercial assignments or forecast values')
    if (not np.isfinite(forecast[['point', 'forecast_integer']].to_numpy(dtype=float)).all()
            or forecast.point.lt(0).any()
            or not forecast.forecast_integer.eq(np.floor(forecast.point + 0.5)).all()):
        raise ValueError('Reconciliation requires finite nonnegative points and original half-up leaf units')
    if not pd.api.types.is_datetime64_any_dtype(keys.month) or not keys.month.dt.day.eq(1).all():
        raise ValueError('Reconciliation requires monthly forecast keys')
    # Test-row product paths must be consistent within a month, without making
    # customer/channel additional leaves or borrowing historical assignments.
    for child, parent in [('sku_id', 'family'), ('sku_id', 'business_unit'), ('family', 'business_unit')]:
        if keys.groupby(['month', child], dropna=False)[parent].nunique(dropna=False).gt(1).any():
            raise ValueError('Conflicting test-row product hierarchy')
    leaves = forecast.merge(keys[['test_row_index', 'business_unit', 'family', 'channel', 'customer_name']],
                            on='test_row_index', validate='one_to_one').sort_values('test_row_index').reset_index(drop=True)
    if 'revenue_estimate_usd' not in leaves:
        leaves['revenue_estimate_usd'] = np.nan
    known = leaves.revenue_estimate_usd.dropna()
    if not np.isfinite(known).all() or known.lt(0).any():
        raise ValueError('Reconciliation revenue must be finite nonnegative or unknown')
    return leaves, {name: artifacts[name]['sha256'] for name in required}


def aggregate_leaves(leaves, levels=None):
    levels = list(LEVELS) if levels is None else levels
    if not set(levels).issubset(LEVELS):
        raise ValueError('Unknown reconciliation level')
    parts = []
    leaves = leaves.assign(_export_units=leaves.forecast_integer.map(int).astype(object))
    for level in levels:
        columns = ['month', *LEVELS[level]]
        # Vectorized sums avoid a Python loop over thousands of SKU-months.
        # Independent math.fsum checks below bound floating-point differences.
        groups = leaves.groupby(columns, dropna=False, sort=True).agg(
            leaf_rows=('test_row_index', 'size'), point_units=('point', 'sum'),
            exported_units=('_export_units', 'sum'), priced_leaf_rows=('revenue_estimate_usd', 'count'),
            estimated_revenue_usd=('revenue_estimate_usd', 'sum')).reset_index()
        groups['estimated_revenue_usd'] = groups.estimated_revenue_usd.where(groups.priced_leaf_rows.eq(groups.leaf_rows))
        if (not np.isfinite(groups.point_units).all()
                or not np.isfinite(groups.estimated_revenue_usd.dropna()).all()):
            raise ValueError('Nonfinite reconciled aggregate')
        groups['level'] = level
        groups['rounding_difference'] = groups.exported_units - groups.point_units
        parts.append(groups)
    return pd.concat(parts, ignore_index=True).reindex(columns=COLUMNS) if parts else pd.DataFrame(columns=COLUMNS)


def coherence_checks(leaves, aggregates):
    checks = []
    for month, group in leaves.groupby('month', sort=True):
        point = finite_sum(group.point)
        exported = sum(int(value) for value in group.forecast_integer)
        priced = int(group.revenue_estimate_usd.notna().sum())
        for level in LEVELS:
            parents = aggregates.loc[aggregates.month.eq(month) & aggregates.level.eq(level)]
            delta = finite_sum(parents.point_units) - point
            revenue_ok = (isclose(finite_sum(parents.estimated_revenue_usd), finite_sum(group.revenue_estimate_usd),
                                 rel_tol=1e-12, abs_tol=1e-8) if priced == len(group)
                          else parents.estimated_revenue_usd.isna().any())
            passed = (parents.leaf_rows.sum() == len(group) and int(parents.exported_units.sum()) == exported
                      and parents.priced_leaf_rows.sum() == priced and revenue_ok
                      and isclose(delta, 0, abs_tol=max(1e-8, abs(point) * 1e-12)))
            if not passed:
                raise ValueError(f'Point reconciliation failed for {level} at {month}')
            checks.append({'month': month, 'level': level, 'parent_rows': len(parents),
                           'leaf_rows': len(group), 'point_difference': delta, 'passed': True})
    return pd.DataFrame(checks, columns=['month', 'level', 'parent_rows', 'leaf_rows', 'point_difference', 'passed'])


def reconcile_selection(source, manifest, filters=None):
    leaves, consumed = load_leaves(source, manifest)
    if filters is not None:
        leaves = filter_stockouts(leaves, filters)
    aggregates = aggregate_leaves(leaves)
    checks = coherence_checks(leaves, aggregates)
    summary = {'source_run_id': manifest['run_id'], 'leaf_rows': len(leaves),
        'months': int(leaves.month.nunique()), 'model_ids': sorted(leaves.model_id.unique().tolist()),
        'point_units': finite_sum(leaves.point), 'exported_units': sum(int(v) for v in leaves.forecast_integer),
        'priced_leaf_rows': int(leaves.revenue_estimate_usd.notna().sum()),
        'estimated_revenue_usd': finite_sum(leaves.revenue_estimate_usd) if len(leaves) and leaves.revenue_estimate_usd.notna().all() else None,
        'checks_passed': len(checks), 'intervals': None, 'policy': POLICY}
    return leaves, aggregates, checks, summary, consumed


def reconcile_run(output, run_id=None):
    source, parent = resolve_run(output, run_id)
    leaves, aggregates, checks, summary, consumed = reconcile_selection(source, parent)
    bundle_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
    root = Path(output).resolve() / 'reconciliations' / parent['run_id']
    stage, final = root / ('.staging_' + bundle_id), root / bundle_id
    stage.mkdir(parents=True, exist_ok=False)
    artifacts = []
    for name, frame in [('leaf_membership', leaves), ('point_aggregate', aggregates), ('coherence_check', checks)]:
        path = stage / (name + '.parquet')
        frame.to_parquet(path, index=False)
        artifacts.append({'artifact_kind': name, 'relative_path': path.name, 'sha256': file_hash(path), 'row_count': len(frame)})
    write_json(stage / 'summary.json', summary)
    artifacts.append({'artifact_kind': 'summary', 'relative_path': 'summary.json', 'sha256': file_hash(stage / 'summary.json')})
    manifest = {'schema_version': 1, 'reconciliation_id': bundle_id, 'source_run_id': parent['run_id'],
        'source_manifest_sha256': file_hash(source / 'manifest.json'), 'source_artifact_hashes': consumed,
        'implementation_sha256': file_hash(Path(__file__)), 'artifacts': artifacts}
    write_json(stage / 'manifest.json', manifest)
    validate_artifacts(stage, manifest)
    stage.rename(final)
    return final
