from io import BytesIO
import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from celeris.api import Filters, create_app
from celeris.reconciliation import aggregate_leaves, coherence_checks, load_leaves, reconcile_run, reconcile_selection
from celeris.storage import RunWriter, file_hash, resolve_run, validate_artifacts


@pytest.fixture
def reconciliation_run(tmp_path):
    keys = pd.DataFrame({
        'test_row_index': [3, 1, 5, 0, 2, 4],
        'month': pd.to_datetime(['2026-11'] * 4 + ['2026-12'] * 2),
        'sku_id': ['A', 'B', 'C', 'A', 'A', 'C'], 'region': ['India', 'India', 'Europe', 'Europe', 'India', 'Europe'],
        'business_unit': ['BU1', 'BU1', 'BU2', 'BU1', 'BU1', 'BU2'],
        'family': ['Parts', 'Parts', 'Tools', 'Parts', 'Parts', 'Tools'],
        'channel': ['Direct', 'Direct', None, 'Partner', 'Partner', None],
        'customer_name': ['Acme', 'Acme', None, 'Other', 'New customer', None],
    })
    forecast = keys[['test_row_index', 'month', 'sku_id', 'region']].assign(
        point=[.49, .49, 0, 2.5, 10.1, 0], forecast_integer=[0, 0, 0, 3, 10, 0], model_id='B1',
        revenue_estimate_usd=[4.9, np.nan, 0, 25, 101, 0])
    writer = RunWriter(tmp_path, 'reference')
    writer.table('forecast', forecast)
    writer.table('test_key', keys)
    writer.table('backtest_prediction', pd.DataFrame({'forbidden_final_truth': [1e12]}))
    writer.csv('submission', pd.DataFrame({'unchanged': [1]}))
    writer.publish({'run_id': 'reference', 'status': 'complete'})
    return tmp_path


def test_all_levels_reconcile_without_rounding_parents_or_losing_unknowns(reconciliation_run):
    source, manifest = resolve_run(reconciliation_run)
    leaves, totals, checks, summary, consumed = reconcile_selection(source, manifest)
    assert leaves.test_row_index.tolist() == list(range(6))
    assert set(consumed) == {'forecast', 'test_key'}
    assert len(checks) == 18 and checks.passed.all()
    assert summary['point_units'] == 13.58 and summary['exported_units'] == 13
    assert summary['intervals'] is None and summary['estimated_revenue_usd'] is None
    overall = totals.loc[totals.level.eq('total')].set_index('month')
    assert overall.loc[pd.Timestamp('2026-11'), 'point_units'] == 3.48
    assert pd.isna(overall.loc[pd.Timestamp('2026-11'), 'estimated_revenue_usd'])
    assert overall.loc[pd.Timestamp('2026-12'), 'estimated_revenue_usd'] == 101
    india = totals.loc[totals.level.eq('region') & totals.region.eq('India') & totals.month.eq('2026-11')].iloc[0]
    assert india.point_units == .98 and india.exported_units == 0
    assert india.rounding_difference == -.98  # Rounding the parent would wrongly give 1.
    unassigned = totals.loc[totals.level.eq('customer') & totals.customer_name.isna()]
    assert unassigned.leaf_rows.sum() == 2 and unassigned.point_units.eq(0).all()
    assert unassigned.estimated_revenue_usd.eq(0).all()  # Known zero is not unknown.
    assert totals.loc[totals.level.eq('customer') & totals.customer_name.eq('New customer'), 'month'].tolist() == [pd.Timestamp('2026-12')]
    assert len(totals.loc[totals.level.eq('sku') & totals.sku_id.eq('A')]) == 2


def test_filters_apply_before_aggregation_and_empty_scope_keeps_schema(reconciliation_run):
    source, manifest = resolve_run(reconciliation_run)
    filters = Filters(family=['Parts'], sku=['A', 'B'], region=['India'], channel=['Direct'], customer=['Acme'])
    leaves, totals, checks, summary, _ = reconcile_selection(source, manifest, filters)
    assert len(leaves) == 2 and summary['point_units'] == .98 and len(checks) == 9
    assert totals.loc[totals.level.eq('total'), 'leaf_rows'].tolist() == [2]
    for name in ['family', 'sku', 'region', 'channel', 'customer']:
        leaves, totals, checks, summary, _ = reconcile_selection(source, manifest, Filters(**{name: 'absent'}))
        assert leaves.empty and totals.empty and checks.empty
        assert 'point_units' in totals and summary['leaf_rows'] == 0 and summary['estimated_revenue_usd'] is None


def test_api_export_and_pagination_preserve_full_population(reconciliation_run):
    with TestClient(create_app(reconciliation_run)) as client:
        result = client.get('/api/reconciliation?level=region&limit=1&offset=1').json()
        assert result['total'] == 4 and len(result['rows']) == 1
        assert result['summary']['leaf_rows'] == 6
        assert result['dimensions'] == ['region']
        for field in ['family', 'sku', 'region', 'channel', 'customer']:
            assert client.get('/api/reconciliation', params={field: 'absent'}).json()['rows'] == []
        assert client.get('/api/reconciliation?level=unsafe').status_code == 422
        assert client.get('/api/reconciliation?limit=501').status_code == 422
        params = {'scope': 'current_filters', 'level': 'region', 'region': 'India', 'offset': '999', 'start_month': '2030-01'}
        response = client.get('/api/export/reconciliation', params=params)
        assert response.status_code == 200
        with ZipFile(BytesIO(response.content)) as archive:
            rows = pd.read_csv(BytesIO(archive.read('reconciliation.csv')))
            metadata = json.loads(archive.read('metadata.json'))
        assert len(rows) == 2 and rows.leaf_rows.sum() == 3 and rows.point_units.sum() == pytest.approx(11.08)
        assert metadata['view_filters'] == {'level': 'region'} and metadata['filters'] == {'region': ['India']}
        assert metadata == client.get('/api/export-preview/reconciliation', params=params).json()
        assert response.content == client.get('/api/export/reconciliation', params=params).content
        assert client.get('/api/export/submission', params=params).content == (reconciliation_run / 'runs/reference/submission.csv').read_bytes()
        empty = client.get('/api/export/reconciliation?scope=current_filters&customer=absent')
        with ZipFile(BytesIO(empty.content)) as archive:
            assert pd.read_csv(BytesIO(archive.read('reconciliation.csv'))).empty


def test_immutable_bundles_repeat_tables_without_reading_truth(reconciliation_run, monkeypatch):
    source, _ = resolve_run(reconciliation_run)
    before = {p: file_hash(p) for p in source.iterdir()}
    active = (reconciliation_run / 'active_run.json').read_bytes()
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert 'backtest_prediction' not in str(path), 'Finalized truth must not be read'
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_parquet', guarded)
    first, second = reconcile_run(reconciliation_run), reconcile_run(reconciliation_run)
    assert first != second
    for bundle in [first, second]:
        manifest = json.loads((bundle / 'manifest.json').read_text())
        validate_artifacts(bundle, manifest)
        assert manifest['source_manifest_sha256'] == file_hash(source / 'manifest.json')
    for name in ['leaf_membership', 'point_aggregate', 'coherence_check']:
        pd.testing.assert_frame_equal(pd.read_parquet(first / (name + '.parquet')), pd.read_parquet(second / (name + '.parquet')))
    assert before == {p: file_hash(p) for p in source.iterdir()}
    assert active == (reconciliation_run / 'active_run.json').read_bytes()


@pytest.mark.parametrize('mutation', ['key', 'duplicate', 'run', 'negative', 'nan', 'rounding', 'revenue', 'hierarchy', 'missing_column'])
def test_invalid_saved_leaf_contract_fails_closed(reconciliation_run, mutation):
    source, manifest = resolve_run(reconciliation_run)
    name = 'test_key' if mutation in {'hierarchy', 'missing_column'} else 'forecast'
    frame = pd.read_parquet(source / (name + '.parquet'))
    if mutation == 'key': frame.loc[0, 'sku_id'] = 'Wrong'
    elif mutation == 'duplicate': frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif mutation == 'run': frame.loc[0, 'run_id'] = 'another'
    elif mutation == 'negative': frame.loc[0, 'point'] = -1
    elif mutation == 'nan': frame.loc[0, 'point'] = np.nan
    elif mutation == 'rounding': frame.loc[0, 'forecast_integer'] = 2
    elif mutation == 'revenue': frame.loc[0, 'revenue_estimate_usd'] = np.inf
    elif mutation == 'hierarchy': frame.loc[3, 'business_unit'] = 'Conflict'
    elif mutation == 'missing_column': frame = frame.drop(columns='business_unit')
    frame.to_parquet(source / (name + '.parquet'), index=False)
    artifact = next(a for a in manifest['artifacts'] if a['artifact_kind'] == name)
    artifact['sha256'] = file_hash(source / (name + '.parquet'))
    with pytest.raises(ValueError):
        load_leaves(source, manifest)


def test_source_tampering_and_missing_sources_are_explicit(reconciliation_run):
    source, manifest = resolve_run(reconciliation_run)
    with (source / 'forecast.parquet').open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='integrity'):
        load_leaves(source, manifest)
    with TestClient(create_app(reconciliation_run)) as client:
        assert client.get('/api/reconciliation').status_code == 409
    manifest['artifacts'] = [a for a in manifest['artifacts'] if a['artifact_kind'] != 'forecast']
    with pytest.raises(ValueError, match='requires saved'):
        load_leaves(source, manifest)


def test_reconciliation_gate_rejects_lost_or_duplicated_parent_totals(reconciliation_run):
    source, manifest = resolve_run(reconciliation_run)
    leaves, _ = load_leaves(source, manifest)
    totals = aggregate_leaves(leaves)
    with pytest.raises(ValueError, match='reconciliation failed'):
        coherence_checks(leaves, totals.iloc[1:])
    with pytest.raises(ValueError, match='reconciliation failed'):
        coherence_checks(leaves, pd.concat([totals, totals.iloc[[0]]]))
    totals.loc[0, 'estimated_revenue_usd'] = 0
    with pytest.raises(ValueError, match='reconciliation failed'):
        coherence_checks(leaves, totals)
