import json

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.exceptions import item, rank_exceptions
from celeris.storage import RunWriter, file_hash, write_json
from test_stockouts import supply_frames


@pytest.fixture
def exception_run(supply_frames, tmp_path):
    inventory, observations, _ = supply_frames
    master = pd.DataFrame({'sku_id': ['A', 'B', 'C'], 'family': 'Parts',
        'launch_month': pd.to_datetime(['2020-01', '2020-01', '2027-03']),
        'eol_month': pd.to_datetime(['2027-05', None, None]), 'replaces_sku': [None, None, 'A']})
    keys = pd.DataFrame({'month': pd.to_datetime(['2026-11', '2027-03', '2027-04']), 'sku_id': ['A', 'C', 'C'],
        'family': 'Parts', 'region': 'India', 'channel': 'Direct OEM', 'customer_name': 'Acme'})
    issues = pd.DataFrame({'issue_id': ['Q1', 'Q2', 'Q3', 'Q4'],
        'month': pd.to_datetime(['2025-01', '2025-04', None, '2025-01']),
        'sku_id': 'A', 'region': 'India', 'severity': ['info', 'high', 'high', 'high'],
        'action': ['corrected', 'quarantined', 'quarantined', 'quarantined'],
        'issue_type': ['price', 'locked', 'undated', 'inventory_shipment_disagreement'], 'reason': 'fixture issue'})
    writer = RunWriter(tmp_path, 'planner')
    for name, frame in {'dim_sku': master, 'test_key': keys, 'inventory_stockout': inventory,
                        'observation': observations, 'quality_issue': issues}.items():
        writer.table(name, frame)
    writer.publish({'run_id': 'planner', 'status': 'complete', 'config': {'cutoff_month': '2026-10', 'forecast_end': '2028-05'}})
    return tmp_path, writer.final


def detector_bundle(root, source, identity, label='structural_break'):
    bundle = root / 'anomalies' / 'planner' / identity
    bundle.mkdir(parents=True)
    register = pd.DataFrame({'anomaly_id': ['S1', 'S2', 'S3'], 'detector': [label, 'supply_constraint', 'ordering_cycle_change'],
        'classification': 'uncertain', 'severity': 'high', 'month': pd.to_datetime(['2025-01', '2025-01', '2025-04']),
        'window_end': pd.to_datetime(['2025-03', '2025-01', '2025-04']), 'sku_id': 'A', 'region': 'India', 'family': 'Parts'})
    members = pd.DataFrame({'anomaly_id': ['S1', 'S2', 'S3'], 'sku_id': 'A', 'region': 'India',
        'family': 'Parts', 'customer_name': 'Acme', 'channel': 'Direct OEM'})
    register.to_parquet(bundle / 'anomaly_register.parquet', index=False)
    members.to_parquet(bundle / 'anomaly_scope.parquet', index=False)
    write_json(bundle / 'manifest.json', {'schema_version': 2, 'source_run_id': 'planner', 'detection_id': identity,
        'source_manifest_sha256': file_hash(source / 'manifest.json'), 'source_artifact_hashes': {},
        'artifacts': [{'relative_path': p.name, 'sha256': file_hash(p)} for p in bundle.iterdir()]})
    return bundle


def test_exception_sources_dates_deduplication_and_missing_detector(exception_run):
    root, source = exception_run
    before = {p.name: file_hash(p) for p in source.iterdir()}
    pointer = (root / 'active_run.json').read_bytes()
    with TestClient(create_app(root)) as client:
        result = client.get('/api/exceptions').json()
        assert result['sources']['signal']['status'] == 'unavailable' and result['detection_id'] is None
        assert result['cacheable'] is False
        assert result['total'] == result['scope_total'] == 5  # Two lifecycle, two supply, one quality.
        assert {row['category'] for row in result['rows']} == {'lifecycle', 'supply', 'data_quality'}
        history = [r for r in result['rows'] if r['period_basis'] == 'historical_development']
        assert all(r['month'][:7] <= '2025-03' for r in history)
        assert {r['evidence_id'] for r in history if r['category'] == 'data_quality'} == {'Q1'}
        lifecycle = [r for r in result['rows'] if r['category'] == 'lifecycle']
        assert len(lifecycle) == 2 and {r['month'][:7] for r in lifecycle} == {'2027-03', '2027-05'}
        assert all(r['impact_value'] is None for r in lifecycle)
        assert result['rows'][0]['severity'] == 'high'
        assert before == {p.name: file_hash(p) for p in source.iterdir()}
        assert pointer == (root / 'active_run.json').read_bytes()


def test_exception_scopes_ranking_and_pagination(exception_run):
    root, _ = exception_run
    with TestClient(create_app(root)) as client:
        for field in ['sku', 'family', 'region', 'channel', 'customer']:
            result = client.get('/api/exceptions', params={field: 'absent'}).json()
            assert result['total'] == 0 and result['scope_total'] == 0 and result['counts'] == []
        result = client.get('/api/exceptions?sku=A&sku=C&region=India&family=Parts&channel=Direct%20OEM&customer=Acme').json()
        assert result['total'] == 4  # Inventory-only B has no known customer/channel.
        result = client.get('/api/exceptions?category=supply&sort=impact&impact_unit=supplied_lost_units').json()
        assert result['total'] == 2 and result['scope_total'] == 5
        assert all(r['impact_unit'] == 'supplied_lost_units' for r in result['rows'])
        losses = {r['exception_id'] for r in result['rows']}
        backlog = client.get('/api/exceptions?category=supply&sort=impact&impact_unit=backordered_units').json()
        assert {r['exception_id'] for r in backlog['rows']} == losses
        assert [r['impact_value'] for r in backlog['rows']] == [4, 2]
        assert all(r['impact_unit'] == 'backordered_units' and r['supplied_lost_units'] == 3 for r in backlog['rows'])
        assert client.get('/api/exceptions?sort=impact').status_code == 422
        assert client.get('/api/exceptions?sort=impact&impact_unit=USD').status_code == 422
        assert client.get('/api/exceptions?category=unknown').status_code == 422
        assert client.get('/api/exceptions?severity=high').json()['total'] == 1
        newest = client.get('/api/exceptions?sort=newest').json()
        assert newest['rows'][0]['month'].startswith('2027-05')
        first = client.get('/api/exceptions?limit=2').json()
        second = client.get('/api/exceptions?limit=2&offset=2').json()
        assert first['total'] == second['total'] == 5
        assert not {r['exception_id'] for r in first['rows']} & {r['exception_id'] for r in second['rows']}
        assert first == client.get('/api/exceptions?limit=2').json()


def test_exception_detector_pinning_and_integrity(exception_run):
    root, source = exception_run
    first = detector_bundle(root, source, '001')
    detector_bundle(root, source, '002', 'customer_switch')
    with TestClient(create_app(root)) as client:
        latest = client.get('/api/exceptions').json()
        assert latest['detection_id'] == '002' and latest['total'] == 6
        pinned = client.get('/api/exceptions?detection_id=001&category=signal').json()
        assert pinned['total'] == 1 and pinned['detection_id'] == '001' and pinned['cacheable']
        assert 'structural break' in pinned['rows'][0]['reason']
        assert client.get('/api/exceptions?detection_id=001&category=signal&customer=Other').json()['total'] == 0
        assert client.get('/api/exceptions?detection_id=absent').status_code == 409
        assert client.get('/api/exceptions?detection_id=../escape').status_code == 422
        with (first / 'anomaly_register.parquet').open('ab') as stream:
            stream.write(b'tampered')
        assert client.get('/api/exceptions?detection_id=001').status_code == 409
        with (source / 'test_key.parquet').open('ab') as stream:
            stream.write(b'tampered')
        assert client.get('/api/exceptions?detection_id=002').status_code == 409


def test_exception_impacts_never_mix_and_ties_are_stable():
    rows = [item(str(i), 'supply', 'review', pd.Timestamp('2025-01'), 'A', 'India', 'Parts', 'reason', 'historical',
                 impact=value, unit=unit, lost_units=value if unit == 'supplied_lost_units' else 0,
                 backordered_units=value if unit == 'backordered_units' else 5)
            for i, (value, unit) in enumerate([(2, 'supplied_lost_units'), (100, 'backordered_units'), (3, 'supplied_lost_units')])]
    ranked, _, _ = rank_exceptions(rows, sort='impact', impact_unit='supplied_lost_units')
    assert ranked.impact_value.tolist() == [3, 2]
    ranked, _, _ = rank_exceptions(rows, sort='impact', impact_unit='backordered_units')
    assert ranked.impact_value.tolist() == [100, 5, 5]
    assert ranked.impact_unit.eq('backordered_units').all()
    assert ranked.exception_id.nunique() == 3
    with pytest.raises(ValueError, match='explicit'):
        rank_exceptions(rows, sort='impact')
    first, _, _ = rank_exceptions(rows)
    second, _, _ = rank_exceptions(rows[::-1])
    assert first.exception_id.tolist() == second.exception_id.tolist()


def test_missing_artifacts_are_explicit_and_locked_rows_do_not_change_results(exception_run, tmp_path):
    root, source = exception_run
    with TestClient(create_app(root)) as client:
        before = client.get('/api/exceptions?run_id=planner').json()
        manifest = json.loads((source / 'manifest.json').read_text())
        for artifact in manifest['artifacts']:
            if artifact['artifact_kind'] not in {'inventory_stockout', 'observation', 'quality_issue'}:
                continue
            path = source / artifact['relative_path']
            frame = pd.read_parquet(path)
            if 'requested_units' in frame:
                frame.loc[frame.month.ge('2025-04'), 'requested_units'] = 1e12
            if 'reason' in frame:
                frame.loc[frame.month.ge('2025-04'), 'reason'] = 'locked changed'
            if 'customer_name' in frame:
                frame.loc[frame.month.ge('2025-04'), 'customer_name'] = 'locked changed'
            frame.to_parquet(path, index=False)
            artifact['sha256'] = file_hash(path)
        write_json(source / 'manifest.json', manifest)
        assert before == client.get('/api/exceptions?run_id=planner').json()
    writer = RunWriter(tmp_path, 'empty')
    writer.publish({'run_id': 'empty', 'status': 'complete'})
    with TestClient(create_app(tmp_path)) as client:
        result = client.get('/api/exceptions').json()
        assert result['total'] == 0
        assert all(s['status'] == 'unavailable' for s in result['sources'].values())
