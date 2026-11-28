from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.storage import RunWriter, file_hash, write_json
from test_exceptions import detector_bundle


@pytest.fixture
def export_run(tmp_path):
    observations = pd.DataFrame({'month': pd.to_datetime(['2025-01', '2025-02', '2025-02', '2025-04']),
        'sku_id': ['A', 'A', 'B', 'A'], 'region': ['India', 'India', 'Europe', 'India'],
        'family': 'Parts', 'channel': 'Direct OEM', 'customer_name': ['Acme', 'Other', 'Acme', 'Locked'],
        'units_shipped_clean': [0., None, 123.456789012345, 1e12], 'target_basis': 'shipment_proxy',
        'observation_state': ['observed', 'row_missing', 'observed', 'observed']})
    keys = pd.DataFrame({'test_row_index': [2, 0, 1], 'month': pd.to_datetime(['2026-11', '2026-12', '2026-11']),
        'sku_id': ['B', 'A', 'A'], 'region': ['Europe', 'India', 'India'], 'family': 'Parts',
        'channel': 'Direct OEM', 'customer_name': ['Other', 'Acme', 'Acme']})
    forecast = keys[['test_row_index', 'month', 'sku_id', 'region']].assign(
        point=[30.1256789012345, 1.1, 0.], forecast_integer=[30, 1, 0], model_id='B1', forecast_basis='fixture')
    predictions = pd.DataFrame({'origin_month': pd.to_datetime(['2022-12'] * 3),
        'target_month': pd.to_datetime(['2023-01', '2023-02', '2023-01']), 'horizon': [1, 2, 1],
        'sku_id': ['A', 'A', 'B'], 'region': ['India', 'India', 'Europe'], 'family': 'Parts',
        'channel': 'Direct OEM', 'customer_name': ['Acme', 'Acme', 'Other'], 'model_id': 'B1',
        'prediction': [20., 10., 3.], 'actual_value': [10., None, 0.], 'scoring_eligible': [True, False, True],
        'actual_basis': ['shipment_proxy', 'unavailable', 'known_requested']})
    predictions = pd.concat([predictions, predictions.assign(model_id='B2', prediction=[9., 10., 2.])], ignore_index=True)
    issues = pd.DataFrame({'issue_id': ['Q1', 'Q2', 'Q3', 'Q4'],
        'month': pd.to_datetime(['2025-01', '2025-02', '2025-04', None]), 'sku_id': 'A', 'region': 'India',
        'reason': ['quoted, "value"\nsecond line', 'unknown', 'locked', 'undated']})
    writer = RunWriter(tmp_path, 'planner')
    for name, frame in {'observation': observations, 'test_key': keys, 'forecast': forecast,
                        'backtest_prediction': predictions, 'quality_issue': issues}.items():
        writer.table(name, frame)
    writer.csv('submission', pd.DataFrame({'Date': ['2026-12', '2026-11', '2026-11'],
        'SKU_ID': ['A', 'A', 'B'], 'Region': ['India', 'India', 'Europe'], 'Units_Sold_Forecast': [1, 0, 30]}))
    writer.publish({'run_id': 'planner', 'status': 'complete'})
    return tmp_path, writer.final


def unpack(response, kind):
    assert response.status_code == 200, response.text
    assert response.headers['x-export-scope'] == 'current_filters'
    with ZipFile(BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {kind + '.csv', 'metadata.json'}
        csv = archive.read(kind + '.csv')
        metadata = json.loads(archive.read('metadata.json'))
    assert sha256(csv).hexdigest() == metadata['csv_sha256'] == response.headers['x-csv-sha256']
    rows = pd.read_csv(BytesIO(csv), float_precision='round_trip')
    assert len(rows) == metadata['row_count'] == int(response.headers['x-export-rows'])
    return rows, metadata


def test_forecast_export_scope_precision_order_and_full_submission(export_run):
    root, source = export_run
    hashes = {p.name: file_hash(p) for p in source.iterdir()}
    pointer = (root / 'active_run.json').read_bytes()
    with TestClient(create_app(root)) as client:
        query = [('scope', 'current_filters'), ('region', 'India'), ('page', '999'), ('limit', '1')]
        response = client.get('/api/export/forecast', params=query)
        rows, metadata = unpack(response, 'forecast')
        assert rows.test_row_index.tolist() == [0, 1] and rows.point.tolist() == [1.1, 0]
        assert rows.month.tolist() == ['2026-12', '2026-11']
        assert metadata['filters'] == {'region': ['India']} and metadata['row_count'] == 2
        assert set(metadata['source_artifact_hashes']) == {'forecast', 'test_key'}
        assert metadata == client.get('/api/export-preview/forecast?region=India').json()
        assert response.content == client.get('/api/export/forecast', params=query).content
        full, _ = unpack(client.get('/api/export/forecast?scope=current_filters'), 'forecast')
        assert full.point.iloc[2] == 30.1256789012345
        submission = client.get('/api/export/submission?scope=current_filters&region=Absent')
        assert submission.headers['x-export-scope'] == 'full_run'
        assert submission.content == (source / 'submission.csv').read_bytes()
        assert client.get('/api/export/forecast?region=Absent').content == (source / 'forecast.parquet').read_bytes()
    assert hashes == {p.name: file_hash(p) for p in source.iterdir()}
    assert pointer == (root / 'active_run.json').read_bytes()


def test_export_all_filters_or_selection_and_header_only_empty(export_run):
    root, _ = export_run
    with TestClient(create_app(root)) as client:
        for field in ['sku', 'family', 'region', 'channel', 'customer']:
            rows, metadata = unpack(client.get('/api/export/forecast', params={'scope': 'current_filters', field: 'absent'}), 'forecast')
            assert rows.empty and 'point' in rows and metadata['row_count'] == 0
        response = client.get('/api/export/forecast', params=[('scope','current_filters'), ('sku','A'), ('sku','B'),
            ('family','Parts'), ('region','India'), ('channel','Direct OEM'), ('customer','Acme')])
        rows, metadata = unpack(response, 'forecast')
        assert len(rows) == 2 and metadata['filters']['sku'] == ['A', 'B']
        rows, _ = unpack(client.get('/api/export/forecast', params={'scope':'current_filters','sku':"x' OR 1=1 --"}), 'forecast')
        assert rows.empty
        assert client.get('/api/export-preview/not_allowed').status_code == 404
        assert client.get('/api/export/observation?scope=current_filters').status_code == 404
        assert client.get('/api/export/forecast?scope=arbitrary').status_code == 422
        assert client.get('/api/export/metrics?scope=current_filters&origin=2025-03').status_code == 422


def test_history_and_quality_exports_keep_missing_zero_and_monthly_assignments(export_run):
    root, _ = export_run
    with TestClient(create_app(root)) as client:
        rows, metadata = unpack(client.get('/api/export/cleaned_history?scope=current_filters'), 'cleaned_history')
        assert rows.month.max() == '2025-02' and len(rows) == 3
        assert rows.units_shipped_clean.iloc[0] == 0 and pd.isna(rows.units_shipped_clean.iloc[1])
        assert rows.units_shipped_clean.iloc[2] == 123.456789012345
        issues, _ = unpack(client.get('/api/export/quality_issues?scope=current_filters&customer=Acme'), 'quality_issues')
        assert issues.issue_id.tolist() == ['Q1']
        assert issues.reason.iloc[0] == 'quoted, "value"\nsecond line'
        issues, _ = unpack(client.get('/api/export/quality_issues?scope=current_filters'), 'quality_issues')
        assert issues.issue_id.tolist() == ['Q1', 'Q2']


def test_metrics_recompute_exact_scoring_mask_and_zero_denominators(export_run):
    root, _ = export_run
    with TestClient(create_app(root)) as client:
        params = {'scope': 'current_filters', 'model_id': 'B1', 'origin': '2022-12', 'region': 'India'}
        predictions, _ = unpack(client.get('/api/export/backtest_predictions', params=params), 'backtest_predictions')
        assert len(predictions) == 2 and predictions.scoring_eligible.tolist() == [True, False]
        metrics, metadata = unpack(client.get('/api/export/metrics', params=params), 'metrics')
        row = metrics.iloc[0]
        assert row.n == 1 and row.predicted_rows == 2 and row.actual_sum == 10 and row.abs_error_sum == 10
        assert row.wape == 1 and row.bias == 1 and row.scoring_coverage == .5
        assert metadata['view_filters'] == {'model_id':'B1', 'origin':'2022-12', 'group_by':'overall'}
        metrics, _ = unpack(client.get('/api/export/metrics', params=params | {'group_by': 'horizon'}), 'metrics')
        assert len(metrics) == 2 and metrics.n.tolist() == [1, 0] and pd.isna(metrics.wape.iloc[1])
        zero, _ = unpack(client.get('/api/export/metrics', params=params | {'region':'Europe'}), 'metrics')
        assert zero.actual_sum.iloc[0] == 0 and pd.isna(zero.wape.iloc[0])
        empty, _ = unpack(client.get('/api/export/metrics', params=params | {'region':'Absent'}), 'metrics')
        assert empty.empty and 'actual_sum' in empty


def test_expert_export_pins_bundle_and_view_filters(export_run):
    root, source = export_run
    with TestClient(create_app(root)) as client:
        assert client.get('/api/export-preview/expert_anomalies').status_code == 409
        bundle = detector_bundle(root, source, '001')
        params = {'scope':'current_filters','detection_id':'001','customer':'Acme','detector':'structural_break','classification':'uncertain'}
        rows, metadata = unpack(client.get('/api/export/expert_anomalies', params=params), 'expert_anomalies')
        assert rows.anomaly_id.tolist() == ['S1'] and metadata['detection_id'] == '001'
        assert metadata['view_filters'] == {'detector':'structural_break', 'classification':'uncertain'}
        assert metadata['detection_manifest_sha256'] == file_hash(bundle / 'manifest.json')
        detector_bundle(root, source, '002', 'customer_switch')
        repeated, _ = unpack(client.get('/api/export/expert_anomalies', params=params), 'expert_anomalies')
        pd.testing.assert_frame_equal(rows, repeated)
        assert client.get('/api/export-preview/expert_anomalies?detection_id=absent').status_code == 409
        with (bundle / 'anomaly_register.parquet').open('ab') as stream:
            stream.write(b'tampered')
        assert client.get('/api/export/expert_anomalies', params=params).status_code == 409


def test_export_integrity_keys_missing_artifacts_and_locked_backtests(export_run):
    root, source = export_run
    with TestClient(create_app(root)) as client:
        original = (source / 'forecast.parquet').read_bytes()
        with (source / 'forecast.parquet').open('ab') as stream:
            stream.write(b'bad')
        assert client.get('/api/export-preview/forecast').status_code == 409
        (source / 'forecast.parquet').write_bytes(original)
        manifest = json.loads((source / 'manifest.json').read_text())
        rows = pd.read_parquet(source / 'backtest_prediction.parquet')
        rows.loc[0, 'target_month'] = pd.Timestamp('2025-04')
        rows.to_parquet(source / 'backtest_prediction.parquet', index=False)
        for a in manifest['artifacts']:
            if a['artifact_kind'] == 'backtest_prediction':
                a['sha256'] = file_hash(source / a['relative_path'])
        write_json(source / 'manifest.json', manifest)
        assert client.get('/api/export-preview/metrics?run_id=planner').status_code == 409
        keys = pd.read_parquet(source / 'test_key.parquet')
        keys.loc[0, 'sku_id'] = 'different-sku'
        keys.to_parquet(source / 'test_key.parquet', index=False)
        for a in manifest['artifacts']:
            if a['artifact_kind'] == 'test_key':
                a['sha256'] = file_hash(source / a['relative_path'])
        write_json(source / 'manifest.json', manifest)
        response = client.get('/api/export-preview/forecast?run_id=planner')
        assert response.status_code == 409 and 'differs from saved test keys' in response.text
    empty = RunWriter(root, 'empty')
    empty.publish({'run_id':'empty','status':'complete'})
    with TestClient(create_app(root)) as client:
        assert client.get('/api/export-preview/forecast').status_code == 409
