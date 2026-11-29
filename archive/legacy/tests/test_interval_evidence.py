from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.intervals import benchmark_intervals, resolve_interval_comparison
from celeris.residual_bank import build_residual_bank
from celeris.storage import file_hash, resolve_run, write_json
from test_repairs_prices_backtest import temporal_frames
from test_uncertainty import uncertainty_run

CONFIG = Path(__file__).resolve().parents[1] / 'config'


@pytest.fixture
def interval_evidence_run(uncertainty_run):
    root, archive, source = uncertainty_run
    bank = build_residual_bank(archive, root, protocol=CONFIG / 'residual_bank_protocol.json')
    bundle = benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
    return root, source, bank, bundle


def test_interval_api_filters_original_scores_and_pinned_exports(interval_evidence_run):
    root, source, bank, bundle = interval_evidence_run
    before = {path: file_hash(path) for folder in [source, bank, bundle] for path in folder.iterdir()}
    pointer = (root / 'active_run.json').read_bytes()
    with TestClient(create_app(root)) as client:
        initial = client.get('/api/intervals').json()
        assert initial['available'] and initial['interval_comparison_id'] == bundle.name
        assert initial['global_decision'] == 'rejected_development_gates'
        assert initial['total'] == 38 and len(initial['rows']) == 20
        assert len(initial['metrics']) == 2
        selected = client.get('/api/intervals', params={'origin': '2023-08', 'limit': 1, 'offset': 2}).json()
        assert selected['total'] == 19 and len(selected['rows']) == 1
        assert len(selected['metrics']) == 1 and selected['metrics'][0]['forecast_rows'] == 19
        assert selected['global_gate_count'] == initial['global_gate_count']
        for name in ['family', 'sku', 'region', 'channel', 'customer']:
            empty = client.get('/api/intervals', params={name: 'absent'}).json()
            assert empty['total'] == 0 and empty['metrics'] == [] and empty['rows'] == []
            assert empty['global_decision'] == initial['global_decision']
        scoped = [('family', 'Parts'), ('sku', 'PMP-001'), ('region', 'India'), ('region', 'Europe'),
                  ('channel', 'Direct OEM'), ('customer', 'Acme')]
        assert client.get('/api/intervals', params=scoped).json()['total'] == 38
        assert client.get('/api/intervals?origin=2025-03').status_code == 422
        assert client.get('/api/intervals?limit=501').status_code == 422
        assert client.get('/api/intervals?group_by=arbitrary').status_code == 422
        for kind in ['interval_predictions', 'interval_metrics']:
            query = dict(scope='current_filters', interval_comparison_id=bundle.name, origin='2023-08',
                         group_by='horizon', region='India', model_id='M1', offset=999)
            preview = client.get('/api/export-preview/' + kind, params=query).json()
            response = client.get('/api/export/' + kind, params=query)
            assert response.status_code == 200
            with ZipFile(BytesIO(response.content)) as archive:
                csv = archive.read(kind + '.csv')
                metadata = json.loads(archive.read('metadata.json'))
            rows = pd.read_csv(BytesIO(csv))
            assert len(rows) == 19 and metadata == preview
            assert metadata['csv_sha256'] == sha256(csv).hexdigest()
            assert metadata['view_filters']['model_id'] == 'B1'
            assert metadata['interval_comparison_id'] == bundle.name
            assert metadata['interval_manifest_sha256'] == file_hash(bundle / 'manifest.json')
            assert metadata['global_interval_decision'] == initial['global_decision']
            assert set(metadata['interval_artifact_hashes']) == {p.name for p in bundle.iterdir() if p.name != 'manifest.json'}
            assert response.content == client.get('/api/export/' + kind, params=query).content
            if kind == 'interval_predictions':
                assert rows.lower_80.isna().all() and rows.upper_80.isna().all()
                assert rows.scoring_eligible.sum() == selected['metrics'][0]['scored_rows']
                assert rows.target_month.max() <= '2025-03'
            else:
                api = client.get('/api/intervals', params=query).json()['metrics']
                assert rows.scored_rows.tolist() == [row['scored_rows'] for row in api]
                assert rows.coverage.fillna(-1).tolist() == [row['coverage'] if row['coverage'] is not None else -1 for row in api]
            empty = client.get('/api/export/' + kind, params=query | {'customer': 'absent'})
            with ZipFile(BytesIO(empty.content)) as archive:
                assert pd.read_csv(BytesIO(archive.read(kind + '.csv'))).empty
    assert before == {path: file_hash(path) for path in before}
    assert pointer == (root / 'active_run.json').read_bytes()


def test_interval_pins_and_lineage_fail_closed(interval_evidence_run):
    root, source, bank, first = interval_evidence_run
    second = benchmark_intervals(root, bank.name, protocol=CONFIG / 'interval_protocol.json')
    _, parent = resolve_run(root)
    assert resolve_interval_comparison(root, source, parent)[0] == second
    with TestClient(create_app(root)) as client:
        assert client.get('/api/intervals').json()['interval_comparison_id'] == second.name
        assert client.get('/api/intervals', params={'interval_comparison_id': first.name}).json()['interval_comparison_id'] == first.name
        assert client.get('/api/intervals?interval_comparison_id=absent').status_code == 409
        assert client.get('/api/intervals?interval_comparison_id=../escape').status_code == 422
        original = json.loads((first / 'manifest.json').read_text())
        for field, value in [('source_manifest_sha256', 'bad'), ('bank_manifest_sha256', 'bad'), ('policy_sha256', 'bad')]:
            write_json(first / 'manifest.json', original | {field: value})
            assert client.get('/api/intervals', params={'interval_comparison_id': first.name}).status_code == 409
        write_json(first / 'manifest.json', original)
        with (first / 'interval_prediction.parquet').open('ab') as stream:
            stream.write(b'tamper')
        for route in ['/api/intervals', '/api/export-preview/interval_predictions']:
            assert client.get(route, params={'interval_comparison_id': first.name}).status_code == 409
        # A damaged explicitly pinned bundle cannot silently switch to the good latest one.
        assert client.get('/api/intervals').json()['interval_comparison_id'] == second.name


def test_missing_interval_comparison_is_not_cached_or_fabricated(uncertainty_run):
    root, _, _ = uncertainty_run
    with TestClient(create_app(root)) as client:
        missing = client.get('/api/intervals')
        assert missing.status_code == 200
        assert missing.json()['available'] is False and missing.json()['cacheable'] is False
        assert missing.json()['interval_comparison_id'] is None
        assert client.get('/api/intervals?interval_comparison_id=absent').status_code == 409
        assert client.get('/api/export-preview/interval_metrics').status_code == 409
