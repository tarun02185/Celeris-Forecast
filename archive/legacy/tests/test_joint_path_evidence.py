from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import Filters, create_app
from celeris.joint_paths import benchmark_paths, window_evidence
from celeris.joint_path_evidence import select_path_evidence
from celeris.residual_bank import build_residual_bank
from celeris.storage import file_hash, write_json
from test_joint_paths import CONFIG, POLICY, evaluation_fixture
from test_repairs_prices_backtest import temporal_frames
from test_uncertainty import uncertainty_run


@pytest.fixture
def evidence_run(uncertainty_run):
    root, archive, source = uncertainty_run
    bank = build_residual_bank(archive, root, protocol=CONFIG / 'residual_bank_protocol.json')
    bundle = benchmark_paths(root, bank.name, protocol=CONFIG / 'joint_path_protocol.json')
    return root, source, bank, bundle


def test_joint_path_api_filters_exports_and_global_decision(evidence_run):
    root, source, bank, bundle = evidence_run
    before = {p: file_hash(p) for folder in [source, bank, bundle] for p in folder.iterdir()}
    pointer = (root / 'active_run.json').read_bytes()
    with TestClient(create_app(root)) as client:
        response = client.get('/api/joint-paths')
        assert response.status_code == 200, response.text
        data = response.json()
        assert data['joint_path_comparison_id'] == bundle.name
        assert data['total'] == 38 and len(data['rows']) == 20
        assert data['global_decision'] == 'rejected_development_gates'
        assert not data['planning_available'] and not data['future_paths_available']
        for name in ['family', 'sku', 'region', 'channel', 'customer']:
            empty = client.get('/api/joint-paths', params={name: 'absent'}).json()
            assert empty['total'] == 0 and empty['rows'] == []
            assert empty['global_gates'] == data['global_gates']
            assert empty['global_sum_metrics'] == data['global_sum_metrics']
        scope = [('family', 'Parts'), ('sku', 'PMP-001'), ('region', 'India'), ('region', 'Europe'),
                 ('channel', 'Direct OEM'), ('customer', 'Acme')]
        assert client.get('/api/joint-paths', params=scope).json()['total'] == 38
        query = {'origin': '2023-08', 'view': 'windows', 'window_length': 3, 'offset': 1, 'limit': 1}
        response = client.get('/api/joint-paths', params=query)
        assert response.status_code == 200, response.text
        selected = response.json()
        assert selected['total'] == 17 and len(selected['rows']) == 1
        assert selected['window_metrics'][0]['forecast_groups'] == 17
        for invalid in [{'origin': '2025-03'}, {'window_length': 2}, {'limit': 501}, {'view': 'samples'}]:
            assert client.get('/api/joint-paths', params=invalid).status_code == 422
        for kind, count in [('joint_path_predictions', 19), ('joint_path_windows', 17),
                            ('joint_path_metrics', 19), ('joint_path_window_metrics', 1)]:
            params = dict(query, scope='current_filters', group_by='horizon', model_id='M1', joint_path_comparison_id=bundle.name)
            preview = client.get('/api/export-preview/' + kind, params=params)
            assert preview.status_code == 200, preview.text
            exported = client.get('/api/export/' + kind, params=params)
            assert exported.status_code == 200, exported.text
            with ZipFile(BytesIO(exported.content)) as archive:
                content = archive.read(kind + '.csv')
                metadata = json.loads(archive.read('metadata.json'))
            assert len(pd.read_csv(BytesIO(content))) == count
            assert metadata == preview.json() and metadata['csv_sha256'] == sha256(content).hexdigest()
            assert metadata['joint_path_comparison_id'] == bundle.name and metadata['view_filters']['model_id'] == 'B1'
            assert metadata['global_joint_path_decision'] == 'rejected_development_gates'
            assert len(metadata['joint_path_artifact_hashes']) == 13
            assert exported.content == client.get('/api/export/' + kind, params=params).content
            empty = client.get('/api/export/' + kind, params=params | {'sku': 'absent'})
            assert empty.status_code == 200, empty.text
            with ZipFile(BytesIO(empty.content)) as archive:
                assert pd.read_csv(BytesIO(archive.read(kind + '.csv'))).empty
    assert before == {p: file_hash(p) for p in before}
    assert pointer == (root / 'active_run.json').read_bytes()


def test_explicit_pins_tampering_and_lineage_fail_closed(evidence_run):
    root, source, bank, bundle = evidence_run
    with TestClient(create_app(root)) as client:
        assert client.get('/api/joint-paths?joint_path_comparison_id=missing').status_code == 409
        assert client.get('/api/joint-paths?joint_path_comparison_id=../escape').status_code == 422
        manifest = json.loads((bundle / 'manifest.json').read_text())
        for field in ['source_manifest_sha256', 'bank_manifest_sha256', 'policy_sha256']:
            write_json(bundle / 'manifest.json', manifest | {field: 'bad'})
            assert client.get('/api/joint-paths').status_code == 409
        write_json(bundle / 'manifest.json', manifest)
        summary = json.loads((bundle / 'summary.json').read_text())
        write_json(bundle / 'summary.json', summary | {'planning_available': True})
        item = next(a for a in manifest['artifacts'] if a['artifact_kind'] == 'summary')
        item['sha256'] = file_hash(bundle / 'summary.json')
        write_json(bundle / 'manifest.json', manifest)
        assert client.get('/api/joint-paths').status_code == 409


def test_absent_evidence_is_explicit_uncached_and_later_bundle_can_be_pinned(uncertainty_run):
    root, archive, source = uncertainty_run
    with TestClient(create_app(root)) as client:
        missing = client.get('/api/joint-paths').json()
        assert not missing['available'] and not missing['cacheable']
        bank = build_residual_bank(archive, root, protocol=CONFIG / 'residual_bank_protocol.json')
        first = benchmark_paths(root, bank.name, protocol=CONFIG / 'joint_path_protocol.json')
        second = benchmark_paths(root, bank.name, protocol=CONFIG / 'joint_path_protocol.json')
        assert client.get('/api/joint-paths').json()['joint_path_comparison_id'] == second.name
        assert client.get('/api/joint-paths', params={'joint_path_comparison_id': first.name}).json()['joint_path_comparison_id'] == first.name


def test_window_scope_requires_every_component_not_just_matching_series(tmp_path):
    rows, demand = evaluation_fixture()
    rows.loc[1, 'customer_name'] = 'Other customer'
    window_evidence(rows, demand, POLICY).to_parquet(tmp_path / 'path_window.parquet', index=False)
    selected, windows = select_path_evidence(rows, tmp_path, Filters(customer='Acme'), window_length=3)
    assert len(selected) == 37
    a = windows.loc[windows.sku_id.eq('A')]
    b = windows.loc[windows.sku_id.eq('B')]
    assert a.start_horizon.min() == 3 and len(a) == 15
    assert b.start_horizon.min() == 1 and len(b) == 17
