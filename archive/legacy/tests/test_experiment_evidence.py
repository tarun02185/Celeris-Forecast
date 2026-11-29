from io import BytesIO
import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import Filters, create_app
from celeris.challengers import select_challenger
from celeris.experiment_evidence import evidence, inventory, register_experiment
from celeris.objective_benchmark import load_inputs
from celeris.objective_protocol import read_freeze, source_bundle
from celeris.storage import file_hash, resolve_run, write_json
from test_objective_benchmark import frozen


@pytest.fixture
def registered(frozen, monkeypatch):
    output, freeze = frozen
    _, policy = read_freeze(freeze)
    source = source_bundle(output, policy)
    reference, _, features = load_inputs(source, policy)
    _, _, _, gates = select_challenger(reference, features, policy['old_policy'])
    gates.to_csv(source / 'selection_gates.csv', index=False)
    write_json(source / 'protocol.json', policy['old_policy'])
    write_json(source / 'summary.json', {'selected_challenger': 'C_25'})
    write_json(source / 'implementation.json', {'test': 'synthetic'})
    run = output / 'runs' / 'source'
    run.mkdir(parents=True)
    reference.to_parquet(run / 'backtest_prediction.parquet', index=False)
    artifact = {'artifact_kind': 'backtest_prediction', 'relative_path': 'backtest_prediction.parquet', 'sha256': file_hash(run / 'backtest_prediction.parquet')}
    write_json(run / 'manifest.json', {'run_id': 'source', 'status': 'complete', 'archive_sha256': 'synthetic', 'artifacts': [artifact]})
    write_json(output / 'active_run.json', {'run_id': 'source', 'manifest_sha256': file_hash(run / 'manifest.json')})
    artifacts = [{'artifact_kind': p.stem, 'relative_path': p.name, 'sha256': file_hash(p)}
        for p in source.iterdir() if p.is_file() and p.name != 'manifest.json']
    write_json(source / 'manifest.json', {'run_id': 'synthetic', 'source_run_id': 'source',
        'source_manifest_sha256': file_hash(run / 'manifest.json'), 'kind': 'development_challengers',
        'status': 'complete', 'activation': 'none', 'artifacts': artifacts})
    monkeypatch.setattr('celeris.challenger_review.verify_challengers', lambda path: {'status': 'valid', 'manifest_sha256': file_hash(path / 'manifest.json')})
    register_experiment(output, 'challengers', 'synthetic')
    digest = file_hash(source / 'manifest.json')
    return output, source, digest


def test_readonly_api_pins_source_aggregates_additive_errors_and_exports_all_rows(registered):
    output, source, digest = registered
    pointer = (output / 'active_run.json').read_bytes()
    client = TestClient(create_app(output))
    catalogue = client.get('/api/experiments').json()
    assert catalogue['bundles'][0]['manifest_sha256'] == digest
    url = '/api/experiments/challengers/synthetic'
    params = {'run_id': 'source', 'manifest_sha256': digest, 'model_id': 'C_25', 'limit': 2}
    response = client.get(url, params=params)
    assert response.status_code == 200, response.text
    data = response.json()
    assert len(data['rows']) == 2 and data['total'] == 114
    metric = data['metrics'][0]
    assert metric['wape'] == pytest.approx(metric['abs_error_sum'] / metric['actual_sum'])
    assert data['source_run_id'] == 'source' and data['independent_final_evaluation'] is False
    exported = client.get(url + '/export', params=params)
    assert exported.status_code == 200
    with ZipFile(BytesIO(exported.content)) as archive:
        rows = pd.read_csv(archive.open('predictions.csv'))
        metadata = json.loads(archive.read('metadata.json'))
        assert len(rows) == 114 and metadata['manifest_sha256'] == digest
        assert metadata['prediction_rows'] == 114 and 'global_selection_gates.csv' in archive.namelist()
    assert (output / 'active_run.json').read_bytes() == pointer


def test_filters_never_change_global_selection_and_empty_ratios_stay_null(registered):
    output, source, digest = registered
    selected = resolve_run(output)
    global_data = evidence(output, selected, 'challengers', 'synthetic', digest, Filters())
    scoped = evidence(output, selected, 'challengers', 'synthetic', digest, Filters(sku=['C']), group='horizon')
    assert scoped[0]['selected_development_candidate'] == global_data[0]['selected_development_candidate']
    pd.testing.assert_frame_equal(scoped[3], global_data[3])
    empty = evidence(output, selected, 'challengers', 'synthetic', digest, Filters(sku='absent'))
    assert empty[1].empty and empty[2].empty and empty[0]['prediction_rows'] == 0
    assert empty[0]['global_outcomes'] == global_data[0]['global_outcomes']


def test_unknown_identity_wrong_digest_and_cached_payload_tampering_fail(registered):
    output, source, digest = registered
    client = TestClient(create_app(output))
    base = '/api/experiments/challengers/synthetic'
    assert client.get(base, params={'manifest_sha256': 'wrong'}).status_code == 409
    assert client.get('/api/experiments/challengers/missing', params={'manifest_sha256': digest}).status_code == 404
    assert client.get(base, params={'manifest_sha256': digest}).status_code == 200
    with (source / 'predictions.parquet').open('ab') as stream:
        stream.write(b'tampered')
    assert client.get(base, params={'manifest_sha256': digest}).status_code == 409
    assert client.get(base + '/export', params={'manifest_sha256': digest}).status_code == 409


def test_incompatible_run_does_not_reassign_experiment_provenance(registered):
    output, source, digest = registered
    run_path, manifest = resolve_run(output)
    manifest['archive_sha256'] = 'different'
    with pytest.raises(ValueError, match='incompatible'):
        evidence(output, (run_path, manifest), 'challengers', 'synthetic', digest, Filters())


def test_unregistered_and_broken_receipts_are_explicit(tmp_path):
    assert inventory(tmp_path)['bundles'] == []
    directory = tmp_path / 'experiment_reviews'
    directory.mkdir()
    (directory / 'broken.json').write_text('{}')
    result = inventory(tmp_path)
    assert result['bundles'] == [] and len(result['unavailable']) == 1
