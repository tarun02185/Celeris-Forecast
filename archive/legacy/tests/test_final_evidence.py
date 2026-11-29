from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris import final_evidence, finalization
from celeris.api import create_app
from celeris.storage import file_hash, write_json
from test_finalization import final_fixture
from test_pipeline_api import tiny_run
from test_repairs_prices_backtest import temporal_frames


@pytest.fixture
def saved_final(final_fixture, monkeypatch):
    archive, output, policy, _, source = final_fixture
    monkeypatch.setattr(final_evidence, 'POLICY_SHA256', file_hash(policy))
    finalization.freeze_policy(output, policy)
    finalization.evaluate_final(archive, output, policy)
    run = finalization.refit_final(archive, output, policy)
    return output, run, source


def test_final_api_filters_and_exports_preserve_global_results(saved_final):
    output, run, source = saved_final
    params = {'run_id': run.name}
    with TestClient(create_app(output)) as client:
        result = client.get('/api/final-evaluation', params={**params, 'limit': 2}).json()
        assert result['status'] == 'available' and result['total'] == 19 and len(result['rows']) == 2
        assert result['metrics'][0]['model_id'] == 'B2' and result['metrics'][0]['n'] == 19
        assert len(client.get('/api/final-evaluation', params={**params, 'group_by': 'horizon'}).json()['metrics']) == 19
        for dimension in ['family', 'sku', 'region', 'channel', 'customer']:
            empty = client.get('/api/final-evaluation', params={**params, dimension: 'absent'}).json()
            assert empty['metrics'] == [] and empty['rows'] == [] and empty['total'] == 0
            assert empty['summary'] == result['summary'] and empty['policy'] == result['policy']
        for kind, count in [('final_predictions', 19), ('final_metrics', 1)]:
            preview = client.get('/api/export-preview/' + kind, params=params).json()
            export = client.get('/api/export/' + kind, params={**params, 'scope': 'current_filters', 'limit': 1})
            with ZipFile(BytesIO(export.content)) as zipped:
                metadata = json.loads(zipped.read('metadata.json'))
                data = zipped.read(kind + '.csv')
                assert metadata == preview and metadata['csv_sha256'] == sha256(data).hexdigest()
                assert len(pd.read_csv(BytesIO(data))) == count
                assert metadata['global_final_summary'] == result['summary']
            empty = client.get('/api/export/' + kind, params={**params, 'scope': 'current_filters', 'sku': 'absent'})
            with ZipFile(BytesIO(empty.content)) as zipped:
                assert len(pd.read_csv(BytesIO(zipped.read(kind + '.csv')))) == 0
        assert client.get('/api/overview', params=params).json()['selected_model'] == 'B2'
        assert client.get('/api/accuracy', params=params).json()['locked_evaluation_run'] is False
        assert client.get('/api/final-evaluation', params={'run_id': source.name}).json()['status'] == 'unavailable'
        assert client.get('/api/export/submission', params={**params, 'scope': 'current_filters', 'sku': 'absent'}).content == (run / 'submission.csv').read_bytes()


@pytest.mark.parametrize('damage', ['prediction', 'capabilities', 'policy', 'archive'])
def test_rehashed_final_evidence_and_activation_tampering_fail_closed(saved_final, damage):
    output, run, _ = saved_final
    manifest = json.loads((run / 'manifest.json').read_text())
    if damage == 'prediction':
        path = run / 'final_evaluation_prediction.parquet'
        rows = pd.read_parquet(path)
        rows.loc[0, 'prediction'] += 1
        rows.to_parquet(path, index=False)
    elif damage == 'capabilities':
        manifest['capabilities']['procurement'] = 'enabled'
        path = None
    elif damage == 'policy':
        path = run / 'final_policy.json'
        policy = json.loads(path.read_text())
        policy['selected_model'] = 'M1F'
        write_json(path, policy)
    else:
        path = run / 'final_evidence.zip'
        with ZipFile(path, 'a') as zipped:
            zipped.writestr('extra.json', '{}')
    if path:
        next(a for a in manifest['artifacts'] if a['relative_path'] == path.name)['sha256'] = file_hash(path)
    write_json(run / 'manifest.json', manifest)
    with TestClient(create_app(output)) as client:
        assert client.get('/api/final-evaluation', params={'run_id': run.name}).status_code == 409
        assert client.get('/api/export-preview/final_metrics', params={'run_id': run.name}).status_code == 409


def test_cached_evidence_still_checks_artifact_bytes(saved_final):
    output, run, _ = saved_final
    with TestClient(create_app(output)) as client:
        params = {'run_id': run.name}
        assert client.get('/api/final-evaluation', params=params).status_code == 200
        path = run / 'final_evaluation_summary.json'
        path.write_bytes(path.read_bytes() + b' ')
        assert client.get('/api/final-evaluation', params=params).status_code == 409
