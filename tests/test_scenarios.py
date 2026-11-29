from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import time
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.scenarios import (INDICATORS, ScenarioRequest, ScenarioService, build_scenario,
                               prepare_scenario, scenario_options, scenario_package)
from celeris.storage import RunWriter, file_hash, resolve_run, write_json


@pytest.fixture
def scenario_run(tmp_path):
    keys = pd.DataFrame([{'test_row_index': i, 'month': month, 'sku_id': sku, 'region': region,
        'business_unit': 'Manufacturing', 'family': 'Parts', 'channel': 'Direct OEM',
        'customer_name': 'Acme' if month.month == 11 else 'Later customer'}
        for i, (month, sku, region) in enumerate((month, sku, region)
        for month in pd.date_range('2026-11', '2027-01', freq='MS') for sku, region in [('A', 'India'), ('B', 'Europe')])])
    forecast = keys[['test_row_index', 'month', 'sku_id', 'region']].assign(
        point=[0., 10.49, 1.5, 7., 4., 0.], forecast_integer=[0, 10, 2, 7, 4, 0], model_id='B1',
        fallback_reason=['inactive_lifecycle', None, None, None, None, 'inactive_lifecycle'],
        revenue_estimate_usd=[0., 104.9, np.nan, 70., 40., 0.])
    macro = []
    for indicator, (unit, *_) in INDICATORS.items():
        for month, value in [('2026-08', 48.), ('2026-09', 50.), ('2026-10', 999.), ('2027-01', 9999.)]:
            macro.append({'month': pd.Timestamp(month), 'indicator': indicator, 'clean_value': value,
                'quality_state': 'observed', 'unit': 'percent' if unit == 'percentage_points' else 'days' if unit == 'days' else 'index'})
    writer = RunWriter(tmp_path, 'reference')
    for name, frame in [('test_key', keys), ('forecast', forecast), ('macro_value', pd.DataFrame(macro))]:
        writer.table(name, frame)
    writer.csv('submission', pd.DataFrame({'untouched': [1]}))
    writer.publish({'run_id': 'reference', 'status': 'complete', 'cutoff_month': '2026-10'})
    return tmp_path


def request(delta=-3., **overrides):
    return ScenarioRequest.model_validate({'base_run_id': 'reference', 'name': 'PMI sensitivity',
        'scope': {'region': ['India']}, 'adjustments': [{'indicator': 'ISM_Manufacturing_PMI',
        'start_month': '2026-11', 'end_month': '2026-12', 'unit': 'index_points', 'delta': delta}], **overrides})


def wait_job(service, scenario_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = service.get(scenario_id)
        if job['status'] not in {'queued', 'running'}:
            return job
        time.sleep(.02)
    pytest.fail('Scenario worker did not finish')


def test_prepare_units_months_scope_and_future_macro_isolation(scenario_run):
    root = scenario_run
    options = scenario_options(root, 'reference')
    assert options['forecast_start'] == '2026-11' and options['forecast_end'] == '2027-01'
    assert all(item['baseline_value'] == 50. and item['source_month'] == '2026-09' for item in options['indicators'])
    source, parent, leaves, macro, evidence, fingerprint = prepare_scenario(root, request())
    assert len(leaves) == 3 and leaves.region.eq('India').all()
    selected = macro.loc[macro.indicator.eq('ISM_Manufacturing_PMI')]
    assert selected.scenario_value.tolist() == [47., 47., 50.]
    assert macro.loc[macro.indicator.ne('ISM_Manufacturing_PMI'), 'scenario_value'].eq(50).all()
    # Later supplied values cannot change the hold-last path.
    frame = pd.read_parquet(source / 'macro_value.parquet')
    frame.loc[frame.month.ge('2026-10'), 'clean_value'] = 1e12
    frame.to_parquet(source / 'macro_value.parquet', index=False)
    next(a for a in parent['artifacts'] if a['artifact_kind'] == 'macro_value')['sha256'] = file_hash(source / 'macro_value.parquet')
    write_json(source / 'manifest.json', parent)
    pd.testing.assert_frame_equal(macro, prepare_scenario(root, request())[3])
    normalized = request(scope={'region': ['India', 'India']}, name='Another display name')
    assert prepare_scenario(root, normalized)[-1] == prepare_scenario(root, request())[-1]
    assert fingerprint != prepare_scenario(root, request())[-1]  # Source hashes still change.


def test_b2_identity_adapter_preserves_saved_points_and_model(scenario_run):
    source, parent = resolve_run(scenario_run, 'reference')
    forecast = pd.read_parquet(source / 'forecast.parquet').assign(model_id='B2')
    forecast.to_parquet(source / 'forecast.parquet', index=False)
    next(a for a in parent['artifacts'] if a['artifact_kind'] == 'forecast')['sha256'] = file_hash(source / 'forecast.parquet')
    write_json(source / 'manifest.json', parent)
    options = scenario_options(scenario_run, 'reference')
    assert options['model_id'] == 'B2' and options['policy']['supported_model'] == 'B2'
    service = ScenarioService(scenario_run)
    try:
        job = wait_job(service, service.submit(request())['scenario_id'])
        assert job['status'] == 'complete'
        _, path, _ = service.result(job['scenario_id'])
        result = pd.read_parquet(path / 'scenario_forecast.parquet')
        assert result.baseline_point.equals(result.scenario_point)
        assert result.baseline_integer.equals(result.scenario_integer)
        assert result.response_basis.eq('B2_has_no_macro_inputs').all()
        assert json.loads((path / 'summary.json').read_text())['model_id'] == 'B2'
    finally:
        service.close()


@pytest.mark.parametrize('change', [
    {'indicator': 'unknown'}, {'unit': 'percentage_points'}, {'delta': 21}, {'delta': float('nan')},
    {'delta': float('inf')}, {'start_month': '2026-13'}, {'start_month': '2027-01', 'end_month': '2026-11'},
    {'start_month': '0000-01'}, {'extra': 'no'},
])
def test_invalid_adjustment_contract(change):
    body = request().model_dump()
    body['adjustments'][0].update(change)
    with pytest.raises(ValueError):
        ScenarioRequest.model_validate(body)


def test_source_support_empty_scope_and_adjusted_value_bounds(scenario_run):
    with pytest.raises(ValueError, match='No forecast rows'):
        prepare_scenario(scenario_run, request(scope={'customer': ['absent']}))
    body = request().model_dump()
    body['adjustments'][0]['start_month'] = '2026-10'
    with pytest.raises(ValueError, match='within'):
        prepare_scenario(scenario_run, ScenarioRequest.model_validate(body))
    source, manifest = resolve_run(scenario_run)
    frame = pd.read_parquet(source / 'macro_value.parquet')
    frame.loc[frame.indicator.eq('ISM_Manufacturing_PMI') & frame.month.eq('2026-09'), 'clean_value'] = 1.
    frame.to_parquet(source / 'macro_value.parquet', index=False)
    next(a for a in manifest['artifacts'] if a['artifact_kind'] == 'macro_value')['sha256'] = file_hash(source / 'macro_value.parquet')
    write_json(source / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='exceeds'):
        prepare_scenario(scenario_run, request())
    frame.loc[frame.month.lt('2026-10'), 'quality_state'] = 'missing'
    frame.to_parquet(source / 'macro_value.parquet', index=False)
    next(a for a in manifest['artifacts'] if a['artifact_kind'] == 'macro_value')['sha256'] = file_hash(source / 'macro_value.parquet')
    write_json(source / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='Cannot adjust'):
        prepare_scenario(scenario_run, request(0))


def test_worker_identity_cached_requests_and_immutable_exports(scenario_run):
    root = scenario_run
    source, _ = resolve_run(root)
    before = {p: file_hash(p) for p in source.iterdir()}
    pointer = (root / 'active_run.json').read_bytes()
    service = ScenarioService(root)
    try:
        job = service.submit(request())
        complete = wait_job(service, job['scenario_id'])
        assert complete['status'] == 'complete'
        _, path, _ = service.result(job['scenario_id'])
        rows = pd.read_parquet(path / 'scenario_forecast.parquet')
        assert rows.baseline_point.tolist() == rows.scenario_point.tolist() == [0., 1.5, 4.]
        assert rows.baseline_integer.tolist() == rows.scenario_integer.tolist() == [0, 2, 4]
        assert rows.point_delta.eq(0).all() and rows.scenario_revenue_estimate_usd.isna().sum() == 1
        cached = service.submit(request(name='New name'))
        assert cached['reused'] and cached['scenario_id'] == job['scenario_id']
        assert cached['name'] == 'PMI sensitivity'
        with ThreadPoolExecutor(max_workers=3) as pool:
            duplicates = list(pool.map(lambda _: service.submit(request()), range(3)))
        assert all(item['scenario_id'] == job['scenario_id'] for item in duplicates)
        zero = service.submit(request(0))
        assert wait_job(service, zero['scenario_id'])['status'] == 'complete'
        _, zero_path, _ = service.result(zero['scenario_id'])
        zero_rows = pd.read_parquet(zero_path / 'scenario_forecast.parquet')
        pd.testing.assert_frame_equal(rows.drop(columns='scenario_id'), zero_rows.drop(columns='scenario_id'))
        meta, content = scenario_package(service, job['scenario_id'])
        assert content == scenario_package(service, job['scenario_id'])[1]
        with ZipFile(BytesIO(content)) as archive:
            assert set(archive.namelist()) == {'scenario_forecast.csv', 'scenario_macro.csv', 'metadata.json', 'assumptions.json'}
            assert sha256(archive.read('scenario_forecast.csv')).hexdigest() == meta['files']['scenario_forecast.csv']['sha256']
        assert meta['scope'] == 'frozen_scenario' and meta['summary']['intervals'] is None
        assert len(service.list('reference')) == 2
        competing = ScenarioService(root)
        with pytest.raises(ValueError, match='Another local planning worker'):
            competing.start()
        with pytest.raises(ValueError, match='Only a failed'):
            service.retry(job['scenario_id'])
        with (path / 'scenario_forecast.parquet').open('ab') as stream:
            stream.write(b'tamper')
        with pytest.raises(ValueError, match='integrity'):
            service.submit(request())  # Cached results cannot conceal corruption.
    finally:
        service.close()
    assert before == {p: file_hash(p) for p in before}
    assert pointer == (root / 'active_run.json').read_bytes()


def test_failure_retry_and_restart_recovery(scenario_run, monkeypatch):
    service = ScenarioService(scenario_run)
    original = build_scenario
    monkeypatch.setattr('celeris.scenarios.build_scenario', lambda *args: (_ for _ in ()).throw(ValueError('Fixture failure')))
    try:
        failed = service.submit(request())
        assert wait_job(service, failed['scenario_id'])['status'] == 'failed'
        monkeypatch.setattr('celeris.scenarios.build_scenario', original)
        retry = service.retry(failed['scenario_id'])
        assert retry['scenario_id'] != failed['scenario_id'] and retry['retry_of'] == failed['scenario_id']
        assert wait_job(service, retry['scenario_id'])['status'] == 'complete'
    finally:
        service.close()
    # Simulate a job claimed just before a process exit. It must not silently
    # become complete or reuse an interrupted output on the next startup.
    with service.connection() as db:
        db.execute("UPDATE scenario_job SET status='running', output_sha256=NULL WHERE scenario_id=?", [failed['scenario_id']])
    recovered = ScenarioService(scenario_run)
    try:
        recovered.start()
        assert recovered.get(failed['scenario_id'])['status'] == 'interrupted'
        retry = recovered.retry(failed['scenario_id'])
        assert wait_job(recovered, retry['scenario_id'])['status'] == 'complete'
    finally:
        recovered.close()


def test_api_jobs_result_pagination_exports_and_source_integrity(scenario_run):
    app = create_app(scenario_run)
    with TestClient(app) as client:
        assert client.get('/api/scenarios/options').json()['macro_response'] == 'none'
        assert client.get('/api/scenarios').json()['jobs'] == []
        for headers in [{'Origin': 'https://external.example'}, {'Origin': 'null'}, {'Sec-Fetch-Site': 'cross-site'}]:
            assert client.post('/api/scenarios', json=request().model_dump(), headers=headers).status_code == 403
            assert client.post('/api/scenarios/absent/retry', headers=headers).status_code == 403
        assert client.get('/api/scenarios').json()['jobs'] == []
        response = client.post('/api/scenarios', json=request().model_dump(), headers={'Origin': 'http://testserver', 'Sec-Fetch-Site': 'same-origin'})
        assert response.status_code == 202
        job = wait_job(app.state.scenarios, response.json()['scenario_id'])
        assert job['status'] == 'complete'
        identifier = job['scenario_id']
        assert client.get(f'/api/scenarios/{identifier}?run_id=another').status_code == 409
        result = client.get(f'/api/scenarios/{identifier}/result?run_id=reference&offset=1&limit=1').json()
        assert result['total'] == 3 and len(result['rows']) == 1 and len(result['monthly']) == 3
        assert result['summary']['point_delta'] == 0 and result['summary']['model_id'] == 'B1'
        preview = client.get(f'/api/scenarios/{identifier}/export-preview').json()
        exported = client.get(f'/api/scenarios/{identifier}/export?customer=absent&limit=1')
        assert exported.headers['x-export-scope'] == 'frozen_scenario'
        with ZipFile(BytesIO(exported.content)) as archive:
            assert json.loads(archive.read('metadata.json')) == preview
        assert client.get('/api/scenarios/absent').status_code == 404
        body = request().model_dump(); body['adjustments'][0]['unit'] = 'percent'
        assert client.post('/api/scenarios', json=body).status_code == 422
        assert client.post('/api/scenarios', json=request(scope={'sku': ['absent']}).model_dump()).status_code == 409
        source, _ = resolve_run(scenario_run)
        with (source / 'forecast.parquet').open('ab') as stream:
            stream.write(b'tamper')
        assert client.get(f'/api/scenarios/{identifier}/result').status_code == 409
