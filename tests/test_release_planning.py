from hashlib import sha256
import json
import shutil
import sqlite3
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.procurement import ProcurementReview, save_review
from celeris.release import package_run, restore_package, verify_package
from celeris.release_planning import SNAPSHOT_NAME
from celeris.scenarios import ScenarioRequest, ScenarioService
from celeris.storage import file_hash, write_json
from test_pipeline_api import tiny_run
from test_release import source_repo
from test_scenarios import wait_job


@pytest.fixture(scope='module')
def planning_package(tiny_run, source_repo, tmp_path_factory):
    root, run, *_ = tiny_run
    workspace = tmp_path_factory.mktemp('planning-package')
    output = workspace / 'outputs'
    shutil.copytree(root / 'outputs/runs', output / 'runs')
    source = output / 'runs' / run.name
    manifest = json.loads((source / 'manifest.json').read_text())
    macro = pd.read_parquet(source / 'macro_value.parquet')
    macro['month'] = pd.Timestamp('2026-09')
    macro.to_parquet(source / 'macro_value.parquet', index=False)
    artifact = next(a for a in manifest['artifacts'] if a['artifact_kind'] == 'macro_value')
    artifact.update(sha256=file_hash(source / 'macro_value.parquet'), byte_size=(source / 'macro_value.parquet').stat().st_size)
    write_json(source / 'manifest.json', manifest)
    request = ScenarioRequest.model_validate({'base_run_id': run.name, 'name': 'Packaged scenario',
        'adjustments': [{'indicator': 'ISM_Manufacturing_PMI', 'start_month': '2026-11',
                         'end_month': '2026-12', 'delta': -3, 'unit': 'index_points'}]})
    service = ScenarioService(output)
    try:
        job = wait_job(service, service.submit(request)['scenario_id'])
        assert job['status'] == 'complete'
    finally:
        service.close()
    with service.connection() as db:
        row = dict(db.execute('SELECT * FROM scenario_job').fetchone())
        ancestor = dict(row, scenario_id='ancestor', status='interrupted', output_sha256=None, error='stopped')
        queued = dict(ancestor, scenario_id='unselected', status='queued', error=None)
        for record in [ancestor, queued]:
            db.execute(f"INSERT INTO scenario_job VALUES ({','.join('?' for _ in record)})", list(record.values()))
            db.execute('INSERT INTO scenario_adjustment SELECT ?,adjustment_index,indicator,start_month,end_month,delta,unit FROM scenario_adjustment WHERE scenario_id=?',
                       [record['scenario_id'], job['scenario_id']])
        db.execute('UPDATE scenario_job SET retry_of=? WHERE scenario_id=?', ['ancestor', job['scenario_id']])
    review = save_review(output, ProcurementReview(base_run_id=run.name, name='Unknown inventory',
                                                   start_month='2026-11', end_month='2026-12'))
    selections = [f"scenarios/{job['scenario_id']}", f"procurement_reviews/{review['review_id']}"]
    package = workspace / 'planning.zip'
    before = {p: file_hash(p) for p in output.rglob('*') if p.is_file()}
    package_run(output, package, source_repo, run.name, evidence=selections)
    assert before == {p: file_hash(p) for p in before}
    return package, output, job, review, selections


def test_planning_restore_serves_exact_results_without_restarting_queue(planning_package, tmp_path):
    package, output, job, review, _ = planning_package
    assert len(verify_package(package)['evidence_bundles']) == 2
    with ZipFile(package) as archive:
        assert 'outputs/planning.sqlite' not in archive.namelist()
        snapshot = json.loads(archive.read(SNAPSHOT_NAME))
        assert {j['scenario_id'] for j in snapshot['jobs']} == {job['scenario_id'], 'ancestor'}
    destination = tmp_path / 'restored'
    restore_package(package, destination)
    with TestClient(create_app(destination / 'outputs')) as client:
        result = client.get(f"/api/scenarios/{job['scenario_id']}/result")
        assert result.status_code == 200 and result.json()['total'] == 19
        assert result.json()['summary']['point_delta'] == 0
        assert client.get('/api/scenarios/unselected').status_code == 404
        assert client.get('/api/scenarios/ancestor').json()['status'] == 'interrupted'
        saved = client.get(f"/api/procurement/reviews/{review['review_id']}").json()
        assert saved['status'] == 'blocked' and not saved['planning_available']
        assert client.get(f"/api/scenarios/{job['scenario_id']}/export").status_code == 200
    for kind, identity in [('scenarios', job['scenario_id']), ('procurement_reviews', review['review_id'])]:
        for file in (output / kind / identity).iterdir():
            assert (destination / 'outputs' / kind / identity / file.name).read_bytes() == file.read_bytes()


@pytest.mark.parametrize('damage', ['queued', 'request', 'adjustment', 'result_hash', 'cycle', 'extra_job', 'missing_ancestor'])
def test_rehashed_planning_damage_fails_before_restore(planning_package, tmp_path, damage):
    package_path, _, selected, _, _ = planning_package
    with ZipFile(package_path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    package = json.loads(files['package_manifest.json'])
    snapshot = json.loads(files[SNAPSHOT_NAME])
    job = next(j for j in snapshot['jobs'] if j['scenario_id'] == selected['scenario_id'])
    if damage == 'queued':
        job['status'] = 'queued'
    elif damage == 'request':
        request = json.loads(job['request_json'])
        request['adjustments'][0]['delta'] = -2
        job['request_json'] = json.dumps(request)
    elif damage == 'adjustment':
        snapshot['adjustments'][0]['delta'] = 0
    elif damage == 'result_hash':
        job['output_sha256'] = '0' * 64
    elif damage == 'cycle':
        next(j for j in snapshot['jobs'] if j['scenario_id'] == 'ancestor')['retry_of'] = selected['scenario_id']
    elif damage == 'extra_job':
        snapshot['jobs'].append(dict(snapshot['jobs'][0], scenario_id='unselected'))
    else:
        snapshot['jobs'] = [job]
    files[SNAPSHOT_NAME] = json.dumps(snapshot).encode()
    package['files'][SNAPSHOT_NAME] = {'sha256': sha256(files[SNAPSHOT_NAME]).hexdigest(), 'byte_size': len(files[SNAPSHOT_NAME])}
    files['package_manifest.json'] = json.dumps(package).encode()
    broken = tmp_path / 'broken.zip'
    with ZipFile(broken, 'w') as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError):
        restore_package(broken, tmp_path / 'restored')
    assert not (tmp_path / 'restored').exists()


def test_packaging_reads_committed_wal_and_does_not_modify_live_queue(planning_package, source_repo, tmp_path):
    _, original, job, _, _ = planning_package
    output = tmp_path / 'outputs'
    shutil.copytree(original, output)
    db = sqlite3.connect(output / 'planning.sqlite')
    try:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute("UPDATE scenario_job SET updated_at='2026-11-29T12:00:00Z' WHERE scenario_id=?", [job['scenario_id']])
        db.commit()
        before = {p: file_hash(p) for p in [output / 'planning.sqlite', output / 'planning.sqlite-wal']}
        package = tmp_path / 'wal.zip'
        package_run(output, package, source_repo, job['base_run_id'], evidence=[f"scenarios/{job['scenario_id']}"])
        assert all(file_hash(p) == digest for p, digest in before.items())
        with ZipFile(package) as archive:
            snapshot = json.loads(archive.read(SNAPSHOT_NAME))
            assert next(j for j in snapshot['jobs'] if j['scenario_id'] == job['scenario_id'])['updated_at'] == '2026-11-29T12:00:00Z'
    finally:
        db.close()


def test_immutable_bundle_destination_is_rejected(planning_package, source_repo):
    _, output, job, review, selections = planning_package
    destination = output / 'procurement_reviews' / review['review_id'] / 'new.zip'
    with pytest.raises(ValueError, match='immutable evidence'):
        package_run(output, destination, source_repo, job['base_run_id'], evidence=selections)
    assert not destination.exists()


def test_rehashed_procurement_activation_claim_is_rejected(planning_package, tmp_path):
    package_path, _, _, review, _ = planning_package
    with ZipFile(package_path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    package = json.loads(files['package_manifest.json'])
    prefix = f"outputs/procurement_reviews/{review['review_id']}"
    report = json.loads(files[f'{prefix}/review.json'])
    report['planning_available'] = True
    files[f'{prefix}/review.json'] = json.dumps(report).encode()
    manifest = json.loads(files[f'{prefix}/manifest.json'])
    manifest['artifacts'][0]['sha256'] = sha256(files[f'{prefix}/review.json']).hexdigest()
    files[f'{prefix}/manifest.json'] = json.dumps(manifest).encode()
    for name in [f'{prefix}/review.json', f'{prefix}/manifest.json']:
        package['files'][name] = {'sha256': sha256(files[name]).hexdigest(), 'byte_size': len(files[name])}
    next(b for b in package['evidence_bundles'] if b['kind'] == 'procurement_reviews')['manifest_sha256'] = sha256(files[f'{prefix}/manifest.json']).hexdigest()
    files['package_manifest.json'] = json.dumps(package).encode()
    broken = tmp_path / 'activated.zip'
    with ZipFile(broken, 'w') as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match='readiness mismatch'):
        restore_package(broken, tmp_path / 'restored')
    assert not (tmp_path / 'restored').exists()
