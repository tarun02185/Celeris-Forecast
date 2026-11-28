from hashlib import sha256
import json
import shutil
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pytest

from celeris.api import create_app
from celeris.reconciliation import reconcile_run
from celeris.release import package_run, restore_package, verify_package
from celeris.storage import file_hash, write_json
from test_pipeline_api import tiny_run
from test_release import source_repo


@pytest.fixture(scope='module')
def evidence_package(tiny_run, source_repo, tmp_path_factory):
    root, run, *_ = tiny_run
    bundle = reconcile_run(root / 'outputs', run.name)
    package = tmp_path_factory.mktemp('evidence-package') / 'checkpoint.zip'
    before = {p: file_hash(p) for p in [*run.iterdir(), *bundle.iterdir()] if p.is_file()}
    pointer = (root / 'outputs/active_run.json').read_bytes()
    package_run(root / 'outputs', package, source_repo, run.name,
                evidence=[f'reconciliations/{bundle.name}'])
    assert all(file_hash(p) == digest for p, digest in before.items())
    assert (root / 'outputs/active_run.json').read_bytes() == pointer
    return package, bundle


def test_evidence_round_trip_preserves_every_registered_byte(evidence_package, tmp_path):
    package, bundle = evidence_package
    result = verify_package(package)
    assert len(result['evidence_bundles']) == 1
    destination = tmp_path / 'restored'
    restore_package(package, destination)
    restored = destination / 'outputs/reconciliations' / bundle.parent.name / bundle.name
    for file in bundle.iterdir():
        assert (restored / file.name).read_bytes() == file.read_bytes()
    with TestClient(create_app(destination / 'outputs')) as client:
        assert client.get('/api/reconciliation').status_code == 200
        assert client.get('/api/forecast').json()['total'] == 19


@pytest.mark.parametrize('damage', ['lineage', 'registration', 'unregistered', 'duplicate', 'claim'])
def test_rehashed_evidence_damage_fails_before_restoration(evidence_package, tmp_path, damage):
    package_path, _ = evidence_package
    with ZipFile(package_path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    package = json.loads(files['package_manifest.json'])
    descriptor = package['evidence_bundles'][0]
    prefix = f"outputs/{descriptor['kind']}/{package['run_id']}/{descriptor['id']}"
    name = f'{prefix}/manifest.json'
    info = json.loads(files[name])
    if damage == 'lineage':
        info['source_manifest_sha256'] = '0' * 64
    elif damage == 'registration':
        info['artifacts'][0]['sha256'] = '0' * 64
    elif damage == 'unregistered':
        files[f'{prefix}/unregistered.txt'] = b'extra'
    elif damage == 'duplicate':
        package['evidence_bundles'].append(descriptor)
    elif damage == 'claim':
        package['final_release'] = True
    files[name] = json.dumps(info).encode()
    descriptor['manifest_sha256'] = sha256(files[name]).hexdigest()
    for member, data in files.items():
        if member != 'package_manifest.json':
            package['files'][member] = {'sha256': sha256(data).hexdigest(), 'byte_size': len(data)}
    files['package_manifest.json'] = json.dumps(package).encode()
    broken = tmp_path / 'broken.zip'
    with ZipFile(broken, 'w') as archive:
        for member, data in files.items():
            archive.writestr(member, data)
    with pytest.raises(ValueError):
        restore_package(broken, tmp_path / 'restored')
    assert not (tmp_path / 'restored').exists()


@pytest.mark.parametrize('selection', ['../x', 'runs/x', 'anomalies/../x', 'anomalies/.staging_x', 'anomalies/x:y'])
def test_invalid_bundle_selection_fails(tiny_run, source_repo, tmp_path, selection):
    root, run, *_ = tiny_run
    with pytest.raises(ValueError, match='KIND/ID'):
        package_run(root / 'outputs', tmp_path / 'invalid.zip', source_repo, run.name, evidence=[selection])
    assert not (tmp_path / 'invalid.zip').exists()


def test_dependency_closure_and_missing_bank_fail_closed(tiny_run, source_repo, tmp_path):
    root, run, *_ = tiny_run
    output = tmp_path / 'saved'
    shutil.copytree(root / 'outputs/runs', output / 'runs')
    parent = json.loads((run / 'manifest.json').read_text())
    consumed = {a['artifact_kind']: a['sha256'] for a in parent['artifacts']}

    def bundle(kind, identity, **extra):
        path = output / kind / run.name / identity
        path.mkdir(parents=True)
        # Invalid parquet is deliberately opaque to the archival layer.
        (path / 'evidence.parquet').write_bytes(b'opaque evidence; do not decode historical targets')
        info = {'bank_id' if kind == 'residual_banks' else 'comparison_id': identity,
                'source_run_id': run.name, 'source_manifest_sha256': file_hash(run / 'manifest.json'),
                'source_artifact_hashes': consumed, 'artifacts': [
                    {'relative_path': 'evidence.parquet', 'sha256': file_hash(path / 'evidence.parquet')}], **extra}
        write_json(path / 'manifest.json', info)
        return path

    bank = bundle('residual_banks', 'bank')
    comparison = bundle('joint_path_comparisons', 'comparison', bank_id='bank',
                        bank_manifest_sha256=file_hash(bank / 'manifest.json'))
    package = tmp_path / 'dependency.zip'
    package_run(output, package, source_repo, run.name, evidence=['joint_path_comparisons/comparison'])
    assert len(verify_package(package)['evidence_bundles']) == 2
    info = json.loads((comparison / 'manifest.json').read_text())
    info['bank_manifest_sha256'] = '0' * 64
    write_json(comparison / 'manifest.json', info)
    with pytest.raises(ValueError, match='bank dependency'):
        package_run(output, tmp_path / 'mismatched.zip', source_repo, run.name, evidence=['joint_path_comparisons/comparison'])
    assert not (tmp_path / 'mismatched.zip').exists()
    (bank / 'manifest.json').unlink()
    with pytest.raises(FileNotFoundError):
        package_run(output, tmp_path / 'missing.zip', source_repo, run.name, evidence=['joint_path_comparisons/comparison'])
