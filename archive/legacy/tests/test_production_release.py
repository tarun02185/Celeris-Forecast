import json
import shutil
from zipfile import ZipFile, ZipInfo

import pytest

from celeris import production_release as release
from celeris.storage import file_hash, validate_artifacts, write_json
from test_pipeline_api import tiny_run
from test_release import source_repo, git


@pytest.fixture
def release_fixture(tiny_run, source_repo, tmp_path, monkeypatch):
    """Archive-layer fixture; model inference itself is covered by production tests."""
    root, original, _, _, _ = tiny_run
    output = tmp_path / 'outputs'
    source_run = output / 'runs' / original.name
    shutil.copytree(original, source_run)
    point = output / 'runs' / 'fixture_production'
    shutil.copytree(original, point)
    source_hash = file_hash(source_run / 'manifest.json')
    obj_id, old_id = 'objective_fixture', 'old_fixture'
    experiments = {}
    for kind, identity in [('challengers', old_id), ('objective_experiments', obj_id)]:
        path = output / kind / identity
        path.mkdir(parents=True)
        protocol = {'source_bundle': old_id, 'source_manifest_sha256': experiments.get('challengers', {}).get('digest', 'unused')}
        write_json(path / 'protocol.json', protocol)
        info = {'status': 'complete', 'artifacts': [{'artifact_kind': 'protocol', 'relative_path': 'protocol.json',
            'sha256': file_hash(path / 'protocol.json'), 'byte_size': (path / 'protocol.json').stat().st_size}]}
        write_json(path / 'manifest.json', info)
        experiments[kind] = {'path': path, 'info': info, 'digest': file_hash(path / 'manifest.json')}
        receipt = output / 'experiment_reviews' / f'{kind}__{identity}.json'
        receipt.parent.mkdir(exist_ok=True)
        write_json(receipt, {'fixture': True})
    policy = {'source_run_id': original.name, 'source_manifest_sha256': source_hash,
        'evidence_id': obj_id, 'evidence_manifest_sha256': experiments['objective_experiments']['digest']}
    write_json(point / 'production_policy.json', policy)
    info = json.loads((point / 'manifest.json').read_text())
    info.update(run_id=point.name, selected_model='B1')
    info['artifacts'].append({'artifact_kind': 'production_policy', 'relative_path': 'production_policy.json',
        'sha256': file_hash(point / 'production_policy.json'), 'byte_size': (point / 'production_policy.json').stat().st_size})
    write_json(point / 'manifest.json', info)
    write_json(output / 'active_run.json', {'run_id': original.name, 'manifest_sha256': source_hash})
    monkeypatch.setattr(release, 'MODEL_ID', 'B1')
    monkeypatch.setattr(release, 'verify_production', lambda *args: {'status': 'valid', 'forecast_rows': 19})
    monkeypatch.setattr(release, 'evidence', lambda *args: None)
    def validated(root, kind, identity, digest):
        path = root / kind / identity
        if file_hash(path / 'manifest.json') != digest:
            raise ValueError('Experiment pin differs')
        current = json.loads((path / 'manifest.json').read_text())
        validate_artifacts(path, current)
        return path, current
    monkeypatch.setattr(release, '_validated', validated)
    runbook = tmp_path / 'local-runbook.md'
    runbook.write_text('Run the saved fixture; no training.\n')
    destination = tmp_path / 'staged'
    pointer = (output / 'active_run.json').read_bytes()
    release.stage_release(output, destination, source_repo, point.name, runbook)
    assert (output / 'active_run.json').read_bytes() == pointer
    return destination


def test_production_release_round_trip_and_no_clobber(release_fixture, tmp_path):
    staged = release_fixture
    result = release.verify_release(staged)
    assert result['submission_rows'] == 19
    assert not (staged / 'docs').exists() and not (staged / '.git').exists()
    archive = tmp_path / 'release.zip'
    packaged = release.package_release(staged, archive)
    assert packaged['sha256'] == file_hash(archive)
    restored = tmp_path / 'restored'
    release.restore_release(archive, restored)
    assert release._inventory(restored) == release._inventory(staged)
    with pytest.raises(FileExistsError):
        release.package_release(staged, archive)
    with pytest.raises(FileExistsError):
        release.restore_release(archive, restored)
    with pytest.raises(ValueError, match='outside'):
        release.package_release(staged, staged / 'archive.zip')


@pytest.mark.parametrize('damage', ['payload', 'extra', 'pointer', 'claim', 'runbook', 'experiment'])
def test_release_rejects_tampering_and_extra_payload(release_fixture, damage):
    staged = release_fixture
    path = staged / release.MANIFEST
    manifest = json.loads(path.read_text())
    if damage == 'payload':
        (staged / 'uv.lock').write_text('tampered')
    elif damage == 'extra':
        (staged / 'private.txt').write_text('unregistered')
        manifest['files'] = release._inventory(staged)
    elif damage == 'pointer':
        pointer = staged / 'outputs/active_run.json'
        value = json.loads(pointer.read_text())
        value['run_id'] = 'other'
        write_json(pointer, value)
        manifest['files'] = release._inventory(staged)
    elif damage == 'claim':
        manifest['validation_scope'] = 'independent_final_holdout'
    elif damage == 'runbook':
        (staged / 'RUNBOOK.md').write_text('changed')
        manifest['files'] = release._inventory(staged)
    else:
        manifest['experiments'][0]['manifest_sha256'] = '0' * 64
    write_json(path, manifest)
    with pytest.raises((ValueError, FileNotFoundError)):
        release.verify_release(staged)


@pytest.mark.parametrize('name', ['../outside', 'C:/outside', 'folder\\file', 'CON.txt'])
def test_archive_rejects_nonportable_paths(tmp_path, name):
    archive = tmp_path / 'unsafe.zip'
    with ZipFile(archive, 'w') as zipped:
        zipped.writestr(release.MANIFEST, json.dumps({'files': {name: {}}}))
        zipped.writestr(name, 'bad')
    destination = tmp_path / 'restored'
    with pytest.raises(ValueError, match='Unsafe'):
        release.restore_release(archive, destination)
    assert not destination.exists()


def test_archive_rejects_symlinks_before_extraction(tmp_path):
    archive = tmp_path / 'link.zip'
    entry = ZipInfo('link')
    entry.external_attr = (0o120777 << 16)
    with ZipFile(archive, 'w') as zipped:
        zipped.writestr(release.MANIFEST, json.dumps({'files': {'link': {}}}))
        zipped.writestr(entry, 'outside')
    with pytest.raises(ValueError, match='ordinary'):
        release.restore_release(archive, tmp_path / 'restored')


def test_source_planning_exclusion_is_explicit_and_keeps_private_docs_out(source_repo, tmp_path):
    source = tmp_path / 'source'
    shutil.copytree(source_repo, source)
    for name in ('EXPERIMENTS.md', 'UI-UX-PLAN.md', 'UI-UX-AUDIT.md'):
        (source / name).write_text('Previously tracked planning, excluded from the production release.\n')
    git(source, 'add', '.')
    git(source, 'commit', '-m', 'Add published planning fixture')
    from celeris.release import _source_snapshot
    with pytest.raises(ValueError, match='Unsupported tracked'):
        _source_snapshot(source)
    _, files = _source_snapshot(source, exclude_planning=True)
    assert 'README.md' in files and not any(name.startswith('docs/') for name in files)
    assert not {'EXPERIMENTS.md', 'UI-UX-PLAN.md', 'UI-UX-AUDIT.md'}.intersection(files)


def test_runtime_snapshot_excludes_tests_but_retains_app_and_locks(source_repo, tmp_path):
    source = tmp_path / 'source'
    shutil.copytree(source_repo, source)
    omitted = ['tests/test_private.py', 'ui/tests/example.spec.ts', 'ui/playwright.config.ts', 'AGENTS.md']
    for name in omitted:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('development only\n')
    git(source, 'add', '.')
    git(source, 'commit', '-m', 'Add development fixture')
    from celeris.release import _source_snapshot, REQUIRED_SOURCE
    _, full = _source_snapshot(source)
    _, runtime = _source_snapshot(source, exclude_planning=True, runtime_only=True)
    assert set(omitted).issubset(full)
    assert not set(omitted).intersection(runtime)
    assert REQUIRED_SOURCE.issubset(runtime)
