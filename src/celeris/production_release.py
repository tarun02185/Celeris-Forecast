"""Version 5 release staging and archives for the approved production point model."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from .experiment_evidence import _validated, evidence
from .pipeline import validate_run
from .production import MODEL_ID, verify_production
from .release import _artifact_files, _safe_name, _source_allowed, _source_snapshot, REQUIRED_SOURCE
from .release_evidence import BUNDLE_IDS, collect_evidence, verify_evidence
from .storage import file_hash, resolve_run, validate_artifacts, write_json

FORMAT = "celeris-production-point-release-v5"
MANIFEST = "release_manifest.json"
SCOPE = "four workspaces; Forecast and Accuracy; development-only validated production point model"


def _inventory(directory):
    result = {}
    for path in sorted(Path(directory).rglob('*')):
        if path.is_symlink():
            raise ValueError('Release payload cannot contain symlinks')
        if path.is_file() and path != Path(directory) / MANIFEST:
            name = _safe_name(path.relative_to(directory).as_posix())
            result[name] = {'sha256': file_hash(path), 'byte_size': path.stat().st_size}
    return result


def _copy_bundle(directory, prefix, manifest, destination):
    for name in ['manifest.json'] + [item['relative_path'] for item in _artifact_files(manifest)]:
        source = directory / name
        if source.is_symlink() or source.resolve().parent != directory.resolve():
            raise ValueError('Run payload must use ordinary registered files')
        target = destination / prefix / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def stage_release(output, destination, source, run_id, runbook, *, comparison_runs=(), analytical_evidence=()):
    """Prepare a new reviewable directory before creating any final archive."""
    output, destination = Path(output).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    protected = {'runs', 'challengers', 'objective_experiments', 'objective_freezes',
        'production_freezes', 'experiment_reviews', 'finalization', *BUNDLE_IDS}
    if destination == output or any(destination.is_relative_to(output / kind) for kind in protected):
        raise ValueError('Release staging cannot be inside immutable runs or evidence')
    point, manifest = resolve_run(output, run_id)
    replay = verify_production(output, run_id)
    policy = json.loads((point / 'production_policy.json').read_text())
    commit, sources = _source_snapshot(source, exclude_planning=True, runtime_only=True)
    runbook = Path(runbook)
    if runbook.is_symlink() or not runbook.is_file() or runbook.suffix.lower() not in {'.md', '.txt'}:
        raise ValueError('An explicit ordinary runtime runbook is required')
    text = runbook.read_text(encoding='utf-8')
    if not text.strip():
        raise ValueError('Runtime runbook is empty')
    runs = list(dict.fromkeys([run_id, policy['source_run_id'], *comparison_runs]))
    selected_runs = []
    for identity in runs:
        path, info = resolve_run(output, identity)
        if info['archive_sha256'] != manifest['archive_sha256']:
            raise ValueError('Comparison runs must use the same input archive')
        validate_run(output, identity)
        selected_runs.append((path, info))
    obj, _ = _validated(output, 'objective_experiments', policy['evidence_id'], policy['evidence_manifest_sha256'])
    protocol = json.loads((obj / 'protocol.json').read_text())
    experiments = [
        {'kind': 'challengers', 'id': protocol['source_bundle'], 'manifest_sha256': protocol['source_manifest_sha256']},
        {'kind': 'objective_experiments', 'id': policy['evidence_id'], 'manifest_sha256': policy['evidence_manifest_sha256']},
    ]
    # Only retained historical analysis belongs in this point-model release.
    if any(not request.startswith('anomalies/') for request in analytical_evidence):
        raise ValueError('Only explicitly selected anomaly/macro evidence is supported')
    analyses, analysis_files = collect_evidence(output, manifest, analytical_evidence)
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in sources.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (destination / 'RUNBOOK.md').write_text(text, encoding='utf-8')
    for path, info in selected_runs:
        _copy_bundle(path, f"outputs/runs/{info['run_id']}", info, destination)
    for item in experiments:
        path, info = _validated(output, item['kind'], item['id'], item['manifest_sha256'])
        prefix = f"outputs/{item['kind']}/{item['id']}"
        for name in ['manifest.json'] + [a['relative_path'] for a in info['artifacts']]:
            _safe_name(name)
            if '/' in name or (path / name).is_symlink():
                raise ValueError('Invalid experiment artifact path')
            target = destination / prefix / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path / name, target)
        receipt = f"experiment_reviews/{item['kind']}__{item['id']}.json"
        target = destination / 'outputs' / receipt
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output / receipt, target)
    for name, path in analysis_files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    write_json(destination / 'outputs/active_run.json', {'run_id': run_id, 'manifest_sha256': file_hash(point / 'manifest.json')})
    package = {'format': FORMAT, 'status': 'final_point_release', 'scope': SCOPE,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'source_commit': commit,
        'source_files': sorted(sources), 'run_id': run_id, 'model_id': MODEL_ID,
        'validation_scope': 'development_only', 'submission_rows': replay['forecast_rows'],
        'runs': [{'run_id': info['run_id'], 'manifest_sha256': file_hash(path / 'manifest.json')} for path, info in selected_runs],
        'experiments': experiments, 'analytical_evidence': analyses,
        'runbook_sha256': file_hash(destination / 'RUNBOOK.md'),
        'excluded': ['raw input ZIP/PDF', 'local planning documents', 'automated tests',
                     'agent instructions', 'environments', 'caches', '.git'],
        'files': _inventory(destination)}
    write_json(destination / MANIFEST, package)
    verify_release(destination)
    return {'staging_path': str(destination), 'source_commit': commit, 'run_id': run_id,
            'files': len(package['files']), 'manifest_sha256': file_hash(destination / MANIFEST)}


def verify_release(directory):
    directory = Path(directory).resolve()
    package = json.loads((directory / MANIFEST).read_text(encoding='utf-8'))
    if (package.get('format') != FORMAT or package.get('status') != 'final_point_release'
            or package.get('scope') != SCOPE or package.get('model_id') != MODEL_ID
            or package.get('validation_scope') != 'development_only'
            or not re.fullmatch(r'[a-f0-9]{40}|[a-f0-9]{64}', package.get('source_commit', ''))):
        raise ValueError('Unsupported production release identity or validation claim')
    files = package['files']
    if files != _inventory(directory):
        raise ValueError('Release payload inventory or hash differs')
    source_files = package['source_files']
    if (len(source_files) != len(set(source_files)) or not REQUIRED_SOURCE.issubset(source_files)
            or not all(_source_allowed(_safe_name(name)) for name in source_files)):
        raise ValueError('Invalid release source allowlist')
    expected = set(source_files) | {'RUNBOOK.md', 'outputs/active_run.json'}
    output = directory / 'outputs'
    selected, point = resolve_run(output)
    if point['run_id'] != package['run_id'] or point.get('selected_model') != MODEL_ID:
        raise ValueError('Release default differs from the approved production run')
    policy = json.loads((selected / 'production_policy.json').read_text())
    runs = package['runs']
    ids = [item['run_id'] for item in runs]
    if len(ids) != len(set(ids)) or not {point['run_id'], policy['source_run_id']}.issubset(ids):
        raise ValueError('Missing or duplicate run lineage')
    for item in runs:
        path, info = resolve_run(output, item['run_id'])
        if info['archive_sha256'] != point['archive_sha256']:
            raise ValueError('Release comparison archive differs')
        if file_hash(path / 'manifest.json') != item['manifest_sha256']:
            raise ValueError('Release run manifest differs')
        validate_run(output, item['run_id'])
        expected.update(f"outputs/runs/{item['run_id']}/{name}" for name in
            ['manifest.json'] + [a['relative_path'] for a in _artifact_files(info)])
    if file_hash(output / 'runs' / policy['source_run_id'] / 'manifest.json') != policy['source_manifest_sha256']:
        raise ValueError('Production development-source lineage differs')
    if file_hash(directory / 'RUNBOOK.md') != package['runbook_sha256']:
        raise ValueError('Release runbook differs')
    obj = output / 'objective_experiments' / policy['evidence_id']
    protocol = json.loads((obj / 'protocol.json').read_text())
    required = [
        {'kind': 'challengers', 'id': protocol['source_bundle'], 'manifest_sha256': protocol['source_manifest_sha256']},
        {'kind': 'objective_experiments', 'id': policy['evidence_id'], 'manifest_sha256': policy['evidence_manifest_sha256']},
    ]
    if package['experiments'] != required:
        raise ValueError('Release experiment lineage differs')
    for item in required:
        path, info = _validated(output, item['kind'], item['id'], item['manifest_sha256'])
        prefix = f"outputs/{item['kind']}/{item['id']}"
        expected.update(f"{prefix}/{name}" for name in ['manifest.json'] + [a['relative_path'] for a in info['artifacts']])
        expected.add(f"outputs/experiment_reviews/{item['kind']}__{item['id']}.json")
        # Reuse the read-only compatibility check against exact saved B1/B2 rows.
        evidence(output, (selected, point), item['kind'], item['id'], item['manifest_sha256'], SimpleNamespace())
    if any(item['kind'] != 'anomalies' for item in package['analytical_evidence']):
        raise ValueError('Unsupported production analytical evidence')
    expected.update(verify_evidence(package['analytical_evidence'], point, file_hash(selected / 'manifest.json'),
        files, lambda name: (directory / name).read_bytes()))
    if set(files) != expected:
        raise ValueError('Unexpected or missing release payload')
    replay = verify_production(output, point['run_id'])
    if replay['forecast_rows'] != package['submission_rows']:
        raise ValueError('Release submission population differs')
    return {'status': 'valid', 'run_id': point['run_id'], 'model_id': MODEL_ID,
        'source_commit': package['source_commit'], 'submission_rows': replay['forecast_rows'],
        'files': len(files), 'validation_scope': 'development_only'}


def package_release(staging, destination):
    staging, destination = Path(staging).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if destination.is_relative_to(staging):
        raise ValueError('Archive must be outside its staging directory')
    verify_release(staging)
    package = json.loads((staging / MANIFEST).read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation; a failed archive stays visibly partial and is never handed off.
    with ZipFile(destination, 'x', ZIP_DEFLATED, compresslevel=6) as archive:
        for name in [*package['files'], MANIFEST]:
            archive.write(staging / name, name)
    result = verify_release_archive(destination)
    return {**result, 'package_path': str(destination), 'sha256': file_hash(destination),
            'byte_size': destination.stat().st_size}


def _extract(archive, destination):
    names = archive.namelist()
    normalized = [_safe_name(name).casefold() for name in names]
    if len(normalized) != len(set(normalized)) or MANIFEST not in names:
        raise ValueError('Duplicate or missing release archive members')
    package = json.loads(archive.read(MANIFEST))
    for name in package['files']:
        _safe_name(name)
    if set(names) != set(package['files']) | {MANIFEST}:
        raise ValueError('Release archive inventory differs')
    for entry in archive.infolist():
        mode = (entry.external_attr >> 16) & 0xffff
        if (entry.filename != entry.orig_filename or entry.is_dir() or stat.S_ISLNK(mode)
                or stat.S_IFMT(mode) not in {0, stat.S_IFREG}):
            raise ValueError('Release archive must contain ordinary files')
        target = destination / entry.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry) as source, target.open('xb') as sink:
            shutil.copyfileobj(source, sink)


def verify_release_archive(package):
    with TemporaryDirectory(prefix='celeris-production-verify-') as temporary:
        with ZipFile(package) as archive:
            _extract(archive, Path(temporary))
        return verify_release(temporary)


def restore_release(package, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.celeris-production-restore-', dir=destination.parent) as temporary:
        stage = Path(temporary) / 'workspace'
        stage.mkdir()
        with ZipFile(package) as archive:
            _extract(archive, stage)
        result = verify_release(stage)
        destination.mkdir(exist_ok=False)
        for child in stage.iterdir():
            child.rename(destination / child.name)
    return {**result, 'restored_path': str(destination)}
