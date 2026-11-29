"""Build the minimal ZIP from the application and its selected compact data."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from .storage import file_hash, resolve_run, validate_artifacts, write_json
from .pipeline import validate_run

ROOT = Path(__file__).resolve().parents[2]


def inventory(directory):
    result = {}
    for path in sorted(directory.rglob('*')):
        relative = path.relative_to(directory)
        if (not path.is_file() or path.name == 'submission_manifest.json'
                or any(p in {'__pycache__', '.venv', 'node_modules'} for p in relative.parts)):
            continue
        result[relative.as_posix()] = {'bytes': path.stat().st_size, 'sha256': file_hash(path)}
    return result


def build(destination, data=ROOT / 'outputs'):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    run, manifest = resolve_run(data)
    validate_run(data)
    if not manifest.get('compact_data') or manifest['selected_model'] != 'TW15_PRODUCTION':
        raise ValueError('Packaging requires the selected compact Tweedie dataset')
    destination.mkdir(parents=True)
    def copy(source, name):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in ['README.md', 'pyproject.toml', 'uv.lock', '.python-version', 'start.bat', 'start.ps1', 'start.sh']:
        copy(ROOT / name, name)
    for path in sorted((ROOT / 'src/celeris').glob('*.py')):
        copy(path, path.relative_to(ROOT))
    for name in ['package.json', 'package-lock.json', 'tsconfig.json', 'vite.config.ts', 'index.html', 'LICENSES.txt']:
        copy(ROOT / 'ui' / name, 'ui/' + name)
    for folder in ['src', 'public', 'dist']:
        for path in sorted((ROOT / 'ui' / folder).rglob('*')):
            if path.is_file():
                copy(path, path.relative_to(ROOT))
    if not (destination / 'ui/dist/index.html').is_file():
        raise ValueError('Build the frontend before packaging')
    for name in ['dataset.zip', 'problem-statement.pdf']:
        copy(ROOT / 'inputs' / name, 'inputs/' + name)
    for item in manifest['artifacts']:
        copy(run / item['relative_path'], 'outputs/runs/' + run.name + '/' + item['relative_path'])
    copy(run / 'manifest.json', 'outputs/runs/' + run.name + '/manifest.json')
    copy(Path(data) / 'active_run.json', 'outputs/active_run.json')
    for path in sorted((Path(data) / 'anomalies' / run.name).glob('*/manifest.json')):
        info = json.loads(path.read_text(encoding='utf-8'))
        validate_artifacts(path.parent, info)
        for item in info['artifacts']:
            source = path.parent / item['relative_path']
            copy(source, 'outputs/' + source.relative_to(data).as_posix())
        copy(path, 'outputs/' + path.relative_to(data).as_posix())
    for name in ['recent-average-final.csv', 'provenance.json']:
        copy(Path(data) / 'comparisons' / name, 'outputs/comparisons/' + name)
    write_json(destination / 'submission_manifest.json', {
        'format': 'celeris-compact-submission-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'run_id': run.name, 'models': ['Recent-average baseline', 'Baseline + CatBoost blend', 'CatBoost Tweedie 1.5'],
        'files': inventory(destination)})
    from .submission import verify
    verify(destination)
    zip_path = destination.with_suffix('.zip')
    if zip_path.exists():
        raise FileExistsError(zip_path)
    with ZipFile(zip_path, 'x', ZIP_DEFLATED, compresslevel=9) as archive:
        for name in [*inventory(destination), 'submission_manifest.json']:
            archive.write(destination / name, 'Celeris-Submission/' + name)
    with ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC check failed')
    result = {'zip': str(zip_path), 'bytes': zip_path.stat().st_size,
              'sha256': file_hash(zip_path), 'files': len(inventory(destination)) + 1}
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT / 'outputs')
    args = parser.parse_args()
    build(args.destination, args.data)
