"""Allowlisted, separate submission assembly. Never alters source artifacts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'submission/src'))
import pandas as pd
import pyarrow.parquet as pq
from celeris.storage import file_hash, write_json, validate_artifacts
from celeris.submission_models import compact_predictions, summary
from celeris.pipeline import validate_run

RUN = '20261129T115445480184Z_dadf10f6'
TABLES = {'source_file', 'raw_record', 'dim_sku', 'observation', 'observation_source',
          'inventory_stockout', 'business_event', 'event_exposure', 'macro_value', 'test_key',
          'quality_issue', 'correction', 'issue_record', 'input_profiles', 'forecast',
          'price_schedule', 'submission', 'quality_report', 'production_model',
          'production_model_spec', 'production_snapshot', 'production_replay'}


def assemble(destination):
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(ROOT / 'submission', destination, ignore=shutil.ignore_patterns(
        '.venv', '__pycache__', 'node_modules', '*.tsbuildinfo', 'outputs', 'inputs', '*.zip'))
    if not (destination / 'ui/dist/index.html').is_file():
        raise ValueError('Build the submission UI first')
    inputs = destination / 'inputs'
    inputs.mkdir()
    shutil.copyfile(ROOT / 'student_data (6)ee1afb6.zip', inputs / 'dataset.zip')
    shutil.copyfile(ROOT / 'Problem_Statement_Extended (4)07778b5.pdf', inputs / 'problem-statement.pdf')
    source = ROOT / 'outputs/runs' / RUN
    original = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    run = destination / 'outputs/runs' / RUN
    run.mkdir(parents=True)
    artifacts = []
    for item in original['artifacts']:
        if item['artifact_kind'] in TABLES:
            validate_artifacts(source, {'artifacts': [item]})
            target = run / item['relative_path']
            copied = dict(item)
            if target.suffix == '.parquet':
                table = pq.read_table(source / item['relative_path'])
                pq.write_table(table, target, compression='zstd', compression_level=9)
                if not table.equals(pq.read_table(target)):
                    raise ValueError('Compression changed table values: ' + target.name)
                copied.update(source_sha256=item['sha256'], sha256=file_hash(target), byte_size=target.stat().st_size)
            else:
                shutil.copyfile(source / item['relative_path'], target)
            artifacts.append(copied)
    parts = [pd.read_parquet(source / 'backtest_prediction.parquet'),
        pd.read_parquet(ROOT / 'outputs/challengers/20261129T061645430894Z_e217ee20/predictions_c_25.parquet'),
        pd.read_parquet(ROOT / 'outputs/objective_experiments/20261129T102153592625Z_1f49b935/predictions_v2_a_tw15.parquet')]
    rows = compact_predictions(pd.concat(parts, ignore_index=True))
    rows.insert(0, 'run_id', RUN)
    rows.to_parquet(run / 'backtest_prediction.parquet', index=False, compression='zstd')
    write_json(run / 'backtest_summary.json', summary(rows))
    for name, kind in [('backtest_prediction.parquet', 'backtest_prediction'), ('backtest_summary.json', 'backtest_summary')]:
        p = run / name
        artifacts.append({'artifact_kind': kind, 'relative_path': name, 'sha256': file_hash(p),
                          'byte_size': p.stat().st_size, 'row_count': len(rows) if p.suffix == '.parquet' else None, 'schema_version': 1})
    manifest = {k: original[k] for k in ['run_id', 'status', 'created_at', 'cutoff_month', 'config',
        'selected_model', 'production_refit', 'locked_evaluation_run', 'validation_scope', 'archive_sha256',
        'limitations', 'environment']}
    manifest.update(checkpoint='compact_tweedie_submission', activation='isolated_submission_only',
        source_original_manifest_sha256=file_hash(source / 'manifest.json'), artifacts=artifacts,
        backtest_status='development_complete', compact_data=True)
    manifest['config'] = {k: v for k, v in manifest['config'].items() if k not in {
        'experiment_enabled', 'evaluate_m1', 'model_iterations', 'model_depth', 'model_threads'}}
    manifest['limitations'] = ['Development validation only; no independent final holdout score.',
        'Static master publication vintages and next-month inventory availability remain assumptions.',
        'Stockout recovery and macro associations are descriptive estimates.',
        'Forecast revenue uses estimated prices and supplied future changes.']
    write_json(run / 'manifest.json', manifest)
    write_json(destination / 'outputs/active_run.json', {'run_id': RUN, 'manifest_sha256': file_hash(run / 'manifest.json')})
    # Preserve exact detector data; record that only its enclosing source manifest was compacted.
    for src in (ROOT / 'outputs/anomalies' / RUN).glob('*/manifest.json'):
        bundle = json.loads(src.read_text(encoding='utf-8'))
        target = destination / 'outputs/anomalies' / RUN / src.parent.name
        target.mkdir(parents=True)
        for artifact in bundle['artifacts']:
            path = src.parent / artifact['relative_path']
            if file_hash(path) != artifact['sha256']:
                raise ValueError('Detector integrity failure')
            shutil.copyfile(path, target / path.name)
        bundle['original_bundle_manifest_sha256'] = file_hash(src)
        bundle['source_manifest_sha256'] = file_hash(run / 'manifest.json')
        bundle['original_source_artifact_hashes'] = bundle['source_artifact_hashes']
        current = {item['artifact_kind']: item['sha256'] for item in artifacts}
        bundle['source_artifact_hashes'] = {name: current[name] for name in bundle['source_artifact_hashes']}
        write_json(target / 'manifest.json', bundle)
    validate_run(destination / 'outputs')
    finalize(destination)
    print(json.dumps({'directory': str(destination), 'models': summary(rows)['pooled_metrics']}, indent=2))


def finalize(destination):
    files = {}
    for path in sorted(destination.rglob('*')):
        if not path.is_file() or path.name == 'submission_manifest.json':
            continue
        name = path.relative_to(destination).as_posix()
        if any(part in {'.venv', 'node_modules', '__pycache__', '.git', 'docs'} for part in path.relative_to(destination).parts):
            continue
        if path.name.endswith('.tsbuildinfo'):
            continue
        files[name] = {'bytes': path.stat().st_size, 'sha256': file_hash(path)}
    write_json(destination / 'submission_manifest.json', {'format': 'celeris-compact-submission-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'run_id': RUN,
        'models': ['B2', 'C_25', 'CatBoost Tweedie 1.5'], 'files': files})


def archive(destination, zip_path):
    manifest = json.loads((destination / 'submission_manifest.json').read_text(encoding='utf-8'))
    names = list(manifest['files']) + ['submission_manifest.json']
    if zip_path.exists():
        raise FileExistsError(zip_path)
    with ZipFile(zip_path, 'x', ZIP_DEFLATED, compresslevel=9) as archive:
        for name in names:
            archive.write(destination / name, 'Celeris-Submission/' + name)
    print(json.dumps({'zip': str(zip_path), 'bytes': zip_path.stat().st_size, 'sha256': file_hash(zip_path)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    parser.add_argument('--zip', type=Path)
    args = parser.parse_args()
    if args.zip:
        archive(args.destination, args.zip)
    else:
        assemble(args.destination)
