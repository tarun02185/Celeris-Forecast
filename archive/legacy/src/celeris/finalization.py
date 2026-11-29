"""Frozen point selection, one-time holdout scoring and an inactive as-of refit.

Development comparisons and final evaluation are deliberately separate tables.
The archive-scoped receipt is retained even if scoring fails after truth access.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
from io import BytesIO, StringIO
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .backtest import aggregate_metrics, metric_slices, prediction_keys, snapshot
from .contracts import KEY, PipelineConfig
from .diagnostics import KEYS, attach_cohorts
from .forecast import baseline_forecast, submission, validate_lifecycle
from .ingest import REQUIRED
from .pipeline import validate_run, validate_saved_contract
from .prices import attach_forecast_prices, build_price_schedule
from .references import clean_events
from .storage import RunWriter, atomic_json, file_hash, resolve_run, validate_artifacts, write_json


POLICY_SHA256 = '1c2848b883b38a12f0cca372f8ccb1daaf30cc4f81231d77e299aa556e260594'
REPOSITORY = Path(__file__).resolve().parents[2]


def _records(frame):
    return json.loads(frame.to_json(orient='records', date_format='iso', double_precision=15))


def _now():
    return datetime.now(timezone.utc).isoformat()


def _frames(archive):
    # Parse original strings without computing profiles/statistics on held-out values.
    result = {}
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            if not member.filename.lower().endswith('.csv'):
                continue
            name = Path(member.filename).stem
            if name not in REQUIRED or name in result or member.file_size > 512_000_000:
                raise ValueError('Unexpected, duplicate or oversized final input')
            result[name] = pd.read_csv(BytesIO(zipped.read(member)), dtype=str, keep_default_na=False)
    if set(result) != REQUIRED:
        raise ValueError('Missing final input tables')
    return result


def load_policy(path):
    if file_hash(path) != POLICY_SHA256:
        raise ValueError('Final policy differs from the committed frozen policy')
    policy = json.loads(Path(path).read_text(encoding='utf-8'))
    for name, digest in policy['frozen_implementation'].items():
        if file_hash(Path(__file__).parent / name) != digest:
            raise ValueError(f'Frozen inference implementation changed: {name}')
    return policy


def _committed_source():
    def git(*args):
        return subprocess.check_output(['git', '-c', f'safe.directory={REPOSITORY.as_posix()}', *args],
                                       cwd=REPOSITORY, text=True).strip()
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Commit the implementation before freezing or evaluating')
    git('ls-files', '--error-unmatch', 'config/final_policy.json', 'src/celeris/finalization.py')
    return {'commit': git('rev-parse', 'HEAD'),
            'implementation': {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
            'lockfile_sha256': file_hash(REPOSITORY / 'uv.lock')}


def _root(output, policy):
    return Path(output).resolve() / 'finalization' / policy['archive_sha256']


def _publish(stage, final, metadata):
    metadata = {**metadata, 'status': 'complete', 'artifacts': [
        {'artifact_kind': p.stem, 'relative_path': p.name, 'sha256': file_hash(p),
         'byte_size': p.stat().st_size} for p in sorted(stage.iterdir())]}
    write_json(stage / 'manifest.json', metadata)
    validate_artifacts(stage, metadata)
    stage.rename(final)
    return final


def _bundle(path):
    info = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    if info.get('status') != 'complete':
        raise ValueError('Incomplete finalization evidence')
    validate_artifacts(path, info)
    return info


def _source(output, policy):
    source, parent = resolve_run(output, policy['source_run_id'])
    if file_hash(source / 'manifest.json') != policy['source_manifest_sha256']:
        raise ValueError('Frozen source manifest changed')
    if parent['archive_sha256'] != policy['archive_sha256']:
        raise ValueError('Frozen source archive mismatch')
    validate_artifacts(source, parent)
    return source, parent


def freeze_policy(output, policy_path):
    """Read only verified development tables; publish the explicit B2 decision."""
    policy = load_policy(policy_path)
    code = _committed_source()
    source, parent = _source(output, policy)
    benchmark = Path(output) / 'intermittent' / parent['run_id'] / policy['benchmark_id']
    if file_hash(benchmark / 'manifest.json') != policy['benchmark_manifest_sha256']:
        raise ValueError('Frozen intermittent benchmark changed')
    bm = _bundle(benchmark)
    if bm['source_manifest_sha256'] != policy['source_manifest_sha256']:
        raise ValueError('Intermittent source lineage mismatch')
    original = pd.read_parquet(source / 'backtest_prediction.parquet').drop(columns='run_id')
    rows = pd.read_parquet(benchmark / 'backtest_prediction.parquet')
    if set(rows.model_id) != {'B1', 'B2', 'M1', 'M1F', 'M2'}:
        raise ValueError('All frozen development candidates are required')
    inherited = rows.loc[rows.model_id.isin(original.model_id), original.columns]
    order = ['model_id'] + KEYS
    pd.testing.assert_frame_equal(original.sort_values(order).reset_index(drop=True),
                                  inherited.sort_values(order).reset_index(drop=True), check_dtype=False)
    attach_cohorts(rows, pd.read_parquet(source / 'origin_feature.parquet'))
    for (_, _), group in rows.groupby(['model_id', 'origin_month']):
        if set(group.horizon) != set(range(1, 20)):
            raise ValueError('Incomplete development horizons')
    root = _root(output, policy)
    root.mkdir(parents=True, exist_ok=True)
    # One freeze per archive, independent of policy ID or source run ID.
    final = root / 'freeze'
    if final.exists():
        raise ValueError('This archive already has a frozen policy')
    stage = root / ('.freeze_' + uuid4().hex)
    stage.mkdir()
    shutil.copyfile(policy_path, stage / 'policy.json')
    metric_slices(rows).to_csv(stage / 'development_metrics.csv', index=False)
    write_json(stage / 'decision.json', {'selected_model': policy['selected_model'],
        'selection_basis': policy['selection_basis'], 'rationale': policy['selection_rationale'],
        'pooled_metrics': _records(aggregate_metrics(rows, ('model_id',))),
        'activation': policy['activation'], 'capabilities': policy['capabilities'],
        'locked_evaluation_run': False})
    return _publish(stage, final, {'created_at': _now(), 'policy_sha256': POLICY_SHA256,
        'source_manifest_sha256': policy['source_manifest_sha256'],
        'benchmark_manifest_sha256': policy['benchmark_manifest_sha256'], 'source': code})


def _frozen(output, policy_path, archive=None, verify_executable=True):
    policy = load_policy(policy_path)
    root = _root(output, policy)
    frozen = _bundle(root / 'freeze')
    if (frozen['policy_sha256'] != POLICY_SHA256
            or file_hash(root / 'freeze' / 'policy.json') != POLICY_SHA256):
        raise ValueError('Frozen policy lineage mismatch')
    if archive is not None and file_hash(archive) != policy['archive_sha256']:
        raise ValueError('Input archive differs from the frozen policy')
    _source(output, policy)
    if verify_executable:
        code = _committed_source()
        if (code['implementation'] != frozen['source']['implementation']
                or code['lockfile_sha256'] != frozen['source']['lockfile_sha256']):
            raise ValueError('Executable source differs from the policy freeze')
    return root, policy, frozen


def _predict(frames, origin, boundary, model):
    history, master, provenance = snapshot(frames, origin, available_before=boundary)
    keys = prediction_keys(history, origin)
    forecast = baseline_forecast(history, master, keys, origin, model)
    validate_lifecycle(forecast, master)
    forecast = forecast.merge(keys[['test_row_index', 'family', 'channel', 'customer_name']],
                              on='test_row_index', validate='one_to_one')
    forecast['origin_month'] = pd.Timestamp(origin)
    forecast['horizon'] = (forecast.month.dt.year - pd.Timestamp(origin).year) * 12 + forecast.month.dt.month - pd.Timestamp(origin).month
    forecast['knowledge_policy'] = provenance['knowledge_policy']
    return forecast.rename(columns={'month': 'target_month', 'point': 'prediction'}), history, master, provenance


def _score(predictions, truth, policy):
    evaluation = policy['evaluation']
    horizon = ((predictions.target_month.dt.year - predictions.origin_month.dt.year) * 12
               + predictions.target_month.dt.month - predictions.origin_month.dt.month)
    if (predictions.empty or predictions.duplicated(KEYS).any()
            or not predictions.model_id.eq(policy['selected_model']).all()
            or not predictions.origin_month.eq(pd.Timestamp(evaluation['origin'])).all()
            or not predictions.target_month.dt.day.eq(1).all()
            or not horizon.eq(predictions.horizon).all() or not horizon.between(1, 19).all()
            or not predictions.groupby(['sku_id', 'region']).size().eq(19).all()
            or not np.isfinite(predictions.prediction).all() or not predictions.prediction.ge(0).all()):
        raise ValueError('Invalid frozen final prediction population')
    labels = truth.loc[truth.month.between(evaluation['target_start'], evaluation['target_end']),
                       KEY + ['target_value', 'target_basis', 'training_eligible']].rename(columns={
        'month': 'target_month', 'target_value': 'actual_value', 'target_basis': 'actual_basis',
        'training_eligible': 'scoring_eligible'})
    rows = predictions.merge(labels, on=['target_month', 'sku_id', 'region'], how='left', validate='one_to_one')
    rows['scoring_eligible'] = rows.scoring_eligible.eq(True) & rows.actual_value.notna()
    rows['actual_basis'] = rows.actual_basis.fillna('unavailable')
    scored = rows.loc[rows.scoring_eligible]
    if (not np.isfinite(scored.actual_value).all() or not scored.actual_value.ge(0).all()
            or not scored.actual_basis.isin(['known_requested', 'shipment_proxy']).all()):
        raise ValueError('Final scoring requires measured eligible labels')
    eligible = labels.loc[labels.scoring_eligible.eq(True) & labels.actual_value.notna()]
    coverage = {'eligible_truth_rows': len(eligible), 'covered_truth_rows': len(scored),
                'unseen_series_truth_rows': len(eligible) - len(scored),
                'coverage': len(scored) / len(eligible) if len(eligible) else None,
                'population_policy': evaluation['population']}
    return rows, coverage


def evaluate_final(archive, output, policy_path):
    """Persist predictions before truth. Repeated successful calls only verify/read."""
    completed = (_root(output, load_policy(policy_path)) / 'evaluation').is_dir()
    root, policy, frozen = _frozen(output, policy_path, archive, verify_executable=not completed)
    final = root / 'evaluation'
    if final.exists():
        _verify_evaluation(root)
        return final
    claim = root / 'evaluation_access.json'
    if claim.exists():
        raise ValueError('Holdout access already claimed; automatic retry is prohibited')
    preparation = root / 'prepared'
    frames = None
    if not preparation.exists():
        frames = _frames(archive)
        spec = policy['evaluation']
        predicted, history, master, provenance = _predict(frames, spec['origin'], spec['available_before'], policy['selected_model'])
        stage = root / ('.prepared_' + uuid4().hex)
        stage.mkdir()
        predicted.to_parquet(stage / 'prediction.parquet', index=False)
        history.to_parquet(stage / 'fit_history.parquet', index=False)
        master.to_parquet(stage / 'fit_master.parquet', index=False)
        write_json(stage / 'snapshot.json', provenance)
        _publish(stage, preparation, {'policy_sha256': POLICY_SHA256,
            'freeze_manifest_sha256': file_hash(root / 'freeze' / 'manifest.json'), 'created_at': _now()})
    prepared = _bundle(preparation)
    if (prepared['policy_sha256'] != POLICY_SHA256
            or prepared['freeze_manifest_sha256'] != file_hash(root / 'freeze' / 'manifest.json')):
        raise ValueError('Prepared forecast lineage mismatch')
    # Exclusive creation is the truth-read barrier, including concurrent workers.
    receipt = {'status': 'truth_access_claimed', 'created_at': _now(), 'policy_sha256': POLICY_SHA256,
               'prepared_manifest_sha256': file_hash(preparation / 'manifest.json'),
               'freeze_manifest_sha256': file_hash(root / 'freeze' / 'manifest.json')}
    with claim.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
    try:
        if frames is None:
            frames = _frames(archive)
        truth, _, provenance = snapshot(frames, policy['evaluation']['target_end'],
                                       available_before=policy['evaluation']['truth_available_before'])
        predicted = pd.read_parquet(preparation / 'prediction.parquet')
        rows, coverage = _score(predicted, truth, policy)
        stage = root / ('.evaluation_' + uuid4().hex)
        stage.mkdir()
        rows.to_parquet(stage / 'prediction.parquet', index=False)
        metric_slices(rows).to_csv(stage / 'metrics.csv', index=False)
        write_json(stage / 'summary.json', {'selected_model': policy['selected_model'],
            'origin': policy['evaluation']['origin'], 'locked_evaluation_run': True,
            'metrics': _records(aggregate_metrics(rows)), 'population_coverage': coverage,
            'truth_snapshot': provenance, 'selection_changed': False,
            'capabilities': policy['capabilities'], 'limitations': policy['limitations']})
        _publish(stage, final, {**receipt, 'truth_access_receipt_sha256': file_hash(claim), 'completed_at': _now()})
        _verify_evaluation(root)
        return final
    except Exception as error:
        # Retain the receipt and any prepared/staged evidence, never silently rerun.
        atomic_json(root / 'evaluation_failure.json', {'error': str(error), 'created_at': _now(),
                                                     'automatic_retry': 'prohibited'})
        raise


def _verify_evaluation(root):
    info = _bundle(root / 'evaluation')
    _bundle(root / 'prepared')
    _bundle(root / 'freeze')
    for field, path in [('prepared_manifest_sha256', root / 'prepared' / 'manifest.json'),
                        ('freeze_manifest_sha256', root / 'freeze' / 'manifest.json'),
                        ('truth_access_receipt_sha256', root / 'evaluation_access.json')]:
        if info[field] != file_hash(path):
            raise ValueError('Final evaluation lineage mismatch')
    if info['policy_sha256'] != POLICY_SHA256:
        raise ValueError('Final evaluation policy mismatch')
    original = pd.read_parquet(root / 'prepared' / 'prediction.parquet')
    scored = pd.read_parquet(root / 'evaluation' / 'prediction.parquet')
    pd.testing.assert_frame_equal(original, scored[original.columns])
    policy = json.loads((root / 'freeze' / 'policy.json').read_text(encoding='utf-8'))
    if file_hash(root / 'freeze' / 'policy.json') != POLICY_SHA256:
        raise ValueError('Final frozen policy changed')
    labels = scored.rename(columns={'target_month': 'month', 'actual_value': 'target_value',
                                    'actual_basis': 'target_basis', 'scoring_eligible': 'training_eligible'})
    recomputed, _ = _score(original, labels, policy)
    pd.testing.assert_frame_equal(scored, recomputed)
    pd.testing.assert_frame_equal(pd.read_csv(root / 'evaluation' / 'metrics.csv'),
        pd.read_csv(StringIO(metric_slices(scored).to_csv(index=False))))
    summary = json.loads((root / 'evaluation' / 'summary.json').read_text(encoding='utf-8'))
    if (summary['metrics'] != _records(aggregate_metrics(scored))
            or summary['selected_model'] != policy['selected_model']
            or summary['capabilities'] != policy['capabilities']
            or summary['selection_changed'] is not False or summary['locked_evaluation_run'] is not True):
        raise ValueError('Final evaluation summary differs from frozen evidence')
    return info


def refit_final(archive, output, policy_path):
    """Refit the frozen B2 on origin-available data; preserve the active pointer."""
    started = time.perf_counter()
    completed = (_root(output, load_policy(policy_path)) / 'refit.json').is_file()
    root, policy, frozen = _frozen(output, policy_path, archive, verify_executable=not completed)
    _verify_evaluation(root)
    published = root / ('catalogue.json' if (root / 'catalogue.json').exists() else 'refit.json')
    if published.exists():
        saved = json.loads(published.read_text(encoding='utf-8'))
        path, _ = resolve_run(output, saved['run_id'])
        if file_hash(path / 'manifest.json') != saved['manifest_sha256']:
            raise ValueError('Published final refit changed')
        validate_run(output, saved['run_id'])
        return path
    with (root / 'refit_access.json').open('x', encoding='utf-8') as stream:
        json.dump({'created_at': _now(), 'policy_sha256': POLICY_SHA256}, stream)
    frames = _frames(archive)
    spec = policy['refit']
    history, master, provenance = snapshot(frames, spec['cutoff'], available_before=spec['available_before'])
    source, parent = _source(output, policy)
    keys = pd.read_parquet(source / 'test_key.parquet').drop(columns='run_id')
    source_master = pd.read_parquet(source / 'dim_sku.parquet').drop(columns='run_id')
    pd.testing.assert_frame_equal(master.sort_values('sku_id').reset_index(drop=True),
                                  source_master.sort_values('sku_id').reset_index(drop=True))
    if (len(keys) != spec['expected_test_rows'] or keys.duplicated(KEY).any()
            or set(keys.month) != set(pd.date_range(spec['forecast_start'], spec['forecast_end'], freq='MS'))):
        raise ValueError('Final test population differs from the frozen contract')
    prices = build_price_schedule(history, master, keys, clean_events(frames['events_calendar']), spec['cutoff'])
    forecast = attach_forecast_prices(baseline_forecast(history, master, keys, spec['cutoff'], policy['selected_model']), prices)
    forecast['forecast_basis'] = 'frozen_B2_point_policy_asof_refit'
    validate_lifecycle(forecast, master)
    new_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
    writer = RunWriter(output, new_id)
    replaced = {'forecast', 'submission', 'price_schedule', 'analytics', 'model_run'}
    for artifact in parent['artifacts']:
        if artifact['artifact_kind'] in replaced:
            continue
        src, dst = source / artifact['relative_path'], writer.stage / artifact['relative_path']
        if src.suffix == '.parquet':
            table = pq.read_table(src)
            index = table.column_names.index('run_id')
            table = table.set_column(index, 'run_id', pa.array([new_id] * table.num_rows))
            pq.write_table(table, dst)
        else:
            shutil.copyfile(src, dst)
        writer.register(artifact['artifact_kind'], dst, artifact.get('row_count'))
    # Historical evidence stays retrospective. Fitting history is separately saved.
    writer.table('final_fit_history', history)
    writer.table('final_fit_master', master)
    writer.json('final_fit_snapshot', provenance)
    writer.table('forecast', forecast)
    writer.table('price_schedule', prices)
    writer.csv('submission', submission(forecast, keys))
    writer.json('final_policy', policy)
    for name, file in [('final_decision', root / 'freeze' / 'decision.json'),
                       ('final_evaluation_summary', root / 'evaluation' / 'summary.json')]:
        writer.json(name, json.loads(file.read_text(encoding='utf-8')))
    writer.table('final_evaluation_prediction', pd.read_parquet(root / 'evaluation' / 'prediction.parquet'))
    writer.table('final_evaluation_metric', pd.read_csv(root / 'evaluation' / 'metrics.csv'))
    # Preserve the exact pre-truth evidence and receipts in every portable run package.
    evidence = writer.stage / 'final_evidence.zip'
    with ZipFile(evidence, 'x', compression=ZIP_DEFLATED) as zipped:
        for directory in ['freeze', 'prepared', 'evaluation']:
            for path in sorted((root / directory).iterdir()):
                zipped.write(path, f'{directory}/{path.name}')
        zipped.write(root / 'evaluation_access.json', 'evaluation_access.json')
    writer.register('final_evidence', evidence)
    models = pd.read_parquet(source / 'model_run.parquet').drop(columns='run_id')
    writer.table('model_run', pd.concat([models, pd.DataFrame([{
        'model_id': 'B2_final', 'model_family': 'recent_mean', 'train_cutoff': pd.Timestamp(spec['cutoff']),
        'config_json': json.dumps(policy), 'feature_hash': file_hash(writer.stage / 'final_fit_history.parquet'),
        'label_policy': 'known_requests_else_trusted_shipment_proxy', 'covariate_policy': provenance['knowledge_policy'],
        'artifact_path': 'forecast.parquet', 'fit_seconds': time.perf_counter() - started}])], ignore_index=True))
    writer.catalog()
    config = {**parent['config'], 'baseline': policy['selected_model']}
    manifest = {**parent, 'run_id': new_id, 'created_at': _now(), 'checkpoint': 'frozen_point_refit',
        'config': config, 'config_hash': sha256(PipelineConfig.model_validate(config).model_dump_json().encode()).hexdigest(),
        'source_run_id': parent['run_id'], 'source_manifest_sha256': policy['source_manifest_sha256'],
        'final_policy_sha256': POLICY_SHA256, 'selected_model': policy['selected_model'],
        'final_evaluation_manifest_sha256': file_hash(root / 'evaluation' / 'manifest.json'),
        'final_freeze_manifest_sha256': file_hash(root / 'freeze' / 'manifest.json'),
        'final_source': frozen['source'], 'locked_evaluation_run': True, 'activation': 'inactive',
        'elapsed_seconds': time.perf_counter() - started, 'elapsed_scope': 'frozen_point_refit_only',
        'source_pipeline_elapsed_seconds': parent['elapsed_seconds'],
        'environment': {**parent['environment'], 'python': sys.version, 'executable': sys.executable,
                        'device': 'CPU', 'gpu_fallback_reason': 'Frozen B2 requires no GPU'},
        'release_status': 'incomplete_advanced_capabilities', 'capabilities': policy['capabilities'],
        'limitations': policy['limitations'] + list(policy['capabilities'].values()) + [
            'Inherited historical tables are retrospective source evidence; only final_fit_history was used for this refit.',
            'Separate evidence bundles belong to their original runs and are not transferred to B2.'],
        'implementation_hash': sha256(json.dumps(frozen['source']['implementation'], sort_keys=True).encode()).hexdigest()}
    validate_artifacts(writer.stage, {'artifacts': writer.artifacts})
    validate_saved_contract(writer.stage, manifest)
    writer.publish(manifest, activate=False)
    atomic_json(published, {'run_id': new_id, 'manifest_sha256': file_hash(writer.final / 'manifest.json')})
    return writer.final


def repair_refit_catalogue(output, policy_path):
    """Publish a metadata-only revision of the initial refit; never fit or score.

    The first implementation replaced baseline_forecast while retaining source
    model_run entries pointing to it. Restore that inherited comparison table.
    """
    root, policy, _ = _frozen(output, policy_path, verify_executable=False)
    _verify_evaluation(root)
    record = root / 'catalogue.json'
    if record.exists():
        saved = json.loads(record.read_text(encoding='utf-8'))
        path, _ = resolve_run(output, saved['run_id'])
        if file_hash(path / 'manifest.json') != saved['manifest_sha256']:
            raise ValueError('Corrected catalogue manifest changed')
        validate_run(output, path.name)
        return path
    saved = json.loads((root / 'refit.json').read_text(encoding='utf-8'))
    prior, manifest = resolve_run(output, saved['run_id'])
    if file_hash(prior / 'manifest.json') != saved['manifest_sha256']:
        raise ValueError('Original refit manifest changed')
    validate_run(output, prior.name)
    source, _ = _source(output, policy)
    original = pd.read_parquet(source / 'baseline_forecast.parquet').drop(columns='run_id')
    current = pd.read_parquet(prior / 'baseline_forecast.parquet').drop(columns='run_id')
    if current.equals(original):
        return prior
    if not current.model_id.eq('B2').all():
        raise ValueError('Unrecognized inherited baseline catalogue mismatch')
    with (root / 'catalogue_access.json').open('x', encoding='utf-8') as stream:
        json.dump({'source_run_id': prior.name, 'created_at': _now()}, stream)
    new_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
    writer = RunWriter(output, new_id)
    for artifact in manifest['artifacts']:
        if artifact['artifact_kind'] in {'analytics', 'baseline_forecast', 'model_run'}:
            continue
        src, dst = prior / artifact['relative_path'], writer.stage / artifact['relative_path']
        if src.suffix == '.parquet':
            table = pq.read_table(src)
            table = table.set_column(table.column_names.index('run_id'), 'run_id', pa.array([new_id] * table.num_rows))
            pq.write_table(table, dst)
        else:
            shutil.copyfile(src, dst)
        writer.register(artifact['artifact_kind'], dst, artifact.get('row_count'))
    writer.table('baseline_forecast', original)
    models = pd.read_parquet(prior / 'model_run.parquet').drop(columns='run_id')
    models['record_scope'] = np.where(models.model_id.eq('B2_final'), 'frozen_refit', 'inherited_source_run')
    models['source_run_id'] = np.where(models.model_id.eq('B2_final'), prior.name, policy['source_run_id'])
    writer.table('model_run', models)
    writer.catalog()
    correction = {'kind': 'metadata_only_no_fitting_or_scoring', 'parent_run_id': prior.name,
                  'parent_manifest_sha256': file_hash(prior / 'manifest.json'),
                  'reason': 'Restore inherited B1/B2 baseline table referenced by inherited model metadata; selected forecast stays exact.',
                  'source_commit': _committed_source()['commit']}
    updated = {**manifest, 'run_id': new_id, 'created_at': _now(), 'catalogue_correction': correction}
    pd.testing.assert_frame_equal(pd.read_parquet(prior / 'forecast.parquet').drop(columns='run_id'),
                                  pd.read_parquet(writer.stage / 'forecast.parquet').drop(columns='run_id'))
    if file_hash(prior / 'submission.csv') != file_hash(writer.stage / 'submission.csv'):
        raise ValueError('Catalogue correction changed the submission')
    validate_artifacts(writer.stage, {'artifacts': writer.artifacts})
    validate_saved_contract(writer.stage, updated)
    writer.publish(updated, activate=False)
    atomic_json(record, {'run_id': new_id, 'manifest_sha256': file_hash(writer.final / 'manifest.json')})
    return writer.final
