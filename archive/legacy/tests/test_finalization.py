import copy
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import pandas as pd
import pytest

from celeris import finalization as final
from celeris.backtest import evaluate_baselines
from celeris.storage import file_hash, write_json
from test_pipeline_api import tiny_run
from test_repairs_prices_backtest import temporal_frames


@pytest.fixture
def final_fixture(tmp_path, monkeypatch, tiny_run, temporal_frames):
    original_root, original, _, archive, _ = tiny_run
    output = tmp_path / 'outputs'
    shutil.copytree(original_root / 'outputs' / 'runs', output / 'runs')
    shutil.copyfile(original_root / 'outputs' / 'active_run.json', output / 'active_run.json')
    source = output / 'runs' / original.name
    with ZipFile(archive) as zipped:
        import io
        frames = {Path(n).stem: pd.read_csv(io.BytesIO(zipped.read(n)), dtype=str, keep_default_na=False)
                  for n in zipped.namelist()}
    frames.update(copy.deepcopy(temporal_frames))
    archive = tmp_path / 'inputs.zip'
    with ZipFile(archive, 'w') as zipped:
        for name, table in frames.items():
            zipped.writestr(name + '.csv', table.to_csv(index=False))
    tables, summary = evaluate_baselines(frames)
    rows = tables['backtest_prediction']
    tables['backtest_prediction'] = pd.concat([rows] + [rows.loc[rows.model_id.eq('B2')].assign(model_id=m)
                                                       for m in ['M1', 'M1F']], ignore_index=True)
    parent = json.loads((source / 'manifest.json').read_text())
    parent['archive_sha256'] = file_hash(archive)
    for name, table in tables.items():
        table.assign(run_id=source.name).to_parquet(source / (name + '.parquet'), index=False)
        parent['artifacts'].append({'artifact_kind': name, 'relative_path': name + '.parquet',
                                   'sha256': file_hash(source / (name + '.parquet')), 'row_count': len(table)})
    write_json(source / 'backtest_summary.json', summary)
    parent['artifacts'].append({'artifact_kind': 'backtest_summary', 'relative_path': 'backtest_summary.json',
                               'sha256': file_hash(source / 'backtest_summary.json')})
    write_json(source / 'manifest.json', parent)
    benchmark = output / 'intermittent' / source.name / 'fixture'
    benchmark.mkdir(parents=True)
    pd.concat([tables['backtest_prediction'], rows.loc[rows.model_id.eq('B1')].assign(model_id='M2')],
              ignore_index=True).to_parquet(benchmark / 'backtest_prediction.parquet', index=False)
    write_json(benchmark / 'manifest.json', {'status': 'complete', 'source_manifest_sha256': file_hash(source / 'manifest.json'),
        'artifacts': [{'artifact_kind': 'backtest_prediction', 'relative_path': 'backtest_prediction.parquet',
                       'sha256': file_hash(benchmark / 'backtest_prediction.parquet')}]})
    policy = json.loads((final.REPOSITORY / 'config/final_policy.json').read_text())
    # This synthetic protocol must pin its own fixture's executing files. Git
    # exports may convert LF/CRLF; the real policy's byte hashes intentionally
    # remain fixed to the original execution and must never be relaxed.
    policy['frozen_implementation'] = {name: file_hash(Path(final.__file__).parent / name)
                                       for name in policy['frozen_implementation']}
    policy.update(source_run_id=source.name, source_manifest_sha256=file_hash(source / 'manifest.json'),
                  benchmark_id='fixture', benchmark_manifest_sha256=file_hash(benchmark / 'manifest.json'),
                  archive_sha256=file_hash(archive))
    policy['refit']['expected_test_rows'] = 19
    policy_path = tmp_path / 'policy.json'
    write_json(policy_path, policy)
    monkeypatch.setattr(final, 'POLICY_SHA256', file_hash(policy_path))
    monkeypatch.setattr(final, '_committed_source', lambda: {'commit': 'fixture', 'implementation': {}, 'lockfile_sha256': 'fixture'})
    return archive, output, policy_path, frames, source


@pytest.mark.parametrize('edit', ['newline', 'code'])
def test_frozen_source_requires_exact_bytes_even_after_export(final_fixture, tmp_path, monkeypatch, edit):
    _, _, policy_path, *_ = final_fixture
    policy = json.loads(policy_path.read_text())
    copied = tmp_path / 'source'
    copied.mkdir()
    for name in policy['frozen_implementation']:
        shutil.copyfile(Path(final.__file__).parent / name, copied / name)
    monkeypatch.setattr(final, '__file__', str(copied / 'finalization.py'))
    assert final.load_policy(policy_path) == policy
    target = copied / 'backtest.py'
    content = target.read_bytes()
    if edit == 'newline':
        content = content.replace(b'\r\n', b'\n') if b'\r\n' in content else content.replace(b'\n', b'\r\n')
    else:
        content += b'\nCHANGED_IMPLEMENTATION = True\n'
    target.write_bytes(content)
    with pytest.raises(ValueError, match='Frozen inference implementation changed'):
        final.load_policy(policy_path)


def test_freeze_uses_only_matched_development_tables(final_fixture, monkeypatch):
    archive, output, policy, _, source = final_fixture
    monkeypatch.setattr(final, '_frames', lambda *_: pytest.fail('Freeze must never open raw inputs'))
    before = {p: file_hash(p) for p in output.rglob('*') if p.is_file()}
    result = final.freeze_policy(output, policy)
    assert json.loads((result / 'decision.json').read_text())['selected_model'] == 'B2'
    metrics = pd.read_csv(result / 'development_metrics.csv')
    assert set(metrics.model_id) == {'B1', 'B2', 'M1', 'M1F', 'M2'}
    assert set(metrics.origin_month) == {'2022-12-01', '2023-08-01'}
    assert all(file_hash(p) == digest for p, digest in before.items())
    with pytest.raises(ValueError, match='already'):
        final.freeze_policy(output, policy)


def test_policy_edit_and_changed_source_fail_before_raw_access(final_fixture, monkeypatch):
    archive, output, policy, *_ = final_fixture
    final.freeze_policy(output, policy)
    monkeypatch.setattr(final, '_frames', lambda *_: pytest.fail('Must fail before input access'))
    other = policy.with_name('changed.json')
    other.write_text(policy.read_text().replace('"selected_model": "B2"', '"selected_model": "M1F"'))
    with pytest.raises(ValueError, match='frozen policy'):
        final.evaluate_final(archive, output, other)
    monkeypatch.setattr(final, '_committed_source', lambda: {'implementation': {'changed': 'code'}, 'lockfile_sha256': 'fixture'})
    with pytest.raises(ValueError, match='Executable source'):
        final.evaluate_final(archive, output, policy)


def test_predictions_persist_before_truth_and_success_never_rescores(final_fixture, monkeypatch):
    archive, output, policy_path, frames, source = final_fixture
    frozen = final.freeze_policy(output, policy_path)
    original_snapshot = final.snapshot
    calls = []
    def guarded(frames, origin, available_before=None):
        calls.append((origin, available_before))
        if origin == '2026-10':
            assert (frozen.parent / 'prepared/prediction.parquet').is_file()
            assert (frozen.parent / 'evaluation_access.json').is_file()
            assert not {'actual_value', 'scoring_eligible'}.intersection(pd.read_parquet(frozen.parent / 'prepared/prediction.parquet').columns)
        return original_snapshot(frames, origin, available_before)
    monkeypatch.setattr(final, 'snapshot', guarded)
    result = final.evaluate_final(archive, output, policy_path)
    assert calls == [('2025-03', '2025-04-01'), ('2026-10', '2026-12-01')]
    rows = pd.read_parquet(result / 'prediction.parquet')
    assert len(rows) == 19 and rows.model_id.eq('B2').all() and rows.scoring_eligible.all()
    assert rows.prediction.eq(10).all() and rows.actual_value.eq(10).all()
    assert json.loads((result / 'summary.json').read_text())['metrics'][0]['wape'] == 0
    monkeypatch.setattr(final, '_frames', lambda *_: pytest.fail('Successful evaluation may only be read'))
    monkeypatch.setattr(final, '_committed_source', lambda: pytest.fail('Read-only reuse must not execute or freeze serving-code changes'))
    assert final.evaluate_final(archive, output, policy_path) == result
    assert len(calls) == 2


def test_truth_failure_consumes_receipt_and_forbids_retry(final_fixture, monkeypatch):
    archive, output, policy, *_ = final_fixture
    frozen = final.freeze_policy(output, policy)
    original_snapshot = final.snapshot
    def fail(frames, origin, available_before=None):
        if origin == '2026-10':
            raise RuntimeError('simulated failure after truth access')
        return original_snapshot(frames, origin, available_before)
    monkeypatch.setattr(final, 'snapshot', fail)
    with pytest.raises(RuntimeError, match='simulated'):
        final.evaluate_final(archive, output, policy)
    receipt = (frozen.parent / 'evaluation_access.json').read_bytes()
    with pytest.raises(ValueError, match='already claimed'):
        final.evaluate_final(archive, output, policy)
    assert (frozen.parent / 'evaluation_access.json').read_bytes() == receipt
    assert (frozen.parent / 'evaluation_failure.json').exists()


def test_future_loads_cannot_change_prepared_predictions(temporal_frames):
    before = final._predict(temporal_frames, '2025-03', '2025-04-01', 'B2')[0]
    changed = copy.deepcopy(temporal_frames)
    mask = pd.to_datetime(changed['train'].Load_Timestamp, format='mixed').ge('2025-04-01')
    changed['train'].loc[mask, ['Units_Sold', 'Revenue_USD', 'Customer_Name']] = ['9999', '99990', 'Future']
    after = final._predict(changed, '2025-03', '2025-04-01', 'B2')[0]
    pd.testing.assert_frame_equal(before, after)


def test_scoring_keeps_missing_zero_and_unseen_populations(temporal_frames):
    policy = json.loads((final.REPOSITORY / 'config/final_policy.json').read_text())
    predicted = final._predict(temporal_frames, '2025-03', '2025-04-01', 'B2')[0]
    truth = final.snapshot(temporal_frames, '2026-10', available_before='2026-12-01')[0]
    truth.loc[truth.month.eq('2025-04'), 'target_value'] = 0
    truth.loc[truth.month.eq('2025-05'), 'training_eligible'] = False
    truth = truth.loc[~truth.month.eq('2025-06')]
    truth = pd.concat([truth, truth.loc[truth.month.eq('2025-07')].assign(sku_id='UNSEEN')], ignore_index=True)
    rows, coverage = final._score(predicted, truth, policy)
    assert rows.scoring_eligible.sum() == 17 and rows.loc[rows.target_month.eq('2025-04'), 'actual_value'].iloc[0] == 0
    assert rows.loc[rows.target_month.eq('2025-06'), 'actual_value'].isna().all()
    assert coverage['unseen_series_truth_rows'] == 1 and len(rows) == 19
    truth.loc[truth.month.eq('2025-07'), 'target_basis'] = 'estimated'
    with pytest.raises(ValueError, match='measured'):
        final._score(predicted, truth, policy)


def test_refit_preserves_originals_and_uses_prefix_history(final_fixture, monkeypatch):
    archive, output, policy, frames, source = final_fixture
    before = {p: file_hash(p) for p in output.rglob('*') if p.is_file()}
    frozen = final.freeze_policy(output, policy)
    final.evaluate_final(archive, output, policy)
    result = final.refit_final(archive, output, policy)
    assert all(file_hash(p) == digest for p, digest in before.items())
    assert final.validate_run(output, result.name)['submission_rows'] == 19
    assert pd.read_parquet(result / 'forecast.parquet').model_id.eq('B2').all()
    assert pd.read_parquet(result / 'final_fit_history.parquet').loc[lambda r: r.month.eq('2026-10'), 'target_value'].isna().all()
    original = pd.read_parquet(source / 'backtest_prediction.parquet').drop(columns='run_id')
    copied = pd.read_parquet(result / 'backtest_prediction.parquet').drop(columns='run_id')
    pd.testing.assert_frame_equal(original, copied)
    pd.testing.assert_frame_equal(pd.read_parquet(source / 'baseline_forecast.parquet').drop(columns='run_id'),
                                  pd.read_parquet(result / 'baseline_forecast.parquet').drop(columns='run_id'))
    manifest = json.loads((result / 'manifest.json').read_text())
    assert manifest['selected_model'] == 'B2' and manifest['activation'] == 'inactive'
    assert manifest['locked_evaluation_run'] and manifest['release_status'] == 'incomplete_advanced_capabilities'
    with ZipFile(result / 'final_evidence.zip') as zipped:
        assert zipped.read('evaluation_access.json') == (frozen.parent / 'evaluation_access.json').read_bytes()
        assert zipped.read('prepared/prediction.parquet') == (frozen.parent / 'prepared/prediction.parquet').read_bytes()
    monkeypatch.setattr(final, '_frames', lambda *_: pytest.fail('Published refit may only be read'))
    assert final.refit_final(archive, output, policy) == result


def test_legacy_refit_catalogue_correction_never_refits_or_changes_points(final_fixture, monkeypatch):
    archive, output, policy, _, source = final_fixture
    frozen = final.freeze_policy(output, policy)
    final.evaluate_final(archive, output, policy)
    prior = final.refit_final(archive, output, policy)
    # Reproduce the first shipped catalogue in an isolated fixture.
    shutil.copyfile(prior / 'forecast.parquet', prior / 'baseline_forecast.parquet')
    manifest = json.loads((prior / 'manifest.json').read_text())
    next(a for a in manifest['artifacts'] if a['artifact_kind'] == 'baseline_forecast')['sha256'] = file_hash(prior / 'baseline_forecast.parquet')
    write_json(prior / 'manifest.json', manifest)
    write_json(frozen.parent / 'refit.json', {'run_id': prior.name, 'manifest_sha256': file_hash(prior / 'manifest.json')})
    before = {p: file_hash(p) for p in prior.iterdir()}
    pointer = (output / 'active_run.json').read_bytes()
    monkeypatch.setattr(final, '_frames', lambda *_: pytest.fail('Catalogue correction must not read raw inputs'))
    corrected = final.repair_refit_catalogue(output, policy)
    assert corrected != prior and all(file_hash(p) == digest for p, digest in before.items())
    assert (output / 'active_run.json').read_bytes() == pointer
    assert (corrected / 'submission.csv').read_bytes() == (prior / 'submission.csv').read_bytes()
    pd.testing.assert_frame_equal(pd.read_parquet(corrected / 'forecast.parquet').drop(columns='run_id'),
                                  pd.read_parquet(prior / 'forecast.parquet').drop(columns='run_id'))
    pd.testing.assert_frame_equal(pd.read_parquet(corrected / 'baseline_forecast.parquet').drop(columns='run_id'),
                                  pd.read_parquet(source / 'baseline_forecast.parquet').drop(columns='run_id'))
    assert final.refit_final(archive, output, policy) == corrected
    assert final.repair_refit_catalogue(output, policy) == corrected


def test_changed_prediction_evidence_fails_on_reuse(final_fixture):
    archive, output, policy, *_ = final_fixture
    final.freeze_policy(output, policy)
    result = final.evaluate_final(archive, output, policy)
    (result / 'prediction.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='integrity'):
        final.evaluate_final(archive, output, policy)
