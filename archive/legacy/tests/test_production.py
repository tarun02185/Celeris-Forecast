import copy
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from celeris import production
from celeris.api import create_app
from celeris.challenger_features import ChallengerFeatures, extra_at
from celeris.contracts import PipelineConfig
from celeris.pipeline import run_pipeline
from celeris.storage import file_hash, write_json
from celeris.training import TemporalExamples, feature_matrix
from test_repairs_prices_backtest import temporal_frames


def test_production_features_match_development_recipe_and_keep_guards(temporal_frames):
    temporal_frames['macro_indicators'] = pd.DataFrame({'Date': ['2022-05'], 'ISM_Manufacturing_PMI': ['50']})
    expected = ChallengerFeatures(temporal_frames).at('2022-12')
    actual = production.ProductionExamples(temporal_frames, production.recipe()).features_at('2022-12')
    pd.testing.assert_frame_equal(feature_matrix(expected, production.NUMERIC), feature_matrix(actual, production.NUMERIC))
    with pytest.raises(ValueError, match='locked'):
        TemporalExamples(temporal_frames).at('2026-10')
    with pytest.raises(ValueError, match='locked'):
        extra_at(pd.DataFrame(), pd.DataFrame(), '2026-10')
    with pytest.raises(ValueError, match='boundary'):
        production.ProductionExamples(temporal_frames, production.recipe()).at('2026-11')
    policy = production.recipe()
    policy['iterations'] = 131
    with pytest.raises(ValueError, match='policy'):
        production.ProductionExamples(temporal_frames, policy)


def test_admitted_labels_never_allow_later_loads_or_future_features(temporal_frames):
    original = production.ProductionExamples(temporal_frames, production.recipe())
    features = original.features_at('2026-10')
    labels = original.labelled_at('2026-06', '2026-10')
    assert labels.target_month.min() > pd.Timestamp('2025-03')
    assert labels.sample_weight.eq(1).all()
    changed = copy.deepcopy(temporal_frames)
    later = pd.to_datetime(changed['train'].Load_Timestamp, format='mixed').ge('2026-11-01')
    changed['train'].loc[later, ['Units_Sold', 'Revenue_USD', 'Customer_Name']] = ['999999', '9999990', 'Later']
    repeated = production.ProductionExamples(changed, production.recipe())
    pd.testing.assert_frame_equal(features, repeated.features_at('2026-10'))
    pd.testing.assert_frame_equal(labels, repeated.labelled_at('2026-06', '2026-10'))
    # A permitted late label can affect fitting, never a feature at an earlier origin.
    earlier_features = original.features_at('2026-06')
    changed['train'].loc[changed['train'].Date.eq('2026-08'), ['Units_Sold', 'Revenue_USD']] = ['20', '200']
    changed_builder = production.ProductionExamples(changed, production.recipe())
    pd.testing.assert_frame_equal(earlier_features, changed_builder.features_at('2026-06'))
    assert not labels.equals(changed_builder.labelled_at('2026-06', '2026-10'))


def test_freeze_requires_explicit_exact_approval(tmp_path):
    path = tmp_path / 'approval.json'
    write_json(path, {'decision': 'pending', 'policy': production.recipe()})
    with pytest.raises(ValueError, match='Explicit approval'):
        production.freeze_production(tmp_path, path)


def test_production_full_refit_replay_inactive_and_no_evaluation(temporal_frames, tmp_path, monkeypatch):
    frames = copy.deepcopy(temporal_frames)
    identity = frames['train'].iloc[0].to_dict()
    frames['test'] = pd.DataFrame([{**{k: identity[k] for k in ['Product_Family', 'Business_Unit', 'SKU_ID',
        'SKU_Description', 'Customer_Name', 'Sales_Channel', 'Region']}, 'Date': month.strftime('%Y-%m'),
        'Year': str(month.year), 'Month': str(month.month)} for month in pd.date_range('2026-11', '2028-05', freq='MS')])
    frames['sample_submission'] = frames['test'][['Date', 'SKU_ID', 'Region']].assign(Units_Sold_Forecast=10)
    frames['macro_indicators'] = pd.DataFrame({'Date': ['2022-01'], 'Year': ['2022'], 'Month': ['1'], 'ISM_Manufacturing_PMI': ['50']})
    archive, output = tmp_path / 'input.zip', tmp_path / 'outputs'
    with ZipFile(archive, 'w') as zipped:
        for name, frame in frames.items():
            zipped.writestr(name + '.csv', frame.to_csv(index=False))
    parent, _ = run_pipeline(archive, output, PipelineConfig(expected_test_rows=19))
    manifest = json.loads((parent / 'manifest.json').read_text())
    pointer = (output / 'active_run.json').read_bytes()
    hashes = {p.name: file_hash(p) for p in parent.iterdir()}
    policy = production.recipe() | {'source_run_id': parent.name, 'source_manifest_sha256': file_hash(parent / 'manifest.json'),
        'archive_sha256': file_hash(archive), 'expected_rows': 19}
    monkeypatch.setattr(production, 'recipe', lambda: copy.deepcopy(policy))
    monkeypatch.setattr(production, '_sources', lambda *args: (parent, manifest))
    monkeypatch.setattr(production, 'source_identity', lambda: {'commit': 'synthetic', 'working_tree_status': ''})
    def forbidden(*args, **kwargs):
        raise AssertionError('Production must never select iterations or evaluate')
    monkeypatch.setattr('celeris.objective_models.select_iterations', forbidden)
    monkeypatch.setattr('celeris.backtest.evaluate_baselines', forbidden)
    monkeypatch.setattr('celeris.finalization.evaluate_final', forbidden)
    approval = tmp_path / 'approval.json'
    write_json(approval, {'decision': 'approved', 'policy': policy, 'user_response': 'synthetic fixture', 'recorded_utc': '2026-11-29'})
    freeze = production.freeze_production(output, approval)
    path = production.refit_production(archive, output, freeze)
    report = production.verify_production(output, path.name)
    assert report['status'] == 'valid' and report['iterations'] == 130
    assert report['forecast_rows'] == 19 and report['maximum_replay_error'] < 1e-9
    assert report['evaluation_performed'] is False
    assert (output / 'active_run.json').read_bytes() == pointer
    assert hashes == {p.name: file_hash(p) for p in parent.iterdir()}
    assert production.refit_production(archive, output, freeze) == path  # verify, never refit
    with TestClient(create_app(output)) as client:
        run = client.get('/api/run', params={'run_id': path.name}).json()
        assert run['selected_model'] == production.MODEL_ID and run['production_refit']
        overview = client.get('/api/overview', params={'run_id': path.name}).json()
        assert overview['selected_model'] == production.MODEL_ID and overview['production_refit']
        assert not run['locked_evaluation_run']
        assert client.get('/api/final-evaluation', params={'run_id': path.name}).json()['status'] == 'unavailable'
    model = production.load_objective_predictor(path, 'production_model')
    assert model.spec['iterations'] == 130
    forecast = pd.read_parquet(path / 'forecast.parquet')
    assert np.array_equal(np.floor(forecast.point + .5), forecast.forecast_integer)
    # Tampering with a constraint result fails independent replay even before hash checking.
    forecast.loc[0, 'point'] += 1
    forecast.to_parquet(path / 'forecast.parquet', index=False)
    current = json.loads((path / 'manifest.json').read_text())
    with pytest.raises(ValueError, match='does not replay'):
        production.verify_production_path(path, current, check_artifacts=False)
