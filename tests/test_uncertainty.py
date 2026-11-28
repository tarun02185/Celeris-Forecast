import copy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from celeris.backtest import evaluate_baselines
from celeris.ingest import read_inputs
from celeris.storage import RunWriter, file_hash, validate_artifacts, write_json
from celeris.uncertainty import audit_uncertainty, load_uncertainty_protocol, residual_support, validate_predictions
from test_repairs_prices_backtest import temporal_frames

PROTOCOL = Path(__file__).resolve().parents[1] / 'config' / 'uncertainty_protocol.json'


def forecasts(origins=('2022-12', '2023-08'), skus=('A', 'B')):
    rows = []
    for origin in pd.to_datetime(list(origins)):
        for sku in skus:
            for h in range(1, 20):
                rows.append({'origin_month': origin, 'target_month': origin + pd.DateOffset(months=h),
                    'sku_id': sku, 'region': 'India', 'family': 'Parts', 'channel': 'Direct OEM',
                    'customer_name': 'Acme', 'model_id': 'B1', 'horizon': h, 'prediction': 10., 'fallback_reason': None})
    return pd.DataFrame(rows)


def labels(start='2023-01', end='2025-03'):
    return pd.DataFrame([{'month': m, 'sku_id': sku, 'region': 'India', 'target_value': 12.,
        'target_basis': 'shipment_proxy', 'training_eligible': True}
        for sku in ['A', 'B'] for m in pd.date_range(start, end, freq='MS')])


def test_residuals_use_only_prior_predictions_and_available_measured_labels():
    predicted, history = forecasts(), labels()
    history.loc[0, 'target_value'] = 0
    history.loc[1, 'target_basis'] = 'estimated'
    history.loc[2, 'training_eligible'] = False
    history.loc[3, 'target_value'] = -1
    history.loc[4, 'target_value'] = np.inf
    history = history.drop(index=5)
    predicted.loc[predicted.sku_id.eq('A') & predicted.horizon.eq(7), 'fallback_reason'] = 'inactive_lifecycle'
    policy = load_uncertainty_protocol(PROTOCOL)
    rows, horizon, paths, joint = residual_support(predicted, history, '2023-08', policy)
    a = rows.loc[rows.sku_id.eq('A')].sort_values('horizon')
    assert a.iloc[0].eligible and a.iloc[0].residual == -10
    assert a.exclusion_reason.iloc[:8].tolist() == ['eligible', 'unmeasured_basis', 'ineligible_label',
        'invalid_value', 'invalid_value', 'missing_label', 'inactive_lifecycle', 'eligible']
    assert a.loc[a.horizon.gt(8), 'exclusion_reason'].eq('target_not_mature').all()
    assert rows.loc[~rows.eligible, ['available_target', 'residual']].isna().all().all()
    assert rows.origin_month.eq('2022-12').all()
    assert horizon.eligible_prior_origins.max() == 1
    assert not paths.complete_path.any() and not joint.complete_joint_path.any()
    changed = predicted.assign(actual_value=1e12, scoring_eligible=False, actual_basis='estimated')
    history.loc[history.month.gt('2023-08'), 'target_value'] = 1e15
    repeated = residual_support(changed, history, '2023-08', policy)
    for expected, actual in zip((rows, horizon, paths, joint), repeated):
        pd.testing.assert_frame_equal(expected, actual)
    first = residual_support(predicted, history, '2022-12', policy)
    assert first[0].empty and first[1].eligible_rows.eq(0).all() and first[2].empty and first[3].empty
    with pytest.raises(ValueError, match='locked'):
        residual_support(predicted, history, '2025-04', policy)


def test_joint_paths_keep_whole_horizon_and_current_population():
    predicted, history = forecasts(('2021-01', '2022-12')), labels('2021-02', '2022-12')
    policy = load_uncertainty_protocol(PROTOCOL)
    _, _, paths, joint = residual_support(predicted, history, '2022-12', policy)
    assert paths.complete_path.all() and joint.complete_joint_path.all()
    assert joint.required_series.tolist() == [2]
    # A new current series cannot be dropped to make an old joint block complete.
    new = predicted.loc[predicted.origin_month.eq('2022-12') & predicted.sku_id.eq('A')].assign(sku_id='C')
    _, _, _, joint = residual_support(pd.concat([predicted, new]), history, '2022-12', policy)
    assert joint.required_series.tolist() == [3] and joint.unsupported_current_series.tolist() == [1]
    assert not joint.complete_joint_path.any()
    # One unknown horizon prevents a path; observed zeros do not.
    history.loc[history.sku_id.eq('A'), 'target_value'] = 0
    history = history.loc[~(history.sku_id.eq('B') & history.month.eq('2021-03'))]
    _, _, paths, joint = residual_support(predicted, history, '2022-12', policy)
    assert paths.complete_path.tolist() == [True, False]
    assert not joint.complete_joint_path.any()


def test_marginal_support_cannot_stitch_different_origins_into_paths():
    predicted = forecasts(('2020-01', '2021-01', '2022-12'))
    history = labels('2020-02', '2022-12')
    history = history.loc[~history.month.isin(pd.to_datetime(['2020-02', '2021-03']))]
    _, horizons, paths, joint = residual_support(predicted, history, '2022-12', load_uncertainty_protocol(PROTOCOL))
    assert horizons.eligible_rows.gt(0).all()  # Every marginal horizon has data.
    assert not paths.complete_path.any() and not joint.complete_joint_path.any()
    assert joint.prior_origin.nunique() == 2  # Neither block is a complete joint draw.


@pytest.mark.parametrize('damage', ['duplicate', 'horizon', 'locked', 'partial', 'population', 'negative'])
def test_saved_forecast_contract_rejects_invalid_inputs(damage):
    rows = forecasts()
    validate_predictions(rows)
    if damage == 'duplicate':
        rows = pd.concat([rows, rows.iloc[:1]])
    elif damage == 'horizon':
        rows.loc[0, 'horizon'] = 2
    elif damage == 'locked':
        rows.loc[0, 'target_month'] = pd.Timestamp('2025-04')
    elif damage == 'partial':
        rows = rows.iloc[1:]
    elif damage == 'population':
        rows = pd.concat([rows, rows.loc[rows.sku_id.eq('A')].assign(model_id='M1')])
    else:
        rows.loc[0, 'prediction'] = -1
    with pytest.raises(ValueError):
        validate_predictions(rows)


@pytest.fixture
def uncertainty_run(temporal_frames, tmp_path):
    frames = copy.deepcopy(temporal_frames)
    revision = frames['train'].loc[frames['train'].Date.eq('2023-01')].copy()
    revision[['Units_Sold', 'Revenue_USD', 'Load_Timestamp']] = ['999', '9990', '2023-11-01']
    frames['train'] = pd.concat([frames['train'], revision], ignore_index=True)
    frames['test'] = pd.DataFrame({'Date': ['2026-11'], 'SKU_ID': ['PMP-001'], 'Region': ['India']})
    frames['sample_submission'] = frames['test'].assign(Units_Sold_Forecast=0)
    frames['macro_indicators'] = pd.DataFrame({'Date': ['2022-01'], 'ISM_Manufacturing_PMI': ['50']})
    archive = tmp_path / 'source.zip'
    with ZipFile(archive, 'w') as zipped:
        for name, frame in frames.items():
            zipped.writestr(name + '.csv', frame.to_csv(index=False))
    tables, _ = evaluate_baselines(frames)
    writer = RunWriter(tmp_path, 'fixture')
    for name, frame in tables.items():
        writer.table(name, frame)
    writer.publish({'run_id': 'fixture', 'status': 'complete', 'archive_sha256': file_hash(archive)})
    return tmp_path, archive, writer.final


def test_audit_rebuilds_vintages_and_preserves_source(uncertainty_run):
    root, archive, source = uncertainty_run
    hashes = {p.name: file_hash(p) for p in source.iterdir()}
    pointer = (root / 'active_run.json').read_bytes()
    original = pd.read_parquet(source / 'backtest_prediction.parquet')
    assert original.loc[original.target_month.eq('2023-01'), 'actual_value'].eq(999).all()
    bundle = audit_uncertainty(archive, root, protocol=PROTOCOL)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    validate_artifacts(bundle, manifest)
    assert len(manifest['artifacts']) == 7
    inputs = pd.read_parquet(bundle / 'residual_input.parquet')
    assert inputs.loc[inputs.target_month.eq('2023-01'), 'available_target'].eq(10).all()
    assert inputs.loc[inputs.target_month.ge('2023-08'), 'available_target'].isna().all()
    assert inputs.loc[inputs.eligible, 'target_month'].le(inputs.loc[inputs.eligible, 'calibration_cutoff']).all()
    summary = json.loads((bundle / 'summary.json').read_text())
    assert {f['decision'] for f in summary['folds']} == {'unavailable_from_saved_backtests'}
    second = audit_uncertainty(archive, root, protocol=PROTOCOL)
    assert second != bundle
    for a in manifest['artifacts']:
        assert (bundle / a['relative_path']).read_bytes() == (second / a['relative_path']).read_bytes()
    assert hashes == {p.name: file_hash(p) for p in source.iterdir()}
    assert pointer == (root / 'active_run.json').read_bytes()
    with (bundle / 'residual_input.parquet').open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='integrity'):
        validate_artifacts(bundle, manifest)


def test_audit_ignores_finalized_labels_and_later_source_values(uncertainty_run, monkeypatch):
    root, archive, source = uncertainty_run
    first = audit_uncertainty(archive, root, protocol=PROTOCOL)
    predictions = pd.read_parquet(source / 'backtest_prediction.parquet')
    predictions[['actual_value', 'scoring_eligible', 'actual_basis']] = [1e12, False, 'estimated']
    predictions.to_parquet(source / 'backtest_prediction.parquet', index=False)
    manifest = json.loads((source / 'manifest.json').read_text())
    for a in manifest['artifacts']:
        if a['artifact_kind'] == 'backtest_prediction':
            a['sha256'] = file_hash(source / a['relative_path'])
    write_json(source / 'manifest.json', manifest)
    frames, profile, hashes = read_inputs(archive)
    future = pd.to_datetime(frames['train'].Load_Timestamp, format='mixed').ge('2023-09-01')
    frames['train'].loc[future, ['Units_Sold', 'Revenue_USD', 'Customer_Name']] = ['99999', '999990', 'Later']
    frames['inventory_stockouts'] = pd.concat([frames['inventory_stockouts'],
        frames['inventory_stockouts'].assign(Date='2025-04', Requested_Units='999999')])
    monkeypatch.setattr('celeris.uncertainty.read_inputs', lambda _: (frames, profile, hashes))
    second = audit_uncertainty(archive, root, 'fixture', PROTOCOL)
    for p in first.glob('*.parquet'):
        assert p.read_bytes() == (second / p.name).read_bytes()
    assert (first / 'summary.json').read_bytes() == (second / 'summary.json').read_bytes()


def test_audit_protocol_archive_source_and_reproduction_guards(uncertainty_run):
    root, archive, source = uncertainty_run
    policy = load_uncertainty_protocol(PROTOCOL)
    policy['horizons'] = 18
    bad_protocol = root / 'bad.json'
    write_json(bad_protocol, policy)
    with pytest.raises(ValueError, match='predeclared'):
        audit_uncertainty(archive, root, protocol=bad_protocol)
    wrong = root / 'wrong.zip'
    wrong.write_bytes(archive.read_bytes() + b'wrong')
    with pytest.raises(ValueError, match='archive differs'):
        audit_uncertainty(wrong, root, protocol=PROTOCOL)
    features = pd.read_parquet(source / 'origin_feature.parquet')
    with (source / 'origin_feature.parquet').open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='integrity'):
        audit_uncertainty(archive, root, protocol=PROTOCOL)
    # Re-signing changed features does not bypass snapshot reproduction.
    manifest = json.loads((source / 'manifest.json').read_text())
    features['observed_count_12'] = 0
    features.to_parquet(source / 'origin_feature.parquet', index=False)
    for a in manifest['artifacts']:
        if a['artifact_kind'] == 'origin_feature':
            a['sha256'] = file_hash(source / a['relative_path'])
    write_json(source / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='features or commercial population'):
        audit_uncertainty(archive, root, 'fixture', PROTOCOL)
