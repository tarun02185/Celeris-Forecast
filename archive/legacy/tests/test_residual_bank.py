import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from celeris.ingest import read_inputs
from celeris.residual_bank import build_residual_bank, earlier_forecast, load_bank_protocol
from celeris.storage import file_hash, validate_artifacts, write_json
from test_repairs_prices_backtest import temporal_frames
from test_uncertainty import uncertainty_run

PROTOCOL = Path(__file__).resolve().parents[1] / 'config' / 'residual_bank_protocol.json'


def test_earlier_forecasts_and_features_ignore_future_loads(temporal_frames):
    first = earlier_forecast(temporal_frames, '2022-12')
    changed = copy.deepcopy(temporal_frames)
    future = pd.to_datetime(changed['train'].Load_Timestamp, format='mixed').ge('2023-01-01')
    changed['train'].loc[future, ['Units_Sold', 'Revenue_USD', 'Customer_Name']] = ['99999', '999990', 'Later assignment']
    changed['inventory_stockouts'] = pd.concat([changed['inventory_stockouts'],
        changed['inventory_stockouts'].assign(Date='2025-04', Requested_Units='99999')], ignore_index=True)
    second = earlier_forecast(changed, '2022-12')
    for expected, actual in zip(first[:4], second[:4]):
        pd.testing.assert_frame_equal(expected, actual)
    assert first[4] == second[4]
    predictions, features = first[:2]
    assert len(predictions) == 19 and predictions.customer_name.eq('Acme').all()
    assert features.feature_cutoff.eq(pd.Timestamp('2022-12')).all()
    assert not {'actual_value', 'scoring_eligible'} & set(predictions.columns)


def test_earlier_forecasts_enforce_lifecycle_and_development_boundary(temporal_frames):
    frames = copy.deepcopy(temporal_frames)
    frames['sku_master']['EOL_Date'] = '2023-03'
    predictions, *_ = earlier_forecast(frames, '2022-12')
    assert predictions.loc[predictions.target_month.le('2023-03'), 'prediction'].gt(0).all()
    inactive = predictions.loc[predictions.target_month.gt('2023-03')]
    assert inactive.prediction.eq(0).all() and inactive.fallback_reason.eq('inactive_lifecycle').all()
    for origin in ['2023-09', '2022-12-15']:
        with pytest.raises(ValueError, match='locked'):
            earlier_forecast(frames, origin)


def test_bank_missing_origins_multiple_paths_vintages_and_immutability(uncertainty_run):
    root, archive, source = uncertainty_run
    before = {p.name:file_hash(p) for p in source.iterdir()}
    pointer = (root/'active_run.json').read_bytes()
    bank = build_residual_bank(archive, root, protocol=PROTOCOL)
    manifest = json.loads((bank/'manifest.json').read_text())
    validate_artifacts(bank, manifest)
    provenance = pd.read_parquet(bank/'snapshot_provenance.parquet')
    unavailable = provenance.loc[provenance.status.eq('no_available_observations')]
    assert unavailable.origin_month.dt.strftime('%Y-%m').tolist() == ['2020-03', '2020-06', '2020-09', '2020-12']
    assert unavailable.forecast_rows.eq(0).all()
    summary = json.loads((bank/'summary.json').read_text())
    assert summary['declared_origins'] == 12 and summary['available_declared_origins'] == 8
    assert summary['outer_reproduction'] == 'exact_for_both_frozen_origins'
    assert all(f['decision'] == 'requires_predeclared_calibration_and_validation' for f in summary['folds'])
    assert summary['folds'][1]['complete_series_paths'] > 0 and summary['folds'][1]['complete_joint_paths'] > 0
    assert summary['folds'][1]['supported_horizons'] == 19
    for cutoff in ['2022_12', '2023_08']:
        rows = pd.read_parquet(bank/f'residual_input_{cutoff}.parquet')
        assert rows.origin_month.lt(rows.calibration_cutoff).all()
        eligible = rows.loc[rows.eligible]
        assert eligible.target_month.le(eligible.calibration_cutoff).all()
        assert rows.loc[~rows.eligible, ['available_target','residual']].isna().all().all()
    january = rows.loc[rows.target_month.eq('2023-01')]
    assert january.available_target.eq(10).all()  # Finalized truth is 999; its revision arrived after cutoff.
    assert rows.loc[rows.target_month.ge('2023-08'), 'available_target'].isna().all()
    second = build_residual_bank(archive, root, protocol=PROTOCOL)
    assert bank != second
    for artifact in manifest['artifacts']:
        name = artifact['relative_path']
        assert (bank/name).read_bytes() == (second/name).read_bytes()
    assert before == {p.name:file_hash(p) for p in source.iterdir()}
    assert pointer == (root/'active_run.json').read_bytes()
    with (bank/'residual_input_2023_08.parquet').open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='integrity'):
        validate_artifacts(bank, manifest)


def test_bank_ignores_later_loads_locked_values_and_final_scoring_labels(uncertainty_run, monkeypatch):
    root, archive, source = uncertainty_run
    first = build_residual_bank(archive, root, protocol=PROTOCOL)
    predictions = pd.read_parquet(source/'backtest_prediction.parquet')
    predictions[['actual_value','scoring_eligible','actual_basis']] = [1e15,False,'estimated']
    predictions.to_parquet(source/'backtest_prediction.parquet', index=False)
    manifest = json.loads((source/'manifest.json').read_text())
    for a in manifest['artifacts']:
        if a['artifact_kind'] == 'backtest_prediction':
            a['sha256'] = file_hash(source/a['relative_path'])
    write_json(source/'manifest.json', manifest)
    frames, profile, hashes = read_inputs(archive)
    future = pd.to_datetime(frames['train'].Load_Timestamp, format='mixed').ge('2023-09-01')
    frames['train'].loc[future, ['Units_Sold','Revenue_USD','Customer_Name']] = ['999999','9999990','Future']
    frames['inventory_stockouts'] = pd.concat([frames['inventory_stockouts'],
        frames['inventory_stockouts'].assign(Date='2025-04', Requested_Units='999999')], ignore_index=True)
    monkeypatch.setattr('celeris.residual_bank.read_inputs', lambda _: (frames,profile,hashes))
    second = build_residual_bank(archive, root, 'fixture', PROTOCOL)
    for path in first.glob('*.parquet'):
        assert path.read_bytes() == (second/path.name).read_bytes()
    assert (first/'summary.json').read_bytes() == (second/'summary.json').read_bytes()


def test_bank_protocol_archive_hash_and_exact_b1_reproduction_guards(uncertainty_run):
    root, archive, source = uncertainty_run
    policy = load_bank_protocol(PROTOCOL)
    policy['forecast_origins'].append('2023-03')
    bad = root/'bad.json'
    write_json(bad,policy)
    with pytest.raises(ValueError, match='predeclared'):
        build_residual_bank(archive, root, protocol=bad)
    wrong = root/'wrong.zip'
    wrong.write_bytes(archive.read_bytes()+b'wrong')
    with pytest.raises(ValueError, match='archive differs'):
        build_residual_bank(wrong, root, protocol=PROTOCOL)
    rows = pd.read_parquet(source/'backtest_prediction.parquet')
    with (source/'backtest_prediction.parquet').open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='integrity'):
        build_residual_bank(archive, root, protocol=PROTOCOL)
    rows.loc[rows.model_id.eq('B1'), 'prediction'] += 1
    rows.to_parquet(source/'backtest_prediction.parquet', index=False)
    manifest = json.loads((source/'manifest.json').read_text())
    for a in manifest['artifacts']:
        if a['artifact_kind'] == 'backtest_prediction':
            a['sha256'] = file_hash(source/a['relative_path'])
    write_json(source/'manifest.json',manifest)
    with pytest.raises(ValueError, match='B1 predictions'):
        build_residual_bank(archive, root, 'fixture', PROTOCOL)
    assert not [p for p in (root/'residual_banks/fixture').iterdir() if not p.name.startswith('.')]
