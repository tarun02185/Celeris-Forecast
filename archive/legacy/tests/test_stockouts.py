import json

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from celeris.api import create_app, Filters
from celeris.stockouts import filter_stockouts, stockout_frames, stockout_summary, stockout_timeline
from celeris.storage import RunWriter, file_hash


@pytest.fixture
def supply_frames():
    inventory = pd.DataFrame({'month': pd.to_datetime(['2025-01', '2025-03', '2025-02', '2025-04']),
        'sku_id': ['A', 'A', 'B', 'A'], 'region': 'India', 'requested_units': [10., 0., 20., 999999.],
        'carried_in_units': [5., 0., 0., 0.], 'shipped_units': [8., 0., 15., 999999.],
        'backordered_units': [4., 0., 2., 0.], 'lost_units': [3., 0., 3., 0.],
        'fill_rate_pct': [53.3, 100., 75., 100.], 'stockout_days': [5., 0., 2., 0.], 'reason': 'test'})
    observations = pd.DataFrame({'month': pd.to_datetime(['2025-01', '2025-02', '2025-03', '2025-04']),
        'sku_id': 'A', 'family': 'Parts', 'region': 'India', 'channel': 'Direct OEM',
        'customer_name': ['Acme', 'Other', 'Other', 'Future'], 'units_shipped_clean': [9., 10., np.nan, 999999.],
        'target_basis': ['known_requested', 'unresolved_supply_or_quantity', 'known_requested', 'known_requested'],
        'training_eligible': [True, False, True, True], 'observation_state': 'observed'})
    master = pd.DataFrame({'sku_id': ['A', 'B'], 'family': 'Parts'})
    return inventory, observations, master


def test_stockout_balances_coverage_and_locked_isolation(supply_frames):
    rows, observations = stockout_frames(*supply_frames)
    summary = stockout_summary(rows, observations)
    assert summary['requested_units'] == 30 and summary['carried_in_units'] == 5
    assert summary['lost_units'] == 6 and summary['backordered_units'] == 6
    assert summary['workload_fill_fraction'] == pytest.approx(23 / 35)
    assert summary['calendar_coverage'] == pytest.approx(2 / 3)
    assert summary['inventory_rows'] == 3 and summary['inventory_only_rows'] == 1
    assert summary['unknown_inventory_calendar_rows'] == 1 and summary['shipment_disagreement_rows'] == 1
    assert summary['balance_failure_rows'] == 0 and summary['unresolved_target_rows'] == 1
    assert rows.loc[rows.month.eq('2025-03'), 'workload_fill_fraction'].isna().all()
    assert rows.month.max() == pd.Timestamp('2025-03')
    scoped_rows = filter_stockouts(rows, Filters(sku='A'))
    timeline = stockout_timeline(scoped_rows, observations)
    assert timeline[1]['lost_units'] is None and timeline[1]['unknown_inventory_calendar_rows'] == 1
    assert timeline[2]['lost_units'] == 0  # Supplied zero differs from absent February evidence.
    assert filter_stockouts(rows, Filters(customer='Acme')).sku_id.tolist() == ['A']
    assert filter_stockouts(rows, Filters(sku='B', customer='Acme')).empty
    empty = stockout_summary(rows.iloc[:0], observations.iloc[:0])
    assert empty['calendar_coverage'] is None and empty['requested_units'] is None
    changed = [f.copy() for f in supply_frames]
    changed[0].loc[changed[0].month.ge('2025-04'), 'requested_units'] = 1e12
    changed[1].loc[changed[1].month.ge('2025-04'), 'customer_name'] = 'Changed'
    repeated = stockout_frames(*changed)
    pd.testing.assert_frame_equal(rows, repeated[0])
    pd.testing.assert_frame_equal(observations, repeated[1])


def test_stockout_api_scope_source_evidence_and_immutability(supply_frames, tmp_path):
    writer = RunWriter(tmp_path, 'supply')
    for name, frame in zip(['inventory_stockout', 'observation', 'dim_sku'], supply_frames):
        writer.table(name, frame)
    writer.table('raw_record', pd.DataFrame([{'source_file_id': 'inventory_stockouts', 'source_row': 1,
        'raw_payload': json.dumps({'Date': 'Jan 2025', 'SKU_ID': 'A', 'Region': 'India', 'Requested_Units': '10', 'Carried_In_Units': '5'}),
        'disposition': 'retained'}]))
    writer.publish({'run_id': 'supply', 'status': 'complete'})
    before = {p.name: file_hash(p) for p in writer.final.iterdir()}
    pointer = (tmp_path / 'active_run.json').read_bytes()
    with TestClient(create_app(tmp_path)) as client:
        result = client.get('/api/stockouts?run_id=supply&limit=1').json()
        assert result['total'] == 3 and len(result['rows']) == 1
        assert result['analysis_end'] == '2025-03'
        identity = result['rows'][0]['evidence_id']
        detail = client.get('/api/stockouts/' + identity + '?run_id=supply').json()
        assert detail['source_rows'][0]['source_row'] == 1
        assert detail['source_rows'][0]['raw_payload']['Carried_In_Units'] == '5'
        assert detail['stockout']['shipment_difference'] == -1
        assert client.get('/api/stockouts/' + identity + '?customer=Other').status_code == 404
        for field in ['family', 'sku', 'region', 'channel', 'customer']:
            response = client.get('/api/stockouts', params={field: 'unknown'}).json()
            assert response['rows'] == [] and response['summary']['lost_units'] is None
        assert client.get('/api/stockouts?sku=A&sku=B&family=Parts&region=India').json()['total'] == 3
        assert client.get('/api/stockouts?sku=B&customer=Acme').json()['rows'] == []
        assert client.get('/api/stockouts?customer=Acme').json()['total'] == 1
        assert client.get('/api/stockouts?customer=Other').json()['total'] == 1
        assert client.get('/api/stockouts?channel=Direct%20OEM').json()['total'] == 2
        assert client.get('/api/stockouts/absent').status_code == 404
        assert before == {p.name: file_hash(p) for p in writer.final.iterdir()}
        assert pointer == (tmp_path / 'active_run.json').read_bytes()
        with (writer.final / 'inventory_stockout.parquet').open('ab') as stream:
            stream.write(b'tampered')
        assert client.get('/api/stockouts').status_code == 409


def test_stockout_duplicate_keys_are_rejected(supply_frames):
    inventory, observations, master = supply_frames
    with pytest.raises(ValueError, match='unique'):
        stockout_frames(pd.concat([inventory, inventory.iloc[:1]]), observations, master)
