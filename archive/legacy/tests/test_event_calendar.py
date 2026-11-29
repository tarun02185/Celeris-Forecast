from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import Filters, create_app
from celeris.event_calendar import (EVENT_COLUMNS, build_event_calendar, calendar_matches,
    calendar_selection, resolve_event_calendar)
from celeris.storage import RunWriter, file_hash, resolve_run, validate_artifacts, write_json
from celeris.uncertainty import PREDICTION_COLUMNS
from test_uncertainty import forecasts


def population():
    return pd.DataFrame([{'month': month, 'sku_id': sku, 'region': region, 'family': 'Parts',
        'channel': 'Direct', 'customer_name': customer, 'fallback_reason': None}
        for month in pd.date_range('2027-01', periods=3, freq='MS')
        for sku, region, customer in [('A', 'India', 'Acme'), ('B', 'Europe', 'Acme'), ('C', 'India', 'Other')]])


def event(**changes):
    return {'event_id': 'E1', 'event_type': 'Planned shutdown', 'description': 'Context only',
        'start_date': pd.Timestamp('2027-01-15'), 'end_date': pd.Timestamp('2027-02-10'),
        'scope_json': json.dumps({'customer_name': 'Acme', 'region': 'India'}), 'known_from': pd.NaT, **changes}


def test_scope_conjunction_partial_month_and_unknown_announcement():
    events, matches = calendar_matches(population(), pd.DataFrame([event()]), '2026-12')
    assert matches.sku_id.tolist() == ['A', 'A']
    assert matches.overlap_days.tolist() == [17, 10]
    assert matches.overlap_fraction.tolist() == [17/31, 10/28]
    assert events.knowledge_status.tolist() == ['unknown_announcement']
    assert not matches.potential_input_available.any()


def test_known_dates_late_announcements_open_end_lists_and_lifecycle():
    leaves = population()
    leaves.loc[0, 'fallback_reason'] = 'inactive_lifecycle'
    inputs = pd.DataFrame([
        event(event_id='known', known_from=pd.Timestamp('2026-12-31 23:59:59'), end_date=pd.NaT,
              scope_json=json.dumps({'region': ['India', 'Europe'], 'customer_name': 'Acme'})),
        event(event_id='late', known_from=pd.Timestamp('2027-01-01')),
        event(event_id='past', start_date=pd.Timestamp('2026-12-01'), end_date=pd.Timestamp('2026-12-31'))])
    events, matches = calendar_matches(leaves, inputs, '2026-12')
    assert events.set_index('event_id').loc['known', 'knowledge_status'] == 'known_at_origin'
    known = matches.loc[matches.event_id.eq('known')]
    assert len(known) == 6 and known.potential_input_available.sum() == 5
    assert known.month.max() == pd.Timestamp('2027-03')
    assert not matches.loc[matches.event_id.eq('late'), 'potential_input_available'].any()
    assert not matches.event_id.eq('past').any()


@pytest.mark.parametrize('changes', [
    {'scope_json': '{'}, {'scope_json': '[]'}, {'scope_json': '{"region":[]}'},
    {'scope_json': '{"unknown":"India"}'}, {'scope_json': '{"region":null}'},
    {'known_from': 'nonsense'}, {'start_date': pd.NaT}, {'end_date': pd.Timestamp('2026-01')}, {'event_id': ' '},
])
def test_invalid_event_contract_fails_closed(changes):
    with pytest.raises(ValueError):
        calendar_matches(population(), pd.DataFrame([event(**changes)]), '2026-12')


def test_empty_events_and_invalid_population():
    events, matches = calendar_matches(population(), pd.DataFrame(columns=EVENT_COLUMNS), '2026-12')
    assert events.empty and matches.empty
    for leaves in [population().iloc[:0], pd.concat([population(), population()]), population().assign(month=pd.Timestamp('2026-12'))]:
        with pytest.raises(ValueError): calendar_matches(leaves, pd.DataFrame([event()]), '2026-12')
    with pytest.raises(ValueError): calendar_matches(population(), pd.DataFrame([event(), event()]), '2026-12')


@pytest.fixture
def event_run(tmp_path):
    leaves = population().assign(test_row_index=range(9), business_unit='Manufacturing')
    forecast = leaves[['test_row_index', 'month', 'sku_id', 'region', 'fallback_reason']].assign(
        point=10., forecast_integer=10, model_id='B1')
    inputs = pd.DataFrame([event(), event(event_id='E2', scope_json='{}', start_date=pd.Timestamp('2023-01'), end_date=pd.NaT),
        event(event_id='E3', scope_json=json.dumps({'region': 'Europe'}), known_from=pd.Timestamp('2026-12'))])
    writer = RunWriter(tmp_path, 'reference')
    for name, frame in [('forecast', forecast), ('test_key', leaves), ('business_event', inputs),
        ('backtest_prediction', forecasts().assign(actual_value=999999, scoring_eligible=True, actual_basis='shipment_proxy'))]:
        writer.table(name, frame)
    writer.publish({'run_id': 'reference', 'status': 'complete', 'cutoff_month': '2026-12'})
    return tmp_path


def test_immutable_bundle_scoped_counts_and_truth_read_barrier(event_run, monkeypatch):
    root = event_run
    source, parent = resolve_run(root)
    before = {p: file_hash(p) for p in source.iterdir()}
    pointer = (root / 'active_run.json').read_bytes()
    original_read = pd.read_parquet
    def guarded(path, *args, **kwargs):
        if str(path).endswith('backtest_prediction.parquet'):
            assert kwargs.get('columns') == PREDICTION_COLUMNS
        assert not any(name in str(path) for name in ['observation.parquet', 'inventory_stockout.parquet'])
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    bundle = build_event_calendar(root)
    second = build_event_calendar(root)
    info = json.loads((bundle / 'manifest.json').read_text())
    validate_artifacts(bundle, info)
    assert bundle != second
    for item in info['artifacts']:
        assert (bundle / item['relative_path']).read_bytes() == (second / item['relative_path']).read_bytes()
    events, matches, summary = calendar_selection(bundle, Filters())
    assert len(events) == 3 and len(matches) == 13
    assert summary['distinct_exposed_leaves'] == 9 and summary['potential_input_matches'] == 2
    assert summary['unknown_announcement_events'] == 2
    filtered, selected, summary = calendar_selection(bundle, Filters(region=['India'], customer=['Acme']))
    assert len(filtered) == 2 and len(selected) == 5 and summary['distinct_exposed_leaves'] == 3
    _, _, development = calendar_selection(bundle, Filters(), '2022-12')
    assert development['potential_input_matches'] == 0 and development['forecast_rows'] == 38
    assert before == {p: file_hash(p) for p in before} and pointer == (root / 'active_run.json').read_bytes()
    assert resolve_event_calendar(root, source, parent, bundle.name)[0] == bundle


def test_frozen_b2_calendar_preserves_context_without_reading_final_truth(event_run, monkeypatch):
    source, parent = resolve_run(event_run, 'reference')
    leaves = pd.read_parquet(source / 'forecast.parquet').assign(model_id='B2')
    leaves.to_parquet(source / 'forecast.parquet', index=False)
    next(a for a in parent['artifacts'] if a['artifact_kind'] == 'forecast')['sha256'] = file_hash(source / 'forecast.parquet')
    write_json(source / 'manifest.json', parent)
    with pytest.raises(ValueError, match='frozen B2'):
        build_event_calendar(event_run, 'reference')
    parent.update(checkpoint='frozen_point_refit', selected_model='B2')
    write_json(source / 'manifest.json', parent)
    original_read = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert 'final_evaluation' not in str(path) and 'observation.parquet' not in str(path)
        if str(path).endswith('backtest_prediction.parquet'):
            assert kwargs.get('columns') == PREDICTION_COLUMNS
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    bundle = build_event_calendar(event_run, 'reference')
    summary = json.loads((bundle / 'summary.json').read_text())
    assert summary['forecast_model'] == 'B2' and summary['development_population_model'] == 'B1'
    assert calendar_selection(bundle, Filters())[2]['effects_applied'] is False
    assert resolve_event_calendar(event_run, source, parent, bundle.name)[0] == bundle


def test_api_scope_pagination_exports_missing_pin_and_integrity(event_run):
    root = event_run
    with TestClient(create_app(root)) as client:
        absent = client.get('/api/event-calendar').json()
        assert not absent['available'] and not absent['cacheable']
        assert client.get('/api/event-calendar?event_calendar_id=missing').status_code == 404
        assert client.get('/api/event-calendar?population=2025-03').status_code == 422
        bundle = build_event_calendar(root)
        query = {'run_id': 'reference', 'event_calendar_id': bundle.name}
        full = client.get('/api/event-calendar', params=query).json()
        assert full['available'] and full['total'] == 3
        page = client.get('/api/event-calendar', params=query | {'limit': 1, 'offset': 1}).json()
        assert len(page['rows']) == 1 and page['summary'] == full['summary']
        for field in ['family', 'sku', 'region', 'channel', 'customer']:
            assert client.get('/api/event-calendar', params=query | {field: 'absent'}).json()['total'] == 0
        scope = {'region': 'India', 'customer': 'Acme'}
        selected = client.get('/api/event-calendar', params=query | scope).json()
        assert selected['total'] == 2
        response = client.get('/api/event-calendar/export', params=query | scope | {'limit': 1, 'offset': 999})
        assert response.status_code == 200
        assert response.content == client.get('/api/event-calendar/export', params=query | scope).content
        with ZipFile(BytesIO(response.content)) as archive:
            metadata = json.loads(archive.read('metadata.json'))
            assert metadata['summary'] == selected['summary']
            assert len(pd.read_csv(BytesIO(archive.read('events.csv')))) == 2
            assert len(pd.read_csv(BytesIO(archive.read('event_matches.csv')))) == 5
            for filename, detail in metadata['files'].items():
                assert sha256(archive.read(filename)).hexdigest() == detail['sha256']
        empty = client.get('/api/event-calendar/export', params=query | {'sku': 'absent'})
        with ZipFile(BytesIO(empty.content)) as archive:
            assert pd.read_csv(BytesIO(archive.read('event_matches.csv'))).empty
        assert client.get('/api/event-calendar/export').status_code == 422  # Explicit bundle pin required.
        assert client.get('/api/event-calendar?event_calendar_id=../escape').status_code == 409
        (bundle / 'calendar_matches.parquet').write_bytes(b'tampered')
        assert client.get('/api/event-calendar', params=query).status_code == 409


@pytest.mark.parametrize('damage', ['source', 'registration', 'policy'])
def test_bundle_lineage_and_registration(damage, event_run):
    bundle = build_event_calendar(event_run)
    source, parent = resolve_run(event_run)
    info = json.loads((bundle / 'manifest.json').read_text())
    if damage == 'source':
        with (source / 'business_event.parquet').open('ab') as stream: stream.write(b'tamper')
    elif damage == 'registration':
        info['artifacts'] = info['artifacts'][:-1]
    else:
        write_json(bundle / 'policy.json', {})
        next(a for a in info['artifacts'] if a['artifact_kind'] == 'policy')['sha256'] = file_hash(bundle / 'policy.json')
    write_json(bundle / 'manifest.json', info)
    with pytest.raises(ValueError): resolve_event_calendar(event_run, source, parent, bundle.name)
