from fastapi.testclient import TestClient
import pytest

from celeris.api import create_app
from celeris.procurement import ProcurementReview, assess, load_review, save_review
from celeris.storage import file_hash, resolve_run
from test_scenarios import scenario_run


def review(**changes):
    return ProcurementReview.model_validate({'base_run_id': 'reference', 'name': 'Inventory readiness',
        'scope': {'region': ['India']}, 'start_month': '2026-11', 'end_month': '2027-01', **changes})


def inventory(**changes):
    return {'sku_id': 'A', 'region': 'India', 'provenance': 'User assumption, fixture only',
        'on_hand': 0, 'backlog': 0, 'lead_time_months': 0, 'review_period_months': 1,
        'lot_size': 5, 'receipts': [], **changes}


def test_missing_inputs_and_explicit_zero_are_distinct(scenario_run):
    report = assess(scenario_run, review())
    assert report['summary']['missing_input_series'] == 1 and report['windows'] == []
    assert len(report['series'][0]['missing_inputs']) == 6
    complete = assess(scenario_run, review(assumptions=[inventory()]))
    assert complete['summary']['input_calendar_ready_series'] == 1
    assert complete['status'] == 'blocked' and not complete['planning_available']
    assert [r['point_demand_reference'] for r in complete['windows']] == [0, 1.5, 4]
    assert all(r['gross_p90'] is None and r['net_order'] is None for r in complete['windows'])
    unknown = assess(scenario_run, review(assumptions=[inventory(receipts=None)]))
    assert unknown['series'][0]['missing_inputs'] == ['receipts']
    assert all(r['initial_receipts_due_in_window'] is None for r in unknown['windows'])


def test_review_cadence_receipt_timing_and_horizon(scenario_run):
    report = assess(scenario_run, review(assumptions=[inventory(lead_time_months=1, review_period_months=2,
        receipts=[{'month': '2026-12', 'units': 10}, {'month': '2027-02', 'units': 30}])]))
    first, last = report['windows']
    assert first['window_end'] == '2027-01' and first['earliest_new_receipt'] == '2026-12'
    assert first['required_months'] == 3 and first['point_demand_reference'] == 5.5
    assert first['initial_receipts_due_in_window'] == 10
    assert last['decision_month'] == '2027-01' and last['missing_months'] == ['2027-02', '2027-03']
    assert last['point_demand_reference'] is None and last['initial_receipts_due_in_window'] == 30
    assert report['receipts'][1]['beyond_forecast_horizon']
    assert report['summary']['incomplete_windows'] == 1


def test_partial_customer_membership_cannot_allocate_whole_inventory(scenario_run):
    report = assess(scenario_run, review(scope={'region': ['India'], 'customer': ['Acme']}, assumptions=[inventory()]))
    assert report['summary']['partial_scope_series'] == 1
    assert report['series'][0]['selected_rows'] == 1 and report['series'][0]['full_series_rows'] == 3
    assert report['summary']['incomplete_windows'] == 2
    assert report['summary']['input_calendar_ready_series'] == 0
    with pytest.raises(ValueError, match='scope'):
        assess(scenario_run, review(assumptions=[inventory(sku_id='B', region='Europe')]))
    with pytest.raises(ValueError, match='No forecast'):
        assess(scenario_run, review(scope={'sku': ['absent']}))


@pytest.mark.parametrize('changes', [
    {'on_hand': -1}, {'backlog': float('nan')}, {'on_hand': float('inf')}, {'on_hand': True},
    {'lead_time_months': -1}, {'lead_time_months': 1.5}, {'lot_size': 0}, {'review_period_months': 0},
    {'provenance': '   '}, {'receipts': [{'month': '2026-10', 'units': 1}]},
    {'receipts': [{'month': '2026-11', 'units': 1}, {'month': '2026-11', 'units': 2}]},
    {'receipts': [{'month': '2026-13', 'units': 1}]}, {'receipts': [{'month': '2026-12', 'units': -1}]},
])
def test_invalid_assumptions(changes):
    with pytest.raises(ValueError):
        review(assumptions=[inventory(**changes)])


def test_unique_assumptions_and_decision_range(scenario_run):
    with pytest.raises(ValueError, match='one assumption'):
        review(assumptions=[inventory(), inventory()])
    with pytest.raises(ValueError, match='ordered'):
        review(start_month='2027-01', end_month='2026-11')
    with pytest.raises(ValueError, match='within'):
        assess(scenario_run, review(end_month='2027-02'))


def test_save_api_export_integrity_and_immutable_sources(scenario_run):
    source, _ = resolve_run(scenario_run)
    before = {p: file_hash(p) for p in source.rglob('*') if p.is_file()}
    with TestClient(create_app(scenario_run)) as client:
        options = client.get('/api/procurement/options?region=India').json()
        assert options['series'] == [{'sku_id': 'A', 'region': 'India', 'selected_rows': 3}]
        body = review(assumptions=[inventory()]).model_dump()
        assert client.post('/api/procurement/reviews', json=body, headers={'Origin': 'https://external.example'}).status_code == 403
        response = client.post('/api/procurement/reviews', json=body)
        assert response.status_code == 201
        report = response.json()
        identifier = report['review_id']
        assert client.get(f'/api/procurement/reviews/{identifier}?run_id=reference').json() == report
        assert client.get('/api/procurement/reviews?run_id=reference').json()['reviews'][0]['review_id'] == identifier
        assert client.get('/api/procurement/reviews?limit=0').status_code == 422
        assert client.get(f'/api/procurement/reviews/{identifier}?run_id=other').status_code == 409
        export = client.get(f'/api/procurement/reviews/{identifier}/export?customer=absent')
        assert export.json() == report and export.headers['x-export-scope'] == 'frozen_review'
        assert client.get('/api/procurement/reviews/absent').status_code == 404
        path = scenario_run / 'procurement_reviews' / identifier / 'review.json'
        path.write_text('{}')
        assert client.get(f'/api/procurement/reviews/{identifier}').status_code == 409
    assert before == {p: file_hash(p) for p in before}
    saved = save_review(scenario_run, review())
    with (source / 'forecast.parquet').open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='integrity'):
        load_review(scenario_run, saved['review_id'])
