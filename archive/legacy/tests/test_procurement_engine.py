import math

import numpy as np
import pandas as pd
import pytest

from celeris.demand_paths import JointDemandPaths, KEY
from celeris.procurement import ProcurementReview
from celeris.procurement_engine import simulate_procurement


def fixture(points=(10., 10., 10., 10.), samples=None):
    leaves = pd.DataFrame({'month': pd.date_range('2026-11', periods=len(points), freq='MS'),
        'sku_id': 'A', 'region': 'India', 'point': points, 'fallback_reason': None,
        'family': 'Parts', 'channel': 'Direct', 'customer_name': 'Acme'})
    samples = samples if samples is not None else [points]
    paths = pd.concat([leaves[KEY].assign(sample_id=str(i), demand=values) for i, values in enumerate(samples)], ignore_index=True)
    return leaves, paths


def request(end='2027-01', **changes):
    assumption = {'sku_id': 'A', 'region': 'India', 'provenance': 'Explicit deterministic test fixture',
        'on_hand': 0, 'backlog': 0, 'lead_time_months': 1, 'review_period_months': 1, 'lot_size': 1, 'receipts': []}
    assumption.update(changes)
    return ProcurementReview.model_validate({'base_run_id': 'fixture', 'name': 'Arithmetic check',
        'start_month': '2026-11', 'end_month': end, 'assumptions': [assumption]})


def simulate(leaves, rows, **changes):
    return simulate_procurement(JointDemandPaths.from_frames(leaves, rows), leaves, request(**changes))


def test_quantile_sums_paired_paths_not_marginal_quantiles():
    leaves, rows = fixture((5., 5.), [[0., 10.], [10., 0.]])
    paths = JointDemandPaths.from_frames(leaves, rows)
    assert paths.quantile(leaves[KEY]) == 10
    assert sum(paths.quantile(leaves.iloc[[i]][KEY]) for i in range(2)) == 20
    assert paths.totals(leaves[KEY]).tolist() == [10., 10.]
    # Changing dependence, while preserving both monthly marginals, changes P90.
    _, positive = fixture((5., 5.), [[0., 0.], [10., 10.]])
    assert JointDemandPaths.from_frames(leaves, positive).quantile(leaves[KEY]) == 20


def test_cross_series_sample_alignment_and_equal_weight_inverse_cdf():
    a, a_paths = fixture((5.,), [[float(i)] for i in range(10)])
    b, b_paths = a.assign(sku_id='B'), a_paths.assign(sku_id='B', demand=9 - a_paths.demand)
    leaves, rows = pd.concat([a, b]), pd.concat([a_paths, b_paths]).sample(frac=1, random_state=3)
    paths = JointDemandPaths.from_frames(leaves, rows)
    assert paths.quantile(a[KEY]) == 8
    assert paths.quantile(leaves[KEY]) == 9
    assert paths.quantile(leaves[KEY], 1) == 9
    with pytest.raises(ValueError):
        paths.quantile(leaves[KEY], float('nan'))
    # Caller-owned inputs and public copies cannot change stored samples.
    rows['demand'] = 999
    paths.leaves['point'] = 999
    assert paths.quantile(leaves[KEY]) == 9


@pytest.mark.parametrize('damage', ['missing', 'extra', 'duplicate', 'negative', 'nan', 'infinite', 'date', 'sample', 'zero_fill'])
def test_path_contract_rejects_invalid_or_incomplete_realizations(damage):
    leaves, rows = fixture(samples=[[10.] * 4, [20.] * 4])
    if damage == 'missing': rows = rows.iloc[:-1]
    if damage == 'extra': rows = pd.concat([rows, rows.iloc[[0]].assign(sku_id='other')])
    if damage == 'duplicate': rows = pd.concat([rows, rows.iloc[[0]]])
    if damage in ['negative', 'nan', 'infinite']:
        rows.loc[0, 'demand'] = {'negative': -1, 'nan': np.nan, 'infinite': np.inf}[damage]
    if damage == 'date': rows.loc[0, 'month'] += pd.Timedelta(days=1)
    if damage == 'sample': rows.loc[0, 'sample_id'] = None
    if damage == 'zero_fill':
        leaves.loc[0, ['point', 'fallback_reason']] = [0, 'inactive_lifecycle']
    with pytest.raises(ValueError):
        JointDemandPaths.from_frames(leaves, rows)


def test_missing_and_duplicate_aggregation_keys_never_silently_drop():
    leaves, rows = fixture()
    paths = JointDemandPaths.from_frames(leaves, rows)
    for keys in [leaves.iloc[:0][KEY], pd.concat([leaves[KEY], leaves.iloc[[0]][KEY]]), leaves[KEY].assign(sku_id='absent')]:
        with pytest.raises(ValueError): paths.quantile(keys)


def test_rolling_receipts_and_backlog_hand_computed():
    leaves, rows = fixture()
    result = simulate(leaves, rows, on_hand=5, backlog=2, lot_size=6,
        receipts=[{'month': '2026-12', 'units': 4}, {'month': '2027-02', 'units': 50}])
    first, second, third = result['decisions']
    assert (first['gross_p90'], first['inventory_position'], first['net_need_before_lot'], first['net_order']) == (20, 7, 13, 18)
    assert first['excluded_later_receipts'] == 50
    assert (second['on_hand_at_review'], second['net_order']) == (15, 6)
    assert (third['on_hand_at_review'], third['inventory_position'], third['net_order']) == (11, 61, 0)
    ledger = result['inventory_ledger']
    assert [r['closing_backlog'] for r in ledger] == [7, 0, 0]
    assert [r['closing_on_hand'] for r in ledger] == [0, 5, 1]
    assert [r['planned_receipts'] for r in ledger] == [0, 18, 6]
    assert [r['new_unmet_demand'] for r in ledger] == [7, 0, 0]
    assert result['exceptions'][0]['month'] == '2026-11'
    later = next(r for r in result['receipts'] if r['units'] == 50)
    assert not later['received_in_projection']
    assert result['status'] == 'unvalidated_simulation' and not result['planning_available']


def test_zero_lead_time_existing_receipts_and_initial_backlog_consumed_once():
    leaves, rows = fixture((10., 10., 10.))
    result = simulate(leaves, rows, lead_time_months=0, on_hand=0, backlog=3,
        receipts=[{'month': '2026-11', 'units': 4}], lot_size=6)
    assert [d['net_order'] for d in result['decisions']] == [12, 12, 6]
    assert [r['closing_on_hand'] for r in result['inventory_ledger']] == [3, 5, 1]
    assert result['exceptions'] == []
    assert sum(r['existing_receipts'] for r in result['inventory_ledger']) == 4
    assert all(r['received_in_projection'] for r in result['receipts'])


def test_review_cadence_advances_nonreview_months_and_open_orders_once():
    leaves, rows = fixture((10.,) * 6)
    result = simulate(leaves, rows, end='2027-02', lead_time_months=2, review_period_months=2)
    assert [r['decision_month'] for r in result['decisions']] == ['2026-11', '2027-01']
    assert [r['net_order'] for r in result['decisions']] == [40, 20]
    assert [r['closing_backlog'] for r in result['inventory_ledger']] == [10, 20, 0, 0]
    assert [r['planned_receipts'] for r in result['inventory_ledger']] == [0, 0, 40, 0]
    assert next(r for r in result['receipts'] if r['release_month'] == '2027-01')['received_in_projection'] is False


def test_shortage_before_late_existing_receipt_is_not_hidden():
    leaves, rows = fixture()
    result = simulate(leaves, rows, end='2026-11', lead_time_months=1,
        receipts=[{'month': '2026-12', 'units': 20}])
    assert result['decisions'][0]['net_order'] == 0
    assert result['inventory_ledger'][0]['closing_backlog'] == 10
    assert len(result['exceptions']) == 1


def test_lifecycle_paths_and_continuous_points_no_quantile_relabeling():
    leaves, rows = fixture((0., 1.5, 0.), [[0., 2., 0.], [0., 3., 0.]])
    leaves.loc[[0, 2], 'fallback_reason'] = 'inactive_lifecycle'
    result = simulate(leaves, rows, lead_time_months=0)
    assert [r['gross_p90'] for r in result['decisions']] == [0, 3, 0]
    assert [r['point_demand'] for r in result['inventory_ledger']] == [0, 1.5, 0]
    assert [r['net_order'] for r in result['decisions']] == [0, 3, 0]


def test_horizon_gaps_unknown_assumptions_and_partial_scope_fail_closed():
    leaves, rows = fixture()
    with pytest.raises(ValueError, match='horizon'):
        simulate(leaves, rows, end='2027-02')
    with pytest.raises(ValueError, match='calendar'):
        simulate(leaves.drop(index=1), rows.drop(index=1))
    with pytest.raises(ValueError, match='Unknown'):
        simulate(leaves, rows, receipts=None)
    leaves.loc[0, 'customer_name'] = 'Other'
    req = request()
    req.scope.customer = ['Acme']
    with pytest.raises(ValueError, match='Whole'):
        simulate_procurement(JointDemandPaths.from_frames(leaves, rows), leaves, req)


def test_path_source_mismatch_and_numeric_overflow_rejected():
    leaves, rows = fixture()
    paths = JointDemandPaths.from_frames(leaves, rows)
    with pytest.raises(ValueError, match='differ'):
        simulate_procurement(paths, leaves.assign(point=11.), request())
    rows['demand'] = 1e308
    with pytest.raises(ValueError, match='overflow'):
        JointDemandPaths.from_frames(leaves, rows).quantile(leaves[KEY])


def test_inventory_conservation_on_varied_policies():
    # Independent conservation identity catches received-order double counting,
    # omitted nonreview consumption, and reusing initial balances each review.
    rng = np.random.default_rng(19)
    for lead, review in [(0, 1), (1, 1), (3, 2), (2, 3)]:
        points = rng.uniform(0, 25, 12)
        leaves, rows = fixture(points, [points * .8, points * 1.2])
        result = simulate(leaves, rows, end='2027-04', lead_time_months=lead,
            review_period_months=review, on_hand=7, backlog=3, lot_size=7,
            receipts=[{'month': '2026-12', 'units': 9}, {'month': '2027-08', 'units': 1000}])
        expected = 4.
        for row in result['inventory_ledger']:
            expected += row['existing_receipts'] + row['planned_receipts'] - row['point_demand']
            assert math.isclose(expected, row['closing_on_hand'] - row['closing_backlog'], abs_tol=1e-10)
            assert row['closing_on_hand'] >= 0 and row['closing_backlog'] >= 0
        assert all(r['net_order'] % 7 == 0 for r in result['decisions'])
