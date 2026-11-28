"""Rolling finished-goods arithmetic for explicit joint paths.

This internal simulator is not a validated forecast provider and is not wired
to planning API routes. Production readiness remains blocked independently.
"""
import math

import pandas as pd

from .demand_paths import KEY, JointDemandPaths
from .procurement import INPUTS, ProcurementReview
from .reconciliation import finite_sum
from .stockouts import filter_stockouts

ENGINE_POLICY = {
    'version': 1,
    'status': 'unvalidated_simulation_only',
    'quantile': 'Equal-weight empirical inverse CDF at 0.90, after summing each complete joint path across the protection window.',
    'window': 'Decision through decision + lead time + review period - 1, inclusive. Missing months reject the entire simulation.',
    'inventory': 'Opening stock/backlog at first decision. Receive due goods and clear backlog before review; release orders before current-month demand.',
    'netting': 'Target minus on-hand plus backlog minus outstanding receipts due within the window; ceil positive remainder to lot size. Later receipts are excluded.',
    'timing': 'New orders arrive at decision + lead time. Zero lead time arrives immediately. Each receipt and each month of demand is applied once.',
    'consumption': 'Advance balances using the supplied continuous point forecast; retain unmet demand as backlog. This is a deterministic projection, not realized inventory.',
    'limitations': 'Structural path checks do not establish calibration. No achieved service level, purchasing costs, BOM, or raw-material quantities are inferred.',
}


def _month(value):
    return value.strftime('%Y-%m')


def simulate_procurement(paths: JointDemandPaths, commercial_leaves, request: ProcurementReview):
    """Reject incomplete inputs atomically, then project orders/receipts/balances.

    commercial_leaves is the complete source forecast population, carrying the
    saved assignments used by the five filters. Its points and lifecycle masks
    must exactly match the path contract. Caller owns source/run provenance.
    """
    leaves = commercial_leaves.copy()
    columns = KEY + ['point', 'fallback_reason']
    try:
        pd.testing.assert_frame_equal(leaves[columns].sort_values(KEY).reset_index(drop=True),
            paths.leaves, check_dtype=False, check_exact=True)
    except (AssertionError, KeyError) as error:
        raise ValueError('Path population, points or lifecycle differ from the source forecast') from error
    selected = filter_stockouts(leaves, request.scope)
    if selected.empty:
        raise ValueError('No forecast rows match the simulation scope')
    groups = {key: group for key, group in selected.groupby(['sku_id', 'region'], sort=True)}
    assumptions = {(a.sku_id, a.region): a for a in request.assumptions}
    if set(groups) != set(assumptions):
        raise ValueError('Exactly one complete inventory assumption is required per selected SKU-region')
    whole_counts = leaves.groupby(['sku_id', 'region']).size()
    start, end = pd.Timestamp(request.start_month), pd.Timestamp(request.end_month)
    months = pd.date_range(start, end, freq='MS')
    prepared = []
    # Preflight every series/window before producing any decisions.
    for key, rows in groups.items():
        a = assumptions[key]
        if any(getattr(a, field) is None for field in INPUTS):
            raise ValueError('Unknown inventory assumptions cannot produce net orders')
        if len(rows) != whole_counts.loc[key]:
            raise ValueError('Whole SKU-region scope is required for physical inventory')
        if any(pd.Timestamp(r.month) < start for r in a.receipts):
            raise ValueError('Past-due receipts require explicit correction')
        indexed = rows.set_index('month')
        if not months.isin(indexed.index).all():
            raise ValueError('Insufficient demand calendar for inventory advancement')
        targets = {}
        for decision in months[::a.review_period_months]:
            finish = decision + pd.DateOffset(months=a.lead_time_months + a.review_period_months - 1)
            needed = pd.date_range(decision, finish, freq='MS')
            if not needed.isin(indexed.index).all():
                raise ValueError(f'Insufficient protection-window horizon for {key} at {_month(decision)}')
            window = rows.loc[rows.month.isin(needed)]
            targets[decision] = (finish, paths.quantile(window[KEY]))
        prepared.append((key, a, indexed, targets))

    decisions, ledger, receipts, exceptions = [], [], [], []
    for key, a, indexed, targets in prepared:
        identity = {'sku_id': key[0], 'region': key[1]}
        pending = [{'month': pd.Timestamp(r.month), 'units': r.units, 'kind': 'existing', 'release_month': None}
                   for r in a.receipts]
        balance = a.on_hand - a.backlog
        for month in months:
            opening = balance
            due = [r for r in pending if r['month'] == month]
            pending = [r for r in pending if r['month'] != month]
            existing = finite_sum([r['units'] for r in due if r['kind'] == 'existing'])
            planned = finite_sum([r['units'] for r in due if r['kind'] == 'planned'])
            balance = finite_sum([balance, existing, planned])
            for r in due:
                receipts.append(identity | {**r, 'month': _month(month), 'received_in_projection': True})
            order = 0
            if month in targets:
                finish, gross = targets[month]
                open_units = finite_sum([r['units'] for r in pending if r['month'] <= finish])
                later_units = finite_sum([r['units'] for r in pending if r['month'] > finish])
                position = finite_sum([balance, open_units])
                need = max(0.0, finite_sum([gross, -position]))
                order = math.ceil(need / a.lot_size) * a.lot_size
                arrival = month + pd.DateOffset(months=a.lead_time_months)
                decisions.append(identity | {'decision_month': _month(month), 'window_end': _month(finish),
                    'receipt_month': _month(arrival), 'gross_p90': gross, 'inventory_position': position,
                    'on_hand_at_review': max(balance, 0), 'backlog_at_review': max(-balance, 0),
                    'open_receipts_in_window': open_units, 'excluded_later_receipts': later_units,
                    'net_need_before_lot': need, 'net_order': order, 'lot_size': a.lot_size})
                if order:
                    receipt = {'month': arrival, 'units': order, 'kind': 'planned', 'release_month': _month(month)}
                    if arrival == month:
                        balance = finite_sum([balance, order])
                        planned = finite_sum([planned, order])
                        receipts.append(identity | {**receipt, 'month': _month(month), 'received_in_projection': True})
                    else:
                        pending.append(receipt)
            demand = float(indexed.loc[month, 'point'])
            served = min(max(balance, 0.0), demand)
            balance = finite_sum([balance, -demand])
            ledger.append(identity | {'month': _month(month), 'opening_on_hand': max(opening, 0),
                'opening_backlog': max(-opening, 0), 'existing_receipts': existing, 'planned_receipts': planned,
                'released_units': order, 'point_demand': demand, 'current_demand_served': served,
                'new_unmet_demand': demand - served, 'closing_on_hand': max(balance, 0), 'closing_backlog': max(-balance, 0)})
            if balance < 0:
                exceptions.append(identity | {'month': _month(month), 'kind': 'projected_backlog', 'units': -balance,
                    'explanation': 'Demand is not covered by goods available this month; future receipts cannot remove the earlier shortage.'})
        for r in pending:
            receipts.append(identity | {**r, 'month': _month(r['month']), 'received_in_projection': False})
    return {'status': 'unvalidated_simulation', 'planning_available': False, 'policy': ENGINE_POLICY,
        'request': request.model_dump(), 'sample_count': paths.sample_count,
        'decisions': decisions, 'inventory_ledger': ledger, 'receipts': receipts, 'exceptions': exceptions}
