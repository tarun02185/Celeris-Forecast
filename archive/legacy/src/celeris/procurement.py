"""Immutable input and calendar reviews; no P90 or net orders without joint paths."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Annotated
from uuid import uuid4

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .reconciliation import finite_sum, load_leaves
from .scenarios import ScenarioScope, canonical
from .stockouts import filter_stockouts
from .storage import file_hash, resolve_run, validate_artifacts, write_json

Month = Annotated[str, Field(pattern=r'^[1-9]\d{3}-(0[1-9]|1[0-2])$')]
Quantity = Annotated[float, Field(ge=0, le=1e12, allow_inf_nan=False, strict=True)]
POLICY = {
    'version': 1,
    'purpose': 'Readiness review only. No gross P90, net order, purchase cost or achieved service level is calculated.',
    'joint_paths': 'Unavailable: no validated future joint demand path provider is enabled. Development marginal bounds cannot supply protection-window P90.',
    'inventory': 'Inputs describe finished goods per whole SKU-region at the beginning of the first decision month. Supplied historical shipment/backlog flows do not establish on-hand stock.',
    'receipts': 'Null means unknown; an explicit empty list confirms no scheduled receipts. Enter existing receipts only, at the beginning of their due month. They are not newly generated orders.',
    'calendar': 'Review every R months. Protection window includes decision month through decision + L + R - 1; earliest new receipt is decision + L. Missing months and beyond-horizon months are never zero-filled.',
    'scope': 'Freeze exact selected test rows. Physical inventory cannot be assigned to a partial customer/channel slice of a SKU-region.',
    'netting': 'Receipt timing is reviewed, but balances are not advanced and orders are not calculated in this readiness report.',
}
INPUTS = ['on_hand', 'backlog', 'lead_time_months', 'review_period_months', 'lot_size', 'receipts']


class Receipt(BaseModel):
    model_config = ConfigDict(extra='forbid')
    month: Month
    units: Quantity


class InventoryAssumption(BaseModel):
    model_config = ConfigDict(extra='forbid')
    sku_id: str = Field(min_length=1, max_length=256)
    region: str = Field(min_length=1, max_length=256)
    provenance: str = Field(min_length=1, max_length=500)
    on_hand: Quantity | None = None
    backlog: Quantity | None = None
    lead_time_months: int | None = Field(default=None, ge=0, le=60, strict=True)
    review_period_months: int | None = Field(default=None, ge=1, le=60, strict=True)
    lot_size: int | None = Field(default=None, ge=1, le=1000000000, strict=True)
    receipts: list[Receipt] | None = Field(default=None, max_length=200)

    @model_validator(mode='after')
    def normalize(self):
        if not self.provenance.strip() or not self.sku_id.strip() or not self.region.strip():
            raise ValueError('Series identity and assumption provenance must not be blank')
        self.provenance = self.provenance.strip()
        if self.receipts is not None:
            if len({r.month for r in self.receipts}) != len(self.receipts):
                raise ValueError('Combine existing receipts into one quantity per month')
            self.receipts.sort(key=lambda r: r.month)
        return self


class ProcurementReview(BaseModel):
    model_config = ConfigDict(extra='forbid')
    base_run_id: str = Field(pattern=r'^[a-zA-Z0-9_-]+$', max_length=128)
    name: str = Field(min_length=1, max_length=120)
    scope: ScenarioScope = Field(default_factory=ScenarioScope)
    start_month: Month
    end_month: Month
    assumptions: list[InventoryAssumption] = Field(default_factory=list, max_length=5000)

    @model_validator(mode='after')
    def validate_request(self):
        if not self.name.strip() or self.start_month > self.end_month:
            raise ValueError('A nonblank name and ordered decision range are required')
        if len({(a.sku_id, a.region) for a in self.assumptions}) != len(self.assumptions):
            raise ValueError('Use one assumption record per SKU-region')
        self.name = self.name.strip()
        self.assumptions.sort(key=lambda a: (a.sku_id, a.region))
        if any(receipt.month < self.start_month for a in self.assumptions for receipt in (a.receipts or [])):
            raise ValueError('Past-due receipts must be resolved into beginning inventory/backlog or rescheduled explicitly')
        return self


def options(output, run_id, scope):
    source, parent = resolve_run(output, run_id)
    leaves, _ = load_leaves(source, parent)
    selected = filter_stockouts(leaves, scope)
    pairs = selected.groupby(['sku_id', 'region'], sort=True).size().rename('selected_rows').reset_index()
    return {'run_id': parent['run_id'], 'forecast_start': leaves.month.min().strftime('%Y-%m'),
        'forecast_end': leaves.month.max().strftime('%Y-%m'), 'series': pairs.to_dict('records'), 'policy': POLICY,
        'scope': scope.model_dump(), 'joint_paths_available': False}


def assess(output, request):
    source, parent = resolve_run(output, request.base_run_id)
    leaves, consumed = load_leaves(source, parent)
    first, last = leaves.month.min().strftime('%Y-%m'), leaves.month.max().strftime('%Y-%m')
    if not first <= request.start_month <= request.end_month <= last:
        raise ValueError(f'Decision months must be within {first} through {last}')
    selected = filter_stockouts(leaves, request.scope)
    if selected.empty:
        raise ValueError('No forecast rows match the review scope')
    assumptions = {(a.sku_id, a.region): a for a in request.assumptions}
    pairs = set(zip(selected.sku_id, selected.region))
    if set(assumptions) - pairs:
        raise ValueError('Inventory assumptions must belong to the frozen forecast scope')
    whole = {key: group for key, group in leaves.groupby(['sku_id', 'region'], sort=True)}
    series, windows, receipts = [], [], []
    for key, rows in selected.groupby(['sku_id', 'region'], sort=True):
        assumption = assumptions.get(key)
        missing = INPUTS if assumption is None else [field for field in INPUTS if getattr(assumption, field) is None]
        full_scope = len(rows) == len(whole[key])
        record = {'sku_id': key[0], 'region': key[1], 'selected_rows': len(rows), 'full_series_rows': len(whole[key]),
            'whole_series_scope': full_scope, 'missing_inputs': list(missing),
            'assumption_provenance': assumption.provenance if assumption else None,
            'windows_reviewed': 0, 'incomplete_windows': 0, 'gross_p90': None, 'net_order': None}
        if assumption and assumption.lead_time_months is not None and assumption.review_period_months is not None:
            decision = pd.Timestamp(request.start_month)
            end = pd.Timestamp(request.end_month)
            known = set(rows.month.dt.strftime('%Y-%m'))
            while decision <= end:
                finish = decision + pd.DateOffset(months=assumption.lead_time_months + assumption.review_period_months - 1)
                required = pd.date_range(decision, finish, freq='MS').strftime('%Y-%m').tolist()
                missing_months = [m for m in required if m not in known]
                included = rows.loc[rows.month.ge(decision) & rows.month.le(finish)]
                calendar_complete = not missing_months
                # A complete point total is descriptive, never a P90 surrogate.
                point = finite_sum(included.point) if calendar_complete else None
                windows.append({'sku_id': key[0], 'region': key[1], 'decision_month': decision.strftime('%Y-%m'),
                    'window_end': finish.strftime('%Y-%m'), 'earliest_new_receipt': (decision + pd.DateOffset(months=assumption.lead_time_months)).strftime('%Y-%m'),
                    'required_months': len(required), 'missing_months': missing_months,
                    'calendar_complete': calendar_complete, 'point_demand_reference': point,
                    'initial_receipts_due_in_window': None if assumption.receipts is None else sum(r.units for r in assumption.receipts if required[0] <= r.month <= required[-1]),
                    'gross_p90': None, 'net_order': None})
                record['windows_reviewed'] += 1
                record['incomplete_windows'] += int(not calendar_complete)
                decision += pd.DateOffset(months=assumption.review_period_months)
        if assumption:
            for receipt in assumption.receipts or []:
                receipts.append({'sku_id': key[0], 'region': key[1], **receipt.model_dump(),
                    'beyond_forecast_horizon': receipt.month > last, 'kind': 'user_entered_existing_receipt'})
        record['input_calendar_ready'] = not missing and full_scope and record['windows_reviewed'] > 0 and record['incomplete_windows'] == 0
        series.append(record)
    return {'run_id': parent['run_id'], 'name': request.name, 'request': request.model_dump(),
        'status': 'blocked', 'planning_available': False, 'joint_paths_available': False,
        'blocker': POLICY['joint_paths'], 'policy': POLICY, 'series': series, 'windows': windows, 'receipts': receipts,
        'summary': {'series': len(series), 'forecast_rows': len(selected),
            'missing_input_series': sum(bool(r['missing_inputs']) for r in series),
            'partial_scope_series': sum(not r['whole_series_scope'] for r in series),
            'windows_reviewed': len(windows), 'unreviewed_series': sum(r['windows_reviewed'] == 0 for r in series),
            'incomplete_windows': sum(r['incomplete_windows'] for r in series),
            'input_calendar_ready_series': sum(r['input_calendar_ready'] for r in series)},
        'source_manifest_sha256': file_hash(source / 'manifest.json'), 'source_artifact_hashes': consumed}


def save_review(output, request):
    report = assess(output, request)
    review_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
    report['review_id'] = review_id
    report['created_at'] = datetime.now(timezone.utc).isoformat()
    root = Path(output).resolve() / 'procurement_reviews'
    stage, final = root / ('.staging_' + review_id), root / review_id
    stage.mkdir(parents=True, exist_ok=False)
    write_json(stage / 'review.json', report)
    info = {'review_id': review_id, 'base_run_id': request.base_run_id,
        'source_manifest_sha256': report['source_manifest_sha256'], 'source_artifact_hashes': report['source_artifact_hashes'],
        'policy_sha256': sha256(canonical(POLICY).encode()).hexdigest(), 'implementation_sha256': file_hash(Path(__file__)),
        'artifacts': [{'artifact_kind': 'review', 'relative_path': 'review.json', 'sha256': file_hash(stage / 'review.json')}]}
    write_json(stage / 'manifest.json', info)
    validate_artifacts(stage, info)
    stage.rename(final)
    return report | {'manifest_sha256': file_hash(final / 'manifest.json')}


def load_review(output, review_id, run_id=None):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', review_id):
        raise ValueError('Invalid procurement review ID')
    path = Path(output).resolve() / 'procurement_reviews' / review_id
    info = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    if info.get('review_id') != review_id or (run_id is not None and info.get('base_run_id') != run_id):
        raise ValueError('Procurement review identity mismatch')
    artifacts = info.get('artifacts', [])
    if len(artifacts) != 1 or artifacts[0].get('artifact_kind') != 'review' or artifacts[0].get('relative_path') != 'review.json':
        raise ValueError('Procurement review artifact registration mismatch')
    validate_artifacts(path, info)
    source, parent = resolve_run(output, info['base_run_id'])
    if file_hash(source / 'manifest.json') != info['source_manifest_sha256']:
        raise ValueError('Procurement review source lineage mismatch')
    consumed = info.get('source_artifact_hashes', {})
    if set(consumed) != {'forecast', 'test_key'} or any(
            next((a['sha256'] for a in parent['artifacts'] if a['artifact_kind'] == name), None) != digest for name, digest in consumed.items()):
        raise ValueError('Procurement review source artifact lineage mismatch')
    validate_artifacts(source, {'artifacts': [a for a in parent['artifacts'] if a['artifact_kind'] in consumed]})
    report = json.loads((path / 'review.json').read_text(encoding='utf-8'))
    if (report.get('review_id') != review_id or report.get('run_id') != info['base_run_id']
            or report.get('request', {}).get('base_run_id') != info['base_run_id']
            or report.get('source_manifest_sha256') != info['source_manifest_sha256']
            or report.get('source_artifact_hashes') != consumed
            or sha256(canonical(report.get('policy')).encode()).hexdigest() != info.get('policy_sha256')):
        raise ValueError('Procurement review content identity mismatch')
    return report | {'manifest_sha256': file_hash(path / 'manifest.json')}


def list_reviews(output, run_id, limit=20):
    root = Path(output).resolve() / 'procurement_reviews'
    result = []
    for path in sorted(root.glob('*/manifest.json'), reverse=True):
        if path.parent.name.startswith('.'):
            continue
        info = json.loads(path.read_text(encoding='utf-8'))
        if info.get('base_run_id') != run_id:
            continue
        report = load_review(output, path.parent.name, run_id)
        result.append({field: report[field] for field in ['review_id', 'run_id', 'name', 'created_at', 'status', 'summary']})
        if len(result) >= limit:
            break
    return result
