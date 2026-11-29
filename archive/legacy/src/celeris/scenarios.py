"""Local queued sensitivity jobs; original forecasts and activation are immutable."""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .reconciliation import finite_sum, load_leaves
from .stockouts import filter_stockouts
from .storage import file_hash, resolve_run, validate_artifacts, write_json

# Fixed input guardrails for illustrative sensitivity assumptions, not fitted
# economic limits or assertions about plausible future indicator outcomes.
INDICATORS = {
    'ISM_Manufacturing_PMI': ('index_points', -20., 20., 0., 100.),
    'Auto_Production_YoY_Pct': ('percentage_points', -50., 50., -100., 200.),
    'Vehicle_Inventory_Days': ('days', -90., 90., 0., 365.),
    'Raw_Material_Cost_Index': ('index_points', -100., 100., 0., 1000.),
    'New_Vehicle_Orders_Index': ('index_points', -100., 100., 0., 1000.),
    'Industrial_Util_Rate_Pct': ('percentage_points', -20., 20., 0., 100.),
    'Fuel_Price_Index': ('index_points', -100., 100., 0., 1000.),
    'EV_Adoption_Index': ('index_points', -100., 100., 0., 1000.),
}
POLICY = {
    'version': 1, 'supported_model': 'B1', 'inference': 'frozen_saved_B1_identity_under_macro_changes',
    'macro_availability': 'Use only observed quality values measured by cutoff minus one month, with maximum age three months at cutoff; publication/revision vintages are unavailable.',
    'macro_path': 'Hold the last eligible measured value across the saved forecast horizon; never read supplied future macro values into this baseline.',
    'adjustment': 'Add the supplied delta to each inclusive selected future measured-month value; units are index points, percentage points or days. Do not multiply percentage values.',
    'scope': 'Freeze the selected original test rows and their monthly commercial assignments. A global macro change on a commercial subset is scoped sensitivity.',
    'response': 'B1 consumes historical demand and lifecycle information, not macro features. Its exact saved point and rounded forecasts therefore remain unchanged for every permitted macro adjustment.',
    'interpretation': 'Sensitivity assumptions are not causal interventions or guaranteed business outcomes. Numeric bounds are fixed input guardrails, not calibrated economic limits.',
    'ranges': 'Unavailable: no validated future joint sample paths. No marginal quantiles are summed or propagated.',
    'immutability': 'Only planning.sqlite and separate scenario bundles are written. Original runs, scoring populations, submissions and active pointers remain unchanged.',
}


def model_policy(leaves):
    models = set(leaves.model_id)
    if len(models) != 1 or not models.issubset({'B1', 'B2'}):
        raise ValueError('Scenario inference supports only saved B1 or B2 forecasts')
    model = next(iter(models))
    if model == 'B1':
        return POLICY
    return {**POLICY, 'version': 2, 'supported_model': model,
            'inference': 'frozen_saved_B2_identity_under_macro_changes',
            'response': POLICY['response'].replace('B1', 'B2')}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ScenarioScope(BaseModel):
    model_config = ConfigDict(extra='forbid')
    family: list[str] = Field(default_factory=list, max_length=100)
    sku: list[str] = Field(default_factory=list, max_length=100)
    region: list[str] = Field(default_factory=list, max_length=100)
    channel: list[str] = Field(default_factory=list, max_length=100)
    customer: list[str] = Field(default_factory=list, max_length=100)

    @field_validator('*')
    @classmethod
    def normalize(cls, values):
        if any(not value.strip() or len(value) > 256 for value in values):
            raise ValueError('Scope values must be nonempty and at most 256 characters')
        return sorted(set(value.strip() for value in values))


class MacroAdjustment(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    indicator: str
    start_month: str = Field(pattern=r'^\d{4}-(0[1-9]|1[0-2])$')
    end_month: str = Field(pattern=r'^\d{4}-(0[1-9]|1[0-2])$')
    delta: float
    unit: Literal['index_points', 'percentage_points', 'days']

    @model_validator(mode='after')
    def validate_adjustment(self):
        if self.indicator not in INDICATORS:
            raise ValueError('Unknown macro indicator')
        unit, low, high, _, _ = INDICATORS[self.indicator]
        if self.unit != unit or not low <= self.delta <= high:
            raise ValueError(f'{self.indicator} requires {unit} and delta between {low:g} and {high:g}')
        if self.start_month.startswith('0000') or self.end_month.startswith('0000'):
            raise ValueError('Adjustment months need a positive calendar year')
        if self.start_month > self.end_month:
            raise ValueError('Adjustment start must not follow its end')
        return self


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    base_run_id: str = Field(pattern=r'^[a-zA-Z0-9_-]+$', max_length=128)
    name: str = Field(min_length=1, max_length=120)
    scope: ScenarioScope = Field(default_factory=ScenarioScope)
    adjustments: list[MacroAdjustment] = Field(min_length=1, max_length=8)

    @field_validator('name')
    @classmethod
    def name_not_blank(cls, value):
        if not value.strip():
            raise ValueError('Scenario name cannot be blank')
        return value.strip()

    @model_validator(mode='after')
    def unique_indicators(self):
        if len({item.indicator for item in self.adjustments}) != len(self.adjustments):
            raise ValueError('Use one inclusive adjustment window per indicator')
        self.adjustments.sort(key=lambda item: item.indicator)
        return self


def macro_baselines(source, parent):
    artifact = next((a for a in parent['artifacts'] if a['artifact_kind'] == 'macro_value'), None)
    if artifact is None:
        raise ValueError('Saved macro inputs are unavailable for this run')
    validate_artifacts(source, {'artifacts': [artifact]})
    macro = pd.read_parquet(source / artifact['relative_path'])
    if 'run_id' not in macro or not macro.run_id.eq(parent['run_id']).all():
        raise ValueError('Macro inputs contain another run')
    if macro.duplicated(['month', 'indicator']).any():
        raise ValueError('Macro inputs must have unique indicator/month keys')
    cutoff = pd.Timestamp(parent['cutoff_month'])
    prefix = macro.loc[macro.month.le(cutoff - pd.DateOffset(months=1)) & macro.quality_state.eq('observed')]
    result = []
    for name, (unit, low, high, value_low, value_high) in INDICATORS.items():
        known = prefix.loc[prefix.indicator.eq(name) & prefix.clean_value.notna()].sort_values('month')
        latest = known.iloc[-1] if len(known) else None
        age = ((cutoff.year - latest.month.year) * 12 + cutoff.month - latest.month.month) if latest is not None else None
        expected_unit = 'percent' if unit == 'percentage_points' else 'days' if unit == 'days' else 'index'
        available = (latest is not None and age <= 3 and latest.unit == expected_unit
                     and np.isfinite(latest.clean_value) and value_low <= latest.clean_value <= value_high)
        result.append({'indicator': name, 'unit': unit, 'delta_min': low, 'delta_max': high,
            'value_min': value_low, 'value_max': value_high, 'available': bool(available),
            'baseline_value': float(latest.clean_value) if available else None,
            'source_month': latest.month.strftime('%Y-%m') if latest is not None else None, 'age_months': age,
            'reason': None if available else 'No recent observed value with a supported unit and range'})
    return result, artifact['sha256']


def scenario_options(output, run_id):
    source, parent = resolve_run(output, run_id)
    leaves, _ = load_leaves(source, parent)
    policy = model_policy(leaves)
    indicators, _ = macro_baselines(source, parent)
    return {'run_id': parent['run_id'], 'forecast_start': leaves.month.min().strftime('%Y-%m'),
        'forecast_end': leaves.month.max().strftime('%Y-%m'), 'indicators': indicators, 'policy': policy,
        'model_id': policy['supported_model'], 'macro_response': 'none', 'intervals': None}


def prepare_scenario(output, request):
    source, parent = resolve_run(output, request.base_run_id)
    leaves, consumed = load_leaves(source, parent)
    policy = model_policy(leaves)
    first, last = leaves.month.min().strftime('%Y-%m'), leaves.month.max().strftime('%Y-%m')
    selected = filter_stockouts(leaves, request.scope).copy()
    if selected.empty:
        raise ValueError('No forecast rows match the scenario scope')
    indicators, consumed['macro_value'] = macro_baselines(source, parent)
    adjustments = {item.indicator: item for item in request.adjustments}
    for item in request.adjustments:
        if not first <= item.start_month <= item.end_month <= last:
            raise ValueError(f'Adjustment months must be within {first} through {last}')
    paths = []
    for indicator in indicators:
        adjustment = adjustments.get(indicator['indicator'])
        if adjustment and not indicator['available']:
            raise ValueError(f"Cannot adjust {indicator['indicator']}: {indicator['reason']}")
        for target in pd.date_range(first, last, freq='MS'):
            month = target.strftime('%Y-%m')
            delta = adjustment.delta if adjustment and adjustment.start_month <= month <= adjustment.end_month else 0.
            baseline = indicator['baseline_value']
            value = baseline + delta if baseline is not None else None
            if value is not None and not indicator['value_min'] <= value <= indicator['value_max']:
                raise ValueError(f"Adjusted {indicator['indicator']} value at {month} exceeds its input bounds")
            paths.append({'month': target, 'indicator': indicator['indicator'], 'unit': indicator['unit'],
                'baseline_value': baseline, 'delta': delta, 'scenario_value': value,
                'source_month': indicator['source_month'], 'available': indicator['available']})
    inputs = request.model_dump()
    identity = {key: value for key, value in inputs.items() if key != 'name'}
    evidence = {'source_manifest_sha256': file_hash(source / 'manifest.json'), 'source_artifact_hashes': consumed,
                'policy_sha256': sha256(canonical(policy).encode()).hexdigest(), 'implementation_sha256': file_hash(Path(__file__))}
    fingerprint = sha256(canonical({'inputs': identity, 'evidence': evidence}).encode()).hexdigest()
    return source, parent, selected, pd.DataFrame(paths), evidence, fingerprint


def build_scenario(output, scenario_id, request, expected_fingerprint):
    _, parent, rows, macro, evidence, fingerprint = prepare_scenario(output, request)
    policy = model_policy(rows)
    if fingerprint != expected_fingerprint:
        raise ValueError('Scenario source or policy changed after the request was saved')
    result = rows.rename(columns={'point': 'baseline_point', 'forecast_integer': 'baseline_integer'}).copy()
    result['scenario_point'] = result.baseline_point
    result['scenario_integer'] = result.baseline_integer
    result['point_delta'] = 0.
    result['scenario_revenue_estimate_usd'] = result.revenue_estimate_usd
    result['response_basis'] = policy['supported_model'] + '_has_no_macro_inputs'
    result['scenario_id'] = scenario_id
    summary = {'scenario_id': scenario_id, 'run_id': parent['run_id'], 'name': request.name,
        'fingerprint': fingerprint, 'scope': request.scope.model_dump(), 'row_count': len(result),
        'baseline_point_units': finite_sum(result.baseline_point), 'scenario_point_units': finite_sum(result.scenario_point),
        'baseline_export_units': sum(int(v) for v in result.baseline_integer),
        'scenario_export_units': sum(int(v) for v in result.scenario_integer), 'point_delta': 0.,
        'estimated_revenue_usd': finite_sum(result.revenue_estimate_usd) if result.revenue_estimate_usd.notna().all() else None,
        'model_id': policy['supported_model'], 'macro_response': 'none', 'intervals': None,
        'explanation': policy['response'], 'interpretation': policy['interpretation'], 'policy': policy}
    root = Path(output).resolve() / 'scenarios'
    stage, final = root / ('.staging_' + scenario_id), root / scenario_id
    stage.mkdir(parents=True, exist_ok=False)
    written = []
    for name, frame in [('scenario_forecast', result), ('scenario_macro', macro)]:
        target = stage / (name + '.parquet')
        frame.to_parquet(target, index=False)
        written.append({'artifact_kind': name, 'relative_path': target.name, 'sha256': file_hash(target), 'row_count': len(frame)})
    for name, value in [('summary', summary), ('assumptions', request.model_dump())]:
        target = stage / (name + '.json')
        write_json(target, value)
        written.append({'artifact_kind': name, 'relative_path': target.name, 'sha256': file_hash(target)})
    manifest = {'schema_version': 1, 'scenario_id': scenario_id, 'base_run_id': parent['run_id'],
        'fingerprint': fingerprint, **evidence, 'implementation_sha256': file_hash(Path(__file__)), 'artifacts': written}
    write_json(stage / 'manifest.json', manifest)
    validate_artifacts(stage, manifest)
    stage.rename(final)
    return file_hash(final / 'manifest.json')


class ScenarioService:
    """One worker and process lock; short SQLite transactions never run inference."""
    def __init__(self, output):
        self.output = Path(output).resolve()
        self.database = self.output / 'planning.sqlite'
        self._mutex = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._lockfile = None

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.database, timeout=30)
        try:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            with db:
                yield db
        finally:
            db.close()

    def start(self):
        with self._mutex:
            if self._thread is not None:
                return
            self.output.mkdir(parents=True, exist_ok=True)
            lock = (self.output / 'planning-worker.lock').open('a+b')
            if lock.tell() == 0:
                lock.write(b'0'); lock.flush()
            lock.seek(0)
            try:
                import os
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (OSError, BlockingIOError) as error:
                lock.close()
                raise ValueError('Another local planning worker owns this output directory') from error
            self._lockfile = lock
            try:
                with self.connection() as db:
                    db.execute('''CREATE TABLE IF NOT EXISTS scenario_job (
                        scenario_id TEXT PRIMARY KEY, base_run_id TEXT NOT NULL, name TEXT NOT NULL,
                        status TEXT NOT NULL CHECK(status IN ('queued','running','complete','failed','interrupted')),
                        request_json TEXT NOT NULL, fingerprint TEXT NOT NULL, created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL, retry_of TEXT REFERENCES scenario_job(scenario_id),
                        output_sha256 TEXT, error TEXT)''')
                    db.execute('CREATE INDEX IF NOT EXISTS scenario_fingerprint ON scenario_job(fingerprint, status)')
                    db.execute('''CREATE TABLE IF NOT EXISTS scenario_adjustment (
                        scenario_id TEXT REFERENCES scenario_job(scenario_id), adjustment_index INTEGER,
                        indicator TEXT NOT NULL, start_month TEXT NOT NULL, end_month TEXT NOT NULL,
                        delta REAL NOT NULL, unit TEXT NOT NULL, PRIMARY KEY(scenario_id, adjustment_index))''')
                    db.execute("UPDATE scenario_job SET status='interrupted', error=?, updated_at=? WHERE status='running'",
                               ('Worker stopped before completion; retry creates a new job.', utc_now()))
                self._stop.clear()
                self._thread = threading.Thread(target=self._worker, name='celeris-scenarios', daemon=True)
                self._thread.start()
            except Exception:
                lock.close(); self._lockfile = None
                raise

    def close(self):
        with self._mutex:
            if self._thread is None:
                return
            self._stop.set(); self._wake.set()
            self._thread.join()
            self._thread = None
            self._lockfile.close(); self._lockfile = None

    def submit(self, request, retry_of=None):
        *_, fingerprint = prepare_scenario(self.output, request)
        self.start()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            if retry_of:
                previous = db.execute('SELECT * FROM scenario_job WHERE scenario_id=?', [retry_of]).fetchone()
                if previous is None or previous['status'] not in {'failed', 'interrupted'}:
                    raise ValueError('Only a failed or interrupted scenario can be retried')
                if previous['fingerprint'] != fingerprint:
                    raise ValueError('Retry source or policy differs from the original request')
            else:
                existing = db.execute("SELECT * FROM scenario_job WHERE fingerprint=? AND status IN ('queued','running','complete') ORDER BY created_at LIMIT 1", [fingerprint]).fetchone()
                if existing is not None:
                    job = self._record(existing)
                    if job['status'] == 'complete':
                        self.result(job['scenario_id'])
                    return job | {'reused': True}
            scenario_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
            now = utc_now()
            db.execute('''INSERT INTO scenario_job(scenario_id,base_run_id,name,status,request_json,fingerprint,created_at,updated_at,retry_of)
                          VALUES (?,?,?,'queued',?,?,?,?,?)''', [scenario_id, request.base_run_id, request.name,
                          canonical(request.model_dump()), fingerprint, now, now, retry_of])
            db.executemany('INSERT INTO scenario_adjustment VALUES (?,?,?,?,?,?,?)',
                [(scenario_id, i, a.indicator, a.start_month, a.end_month, a.delta, a.unit) for i, a in enumerate(request.adjustments)])
        self._wake.set()
        return self.get(scenario_id) | {'reused': False}

    @staticmethod
    def _record(row):
        value = dict(row)
        value['request'] = json.loads(value.pop('request_json'))
        value['run_id'] = value['base_run_id']
        value['cacheable'] = False
        return value

    def get(self, scenario_id):
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', scenario_id):
            raise ValueError('Invalid scenario ID')
        if not self.database.is_file():
            raise FileNotFoundError('Unknown scenario')
        with self.connection() as db:
            row = db.execute('SELECT * FROM scenario_job WHERE scenario_id=?', [scenario_id]).fetchone()
        if row is None:
            raise FileNotFoundError('Unknown scenario')
        return self._record(row)

    def list(self, run_id, limit=20):
        if not self.database.is_file():
            return []
        with self.connection() as db:
            rows = db.execute('SELECT * FROM scenario_job WHERE base_run_id=? ORDER BY created_at DESC,scenario_id DESC LIMIT ?', [run_id, limit]).fetchall()
        return [self._record(row) for row in rows]

    def retry(self, scenario_id):
        job = self.get(scenario_id)
        return self.submit(ScenarioRequest.model_validate(job['request']), retry_of=scenario_id)

    def result(self, scenario_id):
        job = self.get(scenario_id)
        if job['status'] != 'complete':
            raise ValueError('Scenario result is not complete')
        path = self.output / 'scenarios' / scenario_id
        if file_hash(path / 'manifest.json') != job['output_sha256']:
            raise ValueError('Scenario manifest integrity failure')
        info = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
        registered = {a['artifact_kind']: a for a in info.get('artifacts', [])}
        required = {'scenario_forecast': 'parquet', 'scenario_macro': 'parquet', 'summary': 'json', 'assumptions': 'json'}
        if (set(registered) != set(required) or len(info['artifacts']) != len(required)
                or any(registered[name]['relative_path'] != name + '.' + extension for name, extension in required.items())):
            raise ValueError('Scenario artifact registration mismatch')
        source, parent = resolve_run(self.output, job['base_run_id'])
        if (info.get('scenario_id') != scenario_id or info.get('base_run_id') != job['base_run_id']
                or info.get('fingerprint') != job['fingerprint']
                or info.get('source_manifest_sha256') != file_hash(source / 'manifest.json')):
            raise ValueError('Scenario source lineage mismatch')
        hashes = {a['artifact_kind']: a['sha256'] for a in parent['artifacts']}
        if set(info.get('source_artifact_hashes', {})) != {'forecast', 'test_key', 'macro_value'} or any(
                hashes.get(name) != digest for name, digest in info['source_artifact_hashes'].items()):
            raise ValueError('Scenario source artifact lineage mismatch')
        validate_artifacts(source, {'artifacts': [a for a in parent['artifacts'] if a['artifact_kind'] in info['source_artifact_hashes']]})
        validate_artifacts(path, info)
        return job, path, info

    def _worker(self):
        while not self._stop.is_set():
            with self.connection() as db:
                db.execute('BEGIN IMMEDIATE')
                row = db.execute("SELECT * FROM scenario_job WHERE status='queued' ORDER BY created_at,scenario_id LIMIT 1").fetchone()
                if row is not None:
                    db.execute("UPDATE scenario_job SET status='running', updated_at=? WHERE scenario_id=?", [utc_now(), row['scenario_id']])
            if row is None:
                self._wake.wait(1); self._wake.clear()
                continue
            try:
                digest = build_scenario(self.output, row['scenario_id'], ScenarioRequest.model_validate_json(row['request_json']), row['fingerprint'])
                status, error = 'complete', None
            except Exception as failure:
                digest, status, error = None, 'failed', str(failure)
            with self.connection() as db:
                db.execute('UPDATE scenario_job SET status=?,output_sha256=?,error=?,updated_at=? WHERE scenario_id=?',
                           [status, digest, error, utc_now(), row['scenario_id']])


def scenario_package(service, scenario_id):
    from io import BytesIO
    from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

    job, path, manifest = service.result(scenario_id)
    files, metadata_files = {}, {}
    for name in ['scenario_forecast', 'scenario_macro']:
        frame = pd.read_parquet(path / (name + '.parquet'))
        for column in frame:
            if pd.api.types.is_datetime64_any_dtype(frame[column]):
                frame[column] = frame[column].dt.strftime('%Y-%m')
        csv = frame.to_csv(index=False, lineterminator='\n').encode('utf-8')
        files[name + '.csv'] = csv
        metadata_files[name + '.csv'] = {'row_count': len(frame), 'columns': list(frame), 'sha256': sha256(csv).hexdigest()}
    summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
    metadata = {'run_id': job['base_run_id'], 'scenario_id': scenario_id, 'scope': 'frozen_scenario',
        'assumptions': job['request'], 'summary': summary, 'files': metadata_files,
        'manifest_sha256': job['output_sha256'], 'source_manifest_sha256': manifest['source_manifest_sha256'],
        'source_artifact_hashes': manifest['source_artifact_hashes'], 'fingerprint': job['fingerprint'],
        'scope_note': 'All rows in the saved scenario scope, independent of current filters, viewport and pagination. Scenario output is not an official submission.',
        'missing_values': 'Blank CSV fields; observed numeric zero remains zero.'}
    files['metadata.json'] = (json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    files['assumptions.json'] = (path / 'assumptions.json').read_bytes()
    buffer = BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, data)
    return metadata, buffer.getvalue()
