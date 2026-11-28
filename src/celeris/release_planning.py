"""Portable selected terminal jobs; never copy or restart a live SQLite queue."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from .scenarios import ScenarioRequest, canonical


SNAPSHOT_NAME = 'outputs/planning_snapshot.json'
JOB_COLUMNS = ('scenario_id', 'base_run_id', 'name', 'status', 'request_json', 'fingerprint',
               'created_at', 'updated_at', 'retry_of', 'output_sha256', 'error')
ADJUSTMENT_COLUMNS = ('scenario_id', 'adjustment_index', 'indicator', 'start_month', 'end_month', 'delta', 'unit')


def snapshot_jobs(output, selected):
    """One read transaction includes committed WAL records without source writes."""
    path = Path(output).resolve() / 'planning.sqlite'
    if path.is_symlink() or not path.is_file():
        raise ValueError('Selected scenarios require an ordinary planning database')
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        pending, jobs, adjustments = list(selected), {}, []
        while pending:
            scenario_id = pending.pop()
            if scenario_id in jobs:
                continue
            if not isinstance(scenario_id, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', scenario_id):
                raise ValueError('Invalid scenario identity in planning history')
            row = db.execute('SELECT * FROM scenario_job WHERE scenario_id=?', [scenario_id]).fetchone()
            if row is None:
                raise ValueError('Selected scenario or retry ancestor is missing')
            jobs[scenario_id] = dict(row)
            adjustments.extend(dict(a) for a in db.execute(
                'SELECT * FROM scenario_adjustment WHERE scenario_id=? ORDER BY adjustment_index', [scenario_id]))
            if row['retry_of']:
                pending.append(row['retry_of'])
        return {'schema_version': 1, 'jobs': [jobs[key] for key in sorted(jobs)],
                'adjustments': sorted(adjustments, key=lambda a: (a['scenario_id'], a['adjustment_index']))}
    finally:
        db.close()


def verify_jobs(snapshot, selected, run_id, read):
    """Match terminal jobs, frozen requests and artifact lineage; never rerun inference."""
    if set(snapshot) != {'schema_version', 'jobs', 'adjustments'} or snapshot['schema_version'] != 1:
        raise ValueError('Invalid planning snapshot schema')
    jobs = {}
    for job in snapshot['jobs']:
        if (set(job) != set(JOB_COLUMNS) or not isinstance(job['scenario_id'], str)
                or not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', job['scenario_id'])
                or job['scenario_id'] in jobs or job['base_run_id'] != run_id):
            raise ValueError('Invalid or duplicate planning job identity')
        request = ScenarioRequest.model_validate_json(job['request_json'])
        if request.base_run_id != run_id or request.name != job['name']:
            raise ValueError('Planning request identity mismatch')
        if job['scenario_id'] in selected:
            if job['status'] != 'complete' or job['error'] is not None:
                raise ValueError('Only completed selected scenario jobs can be packaged')
            prefix = f"outputs/scenarios/{job['scenario_id']}"
            raw_manifest = read(f'{prefix}/manifest.json')
            manifest = json.loads(raw_manifest)
            assumptions = json.loads(read(f'{prefix}/assumptions.json'))
            summary = json.loads(read(f'{prefix}/summary.json'))
            evidence = {field: manifest[field] for field in ['source_manifest_sha256', 'source_artifact_hashes',
                                                           'policy_sha256', 'implementation_sha256']}
            inputs = {key: value for key, value in request.model_dump().items() if key != 'name'}
            fingerprint = sha256(canonical({'inputs': inputs, 'evidence': evidence}).encode()).hexdigest()
            if (sha256(raw_manifest).hexdigest() != job['output_sha256']
                    or manifest.get('fingerprint') != job['fingerprint'] or fingerprint != job['fingerprint']
                    or assumptions != request.model_dump() or summary.get('fingerprint') != fingerprint
                    or summary.get('scenario_id') != job['scenario_id'] or summary.get('run_id') != run_id
                    or summary.get('name') != job['name']):
                raise ValueError('Planning job, request or result lineage mismatch')
        elif job['status'] not in {'failed', 'interrupted'} or job['output_sha256'] is not None:
            raise ValueError('Retry ancestors must be failed or interrupted without results')
        jobs[job['scenario_id']] = job
    reachable = set()
    for scenario_id in selected:
        seen = set()
        current = scenario_id
        while current is not None:
            if current in seen or current not in jobs:
                raise ValueError('Missing or cyclic planning retry history')
            seen.add(current)
            ancestor = jobs[current]
            if current != scenario_id and (ancestor['status'] not in {'failed', 'interrupted'}
                    or ancestor['fingerprint'] != jobs[scenario_id]['fingerprint']):
                raise ValueError('Planning retry lineage mismatch')
            current = ancestor['retry_of']
        reachable.update(seen)
    if reachable != set(jobs):
        raise ValueError('Unselected planning jobs in snapshot')
    expected = []
    for scenario_id, job in sorted(jobs.items()):
        request = ScenarioRequest.model_validate_json(job['request_json'])
        expected.extend(dict(zip(ADJUSTMENT_COLUMNS, [scenario_id, i, a.indicator, a.start_month,
                        a.end_month, a.delta, a.unit])) for i, a in enumerate(request.adjustments))
    if snapshot['adjustments'] != expected:
        raise ValueError('Planning adjustments disagree with frozen requests')
    return len(jobs)


def restore_jobs(snapshot, output):
    """Rebuild only validated terminal rows in the unpublished restore stage."""
    path = Path(output) / 'planning.sqlite'
    if path.exists():
        raise FileExistsError(path)
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('''CREATE TABLE scenario_job (
                scenario_id TEXT PRIMARY KEY, base_run_id TEXT NOT NULL, name TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('queued','running','complete','failed','interrupted')),
                request_json TEXT NOT NULL, fingerprint TEXT NOT NULL, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, retry_of TEXT REFERENCES scenario_job(scenario_id),
                output_sha256 TEXT, error TEXT)''')
            db.execute('CREATE INDEX scenario_fingerprint ON scenario_job(fingerprint, status)')
            db.execute('''CREATE TABLE scenario_adjustment (
                scenario_id TEXT REFERENCES scenario_job(scenario_id), adjustment_index INTEGER,
                indicator TEXT NOT NULL, start_month TEXT NOT NULL, end_month TEXT NOT NULL,
                delta REAL NOT NULL, unit TEXT NOT NULL, PRIMARY KEY(scenario_id, adjustment_index))''')
            db.execute('PRAGMA defer_foreign_keys=ON')
            db.executemany(f"INSERT INTO scenario_job VALUES ({','.join('?' for _ in JOB_COLUMNS)})",
                           [tuple(job[k] for k in JOB_COLUMNS) for job in snapshot['jobs']])
            db.executemany('INSERT INTO scenario_adjustment VALUES (?,?,?,?,?,?,?)',
                           [tuple(a[k] for k in ADJUSTMENT_COLUMNS) for a in snapshot['adjustments']])
    finally:
        db.close()
