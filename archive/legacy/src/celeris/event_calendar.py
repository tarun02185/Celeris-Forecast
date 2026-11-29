"""Forecast event exposure and announcement availability; no fitted effects."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS
from .diagnostics import records
from .launch import audit_order
from .reconciliation import load_leaves
from .stockouts import filter_stockouts
from .storage import file_hash, resolve_run, validate_artifacts, write_json
from .uncertainty import PREDICTION_COLUMNS, validate_predictions

KEY = ['month', 'sku_id', 'region']
MEMBERS = [*KEY, 'family', 'channel', 'customer_name', 'fallback_reason']
EVENT_COLUMNS = ['event_id', 'event_type', 'description', 'start_date', 'end_date', 'scope_json', 'known_from']
POLICY = {
    'version': 1,
    'purpose': 'Scoped supplied-calendar evidence and knowledge-availability audit; no event effect fitted or applied.',
    'origins': ['2022-12', '2023-08', 'forecast'],
    'availability': 'Known only with an explicit known_from timestamp before the first day after the issue month. Missing announcement dates remain unknown; event start is not announcement time.',
    'scope': 'Use saved origin-known development assignments and exact saved future test assignments. Every scope field is a conjunction; list values are alternatives within a field.',
    'overlap': 'Inclusive day overlap divided by target-month days. Open-ended events are clipped to the saved forecast horizon, without inventing an end date.',
    'counts': 'Event-month-leaf matches may overlap. Distinct exposed forecast rows are deduplicated across events. Neither count is a demand effect.',
    'lifecycle': 'Retain event context on inactive leaves but exclude those matches from potential model input. Forecast lifecycle zeros remain unchanged.',
    'model': 'Known-at-origin exposure is only an input-availability check, not evidence of a learned or causal demand response. Event effects remain unavailable for every row.',
    'boundaries': 'Read saved forecast leaves, assignments and lifecycle basis. No historical demand, finalized backtest actuals, scoring masks or locked evaluation targets are read.',
}
POLICY_HASH = sha256(json.dumps(POLICY, sort_keys=True).encode()).hexdigest()
REQUIRED = {'business_event', 'forecast', 'test_key', 'backtest_prediction'}
BUNDLE_FILES = {'calendar_events': 'calendar_events.parquet', 'calendar_matches': 'calendar_matches.parquet',
                'calendar_population': 'calendar_population.parquet', 'summary': 'summary.json', 'policy': 'policy.json'}


def calendar_matches(population, events, origin):
    """One row per matching event/forecast leaf; overlapping events never join points."""
    origin = pd.Timestamp(origin)
    if origin.day != 1 or origin != origin.normalize():
        raise ValueError('Event issue origin must be a month start')
    if not set(MEMBERS).issubset(population) or population.empty or population.duplicated(KEY).any():
        raise ValueError('Event calendar requires unique nonempty saved forecast leaves')
    if (population[KEY].isna().any().any() or not pd.api.types.is_datetime64_ns_dtype(population.month.dtype)
            or not population.month.eq(population.month.dt.to_period('M').dt.to_timestamp()).all()
            or population.month.le(origin).any() or population.month.gt(origin + pd.DateOffset(months=19)).any()):
        raise ValueError('Event calendar requires the saved 19-month future window')
    if (not set(EVENT_COLUMNS).issubset(events) or events.event_id.duplicated().any()
            or not events.event_id.map(lambda v: isinstance(v, str) and bool(v.strip())).all()):
        raise ValueError('Event calendar requires unique event identities and availability metadata')
    saved = events[EVENT_COLUMNS].copy()
    for column in ['start_date', 'end_date', 'known_from']:
        try:
            saved[column] = pd.to_datetime(saved[column], errors='raise')
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid event dates') from error
        if not pd.api.types.is_datetime64_ns_dtype(saved[column].dtype):
            raise ValueError('Event dates must be timezone-naive timestamps')
    if saved.start_date.isna().any() or saved.end_date.lt(saved.start_date).any():
        raise ValueError('Invalid event date range')
    saved['knowledge_status'] = 'unknown_announcement'
    known = saved.known_from.notna()
    saved.loc[known, 'knowledge_status'] = 'announced_after_origin'
    saved.loc[known & saved.known_from.lt(origin + pd.offsets.MonthBegin(1)), 'knowledge_status'] = 'known_at_origin'
    parts = []
    for event in saved.itertuples():
        try:
            scope = json.loads(event.scope_json)
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid event scope JSON') from error
        if not isinstance(scope, dict) or set(scope) - {'sku_id', 'family', 'region', 'channel', 'customer_name'}:
            raise ValueError('Unsupported event scope fields')
        end = event.end_date if pd.notna(event.end_date) else population.month.max() + pd.offsets.MonthEnd(0)
        mask = population.month.le(end) & (population.month + pd.offsets.MonthEnd(0)).ge(event.start_date)
        for field, value in scope.items():
            values = value if isinstance(value, list) else [value]
            if not values or not all(isinstance(v, str) and v.strip() for v in values):
                raise ValueError('Event scope values must be nonempty strings')
            mask &= population[field].isin(values)
        rows = population.loc[mask, MEMBERS].copy()
        if rows.empty:
            continue
        start_overlap = rows.month.clip(lower=event.start_date)
        end_overlap = (rows.month + pd.offsets.MonthEnd(0)).clip(upper=end)
        # Calendar dates, rather than times within the day, define coverage.
        rows['overlap_days'] = (end_overlap.dt.normalize() - start_overlap.dt.normalize()).dt.days + 1
        rows['overlap_fraction'] = rows.overlap_days / rows.month.dt.days_in_month
        rows['event_id'] = event.event_id
        rows['knowledge_status'] = event.knowledge_status
        rows['inactive_lifecycle'] = rows.fallback_reason.eq('inactive_lifecycle')
        rows['potential_input_available'] = rows.knowledge_status.eq('known_at_origin') & ~rows.inactive_lifecycle
        parts.append(rows)
    columns = MEMBERS + ['overlap_days', 'overlap_fraction', 'event_id', 'knowledge_status', 'inactive_lifecycle', 'potential_input_available']
    matches = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    return saved.sort_values('event_id').reset_index(drop=True), matches.sort_values(['event_id', *KEY]).reset_index(drop=True)


def build_event_calendar(output, run_id=None):
    source, parent = resolve_run(output, run_id)
    artifacts = {a['artifact_kind']: a for a in parent['artifacts']}
    if not REQUIRED.issubset(artifacts):
        raise ValueError('Event calendar requires saved events, forecasts, test keys and development predictions')
    validate_artifacts(source, {'artifacts': [artifacts[name] for name in REQUIRED]})
    events = pd.read_parquet(source / artifacts['business_event']['relative_path'], columns=EVENT_COLUMNS)
    # Project columns at the storage boundary: finalized actuals/masks never load.
    predictions = pd.read_parquet(source / artifacts['backtest_prediction']['relative_path'], columns=PREDICTION_COLUMNS)
    validate_predictions(predictions)
    if 'B1' not in set(predictions.model_id):
        raise ValueError('Event calendar requires the original B1 development population')
    leaves, _ = load_leaves(source, parent)
    current_model = set(leaves.model_id)
    frozen_b2 = (current_model == {'B2'} and parent.get('checkpoint') == 'frozen_point_refit'
                 and parent.get('selected_model') == 'B2')
    if current_model != {'B1'} and not frozen_b2:
        raise ValueError('Event calendar requires saved B1 or frozen B2 forecast leaves')
    populations = [(value, pd.Timestamp(value), predictions.loc[
        predictions.model_id.eq('B1') & predictions.origin_month.eq(pd.Timestamp(value))].rename(columns={'target_month': 'month'})[MEMBERS])
        for value in DEVELOPMENT_ORIGINS]
    populations.append(('forecast', pd.Timestamp(parent['cutoff_month']), leaves[MEMBERS]))
    registers, matched, members, folds = [], [], [], []
    for label, origin, population in populations:
        register, matches = calendar_matches(population, events, origin)
        registers.append(register.assign(population=label, origin_month=origin))
        matched.append(matches.assign(population=label))
        members.append(population.assign(population=label))
        folds.append({'population': label, 'origin_month': origin, 'forecast_rows': len(population),
            'supplied_events': len(register), 'matching_events': matches.event_id.nunique(), 'event_leaf_matches': len(matches),
            'distinct_exposed_leaves': len(matches[KEY].drop_duplicates()),
            'potential_input_matches': int(matches.potential_input_available.sum()),
            'effect_status': 'not_fitted_or_applied'})
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
    root = Path(output).resolve() / 'event_calendars' / parent['run_id']
    stage, final = root / ('.staging_' + identifier), root / identifier
    stage.mkdir(parents=True, exist_ok=False)
    for name, frames in [('calendar_events', registers), ('calendar_matches', matched), ('calendar_population', members)]:
        pd.concat(frames, ignore_index=True).to_parquet(stage / BUNDLE_FILES[name], index=False)
    summary = {'source_run_id': parent['run_id'], 'policy': POLICY, 'folds': records(pd.DataFrame(folds)),
        'forecast_model': next(iter(current_model)), 'development_population_model': 'B1',
        'effect_status': 'not_fitted_or_applied', 'limitations': [
            'The supplied calendar has no demonstrated historical announcement vintage when known_from is missing.',
            'Future test-row commercial assignments are supplied assumptions; development assignments remain origin-known.',
            'Exposure is calendar context, not a demand adjustment or a causal explanation.']}
    write_json(stage / 'summary.json', summary)
    write_json(stage / 'policy.json', POLICY)
    info = {'schema_version': 1, 'event_calendar_id': identifier, 'source_run_id': parent['run_id'],
        'source_manifest_sha256': file_hash(source / 'manifest.json'), 'policy_sha256': POLICY_HASH,
        'source_artifact_hashes': {name: artifacts[name]['sha256'] for name in sorted(REQUIRED)},
        'implementation_sha256': file_hash(Path(__file__)),
        'artifacts': [{'artifact_kind': name, 'relative_path': filename, 'sha256': file_hash(stage / filename)}
                      for name, filename in BUNDLE_FILES.items()]}
    write_json(stage / 'manifest.json', info)
    validate_artifacts(stage, info)
    stage.rename(final)
    return final


def resolve_event_calendar(output, source, parent, calendar_id=None):
    root = Path(output).resolve() / 'event_calendars' / parent['run_id']
    if calendar_id is not None and not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', calendar_id):
        raise ValueError('Invalid event calendar ID')
    choices = sorted((p for p in root.glob('*') if p.is_dir() and not p.name.startswith('.') and (p / 'manifest.json').is_file()), key=audit_order)
    bundle = root / calendar_id if calendar_id else choices[-1] if choices else None
    if bundle is None or not (bundle / 'manifest.json').is_file():
        raise FileNotFoundError('No saved event calendar. Run celeris event-calendar first.')
    info = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
    hashes = {a['artifact_kind']: a['sha256'] for a in parent['artifacts']}
    if (info.get('schema_version') != 1 or info.get('event_calendar_id') != bundle.name
            or info.get('source_run_id') != parent['run_id'] or info.get('policy_sha256') != POLICY_HASH
            or info.get('source_manifest_sha256') != file_hash(source / 'manifest.json')
            or set(info.get('source_artifact_hashes', {})) != REQUIRED
            or any(hashes.get(k) != v for k, v in info['source_artifact_hashes'].items())):
        raise ValueError('Event calendar source lineage or policy mismatch')
    entries = info.get('artifacts', [])
    if len(entries) != len(BUNDLE_FILES) or {a['artifact_kind']: a['relative_path'] for a in entries} != BUNDLE_FILES:
        raise ValueError('Event calendar artifact registration mismatch')
    validate_artifacts(source, {'artifacts': [a for a in parent['artifacts'] if a['artifact_kind'] in REQUIRED]})
    validate_artifacts(bundle, info)
    if json.loads((bundle / 'policy.json').read_text(encoding='utf-8')) != POLICY:
        raise ValueError('Event calendar content policy mismatch')
    return bundle, info


def calendar_selection(bundle, filters, population='forecast'):
    if population not in POLICY['origins']:
        raise ValueError('Unsupported event calendar population')
    events = pd.read_parquet(bundle / 'calendar_events.parquet').loc[lambda f: f.population.eq(population)]
    matches = pd.read_parquet(bundle / 'calendar_matches.parquet').loc[lambda f: f.population.eq(population)]
    leaves = pd.read_parquet(bundle / 'calendar_population.parquet').loc[lambda f: f.population.eq(population)]
    matches, leaves = filter_stockouts(matches, filters), filter_stockouts(leaves, filters)
    counts = matches.groupby('event_id', sort=True).agg(matched_rows=('sku_id', 'size'),
        inactive_rows=('inactive_lifecycle', 'sum'), potential_input_rows=('potential_input_available', 'sum'),
        first_matched_month=('month', 'min'), last_matched_month=('month', 'max')).reset_index()
    events = events.merge(counts, on='event_id', validate='one_to_one').sort_values(['start_date', 'event_id'])
    summary = {'forecast_rows': len(leaves), 'matching_events': len(events), 'event_leaf_matches': len(matches),
        'distinct_exposed_leaves': len(matches[KEY].drop_duplicates()),
        'unknown_announcement_events': int(events.knowledge_status.eq('unknown_announcement').sum()),
        'known_at_origin_events': int(events.knowledge_status.eq('known_at_origin').sum()),
        'potential_input_matches': int(matches.potential_input_available.sum()), 'effects_applied': False}
    return events, matches, summary


def event_calendar_package(bundle, info, filters, population):
    events, matches, summary = calendar_selection(bundle, filters, population)
    files = {name + '.csv': frame.to_csv(index=False, lineterminator='\n', date_format='%Y-%m-%dT%H:%M:%S.%f').encode('utf-8')
             for name, frame in [('events', events), ('event_matches', matches)]}
    metadata = {'run_id': info['source_run_id'], 'event_calendar_id': info['event_calendar_id'],
        'manifest_sha256': file_hash(bundle / 'manifest.json'), 'source_artifact_hashes': info['source_artifact_hashes'],
        'source_manifest_sha256': info['source_manifest_sha256'], 'policy': POLICY,
        'population': population, 'filters': filters.model_dump(), 'summary': summary,
        'pagination': 'All matching events and event-leaf rows; visible pages and timeline viewports are ignored.',
        'files': {name: {'sha256': sha256(value).hexdigest()} for name, value in files.items()}}
    stream = BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_DEFLATED) as archive:
        for name, content in [*files.items(), ('metadata.json', json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False))]:
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, content)
    return stream.getvalue()
