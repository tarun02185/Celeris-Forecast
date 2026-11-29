"""Portable launch, integrity checking, inference and complete reproduction."""
import argparse
from datetime import datetime, timezone
import gc
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .contracts import KEY, PipelineConfig
from .forecast import submission, test_keys
from .storage import RunWriter, file_hash, resolve_run, validate_artifacts, write_json

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_HASH = '7a32aff920c94ed363280ed31c7236fe49ebc302978acbab830bfba82192c395'


def input_archive(value=None):
    path = Path(value) if value else ROOT / 'inputs/dataset.zip'
    if file_hash(path) != ARCHIVE_HASH:
        raise ValueError('Use the original supplied dataset ZIP; its SHA-256 differs')
    return path


def verify(root=ROOT):
    root = Path(root).resolve()
    manifest = json.loads((root / 'submission_manifest.json').read_text(encoding='utf-8'))
    for name, item in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing or unsafe payload: ' + name)
        if path.stat().st_size != item['bytes'] or file_hash(path) != item['sha256']:
            raise ValueError('Changed payload: ' + name)
    from .pipeline import validate_run
    result = validate_run(root / 'outputs')
    path, info = resolve_run(root / 'outputs')
    from .submission_models import compact_predictions, summary
    rows = pd.read_parquet(path / 'backtest_prediction.parquet').drop(columns='run_id')
    compact_predictions(rows)
    from .objective_models import load_objective_predictor
    model = load_objective_predictor(path, 'production_model')
    if model.spec['iterations'] != 130 or model.spec['contract']['objective'] != 'Tweedie:variance_power=1.5':
        raise ValueError('Final model recipe changed')
    comparison = root / 'outputs/comparisons/recent-average-final.csv'
    if comparison.is_file():
        from .forecast import validate_submission
        validate_submission(pd.read_csv(comparison, keep_default_na=False), pd.read_parquet(path / 'test_key.parquet'))
        provenance = json.loads((comparison.parent / 'provenance.json').read_text(encoding='utf-8'))
        if provenance['model_id'] != 'B2' or provenance['csv_sha256'] != file_hash(comparison):
            raise ValueError('Baseline final forecast provenance differs')
    return {**result, 'payload_files': len(manifest['files']), 'models': summary(rows)['pooled_metrics']}


def production_inputs(frames, work):
    from .production import ProductionExamples, CUTOFF
    builder = ProductionExamples(frames, {'origin': CUTOFF})
    history, master, snapshot = builder.at(CUTOFF)
    keys = test_keys(frames['test'], master, PipelineConfig())
    available = builder.features_at(CUTOFF).drop(columns='test_row_index')
    features = keys[KEY + ['test_row_index']].merge(available, on=KEY, how='left', validate='one_to_one')
    work.mkdir(parents=True, exist_ok=True)
    features.to_parquet(work / 'production_features.parquet', index=False)
    features = pd.read_parquet(work / 'production_features.parquet')
    return builder, history, master, keys, features, snapshot


def predict(archive, model_directory, destination):
    """Rebuild October-origin inputs and replay a saved model without fitting."""
    from .ingest import read_inputs
    from .objective_models import load_objective_predictor
    from .production import production_forecast
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    frames, _, _ = read_inputs(input_archive(archive))
    _, history, master, keys, features, _ = production_inputs(frames, destination / 'work')
    predictor = load_objective_predictor(Path(model_directory), 'production_model')
    forecast = production_forecast(predictor, features, history, master, keys)
    submission(forecast, keys).to_csv(destination / 'submission.csv', index=False, lineterminator='\n')
    return {'rows': len(forecast), 'csv_sha256': file_hash(destination / 'submission.csv')}


def reproduce(archive, destination, development_checkpoint=None):
    from .cleaning import clean_history, clean_master
    from .ingest import raw_records, read_inputs
    from .ledger import Ledger
    from .references import clean_events, clean_inventory, clean_macro, event_exposure, recover_targets
    from .prices import attach_forecast_prices, build_price_schedule
    from .objective_models import fit_fixed
    from .production import CUTOFF, NUMERIC, production_forecast
    from .submission_models import evaluate_three, load_checkpoint, summary
    from .pipeline import validate_run
    from .detectors import detect_run
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    archive = input_archive(archive)
    LOGGER.info('Reading original dataset and profiling every input')
    frames, sources, profiles = read_inputs(archive)
    config = PipelineConfig()
    run_id = 'reproduced_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    writer = RunWriter(destination, run_id)
    LOGGER.info('Cleaning historical dashboard data and recording source evidence')
    ledger = Ledger()
    master = clean_master(frames['sku_master'], frames['train'], ledger)
    history, lineage = clean_history(frames['train'], master, ledger, config)
    inventory = clean_inventory(frames['inventory_stockouts'])
    events = clean_events(frames['events_calendar'])
    exposures = event_exposure(history, events)
    history = recover_targets(history, inventory, events, exposures, lineage, ledger)
    macro = clean_macro(frames['macro_indicators'], ledger, CUTOFF)
    raw = raw_records(frames, ledger.dispositions)
    tables = {'source_file': sources, 'raw_record': raw, 'dim_sku': master, 'observation': history,
              'observation_source': lineage, 'inventory_stockout': inventory, 'business_event': events,
              'event_exposure': exposures, 'macro_value': macro, **ledger.frames()}
    report = {'raw_rows': len(raw), 'source_rows': {k: len(v) for k, v in frames.items()},
              'dispositions': raw.groupby(['source_file_id', 'disposition']).size().unstack(fill_value=0).to_dict('index'),
              'unique_affected_rows': len(tables['issue_record'][['source_file_id', 'source_row']].drop_duplicates()),
              'issue_instances': len(tables['quality_issue']),
              'issues_by_rule': tables['quality_issue'].issue_type.value_counts().to_dict(),
              'observation_states': history.observation_state.value_counts().to_dict(),
              'eligible_targets': int(history.training_eligible.sum()),
              'known_requests': int(history.demand_requested.notna().sum())}
    for name, rows in tables.items():
        writer.table(name, rows)
    writer.json('input_profiles', profiles)
    del tables, raw, history, lineage, ledger
    gc.collect()
    development = (load_checkpoint(development_checkpoint) if development_checkpoint
                   else evaluate_three(frames, destination / 'work/development'))
    writer.table('backtest_prediction', development)
    writer.json('backtest_summary', summary(development))
    LOGGER.info('Rebuilding October 2026 production features and training examples')
    builder, history, fit_master, keys, features, snapshot = production_inputs(frames, destination / 'work/production')
    training_path = destination / 'work/production/training.parquet'
    builder.build(CUTOFF).to_parquet(training_path, index=False)
    train = pd.read_parquet(training_path)
    if (len(train) != 1071251 or not train.target_month.le(pd.Timestamp(CUTOFF)).all()
            or not train.origin_month.lt(train.target_month).all()):
        raise ValueError('Final training population differs from the fixed recipe')
    LOGGER.info('Fitting fixed 130-tree Tweedie 1.5 on %s admitted examples', len(train))
    model, spec = fit_fixed(writer.stage, 'production_model', train, NUMERIC, 'Tweedie:variance_power=1.5', 130)
    writer.register('production_model', writer.stage / 'production_model.cbm')
    writer.register('production_model_spec', writer.stage / 'production_model.json')
    final = production_forecast(model, features, history, fit_master, keys)
    prices = build_price_schedule(history, fit_master, keys, events, CUTOFF)
    final = attach_forecast_prices(final, prices)
    writer.table('test_key', keys)
    writer.table('forecast', final)
    writer.table('price_schedule', prices)
    writer.csv('submission', submission(final, keys))
    writer.json('production_snapshot', snapshot)
    writer.json('production_recipe', {'objective': 'Tweedie:variance_power=1.5', 'iterations': 130,
        'origin': CUTOFF, 'archive_sha256': ARCHIVE_HASH, 'training_rows': len(train),
        'closed_period': 'April 2025-October 2026 allowed for final fit/features only; no scoring or tuning',
        'validation_scope': 'development_only'})
    limitations = ['Development validation only; no independent final holdout score.',
        'Static master publication vintages and next-month inventory availability remain assumptions.',
        'Stockout recovery and macro associations are descriptive estimates.',
        'Forecast revenue uses estimated prices and supplied future changes.']
    report.update(forecast_rows=len(final), forecast_priced_rows=int(final.price_estimate_usd.notna().sum()),
                  fallback_counts=final.fallback_reason.fillna('tweedie_model').value_counts().to_dict(), limitations=limitations)
    writer.json('quality_report', report)
    manifest = {'run_id': run_id, 'status': 'complete', 'checkpoint': 'reproduced_tweedie_submission',
        'created_at': datetime.now(timezone.utc).isoformat(), 'cutoff_month': CUTOFF,
        'config': config.model_dump(), 'selected_model': 'TW15_PRODUCTION', 'production_refit': True,
        'locked_evaluation_run': False, 'validation_scope': 'development_only',
        'archive_sha256': ARCHIVE_HASH, 'limitations': limitations, 'backtest_status': 'development_complete',
        'environment': {'device': 'CPU', 'python': sys.version}, 'activation': 'isolated_reproduction_only'}
    writer.publish(manifest)
    validate_run(destination)
    LOGGER.info('Rebuilding anomaly, macro and planner evidence for the new dashboard')
    detect_run(destination, run_id)
    result = {'run_id': run_id, 'forecast_rows': len(final), 'training_rows': len(train),
        'submission_sha256': file_hash(writer.final / 'submission.csv'), 'development': summary(development)}
    write_json(destination / 'reproduction_result.json', result)
    LOGGER.info('Reproduction complete: %s', writer.final)
    return result


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('serve')
    serve.add_argument('--output', type=Path, default=ROOT / 'outputs')
    serve.add_argument('--port', type=int, default=8000)
    serve.add_argument('--open-browser', action='store_true')
    commands.add_parser('verify')
    rebuild = commands.add_parser('reproduce')
    rebuild.add_argument('--input', type=Path)
    rebuild.add_argument('--output', type=Path, required=True)
    rebuild.add_argument('--development-checkpoint', type=Path, help='Reuse a completed hash-verified development run')
    inference = commands.add_parser('predict')
    inference.add_argument('--input', type=Path)
    inference.add_argument('--model-directory', type=Path)
    inference.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'serve':
        from .api import create_app
        from .pipeline import validate_run
        import uvicorn
        validate_run(args.output)
        if args.open_browser:
            import threading
            import webbrowser
            threading.Timer(2, lambda: webbrowser.open(f'http://127.0.0.1:{args.port}/overview')).start()
        uvicorn.run(create_app(args.output, ROOT / 'ui/dist'), host='127.0.0.1', port=args.port)
    elif args.command == 'verify':
        print(json.dumps(verify(), indent=2))
    elif args.command == 'predict':
        directory = args.model_directory or resolve_run(ROOT / 'outputs')[0]
        print(json.dumps(predict(args.input, directory, args.output), indent=2))
    else:
        print(json.dumps(reproduce(args.input, args.output, args.development_checkpoint), indent=2))


if __name__ == '__main__':
    main()
