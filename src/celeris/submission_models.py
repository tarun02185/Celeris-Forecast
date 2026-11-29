"""Reproduce B2, C_25 and Tweedie 1.5 on the original temporal populations."""
import gc
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS, POLICY, aggregate_metrics, evaluate_baselines
from .challenger_features import ChallengerFeatures, numeric_features
from .model import constrained_prediction
from .objective_models import fit_fixed, select_iterations
from .storage import write_json, file_hash
from .training import CATEGORICAL_FEATURES, feature_matrix

LOGGER = logging.getLogger(__name__)
NUMERIC = numeric_features(['long', 'group', 'season'])
MODELS = ['B2', 'C_25', 'V2_A_TW15']
KEYS = ['origin_month', 'target_month', 'sku_id', 'region']
SHARED = ['actual_value', 'actual_basis', 'scoring_eligible', 'horizon', 'family', 'channel', 'customer_name']
COLUMNS = KEYS + SHARED + ['model_id', 'prediction', 'forecast_integer']


def compact_predictions(rows):
    """Retain exact labels, masks, assignments and doubles needed by every filter."""
    result = rows.loc[rows.model_id.isin(MODELS), COLUMNS].copy()
    if set(result.model_id) != set(MODELS) or result.duplicated(KEYS + ['model_id']).any():
        raise ValueError('Three unique, complete development populations are required')
    reference = result.loc[result.model_id.eq('B2')].sort_values(KEYS).reset_index(drop=True)
    if (len(reference) != 108452 or int(reference.scoring_eligible.sum()) != 87447
            or not reference.origin_month.isin(pd.to_datetime(DEVELOPMENT_ORIGINS)).all()
            or reference.target_month.gt('2025-03-01').any()):
        raise ValueError('Development population or locked-period boundary changed')
    for model in MODELS:
        selected = result.loc[result.model_id.eq(model)].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(reference[KEYS + SHARED], selected[KEYS + SHARED], check_dtype=False)
        if not np.isfinite(selected.prediction).all() or not selected.prediction.ge(0).all():
            raise ValueError('Invalid development predictions')
    return result.sort_values(['model_id'] + KEYS).reset_index(drop=True)


def summary(rows):
    return {'origins': list(DEVELOPMENT_ORIGINS), 'knowledge_policy': POLICY,
            'locked_evaluation_run': False, 'models': MODELS,
            'pooled_metrics': json.loads(aggregate_metrics(rows, ['model_id']).to_json(orient='records')),
            'limitations': ['These reused development folds are not an independent final test.',
                'Comparisons retain every predicted row; only measured eligible labels are scored.',
                'C_25 is 75% continuous B2 plus 25% constrained CatBoost MAE, rounded after blending.']}


def fit_c25_component(directory, stem, roles):
    """Original A_ALL component: inner MAE early stopping, then a full refit."""
    from catboost import CatBoostRegressor, Pool
    def pool(rows):
        return Pool(feature_matrix(rows, NUMERIC), label=rows.target_value,
                    weight=rows.sample_weight, cat_features=CATEGORICAL_FEATURES)
    params = dict(loss_function='MAE', eval_metric='MAE', iterations=300, depth=6,
                  learning_rate=.05, random_seed=42, task_type='CPU', thread_count=4,
                  boosting_type='Plain', border_count=64, max_ctr_complexity=1,
                  allow_const_label=True, allow_writing_files=False, verbose=False)
    selector = CatBoostRegressor(**params)
    selector.fit(pool(roles['inner_fit']), eval_set=pool(roles['inner_validation']),
                 early_stopping_rounds=30, use_best_model=True)
    count = max(1, selector.get_best_iteration() + 1)
    model = CatBoostRegressor(**(params | {'iterations': count}))
    model.fit(pool(roles['refit']))
    path = Path(directory) / (stem + '.cbm')
    model.save_model(str(path))
    restored = CatBoostRegressor()
    restored.load_model(str(path))
    write_json(Path(directory) / (stem + '.json'), {'model': 'C_25 CatBoost MAE component',
        'iterations': count, 'numeric': NUMERIC, 'parameters': model.get_all_params()})
    return restored


def evaluate_three(frames, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    LOGGER.info('Rebuilding both original development populations')
    tables, _ = evaluate_baselines(frames)
    base = tables['backtest_prediction']
    parts = [base.loc[base.model_id.eq('B2')].copy()]
    builder = ChallengerFeatures(frames)
    for origin in DEVELOPMENT_ORIGINS:
        LOGGER.info('Rebuilding cleaning and features for development origin %s', origin)
        outer = pd.Timestamp(origin)
        inner = outer - pd.DateOffset(months=6)
        roles = {'refit': builder.builder.build(outer), 'inner_fit': builder.builder.build(inner),
                 'inner_validation': builder.builder.labelled_at(inner, outer)}
        roles = {role: builder.transform(rows) for role, rows in roles.items()}
        # The original experiments fit their saved parquet representations.
        for role, rows in roles.items():
            path = directory / f'{origin}_{role}.parquet'
            rows.to_parquet(path, index=False)
            roles[role] = pd.read_parquet(path)
        probe = builder.at(outer).rename(columns={'target_month': 'month'})
        _, master, _ = builder.builder.at(outer)
        seasonal = base.loc[base.model_id.eq('B1') & base.origin_month.eq(outer)].copy()
        b2 = base.loc[base.model_id.eq('B2') & base.origin_month.eq(outer)].sort_values(KEYS).reset_index(drop=True)
        LOGGER.info('Fitting C_25 component at %s', origin)
        component = fit_c25_component(directory, 'c25_' + origin, roles)
        ml = constrained_prediction(component, probe, seasonal, master, 'C25_COMPONENT', NUMERIC)
        ml = ml.sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(b2[KEYS + SHARED], ml[KEYS + SHARED])
        blend = b2.copy()
        blend['model_id'] = 'C_25'
        blend['prediction'] = .75 * b2.prediction + .25 * ml.prediction
        blend['forecast_integer'] = np.floor(blend.prediction + .5).astype('int64')
        parts.append(blend)
        LOGGER.info('Selecting Tweedie trees on inner validation at %s', origin)
        count, selection = select_iterations(roles['inner_fit'], roles['inner_validation'], NUMERIC,
                                             'Tweedie:variance_power=1.5', maximum=300)
        write_json(directory / ('tweedie_' + origin + '_selection.json'), selection)
        predictor, _ = fit_fixed(directory, 'tweedie_' + origin, roles['refit'], NUMERIC,
                                 'Tweedie:variance_power=1.5', count)
        parts.append(constrained_prediction(predictor, probe, seasonal, master, 'V2_A_TW15', NUMERIC))
        del roles, component, predictor, probe
        gc.collect()
    result = compact_predictions(pd.concat(parts, ignore_index=True))
    save_checkpoint(directory, result)
    return result


def save_checkpoint(directory, rows):
    """Seal a completed development run for restarting an interrupted final fit."""
    directory = Path(directory)
    rows.to_parquet(directory / 'development_predictions.parquet', index=False)
    write_json(directory / 'summary.json', summary(rows))
    write_json(directory / 'checkpoint.json', {
        'archive_sha256': '7a32aff920c94ed363280ed31c7236fe49ebc302978acbab830bfba82192c395',
        'source_sha256': {p.name: file_hash(p) for p in Path(__file__).parent.glob('*.py')},
        'files': {p.name: file_hash(p) for p in directory.iterdir() if p.is_file() and p.name != 'checkpoint.json'}})


def load_checkpoint(directory):
    directory = Path(directory)
    checkpoint = json.loads((directory / 'checkpoint.json').read_text(encoding='utf-8'))
    if checkpoint['archive_sha256'] != '7a32aff920c94ed363280ed31c7236fe49ebc302978acbab830bfba82192c395':
        raise ValueError('Development checkpoint used a different dataset')
    for name, digest in checkpoint['source_sha256'].items():
        if Path(name).name != name or file_hash(Path(__file__).parent / name) != digest:
            raise ValueError('Development checkpoint source changed')
    for name, digest in checkpoint['files'].items():
        if Path(name).name != name or file_hash(directory / name) != digest:
            raise ValueError('Development checkpoint artifact changed')
    return compact_predictions(pd.read_parquet(directory / 'development_predictions.parquet'))
