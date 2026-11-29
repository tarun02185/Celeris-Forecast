"""Run-pinned analytics and isolated local planning jobs. No model fits in handlers."""
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel

from .detectors import detection_manifest, driver_tables
from .driver_analysis import macro_associations
from .event_calendar import POLICY as EVENT_POLICY, calendar_selection, event_calendar_package, resolve_event_calendar
from .exceptions import POLICY as EXCEPTION_POLICY, base_exceptions, rank_exceptions, signal_items
from .exports import EXPORT_KINDS, analytical_frame, export_package
from .final_evidence import load_final_evidence
from .launch import resolve_launch_audit
from .intervals import interval_metrics, load_interval_evidence
from .joint_path_evidence import load_path_evidence, select_path_evidence, selected_path_metrics
from .reconciliation import LEVELS, POLICY as RECONCILIATION_POLICY, Level, reconcile_selection
from .scenarios import ScenarioRequest, ScenarioService, scenario_options, scenario_package
from .procurement import ProcurementReview, list_reviews, load_review, options as procurement_options, save_review
from .stockouts import filter_stockouts, load_stockouts, stockout_summary, stockout_timeline
from .storage import file_hash, read_catalog, resolve_run, validate_artifacts


class Filters(BaseModel):
    family: list[str] | str | None = None
    sku: list[str] | str | None = None
    region: list[str] | str | None = None
    channel: list[str] | str | None = None
    customer: list[str] | str | None = None

    def sql(self, alias=""):
        clauses, params = [], []
        for query, column in {"family": "family", "sku": "sku_id", "region": "region", "channel": "channel", "customer": "customer_name"}.items():
            value = getattr(self, query)
            if value:
                values = value if isinstance(value, list) else [value]
                clauses.append(f"{alias}{column} IN ({','.join('?' for _ in values)})")
                params.extend(values)
        return (" AND " + " AND ".join(clauses)) if clauses else "", params


def records(cursor):
    # pandas encodes missing analytical values as JSON null, never NaN.
    return json.loads(cursor.df().to_json(orient="records", date_format="iso"))


def create_app(output=Path("outputs"), ui_directory=None):
    output = Path(output).resolve()
    scenario_service = ScenarioService(output)

    @asynccontextmanager
    async def lifespan(app):
        if scenario_service.database.is_file():
            scenario_service.start()
        try:
            yield
        finally:
            import asyncio
            await asyncio.to_thread(scenario_service.close)

    app = FastAPI(title="Celeris analytical API", version="0.1.0", lifespan=lifespan)
    app.state.scenarios = scenario_service

    @app.middleware('http')
    async def same_origin_planning(request, call_next):
        if request.method in {'POST', 'PUT', 'PATCH', 'DELETE'}:
            origin = request.headers.get('origin')
            expected = f'{request.url.scheme}://{request.url.netloc}'
            if ((origin is not None and origin != expected)
                    or request.headers.get('sec-fetch-site') == 'cross-site'):
                return JSONResponse({'detail': 'Planning requests must come from the same local origin.'}, status_code=403)
        return await call_next(request)

    def selected_run(run_id: str | None = None):
        try:
            return resolve_run(output, run_id)
        except FileNotFoundError:
            raise HTTPException(503, "No complete run available. Run the pipeline first.")
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            raise HTTPException(409, str(error))

    Run = Annotated[tuple, Depends(selected_run)]

    def selected_window_length(window_length: int | None = None):
        if window_length is not None and window_length not in {1, 3, 6, 12, 19}:
            raise HTTPException(422, 'Window length must be 1, 3, 6, 12 or 19 months')
        return window_length

    WindowLength = Annotated[int | None, Depends(selected_window_length)]
    def query_filters(family: list[str] | None = Query(None), sku: list[str] | None = Query(None),
                      region: list[str] | None = Query(None), channel: list[str] | None = Query(None),
                      customer: list[str] | None = Query(None)):
        return Filters(family=family, sku=sku, region=region, channel=channel, customer=customer)

    Scope = Annotated[Filters, Depends(query_filters)]

    @app.get("/api/health")
    def health():
        try:
            _, manifest = resolve_run(output)
            return {"status": "ok", "run_id": manifest["run_id"], "checkpoint": manifest["checkpoint"]}
        except (OSError, ValueError, KeyError):
            return {"status": "no_active_run", "run_id": None}

    @app.get("/api/run")
    def run(selected: Run):
        return selected[1]

    @app.get("/api/runs")
    def saved_runs():
        """Discover complete manifests without activating or loading model outputs."""
        try:
            _, active = resolve_run(output)
            active_id = active['run_id']
        except (OSError, ValueError, KeyError):
            active_id = None
        entries, unavailable = [], 0
        for candidate in sorted((output / 'runs').glob('*'), reverse=True):
            if not candidate.is_dir() or candidate.is_symlink():
                continue
            try:
                _, manifest = resolve_run(output, candidate.name)
                entries.append({
                    'run_id': manifest['run_id'], 'created_at': manifest['created_at'],
                    'cutoff_month': manifest['cutoff_month'], 'checkpoint': manifest['checkpoint'],
                    'selected_model': manifest.get('selected_model', manifest['config']['baseline']),
                    'frozen_point': bool(manifest.get('locked_evaluation_run', False)),
                    'production_refit': bool(manifest.get('production_refit', False)),
                    'catalogue_correction': bool(manifest.get('catalogue_correction')),
                    'active': manifest['run_id'] == active_id,
                })
            except (OSError, ValueError, KeyError, TypeError):
                unavailable += 1
        return {'runs': entries, 'active_run_id': active_id, 'unavailable_count': unavailable,
                'default_policy': 'Resolve the active pointer once, then pin the run in the URL. Selection does not activate a run.'}

    def scenario_error(error):
        if isinstance(error, FileNotFoundError):
            return HTTPException(404, str(error))
        return HTTPException(409, str(error))

    def check_scenario(scenario_id, run_id):
        job = scenario_service.get(scenario_id)
        if run_id is not None and job['base_run_id'] != run_id:
            raise ValueError('Scenario belongs to another saved run')
        return job

    @app.get('/api/scenarios/options')
    def scenarios_options(selected: Run):
        try:
            return scenario_options(output, selected[1]['run_id'])
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.post('/api/scenarios', status_code=202)
    def create_scenario(request: ScenarioRequest):
        try:
            return scenario_service.submit(request)
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get('/api/scenarios')
    def scenarios(selected: Run, limit: int = Query(20, ge=1, le=100)):
        return {'run_id': selected[1]['run_id'], 'jobs': scenario_service.list(selected[1]['run_id'], limit), 'cacheable': False}

    @app.get('/api/scenarios/{scenario_id}')
    def scenario_status(scenario_id: str, run_id: str | None = None):
        try:
            return check_scenario(scenario_id, run_id)
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.post('/api/scenarios/{scenario_id}/retry', status_code=202)
    def retry_scenario(scenario_id: str, run_id: str | None = None):
        try:
            check_scenario(scenario_id, run_id)
            return scenario_service.retry(scenario_id)
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get('/api/scenarios/{scenario_id}/result')
    def scenario_result(scenario_id: str, run_id: str | None = None,
                        limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0)):
        try:
            job = check_scenario(scenario_id, run_id)
            _, path, info = scenario_service.result(scenario_id)
            rows = pd.read_parquet(path / 'scenario_forecast.parquet')
            summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
            monthly = rows.groupby('month', sort=True).agg(baseline_point=('baseline_point', 'sum'),
                scenario_point=('scenario_point', 'sum'), point_delta=('point_delta', 'sum')).reset_index()
            macro = pd.read_parquet(path / 'scenario_macro.parquet')
            return {'run_id': job['base_run_id'], 'scenario_id': scenario_id, 'summary': summary, 'request': job['request'],
                'rows': json.loads(rows.iloc[offset:offset + limit].to_json(orient='records', date_format='iso')),
                'total': len(rows), 'monthly': json.loads(monthly.to_json(orient='records', date_format='iso')),
                'macro': json.loads(macro.to_json(orient='records', date_format='iso')), 'manifest_sha256': job['output_sha256'],
                'source_artifact_hashes': info['source_artifact_hashes']}
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get('/api/scenarios/{scenario_id}/export-preview')
    def scenario_export_preview(scenario_id: str, run_id: str | None = None):
        try:
            check_scenario(scenario_id, run_id)
            return scenario_package(scenario_service, scenario_id)[0]
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get('/api/scenarios/{scenario_id}/export')
    def scenario_export(scenario_id: str, run_id: str | None = None):
        try:
            job = check_scenario(scenario_id, run_id)
            _, content = scenario_package(scenario_service, scenario_id)
            return Response(content, media_type='application/zip', headers={
                'Content-Disposition': f'attachment; filename="scenario_{scenario_id}.zip"',
                'X-Celeris-Run': job['base_run_id'], 'X-Export-Scope': 'frozen_scenario'})
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    def require_event_calendar(selected, identifier):
        try:
            return resolve_event_calendar(output, *selected, identifier)
        except FileNotFoundError as error:
            raise HTTPException(404, str(error))
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            raise HTTPException(409, str(error))

    @app.get('/api/event-calendar')
    def event_calendar(selected: Run, filters: Scope, event_calendar_id: str | None = None,
                       population: Literal['forecast', '2022-12', '2023-08'] = 'forecast',
                       limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
        try:
            bundle, info = require_event_calendar(selected, event_calendar_id)
        except HTTPException as error:
            if error.status_code == 404 and event_calendar_id is None:
                return {'run_id': selected[1]['run_id'], 'available': False, 'cacheable': False, 'reason': error.detail}
            raise
        rows, _, summary = calendar_selection(bundle, filters, population)
        return {'run_id': info['source_run_id'], 'event_calendar_id': info['event_calendar_id'], 'available': True,
            'population': population, 'total': len(rows), 'rows': json.loads(rows.iloc[offset:offset + limit].to_json(orient='records', date_format='iso')),
            'summary': summary, 'policy': EVENT_POLICY, 'manifest_sha256': file_hash(bundle / 'manifest.json'),
            'effect_status': 'not_fitted_or_applied'}

    @app.get('/api/event-calendar/export')
    def export_event_calendar(selected: Run, filters: Scope, event_calendar_id: str,
                              population: Literal['forecast', '2022-12', '2023-08'] = 'forecast'):
        bundle, info = require_event_calendar(selected, event_calendar_id)
        return Response(event_calendar_package(bundle, info, filters, population), media_type='application/zip',
            headers={'Content-Disposition': f'attachment; filename="event_calendar_{event_calendar_id}_{population}.zip"',
                     'X-Export-Scope': 'current_filters'})

    @app.get('/api/procurement/options')
    def procurement_inputs(selected: Run, filters: Scope):
        try:
            return procurement_options(output, selected[1]['run_id'], filters)
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.post('/api/procurement/reviews', status_code=201)
    def create_procurement_review(request: ProcurementReview):
        try:
            return save_review(output, request)
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get('/api/procurement/reviews')
    def procurement_reviews(selected: Run, limit: int = Query(20, ge=1, le=100)):
        try:
            return {'run_id': selected[1]['run_id'], 'reviews': list_reviews(output, selected[1]['run_id'], limit), 'cacheable': False}
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get('/api/procurement/reviews/{review_id}')
    def procurement_review(review_id: str, run_id: str | None = None):
        try:
            return load_review(output, review_id, run_id)
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get('/api/procurement/reviews/{review_id}/export')
    def procurement_review_export(review_id: str, run_id: str | None = None):
        try:
            report = load_review(output, review_id, run_id)
            return Response(json.dumps(report, indent=2, allow_nan=False) + '\n', media_type='application/json', headers={
                'Content-Disposition': f'attachment; filename="procurement_readiness_{review_id}.json"',
                'X-Celeris-Run': report['run_id'], 'X-Export-Scope': 'frozen_review'})
        except (ValueError, FileNotFoundError) as error:
            raise scenario_error(error)

    @app.get("/api/filters")
    def filter_options(selected: Run, filters: Scope):
        _, manifest = selected
        with read_catalog(output, manifest["run_id"]) as (db, _):
            combined = "(SELECT family,sku_id,region,channel,customer_name FROM observation UNION ALL SELECT family,sku_id,region,channel,customer_name FROM test_key)"
            result, counts = {}, {}
            for query, field in {"family": "family", "sku": "sku_id", "region": "region", "channel": "channel", "customer": "customer_name"}.items():
                # A facet respects every other dimension and permits OR selections within itself.
                cleared = {query: None}
                if query == "family":
                    cleared["sku"] = None  # Family is the parent facet; changing it may clear invalid SKUs.
                clause, params = filters.model_copy(update=cleared).sql()
                rows = db.execute(f"SELECT {field}, COUNT(*) FROM {combined} WHERE {field} IS NOT NULL AND {field} <> ''" + clause + " GROUP BY 1 ORDER BY 1", params).fetchall()
                result[field] = [r[0] for r in rows]
                counts[field] = [{"value": r[0], "assignment_rows": r[1]} for r in rows]
            return {"run_id": manifest["run_id"], "filters": result, "counts": counts}

    @app.get("/api/overview")
    def overview(selected: Run, filters: Scope):
        _, manifest = selected
        clause, params = filters.sql()
        with read_catalog(output, manifest["run_id"]) as (db, _):
            history = records(db.execute("SELECT month, SUM(units_shipped_clean) AS actual_shipments, SUM(demand_requested) AS known_requested, "
                "SUM(observed_revenue_usd) AS observed_revenue_usd, COUNT(*) AS calendar_rows, "
                "COUNT(units_shipped_clean) AS observed_rows, "
                "COUNT(demand_requested) AS request_rows, "
                "COUNT(*) FILTER (WHERE observation_state='observed' AND units_shipped_clean=0) AS state_observed_zero_rows, "
                "COUNT(*) FILTER (WHERE observation_state='observed' AND (units_shipped_clean<>0 OR units_shipped_clean IS NULL)) AS state_observed_rows, "
                "COUNT(*) FILTER (WHERE observation_state='target_missing') AS target_missing_rows, "
                "COUNT(*) FILTER (WHERE observation_state='row_missing') AS row_missing_rows, "
                "COUNT(*) FILTER (WHERE observation_state='inactive') AS inactive_rows, "
                "COUNT(*) FILTER (WHERE observation_state='quarantined') AS quarantined_rows, "
                "COUNT(*) FILTER (WHERE observation_state='observed' AND target_value=0) AS observed_zero_rows "
                "FROM observation WHERE run_id = ?" + clause + " GROUP BY month ORDER BY month",
                [manifest["run_id"], *params]))
            priced = any(a["artifact_kind"] == "price_schedule" for a in manifest["artifacts"])
            revenue_columns = (", CASE WHEN COUNT(f.revenue_estimate_usd)=COUNT(*) THEN SUM(f.revenue_estimate_usd) END AS estimated_revenue_usd, "
                               "COUNT(f.price_estimate_usd) AS priced_rows, COUNT(*) AS forecast_rows") if priced else ", NULL AS estimated_revenue_usd"
            forecast = records(db.execute("SELECT t.month, SUM(f.point) AS baseline_point, SUM(f.forecast_integer) AS exported_units" + revenue_columns + " FROM forecast f JOIN test_key t "
                "ON f.run_id=t.run_id AND f.test_row_index=t.test_row_index WHERE t.run_id = ?" + filters.sql("t.")[0] + " GROUP BY t.month ORDER BY t.month",
                [manifest["run_id"], *params]))
        return {"run_id": manifest["run_id"], "checkpoint": manifest["checkpoint"], "history": history,
                "selected_model": manifest.get('selected_model', manifest['config']['baseline']),
                "locked_evaluation_run": manifest.get('locked_evaluation_run', False),
                "production_refit": manifest.get('production_refit', False),
                "timeline": {"history_start": manifest["config"]["history_start"],
                             "history_end": manifest["cutoff_month"], "forecast_end": manifest["config"]["forecast_end"]},
                "forecast": forecast, "forecast_units": sum(r["baseline_point"] for r in forecast),
                "exported_forecast_units": sum(r["exported_units"] for r in forecast),
                "forecast_revenue": sum(r["estimated_revenue_usd"] for r in forecast) if forecast and all(r["estimated_revenue_usd"] is not None for r in forecast) else None,
                "revenue_basis": "estimated_sales_value_supplied_calendar" if priced else "unavailable",
                "intervals": None, "limitations": manifest["limitations"]}

    def require_backtest(manifest):
        if not any(a["artifact_kind"] == "backtest_prediction" for a in manifest["artifacts"]):
            raise HTTPException(409, "Development backtests have not run for this immutable run. Use pipeline --backtest.")

    @app.get("/api/accuracy")
    def accuracy(selected: Run, filters: Scope,
                 group_by: Literal["overall", "horizon", "family", "region", "actual_basis"] = "overall",
                 model_id: Literal["B1", "B2", "M1", "M1F"] | None = None,
                 origin: str | None = Query(None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")):
        from .backtest import aggregate_metrics
        path, manifest = selected
        require_backtest(manifest)
        clause, params = filters.sql()
        if model_id is not None:
            clause += " AND model_id=?"
            params.append(model_id)
        if origin is not None:
            clause += " AND origin_month=?"
            params.append(origin + "-01")
        with read_catalog(output, manifest["run_id"]) as (db, _):
            predictions = db.execute("SELECT * FROM backtest_prediction WHERE run_id=?" + clause, [manifest["run_id"], *params]).df()
        dimensions = ["model_id", "origin_month"] + ([group_by] if group_by != "overall" else [])
        metrics = aggregate_metrics(predictions, dimensions)
        summary = json.loads((path / "backtest_summary.json").read_text(encoding="utf-8"))
        return {"run_id": manifest["run_id"], "metrics": json.loads(metrics.to_json(orient="records", date_format="iso")),
                "ratio_unit": "fraction", "bias_convention": "prediction_minus_actual", "scope": filters.model_dump(),
                "knowledge_policy": summary["knowledge_policy"], "limitations": summary["limitations"],
                "locked_evaluation_run": False}

    @app.get('/api/final-evaluation')
    def final_evaluation(selected: Run, filters: Scope,
                         group_by: Literal['overall', 'horizon', 'family', 'region', 'actual_basis'] = 'overall',
                         limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        from .backtest import aggregate_metrics
        source, manifest = selected
        try:
            evidence = load_final_evidence(source, manifest)
            if evidence is None:
                return {'status': 'unavailable', 'run_id': manifest['run_id'],
                        'reason': 'No final evaluation is attached to this saved run.'}
            rows = filter_stockouts(evidence.pop('rows'), filters).sort_values(['target_month', 'sku_id', 'region'])
            dimensions = ['model_id', 'origin_month'] + ([group_by] if group_by != 'overall' else [])
            return {'status': 'available', 'run_id': manifest['run_id'], **evidence,
                    'scope': filters.model_dump(), 'total': len(rows), 'offset': offset, 'limit': limit,
                    'metrics': json.loads(aggregate_metrics(rows, dimensions).to_json(orient='records', date_format='iso')),
                    'rows': json.loads(rows.iloc[offset:offset + limit].to_json(orient='records', date_format='iso')),
                    'scope_note': 'Filters describe the fixed holdout; they never change the selected model, full-population results or validation blocks.'}
        except (OSError, ValueError, KeyError, AssertionError) as error:
            raise HTTPException(409, str(error))

    @app.get("/api/backtests")
    def backtests(selected: Run, filters: Scope, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        _, manifest = selected
        require_backtest(manifest)
        clause, params = filters.sql()
        with read_catalog(output, manifest["run_id"]) as (db, _):
            total = db.execute("SELECT COUNT(*) FROM backtest_prediction WHERE run_id=?" + clause, [manifest["run_id"], *params]).fetchone()[0]
            rows = records(db.execute("SELECT * FROM backtest_prediction WHERE run_id=?" + clause +
                " ORDER BY model_id,origin_month,target_month,sku_id,region LIMIT ? OFFSET ?", [manifest["run_id"], *params, limit, offset]))
        return {"run_id": manifest["run_id"], "total": total, "rows": rows}

    def require_intervals(selected, comparison_id):
        source, manifest = selected
        try:
            return load_interval_evidence(output, source, manifest, comparison_id)
        except FileNotFoundError as error:
            raise HTTPException(409, str(error))
        except (ValueError, KeyError) as error:
            raise HTTPException(422 if str(error).startswith('Invalid interval') else 409, str(error))

    def scoped_intervals(rows, filters, origin):
        rows = filter_stockouts(rows, filters)
        if origin:
            rows = rows.loc[rows.origin_month.eq(pd.Timestamp(origin))]
        return rows.sort_values(['origin_month', 'target_month', 'sku_id', 'region']).reset_index(drop=True)

    @app.get('/api/intervals')
    def intervals(selected: Run, filters: Scope, interval_comparison_id: str | None = None,
                  origin: Literal['2022-12', '2023-08'] | None = None,
                  group_by: Literal['overall', 'horizon', 'family', 'region', 'actual_basis'] = 'overall',
                  limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0)):
        try:
            rows, summary, _, info = require_intervals(selected, interval_comparison_id)
        except HTTPException as error:
            if interval_comparison_id is None and error.status_code == 409 and str(error.detail).startswith('No saved B1 interval'):
                return {'run_id': selected[1]['run_id'], 'available': False, 'cacheable': False,
                        'interval_comparison_id': None, 'reason': str(error.detail)}
            raise
        rows = scoped_intervals(rows, filters, origin)
        metrics = interval_metrics(rows, summary['policy']) if len(rows) else pd.DataFrame()
        if len(metrics):
            metrics = metrics.loc[metrics.dimension.eq(group_by) & metrics.origin.ne('pooled')]
        return {'run_id': selected[1]['run_id'], 'available': True, 'interval_comparison_id': info['comparison_id'],
            'candidate_id': summary['candidate_id'], 'global_decision': summary['decision'],
            'global_gate_count': summary['gates'], 'global_failed_gates': summary['failed_gates'],
            'global_metrics': summary['overall_metrics'], 'policy': summary['policy'],
            'metrics': json.loads(metrics.to_json(orient='records', date_format='iso')),
            'rows': json.loads(rows.iloc[offset:offset + limit].to_json(orient='records', date_format='iso')),
            'total': len(rows), 'scope': filters.model_dump(), 'origin': origin, 'group_by': group_by,
            'scope_note': 'B1 development evidence only. Filters recompute coverage on original scored labels; the frozen full-cohort gate decision is unchanged. These intervals are not active future forecasts or aggregate quantiles.'}

    def require_joint_paths(selected, comparison_id):
        try:
            return load_path_evidence(output, *selected, comparison_id)
        except FileNotFoundError as error:
            raise HTTPException(409, str(error))
        except (ValueError, KeyError) as error:
            raise HTTPException(422 if str(error).startswith('Invalid joint-path') else 409, str(error))

    @app.get('/api/joint-paths')
    def joint_paths(selected: Run, filters: Scope, joint_path_comparison_id: str | None = None,
                    origin: Literal['2022-12', '2023-08'] | None = None,
                    group_by: Literal['overall', 'horizon', 'family', 'region', 'actual_basis'] = 'overall',
                    view: Literal['predictions', 'windows'] = 'predictions',
                    window_length: WindowLength = None,
                    limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0)):
        try:
            rows, summary, gates, bundle, info = require_joint_paths(selected, joint_path_comparison_id)
        except HTTPException as error:
            if joint_path_comparison_id is None and error.status_code == 409 and str(error.detail).startswith('No saved B1 joint-path'):
                return {'run_id': selected[1]['run_id'], 'available': False, 'cacheable': False,
                        'joint_path_comparison_id': None, 'reason': str(error.detail)}
            raise
        rows, windows = select_path_evidence(rows, bundle, filters, origin, window_length)
        marginal, sums = selected_path_metrics(rows, windows, summary['policy'], group_by)
        displayed = rows if view == 'predictions' else windows
        serial = lambda frame: json.loads(frame.to_json(orient='records', date_format='iso'))
        return {'run_id': selected[1]['run_id'], 'available': True, 'joint_path_comparison_id': info['comparison_id'],
            'candidate_id': summary['candidate_id'], 'global_decision': summary['decision'],
            'global_gate_count': summary['gates'], 'global_failed_gates': summary['failed_gates'],
            'global_gates': serial(gates), 'global_sum_metrics': summary['sum_metrics'],
            'global_marginal_metrics': summary['marginal_overall'], 'global_folds': summary['folds'],
            'policy': summary['policy'], 'metrics': serial(marginal), 'window_metrics': serial(sums),
            'rows': serial(displayed.iloc[offset:offset + limit]), 'total': len(displayed),
            'scope': filters.model_dump(), 'origin': origin, 'group_by': group_by, 'view': view,
            'window_length': window_length, 'planning_available': False, 'future_paths_available': False,
            'scope_note': 'Inactive B1 development evidence. Selected metrics retain original masks; windows require every component in scope. Global gates and aggregate diagnostics always retain the full original population and are not recomputed by filters. Scored-component aggregates cannot validate missing full-population truth.'}

    @app.get("/api/prices")
    def prices(selected: Run, filters: Scope, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        _, manifest = selected
        if not any(a["artifact_kind"] == "price_schedule" for a in manifest["artifacts"]):
            raise HTTPException(409, "Price schedule is not available for this run")
        clause, params = filters.sql()
        assignments = "(SELECT run_id,month,sku_id,family,region,channel,customer_name FROM observation UNION ALL SELECT run_id,month,sku_id,family,region,channel,customer_name FROM test_key)"
        query = (" FROM price_schedule p WHERE p.run_id=? AND EXISTS (SELECT 1 FROM " + assignments +
                 " a WHERE a.run_id=p.run_id AND a.sku_id=p.sku_id AND a.month=p.month" + filters.sql("a.")[0] + ")")
        with read_catalog(output, manifest["run_id"]) as (db, _):
            total = db.execute("SELECT COUNT(*)" + query, [manifest["run_id"], *params]).fetchone()[0]
            rows = records(db.execute("SELECT p.*" + query + " ORDER BY p.month,p.sku_id LIMIT ? OFFSET ?", [manifest["run_id"], *params, limit, offset]))
        return {"run_id": manifest["run_id"], "total": total, "rows": rows, "price_grain": "SKU-month_shared_across_regions"}

    @app.get("/api/history")
    def history(selected: Run, filters: Scope, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        _, manifest = selected
        clause, params = filters.sql()
        with read_catalog(output, manifest["run_id"]) as (db, _):
            count = db.execute("SELECT COUNT(*) FROM observation WHERE run_id = ?" + clause, [manifest["run_id"], *params]).fetchone()[0]
            rows = records(db.execute("SELECT * FROM observation WHERE run_id = ?" + clause + " ORDER BY month,sku_id,region LIMIT ? OFFSET ?",
                [manifest["run_id"], *params, limit, offset]))
        return {"run_id": manifest["run_id"], "total": count, "rows": rows}

    @app.get("/api/forecast")
    def forecast(selected: Run, filters: Scope, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        _, manifest = selected
        clause, params = filters.sql("t.")
        base = " FROM forecast f JOIN test_key t ON f.run_id=t.run_id AND f.test_row_index=t.test_row_index WHERE t.run_id = ?" + clause
        with read_catalog(output, manifest["run_id"]) as (db, _):
            count = db.execute("SELECT COUNT(*)" + base, [manifest["run_id"], *params]).fetchone()[0]
            rows = records(db.execute("SELECT f.*,t.family,t.customer_name,t.channel" + base + " ORDER BY f.test_row_index LIMIT ? OFFSET ?",
                                      [manifest["run_id"], *params, limit, offset]))
        return {"run_id": manifest["run_id"], "total": count, "rows": rows}

    @app.get("/api/quality")
    def quality(selected: Run):
        path, manifest = selected
        return {"run_id": manifest["run_id"], "scope": "full_run", **json.loads((path / "quality_report.json").read_text(encoding="utf-8"))}

    @app.get("/api/reconciliation")
    def reconciliation(selected: Run, filters: Scope, level: Level = 'family',
                       limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0)):
        source, manifest = selected
        try:
            _, aggregates, _, summary, consumed = reconcile_selection(source, manifest, filters)
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(409, str(error))
        rows = aggregates.loc[aggregates.level.eq(level)]
        return {'run_id': manifest['run_id'], 'level': level, 'dimensions': LEVELS[level],
            'rows': json.loads(rows.iloc[offset:offset + limit].to_json(orient='records', date_format='iso')),
            'total': len(rows), 'summary': summary, 'source_artifact_hashes': consumed,
            'scope': filters.model_dump(), 'policy': RECONCILIATION_POLICY}

    @app.get("/api/issues")
    def issues(selected: Run, filters: Scope, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        _, manifest = selected
        clause, params = filters.sql("o.")
        # Unresolved keys are visible in the unfiltered register; scoped views require a proven association.
        base = " FROM quality_issue q LEFT JOIN observation o ON q.run_id=o.run_id AND q.month=o.month AND q.sku_id=o.sku_id AND q.region=o.region WHERE q.run_id=?" + clause
        with read_catalog(output, manifest["run_id"]) as (db, _):
            total = db.execute("SELECT COUNT(*)" + base, [manifest["run_id"], *params]).fetchone()[0]
            rows = records(db.execute("SELECT q.*" + base + " ORDER BY q.issue_id LIMIT ? OFFSET ?", [manifest["run_id"], *params, limit, offset]))
        return {"run_id": manifest["run_id"], "total": total, "rows": rows}

    @app.get("/api/evidence/{issue_id}")
    def evidence(issue_id: str, selected: Run):
        _, manifest = selected
        with read_catalog(output, manifest["run_id"]) as (db, _):
            issues = records(db.execute("SELECT * FROM quality_issue WHERE run_id=? AND issue_id=?", [manifest["run_id"], issue_id]))
            if not issues:
                raise HTTPException(404, "Unknown issue")
            rows = records(db.execute("SELECT r.* FROM issue_record i JOIN raw_record r ON i.run_id=r.run_id AND i.source_file_id=r.source_file_id AND i.source_row=r.source_row WHERE i.run_id=? AND i.issue_id=?", [manifest["run_id"], issue_id]))
        return {"run_id": manifest["run_id"], "issue": issues[0], "source_rows": rows}

    mix_dimensions = {"family": "Family", "region": "Region", "channel": "Channel"}

    @app.get("/api/mix")
    def mix(selected: Run, filters: Scope):
        """Observed shipment and forecast mix per dimension; shares use the scoped totals."""
        _, manifest = selected
        with read_catalog(output, manifest["run_id"]) as (db, _):
            dimensions = []
            for dimension, label in mix_dimensions.items():
                clause, params = filters.sql()
                history = records(db.execute(
                    "SELECT " + dimension + " AS name, SUM(units_shipped_clean) AS history_units, COUNT(units_shipped_clean) AS observed_rows "
                    "FROM observation WHERE run_id = ? AND units_shipped_clean IS NOT NULL" + clause + " GROUP BY " + dimension,
                    [manifest["run_id"], *params]))
                clause, params = filters.sql("t.")
                forecast = records(db.execute(
                    "SELECT t." + dimension + " AS name, SUM(f.point) AS forecast_units "
                    "FROM forecast f JOIN test_key t ON f.run_id=t.run_id AND f.test_row_index=t.test_row_index "
                    "WHERE t.run_id = ?" + clause + " GROUP BY t." + dimension,
                    [manifest["run_id"], *params]))
                by_name = {}
                for row in history:
                    if row["name"] is None:
                        continue
                    by_name[row["name"]] = {"name": row["name"], "history_units": round(float(row["history_units"]), 2),
                                            "observed_rows": int(row["observed_rows"]), "forecast_units": None}
                for row in forecast:
                    if row["name"] is None:
                        continue
                    entry = by_name.setdefault(row["name"], {"name": row["name"], "history_units": None, "observed_rows": 0, "forecast_units": None})
                    entry["forecast_units"] = round(float(row["forecast_units"] or 0), 2)
                history_total = sum(row["history_units"] or 0 for row in by_name.values())
                forecast_total = sum(row["forecast_units"] or 0 for row in by_name.values())
                rows = sorted(by_name.values(), key=lambda row: (-(row["forecast_units"] or 0), -(row["history_units"] or 0), row["name"]))
                for row in rows:
                    row["history_share"] = round(row["history_units"] / history_total, 4) if row["history_units"] is not None and history_total else None
                    row["forecast_share"] = round(row["forecast_units"] / forecast_total, 4) if row["forecast_units"] is not None and forecast_total else None
                dimensions.append({"dimension": dimension, "label": label, "rows": rows,
                                   "history_total_units": round(history_total, 2), "forecast_total_units": round(forecast_total, 2)})
        return {"run_id": manifest["run_id"], "dimensions": dimensions,
                "basis": "History is observed shipments in the scoped calendar. Forecast is saved point units over the saved horizon. Shares use those scoped totals."}

    @app.get("/api/seasonal")
    def seasonal(selected: Run, filters: Scope):
        """Calendar-month index from year-normalised observed shipments; thin years are reported, not hidden."""
        _, manifest = selected
        minimum_months = 6
        clause, params = filters.sql()
        with read_catalog(output, manifest["run_id"]) as (db, _):
            monthly = db.execute(
                "SELECT month, SUM(units_shipped_clean) AS units FROM observation "
                "WHERE run_id = ? AND observation_state = 'observed' AND units_shipped_clean IS NOT NULL" + clause + " GROUP BY month ORDER BY month",
                [manifest["run_id"], *params]).df()
        ratios: dict[int, list[float]] = {}
        years = []
        for year, frame in monthly.groupby(monthly["month"].dt.year):
            observed = int(len(frame))
            mean = float(frame["units"].mean()) if observed else 0.0
            qualifying = observed >= minimum_months and mean > 0
            years.append({"year": int(year), "observed_months": observed, "qualifying": bool(qualifying)})
            if qualifying:
                for _, row in frame.iterrows():
                    ratios.setdefault(int(row["month"].month), []).append(float(row["units"]) / mean)
        months = []
        for calendar_month in range(1, 13):
            values = ratios.get(calendar_month, [])
            months.append({"calendar_month": calendar_month,
                           "seasonal_index": round(sum(values) / len(values), 3) if values else None,
                           "years_used": len(values)})
        qualifying_years = sum(1 for year in years if year["qualifying"])
        status = "insufficient_calendar_support" if not qualifying_years else ("single_year_limited" if qualifying_years < 2 else "ok")
        return {"run_id": manifest["run_id"], "status": status,
                "method": "For each year with at least " + str(minimum_months) + " observed months, divide that month's shipments by the year's observed monthly mean, then average the ratio for the same calendar month across years.",
                "index_definition": "1.0 is an average month in the same year. Values above 1.0 are seasonally above the year's norm.",
                "minimum_observed_months_per_year": minimum_months,
                "first_month": monthly["month"].min().isoformat() if len(monthly) else None,
                "last_month": monthly["month"].max().isoformat() if len(monthly) else None,
                "years": years, "months": months,
                "limitations": ["Only observed shipment rows are used; missing and inactive months are not zero.",
                                "Fewer than two qualifying years cannot separate seasonality from trend.",
                                "The horizon repeats the calendar pattern only where the forecast model used it."]}

    @app.get("/api/anomalies/timeline")
    def anomaly_timeline(selected: Run, filters: Scope):
        """Substantive ledger flags by month for the shared scope; the first issue id opens its evidence."""
        _, manifest = selected
        clause, params = filters.sql("o.")
        base = (" FROM quality_issue q LEFT JOIN observation o ON q.run_id=o.run_id AND q.month=o.month AND q.sku_id=o.sku_id AND q.region=o.region "
                "WHERE q.run_id = ? AND q.month IS NOT NULL" + clause)
        substantive = "(q.action IN ('corrected','quarantined') OR q.severity='high')"
        with read_catalog(output, manifest["run_id"]) as (db, _):
            months = records(db.execute(
                "WITH flagged AS (SELECT DISTINCT q.issue_id, q.month, q.action, q.severity, q.issue_type" + base + ") "
                "SELECT month, COUNT(*) AS issue_count, "
                "COUNT(*) FILTER (WHERE action='corrected') AS corrected_count, "
                "COUNT(*) FILTER (WHERE action='quarantined') AS quarantined_count, "
                "COUNT(*) FILTER (WHERE severity='high') AS high_severity_count, "
                "MIN(issue_id) FILTER (WHERE action IN ('corrected','quarantined') OR severity='high') AS first_issue_id, "
                "string_agg(DISTINCT issue_type, ' · ') FILTER (WHERE action IN ('corrected','quarantined') OR severity='high') AS issue_types "
                "FROM flagged GROUP BY month ORDER BY month",
                [manifest["run_id"], *params]))
        return {"run_id": manifest["run_id"], "months": months,
                "basis": "Distinct ledger issues by month. Corrections and quarantines (or high severity) are the flagged events; routine retained rows are counted but not flagged. Unresolved keys without an attributable month stay in the register only."}

    def require_detection(selected, detection_id=None):
        source, manifest = selected
        try:
            bundle = detection_manifest(output, manifest["run_id"], detection_id)
        except ValueError as error:
            raise HTTPException(422, str(error))
        if bundle is None:
            raise HTTPException(409, "No anomaly bundle for this run. Run celeris detect first.")
        info = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        if info.get("source_run_id") != manifest["run_id"]:
            raise HTTPException(409, "Detection bundle belongs to a different run")
        if info.get("schema_version") != 2:
            raise HTTPException(409, "This legacy detection bundle failed the continuation audit. Run celeris detect to create corrected evidence.")
        if info.get("source_manifest_sha256") != file_hash(source / "manifest.json"):
            raise HTTPException(409, "Detection source manifest integrity failure")
        source_hashes = {item["artifact_kind"]: item["sha256"] for item in manifest["artifacts"]}
        if any(source_hashes.get(name) != digest for name, digest in info["source_artifact_hashes"].items()):
            raise HTTPException(409, "Detection source artifact lineage mismatch")
        for artifact in info["artifacts"]:
            target = (bundle / artifact["relative_path"]).resolve()
            if (target.parent != bundle.resolve() or not target.is_file()
                    or file_hash(target) != artifact["sha256"]):
                raise HTTPException(409, "Detection artifact integrity failure")
        return bundle, info

    def scope_frame(frame, filters):
        for query, column in {"family": "family", "sku": "sku_id", "region": "region",
                              "channel": "channel", "customer": "customer_name"}.items():
            values = getattr(filters, query)
            if values:
                frame = frame.loc[frame[column].isin(values if isinstance(values, list) else [values])]
        return frame

    @app.get("/api/lifecycle")
    def lifecycle(selected: Run, filters: Scope, limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
        _, manifest = selected
        cutoff, end = pd.Timestamp(manifest["cutoff_month"]), pd.Timestamp(manifest["config"]["forecast_end"])
        with read_catalog(output, manifest["run_id"]) as (db, _):
            master = db.execute("SELECT * FROM dim_sku WHERE run_id=?", [manifest["run_id"]]).df()
            selected_skus = None
            if any(filters.model_dump().values()):
                clause, params = filters.sql()
                selected_skus = db.execute("SELECT DISTINCT sku_id FROM (SELECT sku_id,family,region,channel,customer_name FROM observation "
                    "UNION ALL SELECT sku_id,family,region,channel,customer_name FROM test_key) WHERE 1=1" + clause, params).df().sku_id
        rows = master.loc[master.sku_id.isin(selected_skus)].copy() if selected_skus is not None else master.copy()
        rows["stage"] = "active"
        rows.loc[rows.launch_month.gt(cutoff), "stage"] = "planned"
        rows.loc[rows.eol_month.lt(cutoff), "stage"] = "ended"
        successors = master.loc[master.replaces_sku.notna()].groupby("replaces_sku").sku_id.agg(list).to_dict()
        rows["successor_skus"] = rows.sku_id.map(lambda sku: successors.get(sku, []))
        predecessor = master[["sku_id", "launch_month", "eol_month"]].rename(columns={
            "sku_id": "replaces_sku", "launch_month": "predecessor_launch_month", "eol_month": "predecessor_eol_month"})
        rows = rows.merge(predecessor, on="replaces_sku", how="left", validate="many_to_one")
        summary = {"skus": len(rows), "planned_launches": int(rows.launch_month.between(cutoff + pd.offsets.MonthBegin(1), end).sum()),
            "ending_in_horizon": int(rows.eol_month.between(cutoff, end).sum()), "mapped_successors": int(rows.replaces_sku.notna().sum())}
        rows["sort_group"] = 2
        rows.loc[rows.eol_month.between(cutoff, end), "sort_group"] = 1
        rows.loc[rows.launch_month.gt(cutoff), "sort_group"] = 0
        rows = rows.sort_values(["sort_group", "launch_month", "sku_id"], ascending=[True, False, True]).drop(columns="sort_group")
        return {"run_id": manifest["run_id"], "rows": json.loads(rows.iloc[offset:offset + limit].to_json(orient="records", date_format="iso")),
            "total": len(rows), "summary": summary, "cutoff_month": manifest["cutoff_month"],
            "timeline_start": manifest["config"]["history_start"], "timeline_end": manifest["config"]["forecast_end"],
            "scope": "Unique SKUs with a matching history or test commercial assignment. Related SKUs are context, not added to totals.",
            "availability": "Supplied static master; publication and revision dates are unavailable. Dates are metadata assumptions, not validated ramp forecasts.",
            "boundary_policy": "Launch and EOL months are active; forecast zero before launch and after EOL."}

    def scoped_stockouts(selected, filters):
        try:
            rows, observations = load_stockouts(*selected)
        except ValueError as error:
            raise HTTPException(409, str(error))
        return filter_stockouts(rows, filters), filter_stockouts(observations, filters)

    @app.get("/api/stockouts")
    def stockouts(selected: Run, filters: Scope, limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
        rows, observations = scoped_stockouts(selected, filters)
        timeline = pd.DataFrame(stockout_timeline(rows, observations))
        return {"run_id": selected[1]["run_id"], "analysis_end": "2025-03", "total": len(rows),
            "summary": stockout_summary(rows, observations),
            "months": json.loads(timeline.to_json(orient="records", date_format="iso")),
            "rows": json.loads(rows.iloc[offset:offset + limit].to_json(orient="records", date_format="iso")),
            "balance_equation": "Requested + carried in = shipped + backordered + lost",
            "coverage_basis": "Matched inventory rows / canonical calendar rows in the selection; this is file coverage, not stockout prevalence.",
            "limitations": ["Inventory is incomplete; an absent row is unknown, never zero lost demand.",
                "Requested units are new monthly demand; carried-in backlog is not added to that target.",
                "Lost units are supplied observations, not estimated latent demand; no loss estimate is produced for missing months.",
                "Shipped / (requested + carried in) is fulfilled workload, not current-month request fulfillment.",
                "Stockout days are summed across SKU-region records, not distinct calendar days.",
                "Saved pre-April-2025 evidence may include later revisions; this retrospective view is not an as-of training replay.",
                "Commercial assignments match the same canonical month; absent assignments are not borrowed from later months."]}

    @app.get("/api/stockouts/{evidence_id}")
    def stockout_detail(evidence_id: str, selected: Run, filters: Scope):
        rows, _ = scoped_stockouts(selected, filters)
        selected_rows = rows.loc[rows.evidence_id.eq(evidence_id)]
        if selected_rows.empty:
            raise HTTPException(404, "Unknown stockout evidence in this scope")
        row = selected_rows.iloc[0]
        source, manifest = selected
        artifact = next((a for a in manifest["artifacts"] if a["artifact_kind"] == "raw_record"), None)
        raw_rows = []
        if artifact:
            from .contracts import parse_month
            from .storage import validate_artifacts
            try:
                validate_artifacts(source, {"artifacts": [artifact]})
            except ValueError as error:
                raise HTTPException(409, str(error))
            raw = pd.read_parquet(source / artifact["relative_path"], filters=[("source_file_id", "=", "inventory_stockouts")])
            for candidate in raw.itertuples():
                payload = json.loads(candidate.raw_payload)
                if payload.get("SKU_ID") == row.sku_id and payload.get("Region") == row.region and parse_month(payload.get("Date")) == row.month:
                    raw_rows.append({"source_file_id": candidate.source_file_id, "source_row": candidate.source_row,
                                     "raw_payload": payload, "disposition": candidate.disposition})
        return {"run_id": manifest["run_id"], "stockout": json.loads(selected_rows.to_json(orient="records", date_format="iso"))[0],
                "source_rows": raw_rows, "balance_equation": "Requested + carried in = shipped + backordered + lost"}

    def require_launch(selected, audit_id):
        source, manifest = selected
        try:
            return resolve_launch_audit(output, source, manifest, audit_id)
        except FileNotFoundError as error:
            raise HTTPException(409, str(error))
        except ValueError as error:
            raise HTTPException(422 if str(error).startswith("Invalid") else 409, str(error))

    def scoped_launch(bundle, filters):
        rows = pd.read_parquet(bundle / "pair_support.parquet")
        if any(filters.model_dump().values()):
            members = scope_frame(pd.read_parquet(bundle / "launch_scope.parquet"), filters)
            rows = rows.loc[rows.support_id.isin(members.support_id)]
        return rows

    @app.get("/api/launch-support")
    def launch_support(selected: Run, filters: Scope, launch_audit_id: str | None = None,
                       origin: Literal["2022-12", "2023-08"] | None = None,
                       limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
        bundle, info = require_launch(selected, launch_audit_id)
        rows = scoped_launch(bundle, filters)
        if origin:
            rows = rows.loc[rows.origin_month.eq(pd.Timestamp(origin))]
        summary = json.loads((bundle / "summary.json").read_text(encoding="utf-8"))
        return {"run_id": info["source_run_id"], "launch_audit_id": info["audit_id"], "total": len(rows),
            "rows": json.loads(rows.iloc[offset:offset + limit].to_json(orient="records", date_format="iso")),
            "global_decision": summary["decision"], "global_folds": summary["folds"], "policy": summary["policy"],
            "scope": "Pair evidence matches either member's origin-known assignment. Donor counts and global decisions retain the full declared cohort.",
            "limitations": summary["limitations"]}

    @app.get("/api/launch-support/{support_id}")
    def launch_detail(support_id: str, selected: Run, filters: Scope, launch_audit_id: str | None = None):
        bundle, info = require_launch(selected, launch_audit_id)
        row = scoped_launch(bundle, filters).loc[lambda frame: frame.support_id.eq(support_id)]
        if row.empty:
            raise HTTPException(404, "Unknown launch support evidence in this scope")
        inputs = pd.read_parquet(bundle / "launch_history_input.parquet")
        inputs = inputs.loc[inputs.support_id.eq(support_id)].sort_values(["role", "month"])
        return {"run_id": info["source_run_id"], "launch_audit_id": info["audit_id"],
            "support": json.loads(row.to_json(orient="records", date_format="iso"))[0],
            "observations": json.loads(inputs.to_json(orient="records", date_format="iso"))}

    def scoped_register(bundle, filters):
        register = pd.read_parquet(bundle / "anomaly_register.parquet")
        if any(filters.model_dump().values()):
            members = scope_frame(pd.read_parquet(bundle / "anomaly_scope.parquet"), filters)
            register = register.loc[register.anomaly_id.isin(members.anomaly_id)]
        return register

    @app.get("/api/exceptions")
    def exceptions(selected: Run, filters: Scope, detection_id: str | None = None,
                   category: Literal["lifecycle", "supply", "data_quality", "signal"] | None = None,
                   severity: Literal["high", "review", "info"] | None = None,
                   sort: Literal["priority", "newest", "impact"] = "priority",
                   impact_unit: Literal["supplied_lost_units", "backordered_units"] | None = None,
                   limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
        if sort == "impact" and not impact_unit:
            raise HTTPException(422, "Impact sorting requires one explicit comparable unit")
        source, manifest = selected
        try:
            rows, sources = base_exceptions(source, manifest, filters)
            candidate = detection_manifest(output, manifest["run_id"], detection_id)
        except ValueError as error:
            raise HTTPException(422 if str(error).startswith("Invalid detection") else 409, str(error))
        resolved_detection = None
        if candidate is not None or detection_id is not None:
            bundle, info = require_detection(selected, detection_id)
            rows += signal_items(scoped_register(bundle, filters))
            resolved_detection = info["detection_id"]
            sources["signal"] = {"status": "available", "detection_id": resolved_detection}
        else:
            sources["signal"] = {"status": "unavailable", "reason": "No saved detector bundle; generate one with celeris detect."}
        ranked, counts, scope_total = rank_exceptions(rows, category, severity, sort, impact_unit)
        return {"run_id": manifest["run_id"], "detection_id": resolved_detection,
            "cacheable": resolved_detection is not None, "rows": json.loads(ranked.iloc[offset:offset + limit].to_json(orient="records", date_format="iso")),
            "total": len(ranked), "scope_total": scope_total, "counts": json.loads(counts.to_json(orient="records")),
            "sources": sources, "policy": EXCEPTION_POLICY, "history_end": "2025-03",
            "sort": sort, "impact_unit": impact_unit if sort == "impact" else None,
            "scope": "Lifecycle uses matching forecast test assignments; supply and quality use the same historical month; signals use matching assignments in the finding window. Counts precede category, severity and impact filters."}

    @app.get("/api/anomalies")
    def anomaly_register(selected: Run, filters: Scope, detector: str | None = None,
                         classification: Literal["error", "real_event", "uncertain"] | None = None,
                         severity: Literal["high", "info"] | None = None,
                         detection_id: str | None = None,
                         limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
        """Paged expert register from the saved detection bundle; evidence is a separate detail call."""
        _, manifest = selected
        bundle, info = require_detection(selected, detection_id)
        register = scoped_register(bundle, filters)
        for column, value in {"detector": detector, "classification": classification, "severity": severity}.items():
            if value:
                register = register.loc[register[column].eq(value)]
        page = register.iloc[offset:offset + limit].drop(columns=["evidence_json"])
        summary = register.groupby(["detector", "classification"]).size().rename("anomalies").reset_index()
        return {"run_id": manifest["run_id"], "detection_id": info["detection_id"],
                "total": int(len(register)), "offset": offset, "limit": limit,
                "scope": "Findings with matching historical assignments in their evidence window; evidence values retain the complete finding population.",
                "detectors": json.loads(summary.to_json(orient="records")),
                "anomalies": json.loads(page.to_json(orient="records", date_format="iso"))}

    @app.get("/api/anomalies/{anomaly_id}")
    def anomaly_detail(anomaly_id: str, selected: Run, filters: Scope, detection_id: str | None = None):
        _, manifest = selected
        bundle, info = require_detection(selected, detection_id)
        register = scoped_register(bundle, filters)
        row = register.loc[register.anomaly_id.eq(anomaly_id)]
        if row.empty:
            raise HTTPException(404, "Unknown anomaly id")
        item = json.loads(row.iloc[[0]].to_json(orient="records", date_format="iso"))[0]
        item["evidence"] = json.loads(item.pop("evidence_json"))
        return {"run_id": manifest["run_id"], "detection_id": info["detection_id"], "anomaly": item}

    @app.get("/api/drivers")
    def drivers(selected: Run, filters: Scope, detection_id: str | None = None):
        """Family and application lag associations plus same-calendar exposure indices."""
        _, manifest = selected
        bundle, info = require_detection(selected, detection_id)
        summary = json.loads((bundle / "summary.json").read_text(encoding="utf-8"))
        if any(filters.model_dump().values()):
            observations = scope_frame(pd.read_parquet(bundle / "driver_observation.parquet"), filters)
            master = pd.read_parquet(bundle / "driver_master.parquet")
            events = pd.read_parquet(bundle / "driver_events.parquet")
            exposures = pd.read_parquet(bundle / "driver_exposure.parquet")
            lags, effects = driver_tables(observations, master, events, exposures)
            associations = macro_associations(observations, master, pd.read_parquet(bundle / "driver_macro.parquet"))
        else:
            lags = pd.read_parquet(bundle / "driver_lag_stability.parquet")
            effects = pd.read_parquet(bundle / "driver_event_effects.parquet")
            associations = pd.read_parquet(bundle / "macro_associations.parquet")
        return {"run_id": manifest["run_id"], "detection_id": info["detection_id"],
                "cohort_lags": json.loads(lags.to_json(orient="records", date_format="iso")),
                "cohort_lags_kind": "demand_autocorrelation",
                "event_effects": json.loads(effects.to_json(orient="records", date_format="iso")),
                "macro_associations": json.loads(associations.to_json(orient="records", date_format="iso")),
                "macro_policy": summary["macro_policy"],
                "policy": summary["policy"], "limitations": summary["limitations"]}

    @app.get("/api/downloads")
    def downloads(selected: Run):
        _, manifest = selected
        return {"run_id": manifest["run_id"], "scope": "full_run", "artifacts": manifest["artifacts"]}

    def prepare_export(kind, selected, filters, model_id, origin, detector, classification, detection_id, group_by, level, interval_comparison_id, joint_path_comparison_id, window_length):
        if kind not in EXPORT_KINDS:
            raise HTTPException(404, "Unknown analytical export")
        source, manifest = selected
        detection, interval, joint_path, final, view = None, None, None, None, {}
        try:
            if kind in {'final_predictions', 'final_metrics'}:
                from .backtest import aggregate_metrics
                final = load_final_evidence(source, manifest)
                if final is None:
                    raise ValueError('No final evaluation is attached to this saved run.')
                rows = filter_stockouts(final.pop('rows'), filters).sort_values(['target_month', 'sku_id', 'region'])
                consumed = final['source_artifact_hashes']
                view = {'model_id': final['policy']['selected_model'], 'origin': final['policy']['evaluation']['origin']}
                if kind == 'final_metrics':
                    dimensions = ['model_id', 'origin_month'] + ([group_by] if group_by != 'overall' else [])
                    columns = dimensions + ['n', 'predicted_rows', 'unscored_rows', 'series_n', 'abs_error_sum',
                        'error_sum', 'actual_sum', 'mae', 'wape', 'bias', 'scoring_coverage', 'interval_coverage', 'pinball_loss']
                    rows = aggregate_metrics(rows, dimensions).reindex(columns=columns)
                    rows.insert(0, 'run_id', manifest['run_id'])
                    view['group_by'] = group_by
            elif kind.startswith('joint_path_'):
                leaves, summary, _, bundle, info = require_joint_paths(selected, joint_path_comparison_id)
                leaves, windows = select_path_evidence(leaves, bundle, filters, origin, window_length)
                marginal, sums = selected_path_metrics(leaves, windows, summary['policy'], group_by)
                rows = {'joint_path_predictions': leaves, 'joint_path_windows': windows,
                        'joint_path_metrics': marginal, 'joint_path_window_metrics': sums}[kind].copy()
                rows.insert(0, 'run_id', manifest['run_id'])
                view = {'model_id': 'B1'}
                if origin:
                    view['origin'] = origin
                if kind == 'joint_path_metrics':
                    view['group_by'] = group_by
                if kind in {'joint_path_windows', 'joint_path_window_metrics'} and window_length:
                    view['window_length'] = window_length
                consumed = info['source_artifact_hashes']
                joint_path = {'joint_path_comparison_id': info['comparison_id'],
                    'joint_path_manifest_sha256': file_hash(bundle / 'manifest.json'),
                    'joint_path_artifact_hashes': {a['relative_path']: a['sha256'] for a in info['artifacts']},
                    'joint_path_policy': summary['policy'], 'global_joint_path_decision': summary['decision'],
                    'global_joint_path_gate_count': summary['gates'], 'global_joint_path_failed_gates': summary['failed_gates'],
                    'planning_available': False, 'future_paths_available': False}
            elif kind in {'interval_predictions', 'interval_metrics'}:
                rows, summary, bundle, info = require_intervals(selected, interval_comparison_id)
                rows = scoped_intervals(rows, filters, origin)
                if kind == 'interval_metrics':
                    metrics = interval_metrics(rows, summary['policy'])
                    rows = metrics.loc[metrics.dimension.eq(group_by) & metrics.origin.ne('pooled')]
                    view['group_by'] = group_by
                if origin:
                    view['origin'] = origin
                view['model_id'] = 'B1'
                rows = rows.copy()
                rows.insert(0, 'run_id', manifest['run_id'])
                consumed = info['source_artifact_hashes']
                interval = {'interval_comparison_id': info['comparison_id'], 'manifest_sha256': file_hash(bundle / 'manifest.json'),
                    'artifact_hashes': {a['relative_path']: a['sha256'] for a in info['artifacts']},
                    'global_decision': summary['decision'], 'policy': summary['policy']}
            elif kind == 'reconciliation':
                _, aggregates, _, _, consumed = reconcile_selection(source, manifest, filters)
                rows = aggregates.loc[aggregates.level.eq(level)].copy()
                rows.insert(0, 'run_id', manifest['run_id'])
                view = {'level': level}
            elif kind == "expert_anomalies":
                bundle, info = require_detection(selected, detection_id)
                validate_artifacts(source, {"artifacts": [a for a in manifest["artifacts"] if a["artifact_kind"] in info["source_artifact_hashes"]]})
                rows = scoped_register(bundle, filters)
                rows = rows.loc[rows.month.le("2025-03-01") & rows.window_end.le("2025-03-01")]
                if detector:
                    rows = rows.loc[rows.detector.eq(detector)]
                    view["detector"] = detector
                if classification:
                    rows = rows.loc[rows.classification.eq(classification)]
                    view["classification"] = classification
                rows = rows.sort_values("anomaly_id")
                consumed = info["source_artifact_hashes"]
                detection = {"detection_id": info["detection_id"], "manifest_sha256": file_hash(bundle / "manifest.json"),
                             "artifact_hashes": {a["relative_path"]: a["sha256"] for a in info["artifacts"]}}
            else:
                rows, consumed = analytical_frame(kind, source, manifest, filters, model_id, origin, group_by)
                if kind in {"backtest_predictions", "metrics"}:
                    view = {k: v for k, v in {"model_id": model_id, "origin": origin}.items() if v}
                if kind == "metrics":
                    view["group_by"] = group_by
            return export_package(kind, rows, source, manifest, filters, view, consumed, detection, interval, joint_path, final)
        except (OSError, ValueError, KeyError, AssertionError) as error:
            raise HTTPException(409, str(error))

    @app.get("/api/export-preview/{kind}")
    def export_preview(kind: str, selected: Run, filters: Scope, model_id: str | None = None,
                       origin: Literal["2022-12", "2023-08"] | None = None, detector: str | None = None,
                       classification: Literal["error", "real_event", "uncertain"] | None = None, detection_id: str | None = None,
                       group_by: Literal["overall", "horizon", "family", "region", "actual_basis"] = "overall", level: Level = 'family',
                       interval_comparison_id: str | None = None, joint_path_comparison_id: str | None = None,
                       window_length: WindowLength = None):
        metadata, _ = prepare_export(kind, selected, filters, model_id, origin, detector, classification, detection_id, group_by, level, interval_comparison_id, joint_path_comparison_id, window_length)
        return metadata

    @app.get("/api/export/{kind}")
    def export(kind: str, selected: Run, filters: Scope, scope: Literal["full_run", "current_filters"] = "full_run",
               model_id: str | None = None, origin: Literal["2022-12", "2023-08"] | None = None,
               detector: str | None = None, classification: Literal["error", "real_event", "uncertain"] | None = None,
               detection_id: str | None = None,
               group_by: Literal["overall", "horizon", "family", "region", "actual_basis"] = "overall", level: Level = 'family',
               interval_comparison_id: str | None = None, joint_path_comparison_id: str | None = None,
               window_length: WindowLength = None):
        path, manifest = selected
        if scope == "current_filters" and kind != "submission":
            metadata, content = prepare_export(kind, selected, filters, model_id, origin, detector, classification, detection_id, group_by, level, interval_comparison_id, joint_path_comparison_id, window_length)
            return Response(content, media_type="application/zip", headers={
                "Content-Disposition": f'attachment; filename="{kind}_{manifest["run_id"]}_selection.zip"',
                "X-Celeris-Run": manifest["run_id"], "X-Export-Scope": "current_filters",
                "X-Export-Rows": str(metadata["row_count"]), "X-CSV-SHA256": metadata["csv_sha256"]})
        artifact = next((a for a in manifest["artifacts"] if a["artifact_kind"] == kind), None)
        if artifact is None:
            raise HTTPException(404, "Unknown artifact")
        target = (path / artifact["relative_path"]).resolve()
        if target.parent != path or not target.is_file() or file_hash(target) != artifact["sha256"]:
            raise HTTPException(409, "Artifact integrity failure")
        return FileResponse(target, filename=target.name, headers={"X-Celeris-Run": manifest["run_id"], "X-Export-Scope": "full_run"})

    @app.get("/api/experiments")
    def experiments(selected: Run):
        from .experiment_evidence import inventory
        return {"run_id": selected[1]["run_id"], **inventory(output)}

    def experiment_selection(selected, kind, bundle_id, manifest_sha256, filters, model_id, origin, group_by):
        from .experiment_evidence import evidence
        try:
            return evidence(output, selected, kind, bundle_id, manifest_sha256, filters,
                model=model_id, origin=origin, group=group_by)
        except FileNotFoundError as error:
            raise HTTPException(404, str(error))
        except (OSError, ValueError, KeyError, AssertionError, TypeError) as error:
            raise HTTPException(409, str(error))

    @app.get("/api/experiments/{kind}/{bundle_id}")
    def experiment_detail(kind: str, bundle_id: str, selected: Run, filters: Scope, manifest_sha256: str,
            model_id: str | None = None, origin: Literal["2022-12", "2023-08"] | None = None,
            group_by: Literal["overall", "horizon", "horizon_band", "family", "region", "demand_pattern"] = "overall",
            offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
        metadata, metrics, predictions, gates = experiment_selection(selected, kind, bundle_id,
            manifest_sha256, filters, model_id, origin, group_by)
        def values(frame):
            return json.loads(frame.to_json(orient="records", date_format="iso"))
        return {**metadata, "metrics": values(metrics), "global_gates": values(gates),
            "rows": values(predictions.iloc[offset:offset + limit]), "offset": offset, "limit": limit,
            "total": len(predictions)}

    @app.get("/api/experiments/{kind}/{bundle_id}/export")
    def experiment_export(kind: str, bundle_id: str, selected: Run, filters: Scope, manifest_sha256: str,
            model_id: str | None = None, origin: Literal["2022-12", "2023-08"] | None = None,
            group_by: Literal["overall", "horizon", "horizon_band", "family", "region", "demand_pattern"] = "overall"):
        from .experiment_evidence import evidence_zip
        metadata, metrics, predictions, gates = experiment_selection(selected, kind, bundle_id,
            manifest_sha256, filters, model_id, origin, group_by)
        return Response(evidence_zip(metadata, metrics, predictions, gates), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="development_{bundle_id}.zip"',
            "X-Celeris-Run": selected[1]["run_id"], "X-Experiment-Bundle": bundle_id,
            "X-Experiment-Manifest": manifest_sha256, "X-Export-Rows": str(len(predictions))})

    if ui_directory is not None:
        ui = Path(ui_directory).resolve()
        if not (ui / "index.html").is_file():
            raise ValueError("UI build missing; run npm ci and npm run build in ui/ first")
        app.mount("/assets", StaticFiles(directory=ui / "assets"), name="ui_assets")

        @app.get("/{route:path}", include_in_schema=False)
        def ui_page(route: str):
            if route == "api" or route.startswith("api/"):
                raise HTTPException(404, "Unknown API endpoint")
            return FileResponse(ui / "index.html", headers={"Cache-Control": "no-cache"})

    return app
