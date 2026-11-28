"""Read-only, run-pinned analytical API. No model fits in request handlers."""
import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .storage import file_hash, read_catalog, resolve_run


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
    app = FastAPI(title="Celeris analytical API", version="0.1.0")

    def selected_run(run_id: str | None = None):
        try:
            return resolve_run(output, run_id)
        except FileNotFoundError:
            raise HTTPException(503, "No complete run available. Run the pipeline first.")
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            raise HTTPException(409, str(error))

    Run = Annotated[tuple, Depends(selected_run)]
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
                "COUNT(units_shipped_clean) AS observed_rows FROM observation WHERE run_id = ?" + clause + " GROUP BY month ORDER BY month",
                [manifest["run_id"], *params]))
            priced = any(a["artifact_kind"] == "price_schedule" for a in manifest["artifacts"])
            revenue_columns = (", CASE WHEN COUNT(f.revenue_estimate_usd)=COUNT(*) THEN SUM(f.revenue_estimate_usd) END AS estimated_revenue_usd, "
                               "COUNT(f.price_estimate_usd) AS priced_rows, COUNT(*) AS forecast_rows") if priced else ", NULL AS estimated_revenue_usd"
            forecast = records(db.execute("SELECT t.month, SUM(f.point) AS baseline_point, SUM(f.forecast_integer) AS exported_units" + revenue_columns + " FROM forecast f JOIN test_key t "
                "ON f.run_id=t.run_id AND f.test_row_index=t.test_row_index WHERE t.run_id = ?" + filters.sql("t.")[0] + " GROUP BY t.month ORDER BY t.month",
                [manifest["run_id"], *params]))
        return {"run_id": manifest["run_id"], "checkpoint": manifest["checkpoint"], "history": history,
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

    @app.get("/api/downloads")
    def downloads(selected: Run):
        _, manifest = selected
        return {"run_id": manifest["run_id"], "scope": "full_run", "artifacts": manifest["artifacts"]}

    @app.get("/api/export/{kind}")
    def export(kind: str, selected: Run):
        path, manifest = selected
        artifact = next((a for a in manifest["artifacts"] if a["artifact_kind"] == kind), None)
        if artifact is None:
            raise HTTPException(404, "Unknown artifact")
        target = (path / artifact["relative_path"]).resolve()
        if target.parent != path or not target.is_file() or file_hash(target) != artifact["sha256"]:
            raise HTTPException(409, "Artifact integrity failure")
        return FileResponse(target, filename=target.name, headers={"X-Celeris-Run": manifest["run_id"], "X-Export-Scope": "full_run"})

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
