import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from celeris.api import create_app
from celeris.contracts import PipelineConfig
from celeris.pipeline import run_pipeline, validate_run


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("celeris")
    common = {"Product_Family": "Parts", "Business_Unit": "Manufacturing", "SKU_ID": "PMP-001",
              "SKU_Description": "Part", "Customer_Name": "Acme", "Sales_Channel": "Direct OEM", "Region": "India"}
    train = pd.DataFrame([{**common, "Record_ID": "A", "Date": "2026-01", "Year": "2026", "Month": "1",
        "Units_Sold": "0", "Unit_Price_USD": "10", "Revenue_USD": "0", "Load_Timestamp": "2026-02-01"},
        {**common, "Record_ID": "B", "Date": "2026-03", "Year": "2026", "Month": "3",
        "Units_Sold": "-", "Unit_Price_USD": "10", "Revenue_USD": "", "Load_Timestamp": "2026-04-01"},
        {**common, "Record_ID": "C", "Date": "2062-10", "Year": "2025", "Month": "10",
        "Units_Sold": "100", "Unit_Price_USD": "10", "Revenue_USD": "1000", "Load_Timestamp": "2026-11-01"}])
    test = pd.DataFrame([{**common, "Date": d.strftime("%Y-%m"), "Year": str(d.year), "Month": str(d.month)}
                        for d in pd.date_range("2026-11-01", "2028-05-01", freq="MS")])
    frames = {"train": train, "test": test, "sku_master": pd.DataFrame([{k: common[k] for k in ["SKU_ID", "Product_Family", "Business_Unit", "SKU_Description"]}]).assign(
        Size_Class="Small", Powertrain_Application="Universal", Launch_Date="2020-01", EOL_Date="", Replaces_SKU="", Lifecycle_Status="Active"),
        "inventory_stockouts": pd.DataFrame({"Date": ["2026-01"], "SKU_ID": ["PMP-001"], "Region": ["India"],
            "Requested_Units": ["0"], "Carried_In_Units": ["0"], "Shipped_Units": ["0"], "Backordered_Units": ["0"],
            "Lost_Units": ["0"], "Fill_Rate_Pct": ["100"], "Stockout_Days": ["0"], "Reason": ["test"]}),
        "events_calendar": pd.DataFrame({"Event_ID": ["E"], "Start_Date": ["2026-01"], "End_Date": ["2026-01"], "Scope_Type": ["Global"],
            "Scope_Value": ["All"], "Event_Type": ["Holiday"], "Description": ["test"]}),
        "macro_indicators": pd.DataFrame({"Date": ["2026-01"], "Year": ["2026"], "Month": ["1"], "ISM_Manufacturing_PMI": ["50"]}),
        "sample_submission": pd.DataFrame(columns=["Date", "SKU_ID", "Region", "Units_Sold_Forecast"])}
    archive = root / "fixture.zip"
    with ZipFile(archive, "w") as zipfile:
        for name, frame in frames.items():
            zipfile.writestr(f"input/{name}.csv", frame.to_csv(index=False))
    config = PipelineConfig(expected_test_rows=19)
    path, report = run_pipeline(archive, root / "outputs", config)
    return root, path, report, archive, config


def test_pipeline_states_ledger_and_persisted_contract(tiny_run):
    root, path, report, _, _ = tiny_run
    assert validate_run(root / "outputs")["submission_rows"] == 19
    history = pd.read_parquet(path / "observation.parquet")
    assert history.observation_state.tolist()[:3] == ["observed", "row_missing", "target_missing"]
    assert history.target_value.iloc[0] == 0 and history.target_value.iloc[1:].isna().all()
    assert report["dispositions"]["train"]["quarantined"] == 1
    assert sum(report["dispositions"]["train"].values()) == 3
    assert report["unique_affected_rows"] <= report["raw_rows"]


def test_api_filters_evidence_pagination_and_exports(tiny_run):
    root, path, _, _, _ = tiny_run
    with TestClient(create_app(root / "outputs")) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/api/forecast?region=India&limit=2").json()["total"] == 19
        assert len(client.get("/api/forecast?limit=2").json()["rows"]) == 2
        assert client.get("/api/forecast?region=Europe").json()["total"] == 0
        assert client.get("/api/forecast", params={"sku": "x' OR 1=1 --"}).json()["total"] == 0
        assert client.get("/api/history?limit=1001").status_code == 422
        assert client.get("/api/overview").json()["forecast_units"] == 0
        bounds = {"history_start": "2019-01", "history_end": "2026-10", "forecast_end": "2028-05"}
        assert client.get("/api/overview").json()["timeline"] == bounds
        assert client.get("/api/overview?region=Europe").json()["timeline"] == bounds
        assert client.get("/api/accuracy").status_code == 409
        assert client.get("/api/prices?region=Europe").json()["total"] == 0
        assert client.get("/api/prices?region=India").json()["total"] > 0
        issue = client.get("/api/issues").json()["rows"][0]["issue_id"]
        assert client.get(f"/api/evidence/{issue}").json()["source_rows"]
        assert client.get("/api/evidence/not-found").status_code == 404
        exported = client.get("/api/export/submission?region=Europe")
        assert exported.content == (path / "submission.csv").read_bytes()
        assert exported.headers["X-Export-Scope"] == "full_run"
        assert client.get("/api/export/not-allowlisted").status_code == 404
        assert client.get("/api/run", params={"run_id": "../escape"}).status_code == 409


def test_mix_seasonal_and_flag_timeline(tiny_run):
    root, _, _, _, _ = tiny_run
    with TestClient(create_app(root / "outputs")) as client:
        mix = client.get("/api/mix").json()
        assert [dimension["dimension"] for dimension in mix["dimensions"]] == ["family", "region", "channel"]
        family = next(dimension for dimension in mix["dimensions"] if dimension["dimension"] == "family")
        assert [(row["name"], row["observed_rows"]) for row in family["rows"]] == [("Parts", 1)]
        assert client.get("/api/mix?region=Europe").json()["dimensions"][0]["rows"] == []
        seasonal = client.get("/api/seasonal").json()
        assert seasonal["status"] == "insufficient_calendar_support"
        assert len(seasonal["months"]) == 12 and all(month["seasonal_index"] is None for month in seasonal["months"])
        assert client.get("/api/seasonal?family=Unknown").json()["years"] == []
        timeline = client.get("/api/anomalies/timeline").json()
        assert client.get("/api/anomalies/timeline?family=Unknown").json()["months"] == []
        assert all(entry["month"] for entry in timeline["months"])
        evidence = [entry["first_issue_id"] for entry in timeline["months"] if entry["first_issue_id"]]
        assert all(client.get(f"/api/evidence/{issue_id}").status_code == 200 for issue_id in evidence)



def test_failed_pipeline_preserves_active_and_repeated_output_is_deterministic(tiny_run):
    root, path, _, archive, config = tiny_run
    pointer = root / "outputs" / "active_run.json"
    before = pointer.read_bytes()
    with pytest.raises(ValueError):
        run_pipeline(archive, root / "outputs", config.model_copy(update={"expected_test_rows": 20}))
    assert pointer.read_bytes() == before
    second, _ = run_pipeline(archive, root / "outputs", config)
    assert second != path
    assert (second / "submission.csv").read_bytes() == (path / "submission.csv").read_bytes()
    assert json.loads(pointer.read_text())["run_id"] == second.name


def test_api_without_active_run(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/health").json()["status"] == "no_active_run"
        assert client.get("/api/overview").status_code == 503
        assert client.get('/api/runs').json()['runs'] == []
        assert client.get('/api/runs').json()['active_run_id'] is None


def test_overview_state_proportions_and_request_coverage_keep_unknowns(tiny_run):
    root, path, _, _, _ = tiny_run
    history = pd.read_parquet(path / 'observation.parquet')
    with TestClient(create_app(root / 'outputs')) as client:
        payload = client.get('/api/overview').json()
        for row in payload['history']:
            original = history[history.month.eq(pd.Timestamp(row['month']))]
            assert row['calendar_rows'] == len(original)
            keys = ['state_observed_rows', 'state_observed_zero_rows', 'inactive_rows',
                    'target_missing_rows', 'row_missing_rows', 'quarantined_rows']
            assert sum(row[key] for key in keys) == row['calendar_rows']
            assert row['request_rows'] == original.demand_requested.notna().sum()
            assert row['observed_rows'] == original.units_shipped_clean.notna().sum()
        january, february = payload['history'][:2]
        assert january['state_observed_zero_rows'] == 1
        assert january['state_observed_rows'] == 0
        assert january['actual_shipments'] == january['known_requested'] == 0
        assert january['request_rows'] == 1
        assert february['row_missing_rows'] == 1
        assert february['actual_shipments'] is None and february['known_requested'] is None
        assert february['request_rows'] == 0
        assert client.get('/api/overview?region=Unknown').json()['history'] == []


def test_saved_run_catalogue_is_read_only_and_omits_incomplete_folders(tiny_run):
    root, path, _, _, _ = tiny_run
    output = root / 'outputs'
    pointer = (output / 'active_run.json').read_bytes()
    manifest = (path / 'manifest.json').read_bytes()
    incomplete = output / 'runs' / 'incomplete'
    incomplete.mkdir(exist_ok=True)
    (incomplete / 'manifest.json').write_text('{"status": "incomplete"}')
    try:
        with TestClient(create_app(output)) as client:
            payload = client.get('/api/runs').json()
            entry = next(row for row in payload['runs'] if row['run_id'] == path.name)
            assert entry['selected_model'] == 'B1'
            assert entry['frozen_point'] is False
            assert entry['catalogue_correction'] is False
            assert payload['active_run_id'] == json.loads(pointer)['run_id']
            assert payload['unavailable_count'] == 1
            assert not any(row['run_id'] == 'incomplete' for row in payload['runs'])
            assert client.get('/api/run', params={'run_id': path.name}).status_code == 200
        assert (output / 'active_run.json').read_bytes() == pointer
        assert (path / 'manifest.json').read_bytes() == manifest
    finally:
        (incomplete / 'manifest.json').unlink()
        incomplete.rmdir()


def test_multiselect_filters_facets_and_pinned_exports(tiny_run):
    root, path, _, _, _ = tiny_run
    with TestClient(create_app(root / "outputs")) as client:
        params = [("run_id", path.name), ("region", "India"), ("region", "Europe")]
        assert client.get("/api/forecast", params=params).json()["total"] == 19
        assert client.get("/api/forecast", params=params + [("customer", "Unknown")]).json()["total"] == 0
        assert client.get("/api/forecast", params=[("sku", "PMP-001"), ("sku", "x' OR 1=1 --")]).json()["total"] == 19
        facets = client.get("/api/filters", params=params).json()
        assert facets["filters"]["sku_id"] == ["PMP-001"]
        assert facets["counts"]["sku_id"][0]["assignment_rows"] > 19
        # Ignore the facet's own selection, but respect the other dimensions.
        facets = client.get("/api/filters", params={"family": "Unknown", "run_id": path.name}).json()
        assert facets["filters"]["family"] == ["Parts"]
        assert facets["filters"]["sku_id"] == []
        facets = client.get("/api/filters", params={"sku": "Unknown", "run_id": path.name}).json()
        assert facets["filters"]["family"] == ["Parts"]  # Parent family can recover an invalid child selection.
        export = client.get("/api/export/submission", params=params + [("customer", "Unknown")])
        assert export.content == (path / "submission.csv").read_bytes()
        assert export.headers["X-Celeris-Run"] == path.name


def test_optional_ui_serves_deep_links_without_hiding_api_errors(tmp_path):
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "assets").mkdir()
    (ui / "index.html").write_text("<html>Celeris</html>")
    (ui / "assets" / "app.js").write_text("console.log('fixture')")
    with TestClient(create_app(tmp_path / "outputs", ui)) as client:
        for route in ["/", "/overview", "/demand?tab=explorer", "/planning", "/evidence", "/missing-workspace"]:
            assert client.get(route).text == "<html>Celeris</html>"
        assert client.get("/assets/app.js").status_code == 200
        assert client.get("/api/missing").status_code == 404
        assert client.get("/api/overview").status_code == 503
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/docs").status_code == 200
    with pytest.raises(ValueError, match="UI build missing"):
        create_app(tmp_path, tmp_path / "missing")
