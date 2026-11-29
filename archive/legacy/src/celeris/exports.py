"""Deterministic analytical CSV packages with explicit selection and provenance."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import pandas as pd

from .backtest import DEVELOPMENT_END, DEVELOPMENT_ORIGINS, aggregate_metrics
from .contracts import KEY
from .stockouts import filter_stockouts
from .storage import file_hash, validate_artifacts

EXPORT_KINDS = {"cleaned_history", "forecast", "backtest_predictions", "metrics", "quality_issues", "expert_anomalies", "reconciliation", "interval_predictions", "interval_metrics"}
EXPORT_KINDS.update({'joint_path_predictions', 'joint_path_windows', 'joint_path_metrics', 'joint_path_window_metrics'})
EXPORT_KINDS.update({'final_predictions', 'final_metrics'})
SCOPE_NOTES = {
    'final_predictions': 'Frozen March 2025 B2 holdout predictions, including original missing/ineligible truth. All matching origin-assigned commercial rows; no retuning or model selection.',
    'final_metrics': 'Ratios recomputed on the selected frozen B2 holdout labels. Full-population results, selected policy and capability blocks remain unchanged.',
    'joint_path_predictions': 'Inactive B1 development joint-path quantiles with unchanged original forecasts, labels and masks. B1 point is not sample P50. All matching leaves; no future ranges or procurement.',
    'joint_path_windows': 'Saved rolling development windows with every component inside the selected commercial scope. Missing/ineligible actual components make window truth unknown. Quantiles sum within samples first. Original full-cohort rejection is unchanged.',
    'joint_path_metrics': 'Marginal metrics recomputed on selected original B1 development scoring labels. Frozen global gates/decision remain unchanged; no production uncertainty or procurement is enabled.',
    'joint_path_window_metrics': 'Window metrics recomputed on complete selected windows with all original measured scoring components. Unknown truth remains excluded from coverage with explicit counts. Full-population aggregate diagnostics are separate and never replaced by partial totals.',
    'interval_predictions': 'Saved B1 development interval candidate with original points, labels and scoring masks; commercial assignments are frozen at the issue origin. Unsupported bounds remain null. No active future intervals, aggregate quantiles or model promotion.',
    'interval_metrics': 'Coverage and width recomputed per origin on selected original B1 development scoring populations. Missing intervals count as uncovered in coverage; coverage_on_available is separate. Frozen full-cohort gates remain unchanged. No active future intervals or aggregate quantiles.',
    'reconciliation': 'Monthly bottom-up totals for the selected level and commercial scope. Each original test row contributes once per level. Continuous points and sums of rounded leaf units are separate; missing revenue remains unknown. Levels are alternative views, not additive to one another. No aggregate quantiles are available.',
    "cleaned_history": "Canonical history through March 2025; same-month commercial assignments. Missing values remain blank and observed zeros remain zero.",
    "forecast": "Saved analytical forecast with matching test assignments, in original test-row order. Continuous points and rounded export units are separate columns; this is not the official submission.",
    "backtest_predictions": "Saved development forecasts and original scoring masks; assignments are frozen at each forecast origin. No rows are dropped for missing or excluded truth.",
    "metrics": "Recomputed by model and origin on the selected saved development predictions. Ratios use additive error and actual totals; zero denominators are blank. No model promotion or locked evaluation.",
    "quality_issues": "Dated quality issues through March 2025; commercial filters require a matching canonical observation in the same month. Undated issues remain in full-run artifacts.",
    "expert_anomalies": "Saved development findings; commercial filters match assignments in the evidence window while retaining each finding's full evidence. Detector and classification filters apply.",
}


def analytical_frame(kind, source, manifest, filters, model_id=None, origin=None, group_by="overall"):
    artifacts = {a["artifact_kind"]: a for a in manifest["artifacts"]}
    consumed = {}

    def read(name):
        if name not in artifacts:
            raise ValueError(f"Saved {name} is unavailable for this run")
        artifact = artifacts[name]
        validate_artifacts(source, {"artifacts": [artifact]})
        frame = pd.read_parquet(source / artifact["relative_path"])
        if "run_id" in frame and not frame.run_id.eq(manifest["run_id"]).all():
            raise ValueError("Export source contains another run")
        consumed[name] = artifact["sha256"]
        return frame

    if kind == "cleaned_history":
        rows = read("observation")
        rows = filter_stockouts(rows.loc[rows.month.le(DEVELOPMENT_END)], filters).sort_values(KEY)
    elif kind == "forecast":
        rows, keys = read("forecast"), read("test_key")
        identity = ["test_row_index", *KEY]
        if rows.test_row_index.duplicated().any() or keys.test_row_index.duplicated().any():
            raise ValueError("Forecast export requires unique test indices")
        try:
            pd.testing.assert_frame_equal(rows[identity].sort_values("test_row_index").reset_index(drop=True),
                keys[identity].sort_values("test_row_index").reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError("Forecast export differs from saved test keys") from error
        rows = rows.merge(keys[["test_row_index", "family", "channel", "customer_name"]], on="test_row_index", validate="one_to_one")
        rows = filter_stockouts(rows, filters).sort_values("test_row_index")
    elif kind in {"backtest_predictions", "metrics"}:
        rows = read("backtest_prediction")
        if (not rows.origin_month.isin(pd.to_datetime(list(DEVELOPMENT_ORIGINS))).all()
                or rows.target_month.gt(DEVELOPMENT_END).any()):
            raise ValueError("Analytical backtest export cannot include locked or nondevelopment targets")
        rows = filter_stockouts(rows, filters)
        if model_id:
            rows = rows.loc[rows.model_id.eq(model_id)]
        if origin:
            rows = rows.loc[rows.origin_month.eq(pd.Timestamp(origin))]
        rows = rows.sort_values(["model_id", "origin_month", "target_month", "sku_id", "region"])
        if kind == "metrics":
            columns = ["model_id", "origin_month", "n", "predicted_rows", "unscored_rows", "series_n", "abs_error_sum",
                       "error_sum", "actual_sum", "mae", "wape", "bias", "scoring_coverage", "interval_coverage", "pinball_loss"]
            dimensions = ["model_id", "origin_month"] + ([group_by] if group_by != "overall" else [])
            if group_by != "overall":
                columns.insert(2, group_by)
            rows = aggregate_metrics(rows, dimensions).reindex(columns=columns)
            rows.insert(0, "run_id", manifest["run_id"])
    elif kind == "quality_issues":
        rows = read("quality_issue")
        rows = rows.loc[rows.month.le(DEVELOPMENT_END)]
        if any(filters.model_dump().values()):
            assignments = filter_stockouts(read("observation"), filters)
            rows = rows.merge(assignments[KEY], on=KEY, how="inner", validate="many_to_one")
        rows = rows.sort_values("issue_id")
    else:
        raise ValueError("Unsupported analytical export")
    return rows, consumed


def export_package(kind, rows, source, manifest, filters, view_filters, consumed, detection=None, interval=None, joint_path=None, final=None):
    csv = rows.copy()
    for column in csv:
        if pd.api.types.is_datetime64_any_dtype(csv[column]):
            monthly = column == "month" or column.endswith("_month") or column in {"window_start", "window_end"}
            csv[column] = csv[column].dt.strftime("%Y-%m" if monthly else "%Y-%m-%dT%H:%M:%S")
    data = csv.to_csv(index=False, lineterminator="\n").encode("utf-8")
    normalized = {key: sorted(set(value if isinstance(value, list) else [value]))
                  for key, value in filters.model_dump().items() if value}
    metadata = {"export_schema_version": 1, "kind": kind, "run_id": manifest["run_id"], "scope": "current_filters",
        "filters": normalized, "view_filters": view_filters, "row_count": len(rows), "columns": list(csv.columns),
        "csv_filename": kind + ".csv", "csv_sha256": sha256(data).hexdigest(), "csv_bytes": len(data),
        "source_manifest_sha256": file_hash(source / "manifest.json"), "source_artifact_hashes": consumed,
        "scope_note": SCOPE_NOTES[kind], "pagination": "All matching rows; displayed page and page size are ignored.",
        "encoding": "UTF-8", "missing_values": "Empty CSV fields; numeric zeros are preserved.",
        "precision": "Underlying numerical values without UI abbreviation; monthly dates use YYYY-MM.",
        "detection_id": detection["detection_id"] if detection else None}
    if detection:
        metadata["detection_manifest_sha256"] = detection["manifest_sha256"]
        metadata["detection_artifact_hashes"] = detection["artifact_hashes"]
    if interval:
        metadata['interval_comparison_id'] = interval['interval_comparison_id']
        metadata['interval_manifest_sha256'] = interval['manifest_sha256']
        metadata['interval_artifact_hashes'] = interval['artifact_hashes']
        metadata['interval_policy'] = interval['policy']
        metadata['global_interval_decision'] = interval['global_decision']
    if joint_path:
        metadata.update(joint_path)
    if final:
        metadata['final_policy'] = final['policy']
        metadata['global_final_summary'] = final['summary']
        metadata['final_decision'] = final['decision']
    content = BytesIO()
    with ZipFile(content, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in [(kind + ".csv", data), ("metadata.json", json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")]:
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, value)
    return metadata, content.getvalue()
