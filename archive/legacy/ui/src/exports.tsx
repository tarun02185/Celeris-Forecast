import { Download } from 'lucide-react';
import { Status } from './components';
import { apiUrl, changeQuery, filters, number, useApi } from './state';
import { reconciliationLevel, reconciliationLevels } from './reconciliation';

const kinds: Record<string, string> = {
  final_predictions: 'Frozen final predictions', final_metrics: 'Frozen final metrics',
  joint_path_predictions: 'B1 development path quantiles', joint_path_windows: 'B1 development path windows',
  joint_path_metrics: 'B1 path marginal metrics', joint_path_window_metrics: 'B1 path window metrics',
  interval_predictions: 'B1 development intervals', interval_metrics: 'B1 interval validation metrics',
  reconciliation: 'Reconciled point totals',
  forecast: 'Analytical forecast', cleaned_history: 'Development cleaned history',
  backtest_predictions: 'Development predictions', metrics: 'Development metrics',
  quality_issues: 'Development quality issues', expert_anomalies: 'Expert anomaly findings',
};

export function AnalyticalExports({ params }: { params: URLSearchParams }) {
  const selected = params.get('export_kind') || (params.get('tab') === 'accuracy' ? 'metrics' : params.get('tab') === 'anomalies' ? 'expert_anomalies' : 'forecast');
  const kind = Object.hasOwn(kinds, selected) ? selected : 'forecast';
  const backtest = ['metrics', 'backtest_predictions'].includes(kind);
  const intervals = ['interval_predictions', 'interval_metrics'].includes(kind);
  const jointPaths = kind.startsWith('joint_path_');
  const extra = {
    joint_path_comparison_id: jointPaths ? params.get('joint_path_comparison_id') || '' : '',
    window_length: ['joint_path_windows', 'joint_path_window_metrics'].includes(kind) ? params.get('joint_path_window') || '3' : '',
    interval_comparison_id: intervals ? params.get('interval_comparison_id') || '' : '',
    level: kind === 'reconciliation' ? reconciliationLevel(params) : '',
    model_id: intervals || jointPaths ? 'B1' : backtest ? params.get('model') || '' : '',
    origin: backtest || intervals || jointPaths ? params.get('origin') || (params.get('tab') === 'accuracy' ? '2023-08' : '') : '',
    group_by: kind === 'final_metrics' ? params.get('final_group') || 'overall' : ['metrics', 'interval_metrics', 'joint_path_metrics'].includes(kind) ? params.get('group_by') || 'overall' : '',
    detector: kind === 'expert_anomalies' ? params.get('detector') || '' : '',
    classification: kind === 'expert_anomalies' ? params.get('classification') || '' : '',
    detection_id: kind === 'expert_anomalies' ? params.get('detection_id') || '' : '',
  };
  const preview = useApi(apiUrl('export-preview/' + kind, params, true, extra));
  const selections = filters.flatMap(key => params.getAll(key).map(value => `${key}: ${value}`));
  return <section aria-labelledby="analytical-export-title">
    <h3 id="analytical-export-title">Export current selection</h3>
    <p>Download a CSV with scope, row count and integrity metadata in one ZIP. Exports include every matching row across all pages.</p>
    {(params.has('start_month') || params.has('end_month')) && <p className="note">The timeline viewport does not restrict downloads. Commercial and dataset filters below define this export.</p>}
    <p className="note">{selections.length ? selections.join(' · ') : 'All commercial assignments selected.'}</p>
    <label className="search">Analytical dataset<select aria-label="Analytical dataset" value={kind} onChange={event => changeQuery({ export_kind: event.target.value })}>
      {Object.entries(kinds).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
    </select></label>
    {kind === 'reconciliation' && <label className="search">Grouping<select aria-label="Export reconciliation grouping" value={reconciliationLevel(params)} onChange={event => changeQuery({ reconciliation_level: event.target.value, reconciliation_page: null })}>
      {Object.entries(reconciliationLevels).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
    </select></label>}
    <Status {...preview}>{preview.data && <div className="artifact">
      <p><strong>{number(preview.data.row_count)} matching rows</strong> · {number(preview.data.csv_bytes / 1024)} KB CSV</p>
      <p className="note">{preview.data.scope_note}</p>
      {Object.keys(preview.data.view_filters).length > 0 && <p className="note">View selection: {Object.entries(preview.data.view_filters).map(([key, value]) => `${key.replaceAll('_', ' ')}: ${value}`).join(' · ')}</p>}
      {preview.data.row_count === 0 && <p>No rows match this selection. The download includes CSV headers and the selection metadata.</p>}
      <a className="button primary" href={apiUrl('export/' + kind, params, true, {
        ...extra, scope: 'current_filters', run_id: preview.data.run_id, detection_id: preview.data.detection_id || '',
        interval_comparison_id: preview.data.interval_comparison_id || '',
        joint_path_comparison_id: preview.data.joint_path_comparison_id || '',
      })}><Download size={16}/>Download selected CSV + metadata</a>
      <details><summary>Selection integrity</summary><dl><dt>Saved run</dt><dd className="mono hash">{preview.data.run_id}</dd>
        {preview.data.detection_id && <><dt>Detector bundle</dt><dd className="mono hash">{preview.data.detection_id}</dd></>}
        {preview.data.interval_comparison_id && <><dt>Interval comparison</dt><dd className="mono hash">{preview.data.interval_comparison_id}</dd></>}
        {preview.data.joint_path_comparison_id && <><dt>Joint-path comparison</dt><dd className="mono hash">{preview.data.joint_path_comparison_id}</dd></>}
        <dt>CSV SHA-256</dt><dd className="mono hash">{preview.data.csv_sha256}</dd></dl></details>
    </div>}</Status>
  </section>;
}
