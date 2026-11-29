import { useEffect } from 'react';
import { DataTable, Empty, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, percent, useApi, type Row } from './state';

export function JointPathEvidence({ params }: { params: URLSearchParams }) {
  const expanded = params.get('joint_paths') === 'show';
  const origin = ['2022-12', '2023-08'].includes(params.get('origin') || '') ? params.get('origin')! : '2023-08';
  const group = ['overall', 'horizon', 'family', 'region', 'actual_basis'].includes(params.get('group_by') || '') ? params.get('group_by')! : 'overall';
  const view = params.get('joint_path_view') === 'windows' ? 'windows' : 'predictions';
  const length = ['1', '3', '6', '12', '19'].includes(params.get('joint_path_window') || '') ? params.get('joint_path_window')! : '3';
  const page = Math.max(0, Math.floor(Number(params.get('joint_path_page')) || 0));
  const result = useApi(expanded ? apiUrl('joint-paths', params, true, {
    origin, group_by: group, view, window_length: length, limit: '20', offset: String(page * 20),
  }) : null);
  useEffect(() => {
    if (result.data?.joint_path_comparison_id && !params.has('joint_path_comparison_id')) {
      changeQuery({ joint_path_comparison_id: result.data.joint_path_comparison_id }, true);
    }
  }, [result.data, params.get('joint_path_comparison_id')]);
  return <Panel title="B1 joint-path validation" note="Saved development experiment · Independent of the point-model selector"
    action={<button onClick={() => changeQuery({ joint_paths: expanded ? null : 'show' })}>{expanded ? 'Hide joint-path evidence' : 'Show joint-path evidence'}</button>}>
    <p className="note">Whole 19-month residual paths preserve donor temporal variation. Cross-series dependence is assumed conditional on a shared historical origin. This evidence does not enable future ranges or procurement; the B1 point is separate from sample P50.</p>
    {expanded && <Status {...result}>{result.data && (!result.data.available ? <p role="status">{result.data.reason}</p> : <>
      <div className="notice"><span><strong>{result.data.global_decision === 'rejected_development_gates' ? 'Joint-path candidate rejected.' : 'Joint-path screens passed; inactive.'}</strong> {number(result.data.global_failed_gates)} of {number(result.data.global_gate_count)} frozen full-population checks failed. Procurement remains unavailable.</span></div>
      <p className="note">{result.data.scope_note} Origin and marginal grouping follow the Accuracy controls above.</p>
      {result.data.total === 0 && <Empty text="No joint-path evidence matches this selection."/>}
      <DataTable caption="Selected B1 path marginal metrics" rows={result.data.metrics} columns={[
        { key: 'origin', label: 'Origin', render: row => month(row.origin) },
        { key: 'value', label: 'Cohort' },
        { key: 'scored_rows', label: 'Original scored labels', numeric: true, render: row => number(row.scored_rows) },
        { key: 'coverage', label: '80% coverage', numeric: true, render: row => percent(row.coverage) },
        { key: 'mean_width', label: 'Mean width', numeric: true, render: row => number(row.mean_width) },
      ]}/>
      <div className="controls">
        <label>Path evidence view<select aria-label="Path evidence view" value={view} onChange={event => changeQuery({ joint_path_view: event.target.value, joint_path_page: null })}>
          <option value="predictions">Monthly quantiles</option><option value="windows">Rolling windows</option>
        </select></label>
        <label>Protection window months<select aria-label="Protection window months" value={length} onChange={event => changeQuery({ joint_path_window: event.target.value, joint_path_page: null })}>
          {[1, 3, 6, 12, 19].map(n => <option key={n} value={n}>{n}</option>)}
        </select></label>
      </div>
      <DataTable caption="Selected B1 path window metrics" rows={result.data.window_metrics} columns={[
        { key: 'value', label: 'Months' },
        { key: 'forecast_groups', label: 'Selected windows', numeric: true, render: row => number(row.forecast_groups) },
        { key: 'truth_groups', label: 'Fully measured windows', numeric: true, render: row => number(row.truth_groups) },
        { key: 'unavailable_truth_groups', label: 'Unknown truth', numeric: true, render: row => number(row.unavailable_truth_groups) },
        { key: 'p90_coverage', label: 'P90 coverage', numeric: true, render: row => percent(row.p90_coverage) },
        { key: 'pinball_90', label: 'P90 pinball loss', numeric: true, render: row => number(row.pinball_90) },
      ]}/>
      <DataTable caption="Saved B1 joint-path evidence" rows={result.data.rows} columns={[
        ...(view === 'windows' ? [{ key: 'start_horizon', label: 'Start horizon' }] : [{ key: 'target_month', label: 'Target', render: (row: Row) => month(row.target_month) }]),
        { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' },
        { key: view === 'windows' ? 'point_sum' : 'prediction', label: 'B1 point', numeric: true, render: row => number(view === 'windows' ? row.point_sum : row.prediction) },
        { key: 'p10', label: 'Sample P10', numeric: true, render: row => number(row.p10) },
        { key: 'sample_p50', label: 'Sample P50', numeric: true, render: row => number(row.sample_p50) },
        { key: 'p90', label: 'Sample P90', numeric: true, render: row => number(row.p90) },
        { key: 'actual_value', label: 'Saved actual', numeric: true, render: row => number(row.actual_value) },
        { key: 'truth_available', label: 'Measured scoring truth', render: row => (view === 'windows' ? row.truth_available : row.scoring_eligible) ? 'Available' : 'Unknown / excluded' },
      ]}/>
      <div className="pager"><span>{number(result.data.total)} matching rows · Page {page + 1} of {Math.max(1, Math.ceil(result.data.total / 20))}</span><div>
        <button aria-label="Previous joint-path page" disabled={page === 0} onClick={() => changeQuery({ joint_path_page: String(page - 1) })}>Previous</button>
        <button aria-label="Next joint-path page" disabled={(page + 1) * 20 >= result.data.total} onClick={() => changeQuery({ joint_path_page: String(page + 1) })}>Next</button>
      </div></div>
      <div className="controls">
        <button onClick={() => changeQuery({ drawer: 'downloads', export_kind: view === 'windows' ? 'joint_path_windows' : 'joint_path_predictions' })}>Export path evidence</button>
        <button onClick={() => changeQuery({ drawer: 'downloads', export_kind: 'joint_path_window_metrics' })}>Export path window metrics</button>
      </div>
      <details><summary>Frozen full-population gates and aggregate truth</summary>
        <p className="note">These tables always show the complete original comparison, regardless of filters. Partial scored-component totals are descriptive and cannot validate the full population.</p>
        <DataTable caption="Full-population path aggregate validation" rows={result.data.global_sum_metrics.filter((row: Row) => row.kind === 'aggregate')} columns={[
          { key: 'origin', label: 'Origin', render: row => month(row.origin) }, { key: 'dimension', label: 'Grouping' }, { key: 'population', label: 'Population' },
          { key: 'truth_groups', label: 'Fully measured groups', numeric: true, render: row => number(row.truth_groups) },
          { key: 'unavailable_truth_groups', label: 'Unknown truth', numeric: true, render: row => number(row.unavailable_truth_groups) },
          { key: 'p90_coverage', label: 'P90 coverage', numeric: true, render: row => percent(row.p90_coverage) },
        ]}/>
        <DataTable caption="Failed full-population joint-path gates" rows={result.data.global_gates.filter((row: Row) => !row.passed)} columns={[
          { key: 'origin', label: 'Origin' }, { key: 'dimension', label: 'Grouping' }, { key: 'value', label: 'Cohort' }, { key: 'gate', label: 'Failed check' },
        ]}/>
        {['donors', 'pooling', 'dependence', 'window_validation', 'aggregate_validation', 'production'].map(key => <p className="note" key={key}>{result.data!.policy[key]}</p>)}
      </details>
      <p className="note">Comparison <code className="hash">{result.data.joint_path_comparison_id}</code></p>
    </>)}</Status>}
  </Panel>;
}
