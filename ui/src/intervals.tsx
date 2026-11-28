import { useEffect, useState } from 'react';
import { DataTable, Empty, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, percent, useApi, type Row } from './state';

export function IntervalEvidence({ params }: { params: URLSearchParams }) {
  const expanded = params.get('intervals') === 'show';
  const [boundsOpen, setBoundsOpen] = useState(false);
  const origin = ['2022-12', '2023-08'].includes(params.get('origin') || '') ? params.get('origin')! : '2023-08';
  const group = ['overall', 'horizon', 'family', 'region', 'actual_basis'].includes(params.get('group_by') || '') ? params.get('group_by')! : 'overall';
  const page = Math.max(0, Math.floor(Number(params.get('interval_page')) || 0));
  const result = useApi(expanded ? apiUrl('intervals', params, true, { origin, group_by: group, limit: '20', offset: String(page * 20) }) : null);
  useEffect(() => {
    if (result.data?.interval_comparison_id && !params.has('interval_comparison_id')) changeQuery({ interval_comparison_id: result.data.interval_comparison_id }, true);
  }, [result.data, params.get('interval_comparison_id')]);
  return <Panel title="B1 interval validation" note="Saved development comparison · Independent of the point-model selector"
    action={<button onClick={() => changeQuery({ intervals: expanded ? null : 'show' })}>{expanded ? 'Hide interval evidence' : 'Show interval evidence'}</button>}>
    <p className="note">Nominal 80% marginal bounds around unchanged B1 points. Empirical coverage is descriptive; overlapping folds are dependent. This comparison does not enable future forecast ranges, aggregate quantiles or procurement.</p>
    {expanded && <Status {...result}>{result.data && (!result.data.available ? <p role="status">{result.data.reason}</p> : <>
      <div className="notice"><span><strong>{result.data.global_decision === 'passes_development_screens_not_activated' ? 'Passed development screens; inactive.' : 'Rejected by development gates.'}</strong> {number(result.data.global_gate_count - result.data.global_failed_gates)} of {number(result.data.global_gate_count)} frozen full-cohort checks passed. This decision retains the complete original population.</span></div>
      <p className="note">{result.data.scope_note} Origin and grouping follow the Accuracy controls above. Coverage counts unsupported scored rows as uncovered; mean width and interval score use available scored bounds.</p>
      {result.data.metrics.length ? <DataTable caption="Selected B1 interval validation metrics" rows={result.data.metrics} columns={[
        { key: 'origin', label: 'Origin', render: row => month(row.origin) },
        ...(group === 'overall' ? [] : [{ key: 'value', label: group.replaceAll('_', ' ') }]),
        { key: 'scored_rows', label: 'Original scored labels', numeric: true, render: row => number(row.scored_rows) },
        { key: 'interval_scored_rows', label: 'Scored bounds', numeric: true, render: row => number(row.interval_scored_rows) },
        { key: 'coverage', label: 'Coverage', numeric: true, render: row => percent(row.coverage) },
        { key: 'availability', label: 'Forecast availability', numeric: true, render: row => percent(row.availability) },
        { key: 'mean_width', label: 'Mean width · units', numeric: true, render: row => number(row.mean_width) },
        { key: 'interval_score', label: 'Interval score', numeric: true, render: row => number(row.interval_score) },
        { key: 'width_to_actual', label: 'Width / actual', numeric: true, render: row => number(row.width_to_actual) },
      ]}/> : <Empty text="No interval forecasts match this selection."/>}
      <details open={boundsOpen} onToggle={event => setBoundsOpen(event.currentTarget.open)}><summary>Saved development bounds · {number(result.data.total)} forecast rows</summary>
        {result.data.rows.length > 0 && <DataTable caption="Saved B1 development intervals" rows={result.data.rows} columns={[
          { key: 'target_month', label: 'Target', render: row => month(row.target_month) }, { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' },
          { key: 'prediction', label: 'B1 point', numeric: true, render: row => number(row.prediction) },
          { key: 'lower_80', label: 'Lower bound', numeric: true, render: row => number(row.lower_80) },
          { key: 'upper_80', label: 'Upper bound', numeric: true, render: row => number(row.upper_80) },
          { key: 'actual_value', label: 'Saved actual', numeric: true, render: row => number(row.actual_value) },
          { key: 'scoring_eligible', label: 'Original scored label', render: row => row.scoring_eligible ? 'Yes' : 'Excluded' },
          { key: 'interval_status', label: 'Bound basis', render: row => row.interval_status.replaceAll('_', ' ') },
        ]}/>}
        <div className="pager"><span>Page {page + 1} of {Math.max(1, Math.ceil(result.data.total / 20))}</span><div>
          <button aria-label="Previous interval page" disabled={page === 0} onClick={() => changeQuery({ interval_page: String(page - 1) })}>Previous</button>
          <button aria-label="Next interval page" disabled={(page + 1) * 20 >= result.data.total} onClick={() => changeQuery({ interval_page: String(page + 1) })}>Next</button>
        </div></div>
      </details>
      <div className="controls"><button onClick={() => changeQuery({ drawer: 'downloads', export_kind: 'interval_predictions' })}>Export development intervals</button>
        <button onClick={() => changeQuery({ drawer: 'downloads', export_kind: 'interval_metrics' })}>Export interval metrics</button></div>
      <details><summary>Frozen method and full-population coverage</summary>
        <DataTable caption="Full-population B1 interval coverage" rows={result.data.global_metrics.filter((row: Row) => row.origin !== 'pooled')} columns={[
          { key: 'origin', label: 'Origin', render: row => month(row.origin) },
          { key: 'scored_rows', label: 'Scored labels', numeric: true, render: row => number(row.scored_rows) },
          { key: 'coverage', label: 'Coverage', numeric: true, render: row => percent(row.coverage) },
          { key: 'mean_width', label: 'Mean width', numeric: true, render: row => number(row.mean_width) },
        ]}/>
        {['pooling', 'weighting', 'interval', 'interpretation', 'dependence', 'gate_policy'].map(key => <p className="note" key={key}>{result.data!.policy[key]}</p>)}
      </details>
      <p className="note">Comparison <code className="hash">{result.data.interval_comparison_id}</code></p>
    </>)}</Status>}
  </Panel>;
}
