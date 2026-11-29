import { DataTable, Empty, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, percent, useApi, type Row } from './state';

export function FinalEvaluation({ params }: { params: URLSearchParams }) {
  const group = ['overall', 'horizon', 'family', 'region', 'actual_basis'].includes(params.get('final_group') || '') ? params.get('final_group')! : 'overall';
  const page = Math.max(0, Math.floor(Number(params.get('final_page')) || 0));
  const result = useApi(apiUrl('final-evaluation', params, true, { group_by: group, limit: '20', offset: String(page * 20) }));
  return <Panel title="Frozen final evaluation" note="March 2025 origin · April 2025–October 2026 holdout · Selected B2 policy">
    <p className="note">Predictions were saved before scoring. The holdout did not change the model, settings or validation blocks. This is separate from the development comparison above.</p>
    <label>Final evaluation grouping<select value={group} onChange={e => changeQuery({ final_group: e.target.value, final_page: null })}>{['overall', 'horizon', 'family', 'region', 'actual_basis'].map(g => <option key={g} value={g}>{g.replace('_', ' ')}</option>)}</select></label>
    <Status {...result}>{result.data && (result.data.status === 'unavailable' ? <p role="status">{result.data.reason}</p> : <>
      <p className="note">{result.data.scope_note}</p>
      {result.data.metrics.length ? <DataTable caption="Selected final evaluation metrics" rows={result.data.metrics} columns={[
        { key: 'model_id', label: 'Model' }, ...(group === 'overall' ? [] : [{ key: group, label: group.replace('_', ' ') }]),
        { key: 'wape', label: 'WAPE', numeric: true, render: r => percent(r.wape) },
        { key: 'bias', label: 'Bias', numeric: true, render: r => percent(r.bias) },
        { key: 'mae', label: 'MAE · units', numeric: true, render: r => number(r.mae) },
        { key: 'n', label: 'Scored labels', numeric: true, render: r => number(r.n) },
        { key: 'unscored_rows', label: 'Unscored rows', numeric: true, render: r => number(r.unscored_rows) },
      ]}/> : <Empty text="No evaluable final labels match this selection."/>}
      <details><summary>Full-population result and validation blocks</summary>
        <p>{number(result.data.summary.metrics[0].n)} scored labels · WAPE {percent(result.data.summary.metrics[0].wape)} · Bias {percent(result.data.summary.metrics[0].bias)}. {number(result.data.summary.population_coverage.unseen_series_truth_rows)} additional eligible labels belong to relationships unknown at the forecast origin.</p>
        <p>{result.data.decision.rationale}</p>
        <dl className="facts">{Object.entries(result.data.policy.capabilities).map(([name, value]) => <div key={name}><dt>{name.replaceAll('_', ' ')}</dt><dd>{String(value)}</dd></div>)}</dl>
      </details>
      <details><summary>Frozen final prediction rows</summary>
        <DataTable caption="Frozen final predictions" rows={result.data.rows} columns={[
          { key: 'target_month', label: 'Month', render: r => month(r.target_month) }, { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' },
          { key: 'prediction', label: 'B2 point', numeric: true, render: r => number(r.prediction) },
          { key: 'actual_value', label: 'Actual', numeric: true, render: r => number(r.actual_value) },
          { key: 'actual_basis', label: 'Label basis' }, { key: 'scoring_eligible', label: 'Scored', render: (r: Row) => r.scoring_eligible ? 'Yes' : 'No' },
        ]}/>
        <div className="pager"><button disabled={page === 0} onClick={() => changeQuery({ final_page: String(page - 1) })}>Previous final rows</button><span>{number(result.data.total)} matching rows</span><button disabled={(page + 1) * 20 >= result.data.total} onClick={() => changeQuery({ final_page: String(page + 1) })}>Next final rows</button></div>
      </details>
      <div className="controls"><button onClick={() => changeQuery({ drawer: 'downloads', export_kind: 'final_metrics' })}>Export final metrics</button><button onClick={() => changeQuery({ drawer: 'downloads', export_kind: 'final_predictions' })}>Export final predictions</button></div>
    </>)}</Status>
  </Panel>;
}
