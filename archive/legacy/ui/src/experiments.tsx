import { useEffect } from 'react';
import { DataTable, Panel, Status } from './components';
import { apiUrl, changeQuery, number, percent, useApi, type Row } from './state';

export function Experiments({ params }: { params: URLSearchParams }) {
  const catalogue = useApi(apiUrl('experiments', params, false));
  const kind = params.get('experiment_kind');
  const id = params.get('experiment_id');
  const digest = params.get('experiment_sha256');
  const bundles: Row[] = catalogue.data?.bundles || [];
  const selected = bundles.find(row => row.kind === kind && row.bundle_id === id);
  const group = params.get('experiment_group') || 'overall';
  const origin = params.get('experiment_origin') || '';
  const model = params.get('experiment_model') || '';
  const page = Math.max(0, Number(params.get('experiment_page')) || 0);
  const endpoint = kind && id ? `experiments/${encodeURIComponent(kind)}/${encodeURIComponent(id)}` : null;
  const extra = { manifest_sha256: digest || '', model_id: model, origin, group_by: group };
  const detail = useApi(endpoint && digest ? apiUrl(endpoint, params, true, { ...extra, offset: String(page * 50), limit: '50' }) : null);
  useEffect(() => {
    if (selected && !digest) changeQuery({ experiment_sha256: selected.manifest_sha256 }, true);
  }, [selected?.manifest_sha256, digest]);
  const result = detail.data;
  const models: string[] = result?.available_models || [];
  function choose(value: string) {
    const chosen = bundles.find(row => `${row.kind}/${row.bundle_id}` === value);
    changeQuery({ experiment_kind: chosen?.kind || null, experiment_id: chosen?.bundle_id || null,
      experiment_sha256: chosen?.manifest_sha256 || null, experiment_model: null, experiment_page: null });
  }
  return <Panel title="Saved development experiments" note="Read-only comparisons · Selecting a candidate never changes the forecast">
    <p>These experiments reuse overlapping development folds. They are separate from B2’s frozen final evaluation and provide no new independent holdout score.</p>
    <Status {...catalogue}>{catalogue.data && <>
      <label>Experiment bundle<select aria-label="Experiment bundle" value={selected ? `${kind}/${id}` : ''} onChange={event => choose(event.target.value)}>
        <option value="">Choose verified evidence</option>
        {bundles.map(row => <option key={`${row.kind}/${row.bundle_id}`} value={`${row.kind}/${row.bundle_id}`}>{row.label} · {row.bundle_id}</option>)}
      </select></label>
      {!bundles.length && <p>No verified experiment bundles are registered in this workspace.</p>}
      {!!catalogue.data.unavailable.length && <p role="alert">Some registered evidence is unavailable. Its verification identity could not be confirmed.</p>}
      {id && !selected && <p role="alert">The pinned experiment is not registered or is unavailable.</p>}
    </>}</Status>
    <Status {...detail}>{result && <>
      <p className="notice"><strong>Selected development candidate: {result.selected_development_candidate}.</strong> Saved forecast unchanged. Global selection remains fixed under display filters.</p>
      <p className="note">Source run <code>{result.source_run_id}</code>; viewed run <code>{result.run_id}</code>. Same archive and exact B1/B2 development populations verified.</p>
      <div className="controls">
        <label>Experiment model<select aria-label="Experiment model" value={model} onChange={e => changeQuery({ experiment_model: e.target.value || null, experiment_page: null })}><option value="">Compare all</option>{models.map(m => <option key={m}>{m}</option>)}</select></label>
        <label>Experiment origin<select aria-label="Experiment origin" value={origin} onChange={e => changeQuery({ experiment_origin: e.target.value || null, experiment_page: null })}><option value="">Both folds pooled</option><option value="2022-12">December 2022</option><option value="2023-08">August 2023</option></select></label>
        <label>Experiment grouping<select aria-label="Experiment grouping" value={group} onChange={e => changeQuery({ experiment_group: e.target.value, experiment_page: null })}>{['overall', 'horizon', 'horizon_band', 'family', 'region', 'demand_pattern'].map(g => <option key={g} value={g}>{g.replaceAll('_', ' ')}</option>)}</select></label>
      </div>
      <p>{number(result.prediction_rows)} prediction rows · {number(result.scored_rows)} scored · {number(result.unscored_rows)} unscored in this selection. Counts include each selected model; each full-population candidate has 108,452 rows, including 87,447 scored labels.</p>
      {!result.metrics.length ? <p>No development predictions match this selection. Failed and skipped candidates have no scored predictions.</p> : <DataTable caption="Saved experiment metrics" rows={result.metrics} columns={[
        { key: 'model_id', label: 'Model' }, ...(group === 'overall' ? [] : [{ key: group, label: group.replaceAll('_', ' ') }]),
        { key: 'wape', label: 'WAPE', numeric: true, render: r => percent(r.wape) }, { key: 'bias', label: 'Signed bias', numeric: true, render: r => percent(r.bias) },
        { key: 'mae', label: 'MAE', numeric: true, render: r => number(r.mae) }, { key: 'n', label: 'Scored', numeric: true, render: r => number(r.n) },
        { key: 'predicted_rows', label: 'Predicted', numeric: true, render: r => number(r.predicted_rows) }, { key: 'ratio_status', label: 'Ratio support' },
      ]}/>}
      <details><summary>Frozen candidate decisions and failed gates</summary>
        <DataTable caption="Frozen experiment decisions" rows={result.global_outcomes} columns={[
          { key: 'model_id', label: 'Candidate' }, { key: 'status', label: 'Status' },
          { key: 'passed_gates', label: 'Checks passed', render: r => `${r.passed_gates}/${r.total_gates}` },
          { key: 'reason', label: 'Reason', render: r => r.reason || r.failed_gates.join('; ') || 'All frozen checks passed' },
        ]}/>
        <DataTable caption="Frozen experiment gates" rows={result.global_gates} columns={[
          { key: 'model_id', label: 'Candidate' }, { key: 'gate', label: 'Check' }, { key: 'passed', label: 'Pass', render: r => r.passed ? 'Yes' : 'No' },
          { key: 'value', label: 'Value', render: r => number(r.value) }, { key: 'limit', label: 'Limit', render: r => number(r.limit) },
        ]}/>
      </details>
      <details><summary>Selected development prediction rows</summary>
        <DataTable caption="Saved experiment predictions" rows={result.rows} columns={[
          { key: 'model_id', label: 'Model' }, { key: 'origin_month', label: 'Origin' }, { key: 'target_month', label: 'Target' },
          { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' }, { key: 'prediction', label: 'Prediction', render: r => number(r.prediction) },
          { key: 'actual_value', label: 'Actual', render: r => number(r.actual_value) }, { key: 'scoring_eligible', label: 'Scored', render: r => r.scoring_eligible ? 'Yes' : 'No' },
        ]}/>
        <button disabled={!page} onClick={() => changeQuery({ experiment_page: String(page - 1) })}>Previous experiment rows</button>
        <button disabled={(page + 1) * 50 >= result.total} onClick={() => changeQuery({ experiment_page: String(page + 1) })}>Next experiment rows</button>
      </details>
      <a className="button" href={apiUrl(endpoint + '/export', params, true, extra)}>Download complete experiment selection</a>
      <details><summary>Experiment provenance and recipes</summary>
        <p>Manifest <code className="hash">{result.manifest_sha256}</code></p><p>Protocol <code className="hash">{result.protocol_sha256}</code></p>
        <p>{result.implementation.commit ? `Source commit ${result.implementation.commit}` : 'Original source identity is recorded by implementation-file hashes.'}</p>
        <p>The complete export includes model fit settings, component definitions, timing, global gates, and every selected prediction row across all pages.</p>
      </details>
    </>}</Status>
  </Panel>;
}
