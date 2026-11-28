import { useState } from 'react';
import { Download, FileSearch, Info } from 'lucide-react';
import { DataTable, Empty, Metrics, Pager, Panel, Status, Timeline } from './components';
import { apiUrl, changeQuery, month, money, number, percent, useApi, workspace, type Row } from './state';

export type OpenEvidence = (id: string, element: HTMLElement) => void;
const pageNumber = (params: URLSearchParams) => Math.max(0, Math.floor(Number(params.get('page')) || 0));

export function Issues({ params, openEvidence, compact = false }: { params: URLSearchParams; openEvidence: OpenEvidence; compact?: boolean }) {
  const page = compact ? 0 : pageNumber(params);
  const result = useApi(apiUrl('issues', params, true, { limit: compact ? '5' : '20', offset: String(page * 20) }));
  return <Status {...result}>{result.data?.rows.length ? <><DataTable caption="Evidence register" rows={result.data.rows} columns={[
    { key: 'issue_type', label: 'Issue', render: row => <button className="link-button" onClick={event => openEvidence(row.issue_id, event.currentTarget)}>{String(row.issue_type).replaceAll('_', ' ')}</button> },
    { key: 'sku_id', label: 'SKU', render: row => <span className="mono">{row.sku_id || 'Global / unresolved'}</span> },
    ...(!compact ? [{ key: 'month', label: 'Month', render: (row: Row) => month(row.month) }, { key: 'classification', label: 'Classification' }] : []),
    { key: 'action', label: 'Disposition', render: row => <span className={'badge ' + (row.action === 'quarantined' ? 'risk' : '')}>{row.action}</span> },
  ]}/>{!compact && <Pager total={result.data.total} page={page}/>}</> : result.data && <Empty text="No attributable issues match this selection."/>}</Status>;
}

export function Overview({ params, openEvidence }: { params: URLSearchParams; openEvidence: OpenEvidence }) {
  const overview = useApi(apiUrl('overview', params));
  const accuracy = useApi(apiUrl('accuracy', params, true, { model_id: 'B1', origin: '2023-08' }));
  const issues = useApi(apiUrl('issues', params, true, { limit: '1' }));
  const metric = accuracy.data?.metrics[0];
  const expanded = params.get('panel') === 'exceptions';
  return <><Metrics items={[
    { title: '19-month point demand', value: overview.data?.forecast.length ? number(overview.data.forecast_units, true) : 'â€”', note: 'Units Â· B1 provisional baseline', action: () => workspace('/planning', 'forecast') },
    { title: 'Estimated sales value', value: money(overview.data?.forecast_revenue), note: 'USD Â· Supplied price-calendar assumptions' },
    { title: 'Development WAPE', value: percent(metric?.wape), note: 'B1 Â· Aug 2023 origin Â· 19 horizons', action: () => workspace('/planning', 'accuracy') },
    { title: 'Issue records in scope', value: issues.data ? number(issues.data.total, true) : 'â€”', note: 'Includes retained and corrected records', action: () => changeQuery({ panel: expanded ? null : 'exceptions' }) },
  ]}/><Status {...overview}>{overview.data && (overview.data.history.length || overview.data.forecast.length ? <Timeline overview={overview.data}/> : <Empty/>)}</Status>
    {accuracy.error && <p className="note">Development accuracy unavailable for this selection. <button onClick={accuracy.retry}>Retry accuracy</button></p>}
    <div className="two-columns"><Panel title={expanded ? 'Evidence worklist' : 'Start with the evidence'} note="Pipeline issue records Â· Not a ranked planner-exception model" action={<button onClick={() => changeQuery({ panel: expanded ? null : 'exceptions', page: null })}>{expanded ? 'Collapse' : 'Expand register'}</button>}><Issues params={params} openEvidence={openEvidence} compact={!expanded}/></Panel>
      <Panel title="A provisional planning baseline" note="What this run can support"><div className="explanation"><Info size={22}/><p>Forecasts use seasonal history with documented fallbacks. Model comparisons do not automatically replace the submission.</p></div><dl className="facts"><div><dt>Forecast basis</dt><dd>Continuous point demand</dd></div><div><dt>Uncertainty range</dt><dd>Not yet calibrated</dd></div><div><dt>Final evaluation</dt><dd>Locked Â· Not run</dd></div></dl><button className="primary" onClick={() => workspace('/planning', 'forecast')}>Inspect forecast</button></Panel></div></>;
}

export function Demand({ params }: { params: URLSearchParams }) {
  const overview = useApi(apiUrl('overview', params));
  const page = pageNumber(params);
  const history = useApi(apiUrl('history', params, true, { limit: '20', offset: String(page * 20) }));
  return <><Status {...overview}>{overview.data && (overview.data.history.length ? <Timeline overview={overview.data} historyOnly/> : <Empty text="This selection has no historical observations."/>)}</Status>
    <Panel title="Monthly observations" note="Missing rows, missing targets and observed zeros retain separate states"><Status {...history}>{history.data?.rows.length ? <><DataTable caption="Historical demand observations" rows={history.data.rows} columns={[
      { key: 'month', label: 'Month', render: r => month(r.month) }, { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' }, { key: 'customer_name', label: 'Customer' },
      { key: 'units_shipped_clean', label: 'Shipments', numeric: true, render: r => number(r.units_shipped_clean) }, { key: 'demand_requested', label: 'Known requests', numeric: true, render: r => number(r.demand_requested) },
      { key: 'target_basis', label: 'Target basis' }, { key: 'observation_state', label: 'State' },
    ]}/><Pager total={history.data.total} page={page}/></> : history.data && <Empty/>}</Status></Panel></>;
}

export function Forecast({ params, manifest }: { params: URLSearchParams; manifest: Row }) {
  const overview = useApi(apiUrl('overview', params));
  const page = pageNumber(params);
  const forecast = useApi(apiUrl('forecast', params, true, { limit: '20', offset: String(page * 20) }));
  const submission = manifest.artifacts.find((a: Row) => a.artifact_kind === 'submission');
  return <><div className="notice"><span><strong>B1 provisional point forecast.</strong> Ranges, launch ramps and scenario effects are not yet validated.</span><a className="button primary" href={apiUrl('export/submission', params, false)}><Download size={16}/>Full submission Â· {number(submission?.row_count)} rows</a></div>
    <Status {...overview}>{overview.data && (overview.data.forecast.length ? <Timeline overview={overview.data}/> : <Empty text="This selection has no test rows in the forecast window."/>)}</Status>
    <Panel title="Forecast detail" note="Analytical points retain precision. Official export rounds half up; full submission ignores filters."><Status {...forecast}>{forecast.data?.rows.length ? <><DataTable caption="Forecast details" rows={forecast.data.rows} columns={[
      { key: 'month', label: 'Month', render: r => month(r.month) }, { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' }, { key: 'point', label: 'Point units', numeric: true, render: r => number(r.point) },
      { key: 'forecast_integer', label: 'Export units', numeric: true, render: r => number(r.forecast_integer) }, { key: 'revenue_estimate_usd', label: 'Estimated USD', numeric: true, render: r => number(r.revenue_estimate_usd) }, { key: 'fallback_reason', label: 'Forecast basis' },
    ]}/><Pager total={forecast.data.total} page={page}/></> : forecast.data && <Empty/>}</Status></Panel></>;
}

export function Accuracy({ params, manifest }: { params: URLSearchParams; manifest: Row }) {
  const origin = ['2022-12', '2023-08'].includes(params.get('origin') || '') ? params.get('origin')! : '2023-08';
  const group = ['overall', 'horizon', 'family', 'region', 'actual_basis'].includes(params.get('group_by') || '') ? params.get('group_by')! : 'overall';
  const models = ['B1', 'B2', ...(manifest.artifacts.some((a: Row) => a.artifact_kind === 'm1_fit') ? ['M1'] : []), ...(manifest.artifacts.some((a: Row) => a.artifact_kind === 'm1f_fit') ? ['M1F'] : [])];
  const model = models.includes(params.get('model') || '') ? params.get('model')! : '';
  const result = useApi(apiUrl('accuracy', params, true, { origin, group_by: group, model_id: model }));
  return <Panel title="Development accuracy" note="Matched eligible labels Â· Overlapping development windows are not independent trials">
    <div className="controls"><label>Origin<select value={origin} onChange={e => changeQuery({ origin: e.target.value })}><option value="2022-12">Dec 2022</option><option value="2023-08">Aug 2023</option></select></label>
      <label>Model<select value={model} onChange={e => changeQuery({ model: e.target.value || null })}><option value="">Compare all available</option>{models.map(m => <option key={m}>{m}</option>)}</select></label>
      <label>Group by<select value={group} onChange={e => changeQuery({ group_by: e.target.value })}>{['overall', 'horizon', 'family', 'region', 'actual_basis'].map(g => <option key={g} value={g}>{g.replace('_', ' ')}</option>)}</select></label></div>
    <p className="note">Positive bias means overforecast. Zero-demand denominators have no WAPE or percent bias. Estimated truth is excluded. April 2025â€“October 2026 evaluation remains locked.</p>
    <Status {...result}>{result.data?.metrics.length ? <DataTable caption="Development accuracy by model" rows={result.data.metrics} columns={[
      { key: 'model_id', label: 'Model' }, ...(group !== 'overall' ? [{ key: group, label: group.replace('_', ' ') }] : []),
      { key: 'wape', label: 'WAPE', numeric: true, render: r => percent(r.wape) }, { key: 'bias', label: 'Bias', numeric: true, render: r => percent(r.bias) }, { key: 'mae', label: 'MAE Â· units', numeric: true, render: r => number(r.mae) },
      { key: 'n', label: 'Scored labels', numeric: true, render: r => number(r.n) }, { key: 'scoring_coverage', label: 'Coverage', numeric: true, render: r => percent(r.scoring_coverage) }, { key: 'series_n', label: 'Series', numeric: true, render: r => number(r.series_n) },
    ]}/> : result.data && <Empty text="No evaluable observations match this selection."/>}</Status>
  </Panel>;
}

export function Evidence({ params, tab, openEvidence }: { params: URLSearchParams; tab: string; openEvidence: OpenEvidence }) {
  const quality = useApi(tab === 'health' ? apiUrl('quality', params, false) : null);
  return <>{tab === 'health' && <Status {...quality}>{quality.data && <><Metrics items={[
    { title: 'Original input rows', value: number(quality.data.raw_rows, true), note: 'All seven sources Â· Full run' },
    { title: 'Unique affected rows', value: number(quality.data.unique_affected_rows, true), note: 'Distinct source rows Â· Full run' },
    { title: 'Issue instances', value: number(quality.data.issue_instances, true), note: 'May repeat on one source row Â· Full run' },
    { title: 'Known request records', value: number(quality.data.known_requests), note: 'Supplied inventory coverage Â· Full run' },
  ]}/><Panel title="Source dispositions" note="Global inputs Â· Full-run summary, independent of commercial filters"><DataTable caption="Full-run source dispositions" rows={Object.entries(quality.data.dispositions).map(([name, values]) => ({ name, ...(values as Row) }))} columns={[{ key: 'name', label: 'Source' }, ...['retained', 'corrected', 'quarantined', 'superseded'].map(key => ({ key, label: key[0].toUpperCase() + key.slice(1), numeric: true, render: (r: Row) => number(r[key]) }))]}/></Panel></>}</Status>}
    <Panel title={tab === 'health' ? 'Inspect source evidence' : 'Anomaly and issue register'} note="Commercial filters apply to attributable rows. Global/unresolved issues remain in the unfiltered register."><p className="note">Classification, reasons and dispositions come from the saved pipeline. Advanced structural-break and lost-account detectors are not yet available.</p><Issues params={params} openEvidence={openEvidence}/></Panel></>;
}

const unavailable: Record<string, [string, string]> = {
  lifecycle: ['Lifecycle analysis', 'Predecessor transitions and validated launch-ramp analysis are still being implemented. Existing forecasts already enforce launch and end-of-life boundaries.'],
  stockouts: ['Stockout analysis', 'A dedicated supply-balance workspace is still being implemented. Known requested demand is available in Explorer and raw inventory evidence is in Downloads.'],
  drivers: ['Macro drivers', 'Lag stability and driver analysis are not available in this run. The M1F comparison is a joint feature bundle and does not establish individual or causal effects.'],
  scenarios: ['What-if scenarios', 'The scenario engine is not yet implemented. No sensitivity estimate or changed forecast is available.'],
  procurement: ['Procurement planning', 'Calibrated joint demand paths and explicit inventory, lead-time and lot-size policies are required before a P90 replenishment plan can be calculated.'],
};
export function Unavailable({ tab }: { tab: string }) {
  const [title, reason] = unavailable[tab];
  return <Panel title={title} note="Planned capability"><div className="empty"><FileSearch size={32}/><h3>Not available yet</h3><p>{reason}</p><button onClick={() => workspace('/planning', 'forecast')}>View current forecast</button></div></Panel>;
}

export function Downloads({ params }: { params: URLSearchParams }) {
  const result = useApi(apiUrl('downloads', params, false));
  const [search, setSearch] = useState('');
  const matches = result.data?.artifacts.filter((a: Row) => a.relative_path.toLowerCase().includes(search.toLowerCase()));
  return <><p>Every download contains the full saved run and ignores commercial filters. Filtered analytical exports are not yet available.</p><label className="search">Find an artifact<input value={search} onChange={e => setSearch(e.target.value)} aria-label="Find an artifact"/></label><Status {...result}>{matches?.map((a: Row) => <article className="artifact" key={a.artifact_kind}><div><h3>{a.artifact_kind === 'submission' ? 'Official full submission' : a.relative_path}</h3><span className="badge">Full run</span></div><p>{a.row_count == null ? 'Row count not applicable' : `${number(a.row_count)} rows`} Â· {number(a.byte_size / 1024)} KB Â· Schema v{a.schema_version}</p><details><summary>Integrity and file details</summary><dl><dt>SHA-256</dt><dd className="mono hash">{a.sha256}</dd><dt>File format</dt><dd>{a.relative_path.split('.').pop().toUpperCase()}</dd></dl></details><a className={'button ' + (a.artifact_kind === 'submission' ? 'primary' : '')} href={apiUrl('export/' + encodeURIComponent(a.artifact_kind), params, false)}><Download size={16}/>Download {a.artifact_kind === 'submission' ? 'full submission' : 'artifact'}</a></article>)}{matches?.length === 0 && <p>No artifacts match this search.</p>}</Status></>;
}

export function EvidenceDetail({ params }: { params: URLSearchParams }) {
  const issue = params.get('issue_id');
  const result = useApi(issue ? apiUrl('evidence/' + encodeURIComponent(issue), params, false) : null);
  if (!issue) return <p>No issue selected. Open a record from the evidence register.</p>;
  function parse(value: string) { try { return JSON.parse(value); } catch { return value; } }
  return <Status {...result}>{result.data && <><dl className="evidence-fields">{Object.entries(result.data.issue).filter(([key]) => key !== 'run_id').map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{value == null ? 'â€”' : String(value)}</dd></div>)}</dl><h3>Original source rows</h3>{result.data.source_rows.map((row: Row) => <details key={row.source_file_id + ':' + row.source_row}><summary>{row.source_file_id} Â· Row {row.source_row} Â· {row.disposition}</summary><pre>{JSON.stringify(parse(row.raw_payload), null, 2)}</pre></details>)}<button onClick={() => { const row = result.data!.issue; changeQuery({ sku: row.sku_id || null, region: row.region || null }); workspace('/demand', 'explorer'); }}>View related history</button></>}</Status>;
}
