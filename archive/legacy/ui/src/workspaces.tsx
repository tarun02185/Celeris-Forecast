import { useEffect, useRef, useState } from 'react';
import { Download, FileSearch, Info } from 'lucide-react';
import { DataTable, Empty, Metrics, Pager, Panel, Status, Timeline } from './components';
import { AnomalyRegister } from './analysis';
import { PlannerExceptions, usePlannerExceptions } from './exceptions';
import { AnalyticalExports } from './exports';
import { LaunchEvidence } from './lifecycle';
import { StockoutEvidence } from './stockouts';
import { apiUrl, changeQuery, month, money, number, percent, useApi, workspace, type Row } from './state';
import { StateStrip } from './observations';
import { rangeError, timelineWindow } from './timeline';
import { Reconciliation } from './reconciliation';
import { IntervalEvidence } from './intervals';
import { JointPathEvidence } from './jointPaths';
import { FinalEvaluation } from './finalEvaluation';
import { Experiments } from './experiments';
import { EventCalendar, EventCalendarDownload } from './eventCalendar';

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

export function MixPanels({ params }: { params: URLSearchParams }) {
  const mix = useApi(apiUrl('mix', params));
  return <Status {...mix}>{mix.data && <div className="mix-grid">{mix.data.dimensions.map((dim: Row) => <Panel key={dim.dimension} title={dim.label + ' mix'} note={'Forecast share of ' + number(dim.forecast_total_units, true) + ' units · history share below each bar'}>
    {dim.rows.length ? <ul className="mix-list">{dim.rows.map((row: Row) => {
      const active = params.getAll(dim.dimension).includes(row.name);
      const share = row.forecast_share ?? row.history_share;
      return <li key={row.name}><button className="mix-row" aria-pressed={active} aria-label={`${active ? 'Remove' : 'Apply'} ${dim.label.toLowerCase()} filter ${row.name}. Forecast share ${percent(row.forecast_share)}, history share ${percent(row.history_share)}`} onClick={() => changeQuery({ [dim.dimension]: active ? null : row.name })}>
        <span className="mix-label">{row.name}</span>
        <span className="mix-track" aria-hidden="true"><span className="mix-bar" style={{ width: Math.max(Number(share ?? 0) * 100, 1) + '%' }}/></span>
        <span className="mix-value">{percent(row.forecast_share)}</span>
        <small>{number(row.forecast_units)} forecast units · history {percent(row.history_share)}</small>
      </button></li>;
    })}</ul> : <Empty text="No mix in this scope."/>}
  </Panel>)}</div>}</Status>;
}

export function Flags({ params, openEvidence, compact = false }: { params: URLSearchParams; openEvidence: OpenEvidence; compact?: boolean }) {
  const flags = useApi(apiUrl('anomalies/timeline', params));
  const custom = params.has('start_month') || params.has('end_month');
  const start = params.get('start_month') || '', end = params.get('end_month') || '';
  const error = custom ? rangeError(start, end) : undefined;
  const months: Row[] = (flags.data?.months ?? []).filter((row: Row) => row.first_issue_id && !error &&
    (!custom || (String(row.month).slice(0, 7) >= start && String(row.month).slice(0, 7) <= end)));
  const peak = Math.max(1, ...months.map((row: Row) => Number(row.corrected_count) + Number(row.quarantined_count)));
  return <Status {...flags}>{custom && <p className="note">{error || `Flagged-month viewport: ${month(start)} – ${month(end)}.`} <button onClick={() => changeQuery({ start_month: null, end_month: null })}>Reset flagged-month range</button></p>}{flags.data && (months.length ? <>
    <div className="flag-chart" role="group" aria-label="Corrections and quarantines per issue month. Select a month to open its evidence.">
      {months.map((row: Row) => {
        const total = Number(row.corrected_count) + Number(row.quarantined_count);
        return <button key={row.month} className={'flag-month' + (Number(row.quarantined_count) ? ' risk' : '')} style={{ height: Math.max(4, Math.round(total / peak * 100)) + '%' }}
          title={`${month(row.month)}: ${number(row.corrected_count)} corrected, ${number(row.quarantined_count)} quarantined, ${number(row.high_severity_count)} high severity`}
          aria-label={`${month(row.month)}: ${number(total)} flagged issues, ${number(row.quarantined_count)} quarantined, ${number(row.high_severity_count)} high severity. Open evidence.`}
          onClick={event => openEvidence(String(row.first_issue_id), event.currentTarget)}/>;
      })}
    </div>
    <div className="flag-axis"><span>{month(months[0].month)}</span><span>{month(months[months.length - 1].month)}</span></div>
    <p className="note">{number(months.length)} flagged months · bar height is corrected and quarantined records · copper marks a quarantine{compact ? '' : ' · Select a bar to open the ledger evidence'}. {flags.data.basis}</p>
    <details><summary>Monthly flagged counts and evidence</summary><DataTable caption="Monthly quality flags" rows={months} columns={[
      { key: 'month', label: 'Month', render: row => month(row.month) },
      { key: 'corrected_count', label: 'Corrected', numeric: true },
      { key: 'quarantined_count', label: 'Quarantined', numeric: true },
      { key: 'high_severity_count', label: 'High severity', numeric: true },
      { key: 'first_issue_id', label: 'Evidence', render: row => <button className="link-button" aria-label={`Open evidence for ${month(row.month)}`} onClick={event => openEvidence(String(row.first_issue_id), event.currentTarget)}>Open evidence</button> },
    ]}/></details>
  </> : custom ? <p role="status">No flagged months intersect this range and selection.</p> : <Empty text="No monthly-attributable issues match this selection."/>)}</Status>;
}

export function Seasonal({ params }: { params: URLSearchParams }) {
  const profile = useApi(apiUrl('seasonal', params));
  const node = useRef<HTMLDivElement>(null);
  const [chartError, setChartError] = useState(false);
  const months: Row[] = profile.data?.months ?? [];
  const hasIndex = months.some((row: Row) => row.seasonal_index != null);
  const key = JSON.stringify(months);
  useEffect(() => {
    if (!node.current || !hasIndex) return;
    let chart: import('echarts/core').ECharts | undefined;
    let observer: ResizeObserver | undefined;
    let disposed = false;
    setChartError(false);
    void import('./chart').then(({ initChart }) => {
      if (disposed || !node.current) return;
      chart = initChart(node.current);
      chart.setOption({ animation: false, aria: { enabled: true }, tooltip: { trigger: 'axis', confine: true, renderMode: 'richText', valueFormatter: (value: number | null) => value == null ? 'Unknown' : `${Number(value).toFixed(3)} × year average` },
        grid: { left: 48, right: 24, top: 36, bottom: 36 },
        xAxis: { type: 'category', data: months.map((row: Row) => new Date(Date.UTC(2024, row.calendar_month - 1, 1)).toLocaleDateString('en-US', { month: 'short', timeZone: 'UTC' })) },
        yAxis: { type: 'value', name: 'Index', min: 0 },
        series: [{ type: 'bar', name: 'Seasonal index', data: months.map((row: Row) => row.seasonal_index), itemStyle: { color: '#00324B' },
          markLine: { symbol: 'none', label: { formatter: 'Year average', position: 'insideEndTop' }, lineStyle: { color: '#72787E', type: 'dashed' }, data: [{ yAxis: 1 }] } }] });
      observer = new ResizeObserver(() => chart?.resize()); observer.observe(node.current);
    }).catch(() => { if (!disposed) setChartError(true); });
    return () => { disposed = true; observer?.disconnect(); chart?.dispose(); };
  }, [key]);
  const years: Row[] = profile.data?.years ?? [];
  return <Panel title="Seasonal profile" note="All saved historical months in this commercial selection · Independent of the timeline viewport · Missing and inactive months are not zero">
    <Status {...profile}>{profile.data && (hasIndex ? <>
      {chartError && <p role="alert">Chart could not load. The monthly index values are listed below.</p>}
      <div className="chart" ref={node} role="img" aria-label="Calendar-month seasonal index. The monthly index values are listed below."/>
      <p className="note">{profile.data.method} {profile.data.index_definition}</p>
      {profile.data.status === 'single_year_limited' && <p className="note">Only one qualifying year has enough observed months, so this pattern cannot be separated from that year's trend.</p>}
      <details><summary>Monthly index values and calendar coverage</summary>
        <DataTable caption="Seasonal index by calendar month" rows={months} columns={[{ key: 'calendar_month', label: 'Calendar month' }, { key: 'seasonal_index', label: 'Index · 1.0 = average month', numeric: true, render: (row: Row) => row.seasonal_index == null ? '—' : Number(row.seasonal_index).toFixed(3) }, { key: 'years_used', label: 'Years used', numeric: true }]}/>
        <ul className="state-legend">{years.map((year: Row) => <li key={year.year}>{year.year}: {number(year.observed_months)} observed months{year.qualifying ? '' : ' · below the ' + profile.data?.minimum_observed_months_per_year + '-month minimum'}</li>)}</ul>
      </details>
    </> : <Empty text={'Not enough observed calendar support for a seasonal profile. ' + years.map((year: Row) => year.year + ': ' + year.observed_months + ' months').join(', ') + '.'}/>)}</Status>
  </Panel>;
}


export function Overview({ params, openEvidence }: { params: URLSearchParams; openEvidence: OpenEvidence }) {
  const overview = useApi(apiUrl('overview', params));
  const selectedModel = overview.data?.selected_model || 'B1';
  const production = Boolean(overview.data?.production_refit);
  const accuracy = useApi(overview.data && !production ? apiUrl('accuracy', params, true, { model_id: selectedModel, origin: '2023-08' }) : null);
  const exceptions = usePlannerExceptions(params);
  const metric = accuracy.data?.metrics[0];
  const expanded = params.get('panel') === 'exceptions';
  return <><Metrics items={[
    { title: '19-month point demand', value: overview.data?.forecast.length ? number(overview.data.forecast_units, true) : '—', note: `Units · ${selectedModel} saved point forecast`, action: () => workspace('/planning', 'forecast') },
    { title: 'Estimated sales value', value: money(overview.data?.forecast_revenue), note: 'USD · Supplied price-calendar assumptions' },
    production
      ? { title: 'Model validation', value: 'Dev only', note: 'Tweedie 1.5 · See saved experiments in Accuracy', action: () => workspace('/planning', 'accuracy') }
      : { title: 'Development WAPE', value: percent(metric?.wape), note: `${selectedModel} · Aug 2023 origin · 19 horizons`, action: () => workspace('/planning', 'accuracy') },
    { title: 'Planner review items', value: exceptions.data ? number(exceptions.data.scope_total, true) : '—', note: 'Evidence items; findings may overlap', action: () => changeQuery({ panel: expanded ? null : 'exceptions', page: null }) },
  ]}/><Status {...overview}>{overview.data && (overview.data.history.length || overview.data.forecast.length ? <Timeline overview={overview.data}/> : <Empty/>)}</Status>
    <MixPanels params={params}/>
    {!production && accuracy.error && <p className="note">Development accuracy unavailable for this selection. <button onClick={accuracy.retry}>Retry accuracy</button></p>}
    <PlannerExceptions params={params} result={exceptions} openEvidence={openEvidence}/><div>
      <Panel title={overview.data?.production_refit ? "An approved production refit" : overview.data?.locked_evaluation_run ? "A frozen point policy" : "A provisional planning baseline"} note="What this run can support"><div className="explanation"><Info size={22}/><p>{overview.data?.production_refit ? 'Forecasts use the fixed 130-tree Tweedie model trained through October 2026, with B1 short-history fallbacks. Validation is development-only.' : selectedModel === 'B2' ? 'Forecasts use the recent 12-month mean with documented fallbacks.' : 'Forecasts use seasonal history with documented fallbacks.'} Model comparisons do not automatically replace the submission.</p></div><dl className="facts"><div><dt>Forecast basis</dt><dd>Continuous point demand</dd></div><div><dt>Uncertainty range</dt><dd>Not yet calibrated</dd></div><div><dt>Final evaluation</dt><dd>{overview.data?.locked_evaluation_run ? 'Saved · See Accuracy' : 'Not attached to this run'}</dd></div></dl><button className="primary" onClick={() => workspace('/planning', 'forecast')}>Inspect forecast</button></Panel></div></>;
}

export function Demand({ params, openEvidence }: { params: URLSearchParams; openEvidence: OpenEvidence }) {
  const overview = useApi(apiUrl('overview', params));
  const page = pageNumber(params);
  const history = useApi(apiUrl('history', params, true, { limit: '20', offset: String(page * 20) }));
  return <><Status {...overview}>{overview.data && (overview.data.history.length ? <>
    <Timeline overview={overview.data} historyOnly/>
    <StateStrip rows={timelineWindow(overview.data, params, true).rows}/>
  </> : <Empty text="This selection has no historical observations."/>)}</Status>
    <Seasonal params={params}/>
    <Panel title="Flagged months in this selection" note="Corrections and quarantines from the quality ledger · Select a bar to open its evidence">
      <Flags params={params} openEvidence={openEvidence} compact/>
    </Panel>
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
  return <><div className="notice"><span><strong>{manifest.selected_model || manifest.config.baseline} {manifest.production_refit ? 'production refit' : manifest.locked_evaluation_run ? 'frozen' : 'provisional'} point forecast.</strong> {manifest.production_refit && 'Development validation only. '}Forecast ranges, launch ramps and event effects remain unavailable.</span><a className="button primary" href={apiUrl('export/submission', params, false)}><Download size={16}/>Full submission · {number(submission?.row_count)} rows</a></div>
    <Status {...overview}>{overview.data && (overview.data.forecast.length ? <Timeline overview={overview.data}/> : <Empty text="This selection has no test rows in the forecast window."/>)}</Status>
    <Reconciliation params={params}/>
    <EventCalendar params={params}/>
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
  return <><Panel title="Development accuracy" note="Matched eligible labels · Overlapping development windows are not independent trials">
    <p className="note"><strong>Saved forecast: {manifest.selected_model || manifest.config.baseline}.</strong> The model selector below compares development evidence attached to this run. Choosing a comparison does not change its saved forecast.</p>
    <div className="controls"><label>Origin<select value={origin} onChange={e => changeQuery({ origin: e.target.value })}><option value="2022-12">Dec 2022</option><option value="2023-08">Aug 2023</option></select></label>
      <label>Model<select value={model} onChange={e => changeQuery({ model: e.target.value || null })}><option value="">Compare all available</option>{models.map(m => <option key={m}>{m}</option>)}</select></label>
      <label>Group by<select value={group} onChange={e => changeQuery({ group_by: e.target.value })}>{['overall', 'horizon', 'family', 'region', 'actual_basis'].map(g => <option key={g} value={g}>{g.replace('_', ' ')}</option>)}</select></label></div>
    <p className="note">Positive bias means overforecast. Zero-demand denominators have no WAPE or percent bias. Estimated truth is excluded. {manifest.locked_evaluation_run ? "The fixed final holdout is reported separately below." : "No final evaluation is attached to this run."}</p>
    <Status {...result}>{result.data?.metrics.length ? <DataTable caption="Development accuracy by model" rows={result.data.metrics} columns={[
      { key: 'model_id', label: 'Model' }, ...(group !== 'overall' ? [{ key: group, label: group.replace('_', ' ') }] : []),
      { key: 'wape', label: 'WAPE', numeric: true, render: r => percent(r.wape) }, { key: 'bias', label: 'Bias', numeric: true, render: r => percent(r.bias) }, { key: 'mae', label: 'MAE · units', numeric: true, render: r => number(r.mae) },
      { key: 'n', label: 'Scored labels', numeric: true, render: r => number(r.n) }, { key: 'scoring_coverage', label: 'Coverage', numeric: true, render: r => percent(r.scoring_coverage) }, { key: 'series_n', label: 'Series', numeric: true, render: r => number(r.series_n) },
    ]}/> : result.data && <Empty text="No evaluable observations match this selection."/>}</Status>
  </Panel><Experiments params={params}/>{manifest.locked_evaluation_run && <FinalEvaluation params={params}/>}<IntervalEvidence params={params}/><JointPathEvidence params={params}/></>;
}

export function Evidence({ params, tab, openEvidence }: { params: URLSearchParams; tab: string; openEvidence: OpenEvidence }) {
  const quality = useApi(tab === 'health' ? apiUrl('quality', params, false) : null);
  return <>{tab === 'health' && <Status {...quality}>{quality.data && <><Metrics items={[
    { title: 'Original input rows', value: number(quality.data.raw_rows, true), note: 'All seven sources · Full run' },
    { title: 'Unique affected rows', value: number(quality.data.unique_affected_rows, true), note: 'Distinct source rows · Full run' },
    { title: 'Issue instances', value: number(quality.data.issue_instances, true), note: 'May repeat on one source row · Full run' },
    { title: 'Known request records', value: number(quality.data.known_requests), note: 'Supplied inventory coverage · Full run' },
  ]}/><Panel title="Source dispositions" note="Global inputs · Full-run summary, independent of commercial filters"><DataTable caption="Full-run source dispositions" rows={Object.entries(quality.data.dispositions).map(([name, values]) => ({ name, ...(values as Row) }))} columns={[{ key: 'name', label: 'Source' }, ...['retained', 'corrected', 'quarantined', 'superseded'].map(key => ({ key, label: key[0].toUpperCase() + key.slice(1), numeric: true, render: (r: Row) => number(r[key]) }))]}/></Panel></>}</Status>}
    {tab !== 'health' && <Panel title="Flagged timeline" note="Corrections and quarantines per issue month in this selection · Select a bar to open its evidence"><Flags params={params} openEvidence={openEvidence}/></Panel>}
    {tab !== 'health' && <AnomalyRegister params={params} openEvidence={openEvidence}/>}
    <Panel title={tab === 'health' ? 'Inspect source evidence' : 'Cleaning issue register'} note="Commercial filters apply to attributable rows. Global/unresolved issues remain in the unfiltered register."><p className="note">Classification, reasons and dispositions come from the saved pipeline.{tab !== 'health' && ' First five issues shown; open Data health for the complete cleaning register.'}</p><Issues params={params} openEvidence={openEvidence} compact={tab !== 'health'}/></Panel></>;
}

const unavailable: Record<string, [string, string]> = {
  lifecycle: ['Lifecycle analysis', 'Predecessor transitions and validated launch-ramp analysis are still being implemented. Existing forecasts already enforce launch and end-of-life boundaries.'],
  stockouts: ['Stockout analysis', 'A dedicated supply-balance workspace is still being implemented. Known requested demand is available in Explorer and raw inventory evidence is in Downloads.'],
  drivers: ['Macro drivers', 'Lag stability and driver analysis are not available in this run. The M1F comparison is a joint feature bundle and does not establish individual or causal effects.'],
};
export function Unavailable({ tab }: { tab: string }) {
  const [title, reason] = unavailable[tab];
  return <Panel title={title} note="Planned capability"><div className="empty"><FileSearch size={32}/><h3>Not available yet</h3><p>{reason}</p><button onClick={() => workspace('/planning', 'forecast')}>View current forecast</button></div></Panel>;
}

export function Downloads({ params }: { params: URLSearchParams }) {
  const result = useApi(apiUrl('downloads', params, false));
  const [search, setSearch] = useState('');
  const matches = result.data?.artifacts.filter((a: Row) => a.relative_path.toLowerCase().includes(search.toLowerCase()));
  return <><EventCalendarDownload params={params}/><AnalyticalExports params={params}/><h3>Full saved artifacts</h3><p>The official submission and the artifacts below contain the full saved run and ignore commercial filters.</p><label className="search">Find an artifact<input value={search} onChange={e => setSearch(e.target.value)} aria-label="Find an artifact"/></label><Status {...result}>{matches?.map((a: Row) => <article className="artifact" key={a.artifact_kind}><div><h3>{a.artifact_kind === 'submission' ? 'Official full submission' : a.relative_path}</h3><span className="badge">Full run</span></div><p>{a.row_count == null ? 'Row count not applicable' : `${number(a.row_count)} rows`} · {number(a.byte_size / 1024)} KB · Schema v{a.schema_version}</p><details><summary>Integrity and file details</summary><dl><dt>SHA-256</dt><dd className="mono hash">{a.sha256}</dd><dt>File format</dt><dd>{a.relative_path.split('.').pop().toUpperCase()}</dd></dl></details><a className={'button ' + (a.artifact_kind === 'submission' ? 'primary' : '')} href={apiUrl('export/' + encodeURIComponent(a.artifact_kind), params, false)}><Download size={16}/>Download {a.artifact_kind === 'submission' ? 'full submission' : 'artifact'}</a></article>)}{matches?.length === 0 && <p>No artifacts match this search.</p>}</Status></>;
}

export function EvidenceDetail({ params }: { params: URLSearchParams }) {
  const issue = params.get('issue_id');
  const anomaly = issue?.startsWith('anomaly:');
  const launch = issue?.startsWith('launch:');
  const stockout = issue?.startsWith('stockout:');
  const endpoint = stockout ? 'stockouts/' + encodeURIComponent(issue!.slice(9)) : launch ? 'launch-support/' + encodeURIComponent(issue!.slice(7)) : anomaly ? 'anomalies/' + encodeURIComponent(issue!.slice(8)) : 'evidence/' + encodeURIComponent(issue || '');
  const result = useApi(issue ? apiUrl(endpoint, params, !!(anomaly || launch || stockout)) : null);
  if (!issue) return <p>No issue selected. Open a record from the evidence register.</p>;
  if (stockout) return <Status {...result}>{result.data && <StockoutEvidence data={result.data}/>}</Status>;
  if (launch) return <Status {...result}>{result.data && <LaunchEvidence data={result.data}/>}</Status>;
  if (anomaly) return <Status {...result}>{result.data && <><h3>Detector evidence</h3><p>Bundle <code>{result.data.detection_id}</code>. Evidence describes the full matched finding, not a causal conclusion.</p><dl className="evidence-fields">{Object.entries(result.data.anomaly).filter(([key]) => key !== 'evidence').map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{value == null ? '—' : String(value)}</dd></div>)}</dl><h3>Supporting observations</h3><pre>{JSON.stringify(result.data.anomaly.evidence, null, 2)}</pre><button onClick={() => { const row = result.data!.anomaly; changeQuery({ sku: row.sku_id || null, region: row.region || null }); workspace('/demand', 'explorer'); }}>View related history</button></>}</Status>;
  function parse(value: string) { try { return JSON.parse(value); } catch { return value; } }
  return <Status {...result}>{result.data && <><dl className="evidence-fields">{Object.entries(result.data.issue).filter(([key]) => key !== 'run_id').map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{value == null ? '—' : String(value)}</dd></div>)}</dl><h3>Original source rows</h3>{result.data.source_rows.map((row: Row) => <details key={row.source_file_id + ':' + row.source_row}><summary>{row.source_file_id} · Row {row.source_row} · {row.disposition}</summary><pre>{JSON.stringify(parse(row.raw_payload), null, 2)}</pre></details>)}<button onClick={() => { const row = result.data!.issue; changeQuery({ sku: row.sku_id || null, region: row.region || null }); workspace('/demand', 'explorer'); }}>View related history</button></>}</Status>;
}
