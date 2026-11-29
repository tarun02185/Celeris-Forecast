import { useEffect } from 'react';
import { DataTable, Empty, Pager, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, useApi, type Row } from './state';
import type { OpenEvidence } from './workspaces';

function useDetection(endpoint: string, params: URLSearchParams, extra: Record<string, string> = {}) {
  const result = useApi(apiUrl(endpoint, params, true, extra));
  useEffect(() => {
    if (result.data && !params.has('detection_id')) changeQuery({ detection_id: result.data.detection_id }, true);
  }, [result.data, params.get('detection_id')]);
  return result;
}

export function AnomalyRegister({ params, openEvidence }: { params: URLSearchParams; openEvidence: OpenEvidence }) {
  const page = Math.max(0, Math.floor(Number(params.get('page')) || 0));
  const result = useDetection('anomalies', params, { limit: '20', offset: String(page * 20),
    detector: params.get('detector') || '', classification: params.get('classification') || '' });
  const detectors = ['structural_break', 'early_buying', 'ordering_cycle_change', 'customer_switch',
    'suspected_lost_account', 'master_conflict', 'supply_constraint', 'holiday_effect'];
  return <Panel title="Expert anomaly register" note="Retrospective evidence through March 2025 · Signals require review">
    <div className="controls"><label>Detector<select aria-label="Detector" value={params.get('detector') || ''} onChange={e => changeQuery({ detector: e.target.value || null, page: null })}>
      <option value="">All detectors</option>{detectors.map(value => <option key={value} value={value}>{value.replaceAll('_', ' ')}</option>)}</select></label>
      <label>Classification<select aria-label="Classification" value={params.get('classification') || ''} onChange={e => changeQuery({ classification: e.target.value || null, page: null })}>
        <option value="">All classifications</option><option value="uncertain">Uncertain signal</option><option value="real_event">Recorded event</option><option value="error">Error</option></select></label></div>
    <Status {...result}>{result.data && <><p className="note">{result.data.scope} Confidence is a heuristic, not a probability. A nearby event does not establish a cause.</p>
      {result.data.anomalies.length ? <><DataTable caption="Expert anomaly findings" rows={result.data.anomalies} columns={[
        { key: 'detector', label: 'Finding', render: row => <button className="link-button" onClick={event => openEvidence('anomaly:' + row.anomaly_id, event.currentTarget)}>{row.detector.replaceAll('_', ' ')}</button> },
        { key: 'sku_id', label: 'SKU', render: row => row.sku_id || 'Multiple SKUs' },
        { key: 'region', label: 'Region', render: row => row.region || 'Multiple regions' },
        { key: 'month', label: 'Month', render: row => month(row.month) },
        { key: 'classification', label: 'Classification', render: row => row.classification.replaceAll('_', ' ') },
        { key: 'severity', label: 'Severity' },
      ]}/><Pager total={result.data.total} page={page}/></> : <Empty text="No expert findings match this selection."/>}
      <p className="note">Evidence bundle <code>{result.data.detection_id}</code></p></>}</Status>
  </Panel>;
}

export function Drivers({ params }: { params: URLSearchParams }) {
  const result = useDetection('drivers', params);
  const rows: Row[] = result.data?.macro_associations || [];
  const dimension = params.get('driver_dimension') || 'family';
  const indicator = params.get('indicator') || '';
  const selected = rows.filter(row => row.cohort_type === dimension && (!indicator || row.indicator === indicator));
  const page = Math.max(0, Math.floor(Number(params.get('page')) || 0));
  const indicators = [...new Set(rows.map(row => String(row.indicator)))].sort();
  const correlation = (row: Row) => row.correlation == null ? 'Unavailable' : Number(row.correlation).toFixed(3);
  return <><Panel title="Macro associations" note="Development history through March 2025 · Descriptive associations, not causal effects">
    <p>Compare indicator changes with shipment changes in the same series one year earlier. Each lag is shown in early and late windows. Missing values remain unknown, and no best lag is selected.</p>
    <div className="controls"><label>Cohort type<select aria-label="Cohort type" value={dimension} onChange={e => changeQuery({ driver_dimension: e.target.value, page: null })}><option value="family">Product family</option><option value="application">ICE / EV / Universal</option></select></label>
      <label>Indicator<select aria-label="Indicator" value={indicator} onChange={e => changeQuery({ indicator: e.target.value || null, page: null })}><option value="">All indicators</option>{indicators.map(value => <option key={value}>{value}</option>)}</select></label></div>
    <Status {...result}>{result.data && <>{selected.length ? <><DataTable caption="Macro association support and stability" rows={selected.slice(page * 20, page * 20 + 20)} columns={[
      { key: 'cohort', label: 'Cohort' }, { key: 'indicator', label: 'Indicator' }, { key: 'lag', label: 'Lag · months', numeric: true },
      { key: 'window', label: 'Window' }, { key: 'pairs', label: 'Paired months', numeric: true },
      { key: 'minimum_matched_series', label: 'Minimum series', numeric: true },
      { key: 'correlation', label: 'Correlation', numeric: true, render: correlation },
      { key: 'supported', label: 'Support', render: row => row.supported ? 'Supported' : 'Insufficient' },
      { key: 'sign_agreement', label: 'Sign across windows', render: row => row.sign_agreement == null ? 'Unavailable' : row.sign_agreement ? 'Agrees' : 'Changes' },
    ]}/><Pager total={selected.length} page={page}/></> : <Empty text="No macro comparisons match this selection."/>}
    <details><summary>Method and limitations</summary>{Object.entries(result.data.macro_policy).map(([key, value]) => <p key={key}><strong>{key.replaceAll('_', ' ')}: </strong>{Array.isArray(value) ? value.join(', ') : String(value)}</p>)}{result.data.limitations.map((value: string) => <p key={value}>{value}</p>)}</details>
    <p className="note">Evidence bundle <code>{result.data.detection_id}</code> · Filters recompute the selected population.</p></>}</Status>
  </Panel>{result.data && <Panel title="Supporting demand and event evidence" note="Separate descriptive measures; these are not macro effects">
    <details><summary>Demand autocorrelation · {number(result.data.cohort_lags.length)} rows</summary><DataTable caption="Demand autocorrelation" rows={result.data.cohort_lags} columns={[
      { key: 'cohort_type', label: 'Type' }, { key: 'cohort', label: 'Cohort' }, { key: 'lag', label: 'Lag' }, { key: 'window', label: 'Window' }, { key: 'pairs', label: 'Pairs' }, { key: 'correlation', label: 'Correlation', render: correlation },
    ]}/></details><details><summary>Event comparisons · {number(result.data.event_effects.length)} rows</summary><DataTable caption="Event comparisons" rows={result.data.event_effects} columns={[
      { key: 'application', label: 'Application' }, { key: 'event_type', label: 'Event' }, { key: 'comparisons', label: 'Comparisons' }, { key: 'median_index', label: 'Median index', render: row => number(row.median_index) },
    ]}/></details>
  </Panel>}</>;
}
