import { useEffect, useRef, useState } from 'react';
import { DataTable, Metrics, Panel, SavedTime, Status } from './components';
import { apiUrl, changeQuery, filters, month, number, useApi, type Row } from './state';

type Entry = { provenance: string; on_hand: string; backlog: string; lead_time_months: string;
  review_period_months: string; lot_size: string; receiptsKnown: boolean; receipts: { month: string; units: string }[] };
type Draft = { name: string; start: string; end: string; entries: Record<string, Entry> };
const emptyEntry = (): Entry => ({ provenance: '', on_hand: '', backlog: '', lead_time_months: '', review_period_months: '', lot_size: '', receiptsKnown: false, receipts: [] });
const keyFor = (row: Row) => JSON.stringify([row.sku_id, row.region]);
const scopeFor = (params: URLSearchParams) => Object.fromEntries(filters.map(key => [key, [...new Set(params.getAll(key))].sort()]));
const scopeLabel = (scope: Row) => Object.entries(scope).flatMap(([key, value]) => (value as string[]).map(item => `${key}: ${item}`)).join(' · ') || 'All commercial assignments';
const inputFields = [
  ['on_hand', 'Beginning on-hand units', 0, 1e12, 'any'], ['backlog', 'Beginning backlog units', 0, 1e12, 'any'],
  ['lead_time_months', 'Lead time in months', 0, 60, '1'], ['review_period_months', 'Review every N months', 1, 60, '1'],
  ['lot_size', 'Order lot size in units', 1, 1e9, '1'],
] as const;

export function ProcurementDownload({ params }: { params: URLSearchParams }) {
  const id = params.get('procurement_review_id');
  const result = useApi(id ? apiUrl('procurement/reviews/' + encodeURIComponent(id), params, false) : null);
  if (!id) return null;
  return <section><h3>Saved procurement readiness review</h3><Status {...result}>{result.data && <>
    <p>{result.data.name} · {number(result.data.summary.series)} SKU-region relationships</p>
    <p className="note">Frozen scope: {scopeLabel(result.data.request.scope)}. Includes entered assumptions, calendar checks and blockers. No order quantities or purchase costs.</p>
    <a className="button primary" href={apiUrl('procurement/reviews/' + encodeURIComponent(id!) + '/export', params, false)}>Download readiness + assumptions</a>
    <details><summary>Review integrity</summary><p className="hash">Manifest SHA-256: {result.data.manifest_sha256}</p></details>
  </>}</Status></section>;
}

export function Procurement({ params }: { params: URLSearchParams }) {
  const run = params.get('run_id')!;
  const storageKey = 'celeris-procurement-draft-' + run;
  const options = useApi(apiUrl('procurement/options', params));
  const reviews = useApi(apiUrl('procurement/reviews', params, false));
  const id = params.get('procurement_review_id');
  const result = useApi(id ? apiUrl('procurement/reviews/' + encodeURIComponent(id), params, false) : null);
  const [draft, setDraft] = useState<Draft>(() => {
    try { const saved = JSON.parse(sessionStorage.getItem(storageKey) || 'null'); if (saved && typeof saved.name === 'string' && saved.entries) return saved; } catch { /* Recover a fresh draft. */ }
    return { name: 'Procurement readiness', start: '', end: '', entries: {} };
  });
  const [selected, setSelected] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [page, setPage] = useState(0);
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  useEffect(() => { sessionStorage.setItem(storageKey, JSON.stringify(draft)); }, [storageKey, draft]);
  useEffect(() => {
    if (options.data) {
      setDraft(value => ({ ...value, start: value.start || options.data!.forecast_start, end: value.end || options.data!.forecast_end }));
      setSelected(value => options.data!.series.some((row: Row) => keyFor(row) === value) ? value : options.data!.series[0] ? keyFor(options.data!.series[0]) : '');
    }
  }, [options.data]);
  useEffect(() => setPage(0), [id]);
  useEffect(() => { reviews.retry(); }, [id]);
  const entry = draft.entries[selected] || emptyEntry();
  function edit(change: Partial<Entry>) { setDraft(value => ({ ...value, entries: { ...value.entries, [selected]: { ...(value.entries[selected] || emptyEntry()), ...change } } })); }
  const scope = scopeFor(params);
  const mismatch = result.data && JSON.stringify(scope) !== JSON.stringify(Object.fromEntries(filters.map(key => [key, [...result.data!.request.scope[key]].sort()])));
  async function save() {
    setBusy(true); setError('');
    try {
      const assumptions = options.data!.series.flatMap((row: Row) => {
        const value = draft.entries[keyFor(row)];
        if (!value) return [];
        const entered = value.provenance.trim() || inputFields.some(([field]) => value[field].trim()) || value.receiptsKnown || value.receipts.length;
        if (!entered) return [];
        if (!value.provenance.trim()) throw new Error(`Enter an assumption source for ${row.sku_id} / ${row.region}.`);
        const numeric = Object.fromEntries(inputFields.map(([field]) => [field, value[field].trim() ? Number(value[field]) : null]));
        return [{ sku_id: row.sku_id, region: row.region, provenance: value.provenance, ...numeric,
          receipts: value.receiptsKnown ? value.receipts.map(receipt => {
            if (!receipt.month || !receipt.units.trim()) throw new Error('Each confirmed scheduled receipt needs a month and quantity.');
            return { month: receipt.month, units: Number(receipt.units) };
          }) : null }];
      });
      const response = await fetch('/api/procurement/reviews', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ base_run_id: run, name: draft.name, scope, start_month: draft.start, end_month: draft.end, assumptions }) });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : data.detail?.map((item: Row) => item.msg).join('; ') || 'Unable to save readiness review');
      if (mounted.current && new URL(window.location.href).searchParams.get('run_id') === run) changeQuery({ procurement_review_id: data.review_id });
    } catch (failure) { if (mounted.current) setError(String(failure).replace(/^Error: /, '')); }
    finally { if (mounted.current) setBusy(false); }
  }
  return <>
    <Panel title="Procurement readiness" note="Finished-goods assumptions and calendar coverage · Saved baseline forecast">
      <div className="notice"><span><strong>P90 planning is unavailable.</strong> No validated future joint demand paths are enabled. This review saves assumptions and identifies gaps; gross P90, net orders and purchasing costs remain unknown.</span></div>
      {params.has('scenario_id') && <p className="note">This review uses the saved baseline run. The selected What-if scenario is not an input to procurement readiness.</p>}
      <Status {...options}>{options.data && <>
        <p className="note">Current scope: {scopeLabel(scope)}. Blank fields mean unknown. No inventory is inferred from historical shipments or backlog flows.</p>
        <form onSubmit={event => { event.preventDefault(); void save(); }}>
          <div className="controls">
            <label>Review name<input aria-label="Procurement review name" required maxLength={120} value={draft.name} onChange={event => setDraft({ ...draft, name: event.target.value })}/></label>
            <label>First decision month<input aria-label="First decision month" type="month" required min={options.data.forecast_start} max={options.data.forecast_end} value={draft.start} onChange={event => setDraft({ ...draft, start: event.target.value })}/></label>
            <label>Last decision month<input aria-label="Last decision month" type="month" required min={draft.start || options.data.forecast_start} max={options.data.forecast_end} value={draft.end} onChange={event => setDraft({ ...draft, end: event.target.value })}/></label>
          </div>
          {selected && <fieldset className="scenario-adjustment"><legend>Optional inventory assumptions</legend>
            <div className="controls"><label>SKU / region<select aria-label="Inventory SKU and region" value={selected} onChange={event => setSelected(event.target.value)}>{options.data.series.map((row: Row) => <option value={keyFor(row)} key={keyFor(row)}>{row.sku_id} / {row.region}</option>)}</select></label>
              <label>Source or assumption label<input aria-label="Inventory assumption source" maxLength={500} value={entry.provenance} onChange={event => edit({ provenance: event.target.value })}/></label>
              {inputFields.map(([field, label, min, max, step]) => <label key={field}>{label}<input aria-label={label} type="number" min={min} max={max} step={step} value={entry[field]} onChange={event => edit({ [field]: event.target.value })}/></label>)}
            </div><p className="note">Opening stock and backlog apply at the beginning of {month(draft.start)}. Lead time may be zero. Review period and lot size must be positive integers.</p>
            <label className="checkbox-field"><input type="checkbox" checked={entry.receiptsKnown} onChange={event => edit({ receiptsKnown: event.target.checked })}/> I have entered all existing scheduled receipts (none if the list is empty)</label>
            {entry.receiptsKnown && <>
              {entry.receipts.map((receipt, index) => <div className="controls" key={index}>
                <label>Due month<input aria-label={`Receipt month ${index + 1}`} type="month" required min={draft.start} value={receipt.month} onChange={event => edit({ receipts: entry.receipts.map((item, i) => i === index ? { ...item, month: event.target.value } : item) })}/></label>
                <label>Existing receipt units<input aria-label={`Receipt units ${index + 1}`} type="number" required min={0} max={1e12} step="any" value={receipt.units} onChange={event => edit({ receipts: entry.receipts.map((item, i) => i === index ? { ...item, units: event.target.value } : item) })}/></label>
                <button type="button" onClick={() => edit({ receipts: entry.receipts.filter((_, i) => i !== index) })}>Remove receipt {index + 1}</button>
              </div>)}
              <button type="button" disabled={entry.receipts.length >= 200} onClick={() => edit({ receipts: [...entry.receipts, { month: draft.start, units: '' }] })}>Add existing receipt</button>
            </>}
            <p className="note">Receipt quantities are existing orders only. A date beyond the forecast horizon is retained and flagged. Past-due receipts need an explicit inventory or due-date correction.</p>
            <button type="button" onClick={() => edit(emptyEntry())}>Clear this series' assumptions</button>
          </fieldset>}
          <p className="note">The review includes every relationship in the current scope. Draft entries outside that scope are retained locally and excluded from this review. Unentered relationships remain missing; a partial customer/channel slice cannot use whole-series inventory.</p>
          <button className="primary" type="submit" disabled={busy || options.data.series.length === 0}>{busy ? 'Saving review…' : 'Save readiness review'}</button>
        </form>
      </>}</Status>{error && <p role="alert">{error}</p>}
    </Panel>
    {id && <Panel title="Saved readiness review" note="Completed assessment · Procurement remains blocked">
      <Status {...result}>{result.data && <>
        <p><strong>{result.data.name}</strong> · Frozen scope: {scopeLabel(result.data.request.scope)}</p>
        {mismatch && <div className="notice" role="status">Current filters differ from this saved review. Results and downloads retain its frozen scope.</div>}
        <Metrics items={[
          { title: 'SKU-region relationships', value: number(result.data.summary.series), note: 'Frozen forecast selection' },
          { title: 'Missing inventory inputs', value: number(result.data.summary.missing_input_series), note: 'Relationships with unknown inputs' },
          { title: 'Incomplete demand windows', value: number(result.data.summary.incomplete_windows), note: `${number(result.data.windows.length)} windows checked; lead/review inputs required` },
          { title: 'Input/calendar checks complete', value: number(result.data.summary.input_calendar_ready_series), note: 'Joint paths still required for planning' },
        ]}/><p className="note">{result.data.blocker}</p>
        <DataTable caption="Procurement readiness by series" rows={result.data.series.slice(page * 20, (page + 1) * 20)} columns={[
          { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' },
          { key: 'missing_inputs', label: 'Missing inputs', render: row => row.missing_inputs.join(', ').replaceAll('_', ' ') || 'None' },
          { key: 'whole_series_scope', label: 'Inventory scope', render: row => row.whole_series_scope ? 'Whole series' : 'Partial selection' },
          { key: 'incomplete_windows', label: 'Incomplete windows', numeric: true },
        ]}/>
        <div className="controls"><button disabled={page === 0} onClick={() => setPage(page - 1)}>Previous series</button><span>Page {page + 1} of {Math.max(1, Math.ceil(result.data.series.length / 20))}</span><button disabled={(page + 1) * 20 >= result.data.series.length} onClick={() => setPage(page + 1)}>Next series</button></div>
        <details><summary>Protection-window calendar checks</summary><p className="note">First 100 windows shown; the download includes all windows. Point totals are references, not P90. Receipt amounts describe the original schedule within each window; no inventory balance is advanced or netted.</p>
          <DataTable caption="Procurement protection windows" rows={result.data.windows.slice(0, 100)} columns={[
            { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' }, { key: 'decision_month', label: 'Decision', render: row => month(row.decision_month) },
            { key: 'window_end', label: 'Through', render: row => month(row.window_end) }, { key: 'earliest_new_receipt', label: 'Earliest new receipt', render: row => month(row.earliest_new_receipt) },
            { key: 'missing_months', label: 'Missing months', render: row => row.missing_months.join(', ') || 'None' },
            { key: 'point_demand_reference', label: 'Point reference', numeric: true, render: row => number(row.point_demand_reference) },
            { key: 'initial_receipts_due_in_window', label: 'Existing receipts due', numeric: true, render: row => number(row.initial_receipts_due_in_window) },
          ]}/></details>
        <details><summary>Saved inventory assumptions and receipts</summary><pre className="hash">{JSON.stringify(result.data.request.assumptions, null, 2)}</pre>
          <DataTable caption="Saved existing receipts" rows={result.data.receipts} columns={[{ key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' }, { key: 'month', label: 'Due month' }, { key: 'units', label: 'Units', numeric: true }, { key: 'beyond_forecast_horizon', label: 'Horizon', render: row => row.beyond_forecast_horizon ? 'Beyond forecast horizon' : 'Within forecast horizon' }]}/></details>
        <button onClick={() => changeQuery({ drawer: 'downloads' })}>Download saved readiness</button>
      </>}</Status>
    </Panel>}
    <Panel title="Saved procurement reviews" note="Most recent 20 reviews for this run · Assumptions remain versioned">
      <Status {...reviews}>{reviews.data && (reviews.data.reviews.length ? <DataTable caption="Saved procurement readiness reviews" rows={reviews.data.reviews} columns={[
        { key: 'name', label: 'Review', render: row => <button className="link-button" onClick={() => changeQuery({ procurement_review_id: row.review_id })}>{row.name}</button> },
        { key: 'created_at', label: 'Created (UTC)', render: row => <SavedTime value={row.created_at}/> }, { key: 'status', label: 'Planning', render: () => 'Blocked: joint paths unavailable' },
      ]}/> : <p>No procurement readiness reviews have been saved for this run.</p>)}</Status>
      <button onClick={reviews.retry}>Refresh saved reviews</button>
    </Panel>
  </>;
}
