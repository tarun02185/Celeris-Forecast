import { useEffect, useRef, useState } from 'react';
import { DataTable, Metrics, Panel, SavedTime, Status } from './components';
import { apiUrl, changeQuery, filters, month, number, useApi, type Row } from './state';

type Adjustment = { indicator: string; start_month: string; end_month: string; delta: string };
type Draft = { name: string; adjustments: Adjustment[] };
const freshAdjustment = (): Adjustment => ({ indicator: 'ISM_Manufacturing_PMI', start_month: '', end_month: '', delta: '-3' });
const defaultDraft = (): Draft => ({ name: 'PMI sensitivity', adjustments: [freshAdjustment()] });
const normalizedScope = (params: URLSearchParams) => Object.fromEntries(filters.map(key => [key, [...new Set(params.getAll(key))].sort()]));
const scopeLabel = (scope: Row) => Object.entries(scope).flatMap(([key, values]) => (values as string[]).map(value => `${key}: ${value}`)).join(' · ') || 'All commercial assignments';

function useJob(params: URLSearchParams) {
  const id = params.get('scenario_id');
  const url = id ? apiUrl('scenarios/' + encodeURIComponent(id), params, false) : null;
  const [state, setState] = useState<{ key: string | null; data?: Row; error?: string }>({ key: null });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const response = await fetch(url, { signal: controller.signal });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Unable to load scenario');
        if (data.run_id !== params.get('run_id') || data.scenario_id !== id) throw new Error('Scenario identity mismatch');
        if (!controller.signal.aborted) {
          setState({ key: url, data });
          if (['queued', 'running'].includes(data.status)) timer = setTimeout(poll, 1000);
        }
      } catch (error) { if (!controller.signal.aborted) setState({ key: url, error: String(error) }); }
    };
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [url, attempt]);
  return { data: state.key === url ? state.data : undefined, error: state.key === url ? state.error : undefined,
    loading: !!url && (state.key !== url || (!state.data && !state.error)), retry: () => setAttempt(value => value + 1) };
}

export function ScenarioDownload({ params }: { params: URLSearchParams }) {
  const id = params.get('scenario_id');
  const result = useApi(id ? apiUrl('scenarios/' + encodeURIComponent(id) + '/export-preview', params, false) : null);
  if (!id) return null;
  return <section aria-labelledby="scenario-export-title"><h3 id="scenario-export-title">Saved scenario package</h3>
    <Status {...result}>{result.data && <>
      <p>{result.data.assumptions.name} · {number(result.data.files['scenario_forecast.csv'].row_count)} forecast rows</p>
      <p className="note">{result.data.scope_note} Frozen scope: {scopeLabel(result.data.assumptions.scope)}.</p>
      <a className="button primary" href={apiUrl('scenarios/' + encodeURIComponent(id!) + '/export', params, false)}>Download saved scenario + assumptions</a>
      <details><summary>Scenario integrity</summary><p className="hash">Scenario: {id}</p><p className="hash">Manifest SHA-256: {result.data.manifest_sha256}</p></details>
    </>}</Status>
  </section>;
}

export function Scenarios({ params }: { params: URLSearchParams }) {
  const run = params.get('run_id')!;
  const draftKey = 'celeris-scenario-draft-' + run;
  const [draft, setDraft] = useState<Draft>(() => {
    try { const saved = JSON.parse(sessionStorage.getItem(draftKey) || 'null'); if (saved && typeof saved.name === 'string' && Array.isArray(saved.adjustments) && saved.adjustments.length) return saved; } catch { /* Start a clean draft if local storage is invalid. */ }
    return defaultDraft();
  });
  const options = useApi(apiUrl('scenarios/options', params, false));
  const jobs = useApi(apiUrl('scenarios', params, false));
  const job = useJob(params);
  const id = params.get('scenario_id');
  const result = useApi(job.data?.status === 'complete' && id ? apiUrl('scenarios/' + encodeURIComponent(id) + '/result', params, false, { limit: '20' }) : null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  useEffect(() => { sessionStorage.setItem(draftKey, JSON.stringify(draft)); }, [draftKey, draft]);
  useEffect(() => {
    if (options.data) setDraft(previous => ({ ...previous, adjustments: previous.adjustments.map(item => ({ ...item,
      start_month: item.start_month || options.data!.forecast_start, end_month: item.end_month || options.data!.forecast_end })) }));
  }, [options.data]);
  useEffect(() => { if (job.data) jobs.retry(); }, [job.data?.scenario_id, job.data?.status]);
  const scope = normalizedScope(params);
  const mismatch = job.data && JSON.stringify(scope) !== JSON.stringify(Object.fromEntries(filters.map(key => [key, [...(job.data!.request.scope[key] || [])].sort()])));
  function edit(index: number, update: Partial<Adjustment>) {
    setDraft(previous => ({ ...previous, adjustments: previous.adjustments.map((item, i) => i === index ? { ...item, ...update } : item) }));
  }
  async function submit(retry = false) {
    setBusy(true); setError(''); setNotice('');
    try {
      const adjustments = retry ? [] : draft.adjustments.map(item => {
        const indicator = options.data!.indicators.find((row: Row) => row.indicator === item.indicator);
        if (!item.delta.trim() || !Number.isFinite(Number(item.delta))) throw new Error('Enter a finite numeric adjustment.');
        if (!indicator) throw new Error('Choose an available indicator.');
        return { ...item, delta: Number(item.delta), unit: indicator.unit };
      });
      const url = retry ? apiUrl('scenarios/' + encodeURIComponent(id!) + '/retry', params, false) : '/api/scenarios';
      const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        ...(!retry ? { body: JSON.stringify({ base_run_id: run, name: draft.name, scope, adjustments }) } : {}) });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : data.detail?.map((item: Row) => item.msg).join('; ') || 'Unable to save scenario');
      if (mounted.current && new URL(window.location.href).searchParams.get('run_id') === run) {
        changeQuery({ scenario_id: data.scenario_id });
        if (data.reused) setNotice('Reused the identical saved request. Its original name and assumptions are retained.');
        jobs.retry(); job.retry();
      }
    } catch (failure) { if (mounted.current) setError(String(failure).replace(/^Error: /, '')); }
    finally { if (mounted.current) setBusy(false); }
  }
  return <>
    <Panel title="What-if sensitivity" note="Saved assumptions and frozen forecasts · No model retraining">
      <Status {...options}>{options.data && <>
        <div className="notice"><span><strong>{options.data.model_id} has no macro response.</strong> Adjusted macro paths are saved, while this model's demand forecast remains identical. No elasticity or uncertainty range is inferred.</span></div>
        <p className="note">New scenario scope: {scopeLabel(scope)}. Global indicators applied to a subset are scoped sensitivities, not causal forecasts.</p>
        <form onSubmit={event => { event.preventDefault(); void submit(); }}>
          <div className="controls"><label>Scenario name<input aria-label="Scenario name" required maxLength={120} value={draft.name} onChange={event => setDraft({ ...draft, name: event.target.value })}/></label></div>
          {draft.adjustments.map((item, index) => {
            const indicator = options.data!.indicators.find((row: Row) => row.indicator === item.indicator);
            return <fieldset className="scenario-adjustment" key={index}><legend>Adjustment {index + 1}</legend><div className="controls">
              <label>Indicator<select aria-label={`Scenario indicator ${index + 1}`} value={item.indicator} onChange={event => edit(index, { indicator: event.target.value, delta: '0' })}>
                {options.data!.indicators.map((row: Row) => <option key={row.indicator} value={row.indicator} disabled={draft.adjustments.some((other, j) => j !== index && other.indicator === row.indicator)}>{row.indicator.replaceAll('_', ' ')}</option>)}
              </select></label>
              <label>From month<input aria-label={`Scenario start month ${index + 1}`} type="month" required min={options.data!.forecast_start} max={options.data!.forecast_end} value={item.start_month} onChange={event => edit(index, { start_month: event.target.value })}/></label>
              <label>Through month<input aria-label={`Scenario end month ${index + 1}`} type="month" required min={item.start_month || options.data!.forecast_start} max={options.data!.forecast_end} value={item.end_month} onChange={event => edit(index, { end_month: event.target.value })}/></label>
              <label>Additive delta · {indicator?.unit.replaceAll('_', ' ')}<input aria-label={`Scenario delta ${index + 1}`} type="number" step="any" required min={indicator?.delta_min} max={indicator?.delta_max} value={item.delta} onChange={event => edit(index, { delta: event.target.value })}/></label>
            </div><p className="note">{indicator?.available ? `Baseline ${number(indicator.baseline_value)} ${indicator.unit.replaceAll('_', ' ')} held from ${month(indicator.source_month)}. Allowed delta ${indicator.delta_min} to ${indicator.delta_max}; adjusted values ${indicator.value_min} to ${indicator.value_max}.` : indicator?.reason}</p>
              {draft.adjustments.length > 1 && <button type="button" onClick={() => setDraft({ ...draft, adjustments: draft.adjustments.filter((_, i) => i !== index) })}>Remove adjustment {index + 1}</button>}
            </fieldset>;
          })}
          <div className="controls"><button type="button" disabled={draft.adjustments.length >= 8} onClick={() => {
            const next = options.data!.indicators.find((row: Row) => !draft.adjustments.some(item => item.indicator === row.indicator));
            if (next) setDraft({ ...draft, adjustments: [...draft.adjustments, { indicator: next.indicator, start_month: options.data!.forecast_start, end_month: options.data!.forecast_end, delta: '0' }] });
          }}>Add indicator</button><button type="button" onClick={() => setDraft({ ...draft, adjustments: draft.adjustments.map(item => ({ ...item, delta: '0' })) })}>Reset deltas to baseline</button>
            <button type="submit" className="primary" disabled={busy || draft.adjustments.some(item => !options.data!.indicators.find((row: Row) => row.indicator === item.indicator)?.available)}>{busy ? 'Saving request…' : 'Run sensitivity scenario'}</button></div>
        </form>
        <p className="note">{options.data.policy.macro_availability} Input bounds are fixed guardrails, not calibrated economic limits.</p>
      </>}</Status>
      {error && <p role="alert">{error}</p>}{notice && <p role="status">{notice}</p>}
    </Panel>
    {id && <Panel title="Selected scenario" note="Results retain the scope and assumptions saved when submitted">
      <Status {...job}>{job.data && <>
        <p><strong>{job.data.name}</strong> · <span role="status">Scenario status: {job.data.status}</span></p>
        <p className="note">Frozen scope: {scopeLabel(job.data.request.scope)}.</p>
        {mismatch && <div className="notice" role="status">Current filters differ from this saved scenario. Its results and downloads still use the frozen scope.</div>}
        {['failed', 'interrupted'].includes(job.data.status) && <div role="alert"><p>{job.data.error}</p><button disabled={busy} onClick={() => void submit(true)}>Retry as new scenario</button></div>}
        <details><summary>Saved scenario assumptions</summary><DataTable caption="Saved scenario adjustments" rows={job.data.request.adjustments} columns={[
          { key: 'indicator', label: 'Indicator' }, { key: 'start_month', label: 'From', render: row => month(row.start_month) },
          { key: 'end_month', label: 'Through', render: row => month(row.end_month) }, { key: 'delta', label: 'Additive delta' }, { key: 'unit', label: 'Unit' },
        ]}/></details>
      </>}</Status>
      <Status {...result}>{result.data && <>
        <Metrics items={[
          { title: 'Baseline point units', value: number(result.data.summary.baseline_point_units), note: 'Saved scope · Continuous units' },
          { title: 'Scenario point units', value: number(result.data.summary.scenario_point_units), note: `Same frozen ${result.data.summary.model_id} forecasts` },
          { title: 'Point difference', value: number(result.data.summary.point_delta), note: `${result.data.summary.model_id} has no macro inputs` },
          { title: 'Selected forecast rows', value: number(result.data.total), note: 'Exact original test keys' },
        ]}/>
        <p className="note">{result.data.summary.explanation} {result.data.summary.interpretation}</p>
        <DataTable caption="Monthly baseline and scenario comparison" rows={result.data.monthly} columns={[
          { key: 'month', label: 'Month', render: row => month(row.month) },
          { key: 'baseline_point', label: 'Baseline units', numeric: true, render: row => number(row.baseline_point) },
          { key: 'scenario_point', label: 'Scenario units', numeric: true, render: row => number(row.scenario_point) },
          { key: 'point_delta', label: 'Difference', numeric: true, render: row => number(row.point_delta) },
        ]}/>
        <details><summary>Adjusted macro paths</summary><DataTable caption="Saved scenario macro paths" rows={result.data.macro.filter((row: Row) => result.data!.request.adjustments.some((item: Row) => item.indicator === row.indicator))} columns={[
          { key: 'month', label: 'Measured month', render: row => month(row.month) }, { key: 'indicator', label: 'Indicator' },
          { key: 'baseline_value', label: 'Baseline', numeric: true, render: row => number(row.baseline_value) },
          { key: 'scenario_value', label: 'Scenario', numeric: true, render: row => number(row.scenario_value) }, { key: 'unit', label: 'Unit' },
        ]}/></details>
        <button onClick={() => changeQuery({ drawer: 'downloads' })}>Download selected scenario</button>
      </>}</Status>
    </Panel>}
    <Panel title="Saved sensitivity jobs" note="Most recent 20 jobs for this run · Inputs and results remain versioned">
      <Status {...jobs}>{jobs.data && (jobs.data.jobs.length ? <DataTable caption="Saved scenario jobs" rows={jobs.data.jobs} columns={[
        { key: 'name', label: 'Scenario', render: row => <button className="link-button" onClick={() => changeQuery({ scenario_id: row.scenario_id })}>{row.name}</button> },
        { key: 'status', label: 'Status' }, { key: 'created_at', label: 'Created (UTC)', render: row => <SavedTime value={row.created_at}/> },
      ]}/> : <p>No scenarios have been saved for this run.</p>)}</Status>
      <button onClick={jobs.retry}>Refresh saved scenarios</button>
    </Panel>
  </>;
}
