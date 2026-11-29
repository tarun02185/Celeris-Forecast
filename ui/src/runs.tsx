import { useEffect, useRef, useState } from 'react';
import { Popover } from './popover';
import { changeQuery, month, modelName, useApi, type Row } from './state';

export function runLabel(run: Row) {
  return `${modelName(run.selected_model || run.config?.baseline)} · ${run.production_refit ? 'Production refit' : run.frozen_point || run.locked_evaluation_run ? 'Frozen point' : 'Provisional baseline'}`;
}

export function RunPicker({ params }: { params: URLSearchParams }) {
  const catalogue = useApi('/api/runs');
  const selectedRun = params.get('run_id') || '';
  const previousRun = useRef(selectedRun);
  const [runInput, setRunInput] = useState(selectedRun);
  useEffect(() => {
    const wasUnpinned = !previousRun.current;
    previousRun.current = selectedRun;
    // Resolving the initial active default must not erase a draft already typed.
    // Subsequent explicit navigation and active resets still synchronize the field.
    setRunInput(current => wasUnpinned && current ? current : selectedRun);
  }, [selectedRun]);
  const runs: Row[] = catalogue.data?.runs || [];
  const choice = runs.find(run => run.run_id === runInput);
  function close(element: HTMLElement) {
    const disclosure = element.closest('details');
    if (disclosure) { disclosure.open = false; disclosure.querySelector('summary')?.focus(); }
  }
  return <Popover className="run-picker" label="Change run"><form onSubmit={event => {
    event.preventDefault();
    if (!runInput.trim()) return;
    close(event.currentTarget);
    changeQuery({ run_id: runInput.trim(), page: null, drawer: null });
  }}>
    <p className="note">Choose a saved run to inspect. This changes your view; the active run and saved evidence stay intact.</p>
    {catalogue.loading && <p role="status">Loading saved runs…</p>}
    {catalogue.error && <p role="alert">Saved runs could not load. Enter an ID below or <button type="button" onClick={catalogue.retry}>Retry list</button>.</p>}
    {!!runs.length && <label>Available saved runs<select aria-label="Available saved runs" value={choice ? runInput : ''} onChange={event => setRunInput(event.target.value)}>
      <option value="" disabled>Select a saved run</option>
      {runs.map(run => <option key={run.run_id} value={run.run_id}>{runLabel(run)}{run.catalogue_correction ? ' · Reviewed catalogue' : ''}{run.active ? ' · Active default' : ''} · {run.run_id}</option>)}
    </select></label>}
    {choice && <p className="note run-choice">{runLabel(choice)} · Cutoff {month(choice.cutoff_month)}{choice.catalogue_correction && ' · Metadata-corrected catalogue; original forecast retained.'}</p>}
    {catalogue.data && !runs.length && <p role="status">No complete saved runs are available.</p>}
    {!!catalogue.data?.unavailable_count && <p className="note">{catalogue.data.unavailable_count} incomplete or unreadable run folders are omitted.</p>}
    <label>Saved run ID<input value={runInput} onChange={event => setRunInput(event.target.value)} pattern="[a-zA-Z0-9_-]+" required/></label>
    <button type="submit" className="primary">Open saved run</button>
    <button type="button" onClick={event => { close(event.currentTarget); changeQuery({ run_id: null, page: null, drawer: null }); }}>Reload active run</button>
    <p className="note">Without a run in the URL, the app opens the existing active default and pins it. Frozen and older provisional runs remain available here.</p>
  </form></Popover>;
}
