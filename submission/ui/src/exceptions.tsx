import { useEffect } from 'react';
import { DataTable, Empty, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, useApi, workspace } from './state';
import type { OpenEvidence } from './workspaces';

const categories = ['lifecycle', 'supply', 'data_quality', 'signal'];
const label = (value: string) => value.replaceAll('_', ' ');

export function usePlannerExceptions(params: URLSearchParams) {
  const expanded = params.get('panel') === 'exceptions';
  const page = expanded ? Math.max(0, Math.floor(Number(params.get('page')) || 0)) : 0;
  const order = params.get('exception_sort') || 'priority';
  const result = useApi(apiUrl('exceptions', params, true, {
    limit: expanded ? '20' : '5', offset: String(page * 20),
    category: categories.includes(params.get('exception_category') || '') ? params.get('exception_category')! : '',
    severity: ['high', 'review', 'info'].includes(params.get('exception_severity') || '') ? params.get('exception_severity')! : '',
    sort: ['supplied_lost_units', 'backordered_units'].includes(order) ? 'impact' : order === 'newest' ? 'newest' : 'priority',
    impact_unit: ['supplied_lost_units', 'backordered_units'].includes(order) ? order : '',
  }));
  useEffect(() => {
    if (result.data?.detection_id && !params.has('detection_id')) changeQuery({ detection_id: result.data.detection_id }, true);
  }, [result.data, params.get('detection_id')]);
  return result;
}

export function PlannerExceptions({ params, result, openEvidence }: {
  params: URLSearchParams; result: ReturnType<typeof usePlannerExceptions>; openEvidence: OpenEvidence;
}) {
  const expanded = params.get('panel') === 'exceptions';
  const page = expanded ? Math.max(0, Math.floor(Number(params.get('page')) || 0)) : 0;
  return <Panel title="Planner exceptions" note="Review worklist · Saved evidence, no resolution workflow" action={
    <button aria-expanded={expanded} onClick={() => changeQuery({ panel: expanded ? null : 'exceptions', page: null })}>{expanded ? 'Collapse exceptions' : 'Expand exceptions'}</button>}>
    {expanded && <div className="controls">
      <label>Exception category<select value={params.get('exception_category') || ''} onChange={event => changeQuery({ exception_category: event.target.value || null, page: null })}>
        <option value="">All categories</option>{categories.map(value => <option key={value} value={value}>{label(value)}</option>)}
      </select></label>
      <label>Review severity<select value={params.get('exception_severity') || ''} onChange={event => changeQuery({ exception_severity: event.target.value || null, page: null })}>
        <option value="">All severities</option><option value="high">High</option><option value="review">Review</option><option value="info">Info</option>
      </select></label>
      <label>Rank exceptions<select value={params.get('exception_sort') || 'priority'} onChange={event => changeQuery({ exception_sort: event.target.value, page: null })}>
        <option value="priority">Severity, then newest</option><option value="newest">Newest date</option>
        <option value="supplied_lost_units">Supplied lost units only</option><option value="backordered_units">Backordered units only</option>
      </select></label>
      <button onClick={() => changeQuery({ exception_category: null, exception_severity: null, exception_sort: null, page: null })}>Reset exception filters</button>
    </div>}
    <Status {...result}>{result.data && <>
      <p className="note">Planned lifecycle dates and historical findings through March 2025 have different time bases. Severity is a review heuristic, not a probability or financial impact.</p>
      {Object.entries(result.data.sources).filter(([, value]) => (value as { status: string }).status !== 'available').map(([name, value]) =>
        <div className="notice" role="status" key={name}><span>{label(name)} unavailable: {(value as { reason: string }).reason} Other categories remain visible; no findings does not mean no risk.</span></div>)}
      {result.data.rows.length ? <DataTable caption="Planner exception worklist" rows={result.data.rows} columns={[
        { key: 'severity', label: 'Severity' }, { key: 'category', label: 'Category', render: row => label(row.category) },
        { key: 'month', label: 'Evidence / planned month', render: row => <>{month(row.month)}<br/><small>{row.period_basis === 'planned_metadata' ? 'Planned metadata' : 'Historical evidence'}</small></> },
        { key: 'sku_id', label: 'SKU', render: row => row.sku_id || 'Multiple / unassigned' },
        { key: 'region', label: 'Region', render: row => row.region || 'Multiple / unassigned' },
        { key: 'reason', label: 'Reason' },
        { key: 'impact_value', label: 'Recorded amount', render: row => row.impact_value == null ? 'Not quantified' : `${number(row.impact_value)} ${label(row.impact_unit)}` },
        { key: 'evidence_id', label: 'Inspect', render: row => <button className="link-button" onClick={event => {
          if (row.evidence_id) openEvidence(row.evidence_id, event.currentTarget);
          else { changeQuery({ sku: row.sku_id || null, region: row.region || null, page: null }); workspace(row.workspace, row.tab); }
        }}>{row.evidence_id ? 'Open evidence' : 'View lifecycle'}</button> },
      ]}/> : <Empty text="No planner exceptions match this selection."/>}
      <div className="pager"><span>{number(result.data.total)} matching items · {number(result.data.scope_total)} before worklist filters{!expanded && ' · First five shown'}</span>
        {expanded && <div><button aria-label="Previous exception page" disabled={page === 0} onClick={() => changeQuery({ page: String(page - 1) })}>Previous</button>
          <span>Page {page + 1} of {Math.max(1, Math.ceil(result.data.total / 20))}</span>
          <button aria-label="Next exception page" disabled={(page + 1) * 20 >= result.data.total} onClick={() => changeQuery({ page: String(page + 1) })}>Next</button></div>}</div>
      {expanded && <details><summary>Ranking, coverage and evidence scope</summary><p className="note">{result.data.scope}</p>{Object.values(result.data.policy).filter(value => typeof value === 'string').map(value => <p className="note" key={String(value)}>{String(value)}</p>)}
        <p className="note">{result.data.detection_id ? `Detector bundle ${result.data.detection_id}` : 'No detector bundle pinned.'} Counts are evidence items; findings can overlap.</p></details>}
    </>}</Status>
  </Panel>;
}
