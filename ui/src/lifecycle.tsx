import { useEffect } from 'react';
import { DataTable, Empty, Metrics, Pager, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, useApi, workspace, type Row } from './state';
import type { OpenEvidence } from './workspaces';

const monthIndex = (value: string) => Number(value.slice(0, 4)) * 12 + Number(value.slice(5, 7)) - 1;
const readable = (value: string | null) => value ? value.replaceAll('_', ' ') : 'Eligible donor history';

function LifecycleTimeline({ data }: { data: Row }) {
  const start = monthIndex(data.timeline_start), end = monthIndex(data.timeline_end) + 1;
  const position = (value: number) => Math.max(0, Math.min(100, (value - start) / (end - start) * 100));
  const cutoff = position(monthIndex(data.cutoff_month) + 1);
  return <div className="lifecycle-timeline" role="region" aria-label="SKU active lifecycle timeline">
    <div className="lifecycle-axis"><span>{month(data.timeline_start)}</span><span>Forecast begins after {month(data.cutoff_month)}</span><span>{month(data.timeline_end)}</span></div>
    <ul>{data.rows.map((row: Row) => {
      const left = position(monthIndex(row.launch_month));
      const right = position(row.eol_month ? monthIndex(row.eol_month) + 1 : end);
      const description = `${row.sku_id}: launch ${month(row.launch_month)}; ${row.eol_month ? 'last active month ' + month(row.eol_month) : 'no recorded end of life'}`;
      return <li key={row.sku_id}><div className="lifecycle-label"><strong>{row.sku_id}</strong><span>{row.stage}{row.replaces_sku ? ` · Replaces ${row.replaces_sku}` : ''}</span></div>
        <div className="lifecycle-track" role="img" aria-label={description}><span className="lifecycle-cutoff" style={{ left: `${cutoff}%` }}/>{right > left && <span className={'lifecycle-bar ' + row.stage} style={{ left: `${left}%`, width: `${right - left}%` }}/>}</div>
        <p>{month(row.launch_month)} to {row.eol_month ? month(row.eol_month) : 'no recorded EOL'}{row.predecessor_eol_month && ` · Predecessor EOL ${month(row.predecessor_eol_month)}`}</p></li>;
    })}</ul><p className="note">Bars show eligible months, clipped to the displayed window. The dashed marker separates history from forecast. Dates remain assumptions from the supplied master.</p>
  </div>;
}

export function Lifecycle({ params, openEvidence }: { params: URLSearchParams; openEvidence: OpenEvidence }) {
  const page = Math.max(0, Math.floor(Number(params.get('page')) || 0));
  const result = useApi(apiUrl('lifecycle', params, true, { limit: '20', offset: String(page * 20) }));
  const audit = useApi(apiUrl('launch-support', params, true, { limit: '200' }));
  useEffect(() => {
    if (audit.data && !params.has('launch_audit_id')) changeQuery({ launch_audit_id: audit.data.launch_audit_id }, true);
  }, [audit.data, params.get('launch_audit_id')]);
  return <><Status {...result}>{result.data && <>
    <Metrics items={[
      { title: 'SKUs in selection', value: number(result.data.summary.skus), note: 'Each SKU counted once' },
      { title: 'Planned launches', value: number(result.data.summary.planned_launches), note: 'Within the forecast horizon' },
      { title: 'Reaching end of life', value: number(result.data.summary.ending_in_horizon), note: 'From cutoff through horizon end' },
      { title: 'Mapped successors', value: number(result.data.summary.mapped_successors), note: 'Explicit predecessor links' },
    ]}/>
    <Panel title="Launch and end-of-life timeline" note="Planned launches first · Launch and EOL months remain active">
      {result.data.rows.length ? <><LifecycleTimeline data={result.data}/><DataTable caption="Lifecycle dates and predecessor links" rows={result.data.rows} columns={[
        { key: 'sku_id', label: 'SKU' }, { key: 'family', label: 'Family' }, { key: 'application', label: 'Application' },
        { key: 'launch_month', label: 'Launch', render: row => month(row.launch_month) },
        { key: 'eol_month', label: 'Last active month', render: row => row.eol_month ? month(row.eol_month) : 'Not recorded' },
        { key: 'replaces_sku', label: 'Predecessor' }, { key: 'successor_skus', label: 'Successors', render: row => row.successor_skus.join(', ') || 'None recorded' },
        { key: 'forecast', label: 'Existing forecast', render: row => <button className="link-button" onClick={() => {
          changeQuery({ sku: row.replaces_sku ? [row.sku_id, row.replaces_sku] : [row.sku_id], page: null }); workspace('/planning', 'forecast');
        }}>{row.replaces_sku ? 'Inspect pair forecast' : 'Inspect SKU forecast'}</button> },
      ]}/><Pager total={result.data.total} page={page}/></> : <Empty text="No lifecycle records match these filters."/>}
      <p className="note">{result.data.scope} {result.data.boundary_policy}</p>
    </Panel></>}</Status>
    <Panel title="Launch-ramp evidence" note="Frozen development origins · No fitted ramp or demand-transfer effect">
      <p className="note">A predecessor link alone does not establish a launch curve. Existing pair forecasts remain provisional; combined volume is not a validated cannibalization allocation.</p>
      <Status {...audit}>{audit.data && <>
        <div className="notice" role="status"><span><strong>{audit.data.global_decision === 'no_go_insufficient_launch_support' ? 'Insufficient evidence for a transferable launch ramp.' : 'Support review complete; a candidate still needs predeclaration.'}</strong> The full-run decision is unchanged by filters. Forecasts remain unchanged.</span></div>
        <p className="note">{audit.data.scope}</p>
        {audit.data.rows.length ? <DataTable caption="Predecessor launch support" rows={audit.data.rows} columns={[
          { key: 'sku_id', label: 'Successor', render: row => <button className="link-button" onClick={event => openEvidence('launch:' + row.support_id, event.currentTarget)}>{row.sku_id}</button> },
          { key: 'predecessor_sku', label: 'Predecessor' }, { key: 'region', label: 'Region' },
          { key: 'origin_month', label: 'Origin', render: row => month(row.origin_month) },
          { key: 'predecessor_observations', label: 'Prelaunch months', numeric: true },
          { key: 'successor_observations', label: 'Successor months', numeric: true },
          { key: 'donor_reason', label: 'History support', render: row => readable(row.donor_reason) },
          { key: 'distinct_donor_skus', label: 'Other donor SKUs', numeric: true },
          { key: 'transfer_supported', label: 'Transfer support', render: row => row.transfer_supported ? 'Candidate review required' : 'Insufficient' },
        ]}/> : <Empty text="No origin-known predecessor pairs match this selection."/>}
        <p className="note">Showing {number(audit.data.rows.length)} of {number(audit.data.total)} pair-region-origin records. Three other donor SKUs in the same family, application and size are required; regions never count as separate launches.</p>
        <p className="note">Audit <code>{audit.data.launch_audit_id}</code>. Static master publication dates are unavailable. Planned-launch commercial assignments may appear in the lifecycle timeline without existing at either development origin.</p>
      </>}</Status>
    </Panel></>;
}

export function LaunchEvidence({ data }: { data: Row }) {
  return <><h3>Launch support evidence</h3><p>Origin {month(data.support.origin_month)} · Audit <code>{data.launch_audit_id}</code></p>
    <p className="note">Predecessor observations come from the snapshot before launch. Successor labels stop at the development origin. Unknown months remain unknown.</p>
    <dl className="evidence-fields">{Object.entries(data.support).map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{value == null ? '—' : String(value)}</dd></div>)}</dl>
    <h3>Observed calendar support</h3>{data.observations.length ? <DataTable caption="Launch evidence observations" rows={data.observations} columns={[
      { key: 'sku_id', label: 'SKU' }, { key: 'role', label: 'Role' }, { key: 'month', label: 'Month', render: row => month(row.month) },
      { key: 'snapshot_cutoff', label: 'Snapshot cutoff', render: row => month(row.snapshot_cutoff) },
      { key: 'value', label: 'Eligible units', numeric: true, render: row => number(row.value) },
      { key: 'measured', label: 'Measured', render: row => row.measured ? 'Yes' : 'Unknown / excluded' },
    ]}/> : <p>No historical launch-window observations were available at this origin.</p>}</>;
}
