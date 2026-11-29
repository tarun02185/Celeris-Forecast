import { DataTable, Empty, Metrics, Pager, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, useApi, workspace, type Row } from './state';
import type { OpenEvidence } from './workspaces';

const monthIndex = (value: string) => Number(value.slice(0, 4)) * 12 + Number(value.slice(5, 7)) - 1;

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

export function Lifecycle({ params }: { params: URLSearchParams; openEvidence: OpenEvidence }) {
  const page = Math.max(0, Math.floor(Number(params.get('page')) || 0));
  const result = useApi(apiUrl('lifecycle', params, true, { limit: '20', offset: String(page * 20) }));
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
    </>;
}
