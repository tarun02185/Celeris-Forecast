import { DataTable, Empty, Metrics, Pager, Panel, Status } from './components';
import { apiUrl, month, number, percent, useApi, type Row } from './state';
import type { OpenEvidence } from './workspaces';

const amounts = [
  { key: 'requested_units', label: 'Requested' }, { key: 'carried_in_units', label: 'Carried in' },
  { key: 'shipped_units', label: 'Shipped' }, { key: 'backordered_units', label: 'Backordered' }, { key: 'lost_units', label: 'Supplied lost' },
].map(column => ({ ...column, numeric: true, render: (row: Row) => number(row[column.key]) }));

export function Stockouts({ params, openEvidence }: { params: URLSearchParams; openEvidence: OpenEvidence }) {
  const page = Math.max(0, Math.floor(Number(params.get('page')) || 0));
  const result = useApi(apiUrl('stockouts', params, true, { limit: '20', offset: String(page * 20) }));
  return <Status {...result}>{result.data && <>
    <div className="notice"><span><strong>Supply evidence through March 2025.</strong> Missing inventory records mean unknown coverage. Supplied lost units are not an estimate of all lost demand.</span></div>
    <Metrics items={[
      { title: 'Known requested units', value: number(result.data.summary.requested_units, true), note: 'New demand; excludes carried backlog' },
      { title: 'Supplied lost units', value: number(result.data.summary.lost_units, true), note: 'Recorded inventory rows only' },
      { title: 'Inventory coverage', value: percent(result.data.summary.calendar_coverage), note: `${number(result.data.summary.covered_calendar_rows)} of ${number(result.data.summary.canonical_calendar_rows)} calendar rows` },
      { title: 'Unknown inventory rows', value: number(result.data.summary.unknown_inventory_calendar_rows), note: 'Missing coverage; no loss estimate' },
    ]}/>
    <Panel title="Requested demand and supply balance" note="Requested + carried in = shipped + backordered + lost">
      <p className="note">Carried-in units belong to earlier demand. Fulfilled workload is shipped divided by requested plus carried in; it does not identify how much of this month's requests shipped.</p>
      {result.data.rows.length ? <><DataTable caption="Supplied monthly stockout balances" rows={result.data.rows} columns={[
        { key: 'month', label: 'Evidence month', render: row => <button className="link-button" onClick={event => openEvidence('stockout:' + row.evidence_id, event.currentTarget)}>{month(row.month)}</button> },
        { key: 'sku_id', label: 'SKU' }, { key: 'region', label: 'Region' }, ...amounts,
        { key: 'workload_fill_fraction', label: 'Fulfilled workload', numeric: true, render: row => percent(row.workload_fill_fraction) },
        { key: 'stockout_days', label: 'Stockout days', numeric: true },
      ]}/><Pager total={result.data.total} page={page}/></> : <Empty text="No supplied inventory records match this selection."/>}
      <p className="note">{result.data.coverage_basis}</p>
    </Panel>
    <Panel title="Coverage and reconciliation" note="Missing months retain unknown values; estimated losses are not supplied losses">
      <dl className="facts"><div><dt>Fulfilled workload across supplied rows</dt><dd>{percent(result.data.summary.workload_fill_fraction)}</dd></div>
        <div><dt>Shipment disagreements with cleaned sales</dt><dd>{number(result.data.summary.shipment_disagreement_rows)}</dd></div>
        <div><dt>Inventory rows without a canonical month</dt><dd>{number(result.data.summary.inventory_only_rows)}</dd></div>
        <div><dt>Canonical targets unresolved due to supply or quantity</dt><dd>{number(result.data.summary.unresolved_target_rows)}</dd></div>
        <div><dt>Supply-balance failures</dt><dd>{number(result.data.summary.balance_failure_rows)}</dd></div></dl>
      <details><summary>Monthly balances and coverage</summary>{result.data.months.length ? <DataTable caption="Monthly inventory coverage" rows={result.data.months} columns={[
        { key: 'month', label: 'Month', render: row => month(row.month) }, ...amounts,
        { key: 'inventory_rows', label: 'Supplied rows', numeric: true },
        { key: 'unknown_inventory_calendar_rows', label: 'Unknown rows', numeric: true },
        { key: 'calendar_coverage', label: 'Coverage', numeric: true, render: row => percent(row.calendar_coverage) },
      ]}/> : <p>No calendar rows match this selection.</p>}</details>
      {result.data.limitations.map((text: string) => <p className="note" key={text}>{text}</p>)}
    </Panel>
  </>}</Status>;
}

export function StockoutEvidence({ data }: { data: Row }) {
  return <><h3>Stockout balance evidence</h3><p>{data.balance_equation}</p><p className="note">The requested value is monthly demand. Carried backlog is separate. Unknown sales shipments do not imply zero shipments.</p>
    <dl className="evidence-fields">{Object.entries(data.stockout).filter(([key]) => key !== 'run_id').map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{value == null ? 'Unknown' : String(value)}</dd></div>)}</dl>
    <h3>Original inventory rows</h3>{data.source_rows.length ? data.source_rows.map((row: Row) => <details key={row.source_row}><summary>{row.source_file_id} · Row {row.source_row}</summary><pre>{JSON.stringify(row.raw_payload, null, 2)}</pre></details>) : <p>No matching raw inventory record is available in this saved run.</p>}</>;
}
