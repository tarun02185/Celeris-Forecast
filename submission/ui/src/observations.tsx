import { DataTable, Panel } from './components';
import { month, number, percent, type Row } from './state';

const states = [
  ['state_observed_rows', 'Observed shipments', 'observed'],
  ['state_observed_zero_rows', 'Observed zero shipments', 'observed_zero'],
  ['inactive_rows', 'Inactive', 'inactive'],
  ['target_missing_rows', 'Target missing', 'target_missing'],
  ['row_missing_rows', 'Row missing', 'row_missing'],
  ['quarantined_rows', 'Quarantined', 'quarantined'],
] as const;

export function observationCounts(row: Row) {
  const total = Number(row.calendar_rows || 0);
  const counts = states.map(([key, label, state]) => ({ key, label, state, count: Number(row[key] || 0) }));
  const unknown = Math.max(0, total - counts.reduce((sum, item) => sum + item.count, 0));
  return { total, counts: [...counts, { key: 'unknown_rows', label: 'Unclassified state', state: 'unknown', count: unknown }] };
}

export function StateStrip({ rows }: { rows: Row[] }) {
  return <Panel title="Observation coverage" note="Each column is one month · Colors show shares of selected SKU–region calendar rows, not shares of demand">
    <p className="note">A missing row means one SKU–region record is absent; it does not mean the entire month is missing. Observed zeros are measured shipments. Missing targets and absent rows remain unknown.</p>
    <div className="state-strip" role="list" aria-label="Observation state proportions by month">
      {rows.map(row => {
        const { total, counts } = observationCounts(row);
        const description = `${month(row.month)}: ${total ? `${number(total)} calendar rows. ` + counts.filter(item => item.count).map(item => `${item.label}: ${number(item.count)} (${percent(item.count / total)})`).join('; ') : 'No matching saved rows; coverage unknown.'}`;
        return <div role="listitem" key={row.month} className={'state-cell' + (total ? '' : ' state-unknown')} title={description} aria-label={description}>
          {counts.filter(item => item.count).map(item => <span aria-hidden="true" key={item.key} className={'state-segment state-' + item.state} style={{ height: `${item.count / total * 100}%` }}/>)}</div>;
      })}
    </div>
    {!!rows.length && <div className="flag-axis"><span>{month(rows[0].month)}</span><span>{month(rows[rows.length - 1].month)}</span></div>}
    <ul className="state-legend">{states.map(([key, label, state]) => <li key={key}><span className={'state-swatch state-' + state} aria-hidden="true"/>{label}</li>)}<li><span className="state-swatch state-unknown" aria-hidden="true"/>Unknown coverage</li></ul>
    {!rows.length ? <p role="status">No historical months in the selected range.</p> : <details><summary>Monthly state counts and request coverage</summary>
      <DataTable caption="Monthly observation coverage" rows={rows.map(row => ({ ...row, unknown_rows: row.calendar_rows == null ? null : observationCounts(row).counts.at(-1)?.count }))} columns={[
        { key: 'month', label: 'Month', render: row => month(row.month) },
        { key: 'calendar_rows', label: 'Calendar rows', numeric: true },
        ...states.map(([key, label]) => ({ key, label, numeric: true })),
        { key: 'unknown_rows', label: 'Unclassified', numeric: true },
        { key: 'request_rows', label: 'Rows with known requests', numeric: true },
      ]}/>
    </details>}
  </Panel>;
}
