import { DataTable, Empty, Panel, Status } from './components';
import { apiUrl, changeQuery, month, money, number, useApi, type Row } from './state';

export const reconciliationLevels: Record<string, string> = {
  total: 'Total', business_unit: 'Business unit', family: 'Business unit / family', sku: 'Business unit / family / SKU',
  region: 'Region', family_region: 'Family / region', channel: 'Channel', customer: 'Customer', region_channel: 'Region / channel',
};
export const reconciliationLevel = (params: URLSearchParams) => Object.hasOwn(reconciliationLevels, params.get('reconciliation_level') || '') ? params.get('reconciliation_level')! : 'family';

export function Reconciliation({ params }: { params: URLSearchParams }) {
  const level = reconciliationLevel(params);
  const page = Math.max(0, Math.floor(Number(params.get('reconciliation_page')) || 0));
  const result = useApi(apiUrl('reconciliation', params, true, { level, limit: '20', offset: String(page * 20) }));
  return <Panel title="Reconciled point totals" note="Monthly totals from the exact saved forecast leaves · Full forecast horizon in this commercial selection">
    <div className="controls"><label>Aggregate by<select aria-label="Reconciliation grouping" value={level} onChange={event => changeQuery({ reconciliation_level: event.target.value, reconciliation_page: null })}>
      {Object.entries(reconciliationLevels).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
    </select></label></div>
    <p className="note">Each test row counts once in each grouping. Groupings are alternative views; do not add them together. Export units sum rounded leaves. Point totals are not aggregate medians; uncertainty ranges are unavailable.</p>
    <Status {...result}>{result.data && <>
      <p className="note">{number(result.data.summary.leaf_rows)} selected leaves · {number(result.data.summary.point_units)} point units · {number(result.data.summary.exported_units)} export units · {number(result.data.summary.checks_passed)} coherence checks passed. Missing assignments appear as Unassigned; parent revenue is unknown if any leaf lacks a price estimate.</p>
      {result.data.rows.length ? <DataTable caption="Reconciled monthly forecast totals" rows={result.data.rows} columns={[
        { key: 'month', label: 'Month', render: row => month(row.month) },
        ...result.data.dimensions.map((key: string) => ({ key, label: key === 'sku_id' ? 'SKU' : key.replaceAll('_', ' '), render: (row: Row) => row[key] ?? 'Unassigned' })),
        { key: 'leaf_rows', label: 'Leaves', numeric: true, render: row => number(row.leaf_rows) },
        { key: 'point_units', label: 'Point units', numeric: true, render: row => number(row.point_units) },
        { key: 'exported_units', label: 'Export units', numeric: true, render: row => number(row.exported_units) },
        { key: 'rounding_difference', label: 'Rounding difference', numeric: true, render: row => number(row.rounding_difference) },
        { key: 'estimated_revenue_usd', label: 'Estimated USD', numeric: true, render: row => money(row.estimated_revenue_usd) },
      ]}/> : <Empty text="No forecast groups match this selection."/>}
      <div className="pager"><span>{number(result.data.total)} groups · Page {page + 1} of {Math.max(1, Math.ceil(result.data.total / 20))}</span><div>
        <button aria-label="Previous reconciliation page" disabled={page === 0} onClick={() => changeQuery({ reconciliation_page: String(page - 1) })}>Previous</button>
        <button aria-label="Next reconciliation page" disabled={(page + 1) * 20 >= result.data.total} onClick={() => changeQuery({ reconciliation_page: String(page + 1) })}>Next</button>
      </div></div>
      <button onClick={() => changeQuery({ drawer: 'downloads', export_kind: 'reconciliation' })}>Export reconciled totals</button>
    </>}</Status>
  </Panel>;
}
