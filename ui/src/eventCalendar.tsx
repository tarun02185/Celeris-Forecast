import { useEffect } from 'react';
import { DataTable, Empty, Metrics, Panel, Status } from './components';
import { apiUrl, changeQuery, month, number, useApi, workspace } from './state';

const population = (params: URLSearchParams) => ['2022-12', '2023-08'].includes(params.get('event_population') || '') ? params.get('event_population')! : 'forecast';
const date = (value: unknown) => value ? String(value).slice(0, 10) : 'Not recorded';
const availability: Record<string, string> = {
  unknown_announcement: 'Announcement date unknown', announced_after_origin: 'Announced after issue month', known_at_origin: 'Known by issue month',
};
function scopeText(value: string) {
  const fields = JSON.parse(value);
  return Object.entries(fields).map(([key, values]) => `${key.replaceAll('_', ' ')}: ${Array.isArray(values) ? values.join(' or ') : values}`).join(' · ') || 'Global';
}

export function EventCalendar({ params }: { params: URLSearchParams }) {
  const expanded = params.get('events') === 'show';
  const selected = population(params);
  const page = Math.max(0, Math.floor(Number(params.get('event_page')) || 0));
  const result = useApi(expanded ? apiUrl('event-calendar', params, true, { population: selected, limit: '5', offset: String(page * 5) }) : null);
  useEffect(() => {
    if (result.data?.event_calendar_id && !params.has('event_calendar_id')) changeQuery({ event_calendar_id: result.data.event_calendar_id }, true);
  }, [result.data, params.get('event_calendar_id')]);
  return <Panel title="Supplied event calendar" note="Calendar context · Saved forecast assignments · Demand effects unavailable"
    action={<button onClick={() => changeQuery({ events: expanded ? null : 'show' })}>{expanded ? 'Hide event calendar' : 'Show event calendar'}</button>}>
    <p className="note">An event start date does not establish when it was announced. This review separates supplied calendar matches from information known when the forecast was issued. No demand adjustment is fitted or applied.</p>
    {expanded && <>
      <div className="controls"><label>Event forecast population<select value={selected} onChange={event => changeQuery({ event_population: event.target.value, event_page: null })}>
        <option value="forecast">Current saved forecast</option><option value="2022-12">December 2022 development forecast</option><option value="2023-08">August 2023 development forecast</option>
      </select></label></div>
      <Status {...result}>{result.data && (!result.data.available ? <p role="status">{result.data.reason}</p> : <>
        <Metrics items={[
          { title: 'Matching supplied events', value: number(result.data.summary.matching_events), note: 'Events with at least one selected forecast row' },
          { title: 'Distinct exposed forecast rows', value: number(result.data.summary.distinct_exposed_leaves), note: 'Deduplicated across overlapping events' },
          { title: 'Unknown announcement dates', value: number(result.data.summary.unknown_announcement_events), note: 'Matching events without a recorded known-from date' },
          { title: 'Known-at-origin events', value: number(result.data.summary.known_at_origin_events), note: 'Availability only; no validated demand effect' },
        ]}/>
        <p className="note">{number(result.data.summary.event_leaf_matches)} event-to-forecast matches across {number(result.data.summary.forecast_rows)} selected forecast rows. Overlapping matches are not additive demand. The full saved horizon is used, independently of the timeline viewport.</p>
        {result.data.rows.length ? <DataTable caption="Forecast event calendar" rows={result.data.rows} columns={[
          { key: 'event_id', label: 'Event', render: row => <details><summary>{row.event_id} · {row.event_type}</summary><p>{row.description}</p><p>{scopeText(row.scope_json)}</p>
            <p>Recorded announcement: {date(row.known_from)}. Issue month: {month(row.origin_month)}.</p>
            <p>{number(row.inactive_rows)} inactive lifecycle matches remain context only. {number(row.potential_input_rows)} active matches pass the availability check; no effect is applied.</p></details> },
          { key: 'start_date', label: 'Starts', render: row => date(row.start_date) },
          { key: 'end_date', label: 'Ends', render: row => row.end_date ? date(row.end_date) : 'Open end · clipped to horizon' },
          { key: 'knowledge_status', label: 'At forecast issue', render: row => availability[row.knowledge_status] },
          { key: 'matched_rows', label: 'Forecast row matches', numeric: true, render: row => number(row.matched_rows) },
        ]}/> : <Empty text="No supplied events match this forecast selection."/>}
        <div className="pager"><span>Page {page + 1} of {Math.max(1, Math.ceil(result.data.total / 5))}</span><div>
          <button aria-label="Previous event page" disabled={page === 0} onClick={() => changeQuery({ event_page: String(page - 1) })}>Previous</button>
          <button aria-label="Next event page" disabled={(page + 1) * 5 >= result.data.total} onClick={() => changeQuery({ event_page: String(page + 1) })}>Next</button>
        </div></div>
        <button onClick={() => changeQuery({ drawer: 'downloads' })}>Export event calendar evidence</button>
        <p className="note">Calendar <code className="hash">{result.data.event_calendar_id}</code>. Development assignments are origin-known; future assignments come from supplied test rows.</p>
      </>)}</Status>
    </>}
  </Panel>;
}

export function EventCalendarDownload({ params }: { params: URLSearchParams }) {
  const pinned = params.has('event_calendar_id');
  const selected = population(params);
  const result = useApi(pinned ? apiUrl('event-calendar', params, true, { population: selected, limit: '1' }) : null);
  return <section><h3>Event calendar evidence</h3>{!pinned ? <p>Open the saved calendar to choose its evidence bundle. <button onClick={() => {
    changeQuery({ events: 'show' }); workspace('/planning', 'forecast');
  }}>Inspect event calendar</button></p> : <Status {...result}>{result.data?.available && <>
    <p>{selected === 'forecast' ? 'Current saved forecast' : month(selected) + ' development forecast'} · {number(result.data.summary.matching_events)} events and {number(result.data.summary.event_leaf_matches)} event-to-forecast matches in the current commercial selection.</p>
    <p className="note">Two CSVs and metadata retain full descriptions, scopes, date overlap, announcement status, lifecycle exclusions and source hashes. Includes every matching row, independently of the displayed page or timeline viewport. No demand effects are applied.</p>
    <a className="button" href={apiUrl('event-calendar/export', params, true, { population: selected })}>Download event calendar CSVs + metadata</a>
    <p className="note">Calendar <code className="hash">{result.data.event_calendar_id}</code></p>
  </>}</Status>}</section>;
}
