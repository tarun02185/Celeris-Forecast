import type { Row } from './state';

export const validMonth = (value: string) => /^(?!0000)\d{4}-(0[1-9]|1[0-2])$/.test(value);
const monthIndex = (value: string) => Number(value.slice(0, 4)) * 12 + Number(value.slice(5, 7)) - 1;
const monthAt = (index: number) => `${String(Math.floor(index / 12)).padStart(4, '0')}-${String(index % 12 + 1).padStart(2, '0')}`;

export function rangeError(start: string, end: string): string | undefined {
  if (!validMonth(start) || !validMonth(end)) return 'Enter both months in YYYY-MM format.';
  if (start > end) return 'Start month must be on or before end month.';
}

export function timelineWindow(overview: Row, params: URLSearchParams, historyOnly = false) {
  const bounds = overview.timeline;
  const custom = params.has('start_month') || params.has('end_month');
  const start = custom ? params.get('start_month') || '' : params.get('history') === 'full'
    ? bounds.history_start : monthAt(Math.max(monthIndex(bounds.history_start), monthIndex(bounds.history_end) - 23));
  const end = custom ? params.get('end_month') || '' : historyOnly ? bounds.history_end : bounds.forecast_end;
  const error = rangeError(start, end);
  const first = error ? 1 : Math.max(monthIndex(start), monthIndex(bounds.history_start));
  const last = error ? 0 : Math.min(monthIndex(end), monthIndex(historyOnly ? bounds.history_end : bounds.forecast_end));
  const history = new Map<string, Row>(overview.history.map((row: Row) => [String(row.month).slice(0, 7), row]));
  const forecast = new Map<string, Row>(overview.forecast.map((row: Row) => [String(row.month).slice(0, 7), row]));
  const rows: Row[] = [];
  for (let index = first; index <= last; index++) {
    const month = monthAt(index);
    const part = month <= bounds.history_end ? 'History' : 'Forecast';
    const source = (part === 'History' ? history : forecast).get(month);
    rows.push({ ...source, month, part, has_saved_row: !!source });
  }
  return { start, end, custom, error, rows, hasData: rows.some(row => row.has_saved_row),
    forecastStart: monthAt(monthIndex(bounds.history_end) + 1) };
}
