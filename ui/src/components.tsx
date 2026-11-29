import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Popover } from './popover';
import type { ECharts } from 'echarts/core';
import { ChevronLeft, ChevronRight, RefreshCw, Search, X } from 'lucide-react';
import { apiUrl, changeQuery, fields, filters, month, number, useApi, useLocation, type Filter, type Row } from './state';
import { rangeError, timelineWindow } from './timeline';

export function Panel({ title, note, action, children, className = '' }: { title: string; note?: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={'panel ' + className}><div className="panel-heading"><div><h2>{title}</h2>{note && <p>{note}</p>}</div>{action}</div>{children}</section>;
}
export function Status({ loading, error, retry, children }: { loading: boolean; error?: string; retry: () => void; children: ReactNode }) {
  if (error) return <div className="notice error" role="alert"><p>{error}</p><button onClick={retry}><RefreshCw size={16}/>Retry</button></div>;
  if (loading) return <div className="loading" role="status">Loading saved run data…</div>;
  return <>{children}</>;
}
export function Empty({ text = 'No records match these filters.' }: { text?: string }) {
  return <div className="empty"><Search size={24}/><h3>{text}</h3><p>Try broadening the selection or clearing the applied filters.</p><button onClick={() => changeQuery(Object.fromEntries([...filters.map(key => [key, null]), ['page', null]]))}>Clear filters</button></div>;
}
export function Metrics({ items }: { items: { title: string; value: string; note: string; action?: () => void }[] }) {
  return <div className="metrics">{items.map(item => <div className="metric" key={item.title}><span>{item.title}</span>{item.action ? <button className="metric-value" onClick={item.action}>{item.value}</button> : <strong>{item.value}</strong>}<small>{item.note}</small></div>)}</div>;
}
export function DataTable({ rows, columns, caption }: { rows: Row[]; columns: { key: string; label: string; render?: (row: Row) => ReactNode; numeric?: boolean }[]; caption: string }) {
  return <div className="table-scroll" tabIndex={0} role="region" aria-label={caption}><table><caption className="sr-only">{caption}</caption><thead><tr>{columns.map(c => <th key={c.key} scope="col" className={c.numeric ? 'numeric' : ''}>{c.label}</th>)}</tr></thead><tbody>{rows.map((row, i) => <tr key={row.issue_id || i}>{columns.map(c => <td key={c.key} className={c.numeric ? 'numeric mono' : ''}>{c.render ? c.render(row) : row[c.key] == null ? '—' : String(row[c.key])}</td>)}</tr>)}</tbody></table></div>;
}
export function Pager({ total, page, size = 20 }: { total: number; page: number; size?: number }) {
  return <div className="pager"><span>{number(total)} rows · Page {page + 1} of {Math.max(1, Math.ceil(total / size))}</span><div><button aria-label="Previous page" disabled={page === 0} onClick={() => changeQuery({ page: String(page - 1) })}><ChevronLeft size={16}/></button><button aria-label="Next page" disabled={(page + 1) * size >= total} onClick={() => changeQuery({ page: String(page + 1) })}><ChevronRight size={16}/></button></div></div>;
}
function Facet({ name, options, selected, onChange }: { name: Filter; options: string[]; selected: string[]; onChange: (value: string[]) => void }) {
  const [search, setSearch] = useState('');
  const all = [...new Set([...selected, ...options])];
  return <Popover className="facet" label={<>{name === 'sku' ? 'SKU' : name[0].toUpperCase() + name.slice(1)}<span>{selected.length ? `${selected.length} selected` : 'All'}</span></>}><div className="facet-menu"><label className="search"><Search size={15}/><input aria-label={`Search ${name}`} value={search} onChange={e => setSearch(e.target.value)}/></label><div className="facet-options">{all.filter(v => v.toLowerCase().includes(search.toLowerCase())).map(value => <label key={value}><input type="checkbox" checked={selected.includes(value)} onChange={() => onChange(selected.includes(value) ? selected.filter(v => v !== value) : [...selected, value])}/><span>{value}{!options.includes(value) && <small> · No matches in current scope</small>}</span></label>)}</div>{!all.filter(v => v.toLowerCase().includes(search.toLowerCase())).length && <p role="status">{search ? 'No values match your search.' : 'No available values.'}</p>}<button onClick={() => onChange([])}>Clear {name}</button></div></Popover>;
}
export function FilterBar({ params }: { params: URLSearchParams }) {
  const result = useApi(apiUrl('filters', params));
  const [notice, setNotice] = useState('');
  const sequence = useRef(0);
  async function select(name: Filter, values: string[]) {
    const selection = ++sequence.current;
    const original = window.location.href;
    const update: Record<string, string[] | null> = { [name]: values, page: null };
    if (name === 'family' && params.getAll('sku').length) {
      setNotice('Checking SKU selections against the new family scope…');
      const next = new URLSearchParams(params);
      next.delete('family'); next.delete('sku'); values.forEach(value => next.append('family', value));
      try {
        const response = await fetch(apiUrl('filters', next));
        if (!response.ok) throw new Error('Unable to check related SKUs. Please try again.');
        const data = await response.json();
        if (selection !== sequence.current || window.location.href !== original) return;
        if (data.run_id !== params.get('run_id')) throw new Error('Run mismatch. Please reload.');
        const retained = params.getAll('sku').filter(value => data.filters.sku_id.includes(value));
        update.sku = retained;
        setNotice(retained.length < params.getAll('sku').length ? 'SKU selections outside the new family scope were cleared.' : '');
      } catch (error) { setNotice(String(error)); return; }
    }
    changeQuery(update);
  }
  return <><div className="filter-row">{filters.map(name => <Facet key={name} name={name} options={result.data?.filters[fields[name]] || []} selected={params.getAll(name)} onChange={values => void select(name, values)}/>)}</div>{result.error && <p role="alert">Filter options could not load. <button onClick={result.retry}>Retry</button></p>}<span className="filter-notice" role="status">{notice}</span></>;
}
export function Chips({ params }: { params: URLSearchParams }) {
  const applied = filters.flatMap(key => params.getAll(key).map(value => ({ key, value })));
  return applied.length ? <div className="chips" aria-label="Applied filters">{applied.map(({ key, value }) => <button key={key + value} aria-label={`Remove ${key} ${value}`} onClick={() => changeQuery({ [key]: params.getAll(key).filter(v => v !== value), page: null })}>{value}<X size={13}/></button>)}<button className="text-button" onClick={() => changeQuery(Object.fromEntries([...filters.map(key => [key, null]), ['page', null]]))}>Clear all</button></div> : <div className="scope-label">All families · All regions · All commercial assignments</div>;
}
export function Timeline({ overview, historyOnly = false }: { overview: Row; historyOnly?: boolean }) {
  const location = useLocation();
  const revenue = location.searchParams.get('metric') === 'revenue';
  const setRevenue = (value: boolean) => changeQuery({ metric: value ? 'revenue' : null });
  const [table, setTable] = useState(false);
  const full = location.searchParams.get('history') === 'full';
  const setFull = (value: boolean) => changeQuery({ history: value ? 'full' : null, start_month: null, end_month: null });
  const window = timelineWindow(overview, location.searchParams, historyOnly);
  const [start, setStart] = useState(window.start);
  const [end, setEnd] = useState(window.end);
  const [inputError, setInputError] = useState<string>();
  useEffect(() => { setStart(window.start); setEnd(window.end); setInputError(undefined); }, [window.start, window.end]);
  const [chartError, setChartError] = useState(false);
  const node = useRef<HTMLDivElement>(null);
  const data = window.rows;
  const boundaryVisible = !historyOnly && data.some(row => row.month === window.forecastStart);
  const key = JSON.stringify([data, revenue, table, boundaryVisible, window.error, overview.selected_model]);
  useEffect(() => {
    if (!node.current || table || !window.hasData || window.error) return;
    let chart: ECharts | undefined;
    let observer: ResizeObserver | undefined;
    let disposed = false;
    setChartError(false);
    void import('./chart').then(({ initChart }) => {
    if (disposed || !node.current) return;
    chart = initChart(node.current);
    const series = revenue ? [
      { name: 'Observed revenue (USD)', data: data.map(r => r.observed_revenue_usd ?? null), color: '#51606D', dash: false },
      { name: 'Estimated forecast revenue (USD)', data: data.map(r => r.estimated_revenue_usd ?? null), color: '#00324B', dash: true },
    ] : [
      { name: 'Actual shipments', data: data.map(r => r.actual_shipments ?? null), color: '#51606D', dash: false },
      { name: 'Known requests · partial coverage', data: data.map(r => r.known_requested ?? null), color: '#0369A1', dash: true },
      { name: `${overview.selected_model || 'B1'} point forecast`, data: data.map(r => r.baseline_point ?? null), color: '#00324B', dash: true },
    ];
    chart.setOption({ animation: false, aria: { enabled: true }, tooltip: { trigger: 'axis' }, legend: { bottom: 0, type: 'scroll' }, grid: { left: 70, right: 24, top: 30, bottom: 80 },
      xAxis: { type: 'category', data: data.map(r => month(r.month)), boundaryGap: false, axisLabel: { hideOverlap: true } },
      yAxis: { type: 'value', name: revenue ? 'USD' : 'Units', axisLabel: { formatter: (v: number) => number(v, true) } },
      series: series.filter(s => !historyOnly || !s.name.toLowerCase().includes('forecast')).map((s, i) => ({ type: 'line', name: s.name, data: s.data, connectNulls: false, showSymbol: false,
        itemStyle: { color: s.color }, lineStyle: { width: 2, type: s.dash ? 'dashed' : 'solid' },
        markLine: i === 0 && boundaryVisible ? { symbol: 'none', label: { formatter: 'Forecast', position: 'insideEndTop' }, lineStyle: { color: '#72787E', type: 'dashed' }, data: [{ xAxis: month(window.forecastStart) }] } : undefined })) });
    observer = new ResizeObserver(() => chart?.resize()); observer.observe(node.current);
    }).catch(() => { if (!disposed) setChartError(true); });
    return () => { disposed = true; observer?.disconnect(); chart?.dispose(); };
  }, [key, table]);
  return <Panel title={historyOnly ? 'Demand through time' : 'History into the forecast horizon'} note="Calendar months · Gaps remain unknown · No calibrated range available" action={<div className="segmented"><button aria-pressed={!revenue} onClick={() => setRevenue(false)}>Units</button><button aria-pressed={revenue} onClick={() => setRevenue(true)}>Revenue</button></div>}>
    <div className="chart-toolbar"><label><input type="checkbox" checked={full && !window.custom} onChange={e => setFull(e.target.checked)}/> Full history</label><button onClick={() => setTable(!table)}>{table ? 'Show chart' : 'Show data table'}</button></div>
    <form className="timeline-range" noValidate onSubmit={event => {
      event.preventDefault(); const error = rangeError(start, end); setInputError(error);
      if (!error) changeQuery({ start_month: start, end_month: end });
    }}>
      <label>Start month<input type="month" aria-label="Timeline start month" value={start} onChange={event => setStart(event.target.value)}/></label>
      <label>End month<input type="month" aria-label="Timeline end month" value={end} onChange={event => setEnd(event.target.value)}/></label>
      <button type="submit">Apply range</button><button type="button" disabled={!window.custom} onClick={() => changeQuery({ start_month: null, end_month: null })}>Reset range</button>
    </form>
    {(inputError || window.error) && <p role="alert">{inputError || window.error}</p>}
    <p className="note">Inclusive timeline viewport{!window.error && `: ${month(window.start)} – ${month(window.end)}`}. {historyOnly ? `History ends ${month(overview.timeline.history_end)}. ` : `Forecast begins ${month(window.forecastStart)}. `}Headlines, detail registers and downloads keep their full selected scope.</p>
    {chartError && <p role="alert">Chart could not load. Use the data table to inspect the saved values.</p>}
    {window.error ? null : !window.hasData ? <p role="status" className="empty">No saved timeline data intersects this range and selection. Choose another range or reset it.</p> : table ? <DataTable caption="Monthly history and forecast" rows={data} columns={[{ key: 'month', label: 'Month', render: r => month(r.month) }, { key: 'part', label: 'Basis' }, ...(revenue ? [{ key: 'observed_revenue_usd', label: 'Observed USD', numeric: true, render: (r: Row) => number(r.observed_revenue_usd) }, { key: 'estimated_revenue_usd', label: 'Estimated USD', numeric: true, render: (r: Row) => number(r.estimated_revenue_usd) }] : [{ key: 'actual_shipments', label: 'Shipments', numeric: true, render: (r: Row) => number(r.actual_shipments) }, { key: 'known_requested', label: 'Known requests', numeric: true, render: (r: Row) => number(r.known_requested) }, { key: 'baseline_point', label: `${overview.selected_model || 'B1'} point`, numeric: true, render: (r: Row) => number(r.baseline_point) }])]} /> : <div className="chart" ref={node} role="img" aria-label="Monthly time series. Use Show data table for accessible values."/>}
  </Panel>;
}
