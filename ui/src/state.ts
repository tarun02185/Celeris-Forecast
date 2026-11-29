import { useEffect, useState, useSyncExternalStore } from 'react';

export const filters = ['family', 'sku', 'region', 'channel', 'customer'] as const;
export const fields = { family: 'family', sku: 'sku_id', region: 'region', channel: 'channel', customer: 'customer_name' };
export type Filter = typeof filters[number];
export type Row = Record<string, any>;
export const tabs: Record<string, [string, string][]> = {
  '/demand': [['explorer', 'Explorer'], ['lifecycle', 'Lifecycle'], ['stockouts', 'Stockouts'], ['drivers', 'Macro drivers']],
  '/planning': [['forecast', 'Forecast'], ['accuracy', 'Accuracy']],
  '/evidence': [['health', 'Data health'], ['anomalies', 'Anomalies']],
};
const subscribe = (callback: () => void) => { window.addEventListener('popstate', callback); return () => window.removeEventListener('popstate', callback); };
export function useLocation() { return new URL(useSyncExternalStore(subscribe, () => window.location.href)); }
export function navigate(url: URL, replace = false) {
  window.history[replace ? 'replaceState' : 'pushState']({}, '', url);
  window.dispatchEvent(new PopStateEvent('popstate'));
}
export function changeQuery(values: Record<string, string | string[] | null>, replace = false) {
  const url = new URL(window.location.href);
  // Notify before navigation mounts the dialog and moves focus. Panel export
  // controls use this shared URL path without going through App.open().
  if (typeof values.drawer === 'string' && ['downloads', 'evidence'].includes(values.drawer)
      && !['downloads', 'evidence'].includes(url.searchParams.get('drawer') || '')) {
    window.dispatchEvent(new CustomEvent('celeris:drawer-open', { detail: document.activeElement }));
  }
  // Initial active-run pinning must retain explicit evidence IDs from a deep
  // link. Only a deliberate change from an existing run clears its evidence.
  const runChanged = 'run_id' in values && values.run_id !== url.searchParams.get('run_id') && (url.searchParams.has('run_id') || values.run_id === null);
  if (runChanged || filters.some(key => key in values)) url.searchParams.delete('reconciliation_page');
  if (runChanged || filters.some(key => key in values)) url.searchParams.delete('final_page');
  if (runChanged || filters.some(key => key in values)) url.searchParams.delete('experiment_page');
  if (runChanged || 'origin' in values || filters.some(key => key in values)) url.searchParams.delete('interval_page');
  if (runChanged || 'origin' in values || filters.some(key => key in values)) url.searchParams.delete('joint_path_page');
  if (runChanged || 'event_population' in values || filters.some(key => key in values)) url.searchParams.delete('event_page');
  if (runChanged) {
    url.searchParams.delete('detection_id'); url.searchParams.delete('launch_audit_id'); url.searchParams.delete('issue_id');
    url.searchParams.delete('interval_comparison_id');
    url.searchParams.delete('joint_path_comparison_id');
    url.searchParams.delete('scenario_id');
    url.searchParams.delete('procurement_review_id');
    url.searchParams.delete('event_calendar_id');
    for (const key of ['experiment_kind', 'experiment_id', 'experiment_sha256', 'experiment_model', 'experiment_page']) url.searchParams.delete(key);
  }
  for (const [key, value] of Object.entries(values)) {
    url.searchParams.delete(key);
    if (value !== null) for (const v of Array.isArray(value) ? value : [value]) url.searchParams.append(key, v);
  }
  navigate(url, replace);
}
export function workspaceUrl(path: string, tab?: string) {
  const url = new URL(window.location.href);
  url.pathname = path;
  for (const key of ['tab', 'drawer', 'issue_id', 'page', 'panel']) url.searchParams.delete(key);
  const remembered = tab || sessionStorage.getItem('celeris-tab-' + path);
  if (remembered && tabs[path]?.some(([id]) => id === remembered)) url.searchParams.set('tab', remembered);
  return url;
}
export function workspace(path: string, tab?: string) {
  const url = workspaceUrl(path, tab);
  navigate(url);
  window.scrollTo(0, 0);
}
export function apiUrl(endpoint: string, params: URLSearchParams, scoped = true, extra: Record<string, string> = {}) {
  const query = new URLSearchParams();
  if (params.has('run_id')) query.set('run_id', params.get('run_id')!);
  if ((endpoint === 'exceptions' || endpoint === 'drivers' || endpoint === 'anomalies' || (endpoint.startsWith('anomalies/') && endpoint !== 'anomalies/timeline')) && params.has('detection_id')) query.set('detection_id', params.get('detection_id')!);
  if (endpoint.startsWith('launch-support') && params.has('launch_audit_id')) query.set('launch_audit_id', params.get('launch_audit_id')!);
  if (endpoint === 'intervals' && params.has('interval_comparison_id')) query.set('interval_comparison_id', params.get('interval_comparison_id')!);
  if (endpoint === 'joint-paths' && params.has('joint_path_comparison_id')) query.set('joint_path_comparison_id', params.get('joint_path_comparison_id')!);
  if (endpoint.startsWith('event-calendar') && params.has('event_calendar_id')) query.set('event_calendar_id', params.get('event_calendar_id')!);
  if (scoped) for (const key of filters) for (const value of params.getAll(key)) query.append(key, value);
  for (const [key, value] of Object.entries(extra)) if (value) query.set(key, value);
  query.sort();
  return '/api/' + endpoint + '?' + query.toString();
}
const cache = new Map<string, any>();
export function useApi<T = Row>(url: string | null) {
  const [state, setState] = useState<{ key: string | null; data?: T; error?: string }>({ key: null });
  const [attempt, retry] = useState(0);
  useEffect(() => {
    if (!url) return;
    if (cache.has(url)) { setState({ key: url, data: cache.get(url) }); return; }
    const controller = new AbortController();
    setState({ key: url });
    fetch(url, { signal: controller.signal }).then(async response => {
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'The request could not be completed. Check the selected filters.');
      const pinned = new URL(url, window.location.origin).searchParams.get('run_id');
      if (pinned && value.run_id !== pinned) throw new Error('Run mismatch. Reload this workspace.');
      const detection = new URL(url, window.location.origin).searchParams.get('detection_id');
      if (detection && value.detection_id !== detection) throw new Error('Evidence bundle mismatch. Reload this workspace.');
      const launchAudit = new URL(url, window.location.origin).searchParams.get('launch_audit_id');
      if (launchAudit && value.launch_audit_id !== launchAudit) throw new Error('Launch evidence bundle mismatch. Reload this workspace.');
      const intervalComparison = new URL(url, window.location.origin).searchParams.get('interval_comparison_id');
      if (intervalComparison && value.interval_comparison_id !== intervalComparison) throw new Error('Interval comparison mismatch. Reload this workspace.');
      const jointPathComparison = new URL(url, window.location.origin).searchParams.get('joint_path_comparison_id');
      if (jointPathComparison && value.joint_path_comparison_id !== jointPathComparison) throw new Error('Joint-path comparison mismatch. Reload this workspace.');
      const eventCalendar = new URL(url, window.location.origin).searchParams.get('event_calendar_id');
      if (eventCalendar && value.event_calendar_id !== eventCalendar) throw new Error('Event calendar mismatch. Reload this workspace.');
      if (!controller.signal.aborted) {
        // Cache only immutable pinned responses, never the active-run bootstrap.
        const detectionPinned = !value.detection_id || new URL(url, window.location.origin).searchParams.get('detection_id') === value.detection_id;
        const launchPinned = !value.launch_audit_id || launchAudit === value.launch_audit_id;
        const intervalPinned = !value.interval_comparison_id || intervalComparison === value.interval_comparison_id;
        const eventPinned = !value.event_calendar_id || eventCalendar === value.event_calendar_id;
        const jointPathPinned = !value.joint_path_comparison_id || jointPathComparison === value.joint_path_comparison_id;
        if (pinned && detectionPinned && launchPinned && intervalPinned && eventPinned && jointPathPinned && value.cacheable !== false) { if (cache.size > 120) cache.delete(cache.keys().next().value!); cache.set(url, value); }
        setState({ key: url, data: value });
      }
    }).catch(error => { if (!controller.signal.aborted) setState({ key: url, error: error.message }); });
    return () => controller.abort();
  }, [url, attempt]);
  return { data: state.key === url ? state.data : undefined, error: state.key === url ? state.error : undefined,
    loading: !!url && (state.key !== url || (!state.data && !state.error)), retry: () => { if (url) cache.delete(url); retry(n => n + 1); } };
}
export const number = (value: unknown, compact = false) => value == null ? '—' : new Intl.NumberFormat('en-US', { maximumFractionDigits: 1, notation: compact ? 'compact' : 'standard' }).format(Number(value));
export const money = (value: unknown) => value == null ? 'Unavailable' : new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact', maximumFractionDigits: 1 }).format(Number(value));
export const percent = (value: unknown) => value == null ? '—' : new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1 }).format(Number(value));
export const month = (value: unknown) => value ? new Date(String(value).slice(0, 7) + '-01T00:00:00Z').toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' }) : '—';


export function modelName(value: string | undefined): string {
  const names: Record<string, string> = {
    B2: 'Recent-average baseline', C_25: 'Baseline + CatBoost blend',
    V2_A_TW15: 'CatBoost Tweedie 1.5', TW15_PRODUCTION: 'CatBoost Tweedie 1.5',
  };
  return names[value || ''] || value || 'Unknown model';
}
