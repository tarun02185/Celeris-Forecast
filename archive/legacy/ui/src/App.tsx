import { useEffect, useRef, useState } from 'react';
import { RunPicker, runLabel } from './runs';
import * as Dialog from '@radix-ui/react-dialog';
import { Activity, BarChart3, ChevronRight, Download, FileSearch, LayoutDashboard, Menu, PanelLeftClose, SlidersHorizontal, X } from 'lucide-react';
import { Chips, FilterBar, Status } from './components';
import { Drivers } from './analysis';
import { Lifecycle } from './lifecycle';
import { Stockouts } from './stockouts';
import { Accuracy, Demand, Downloads, Evidence, EvidenceDetail, Forecast, Overview, Unavailable } from './workspaces';
import { apiUrl, changeQuery, month, navigate, tabs, useApi, useLocation, workspace, workspaceUrl } from './state';

const routes = [
  { path: '/overview', title: 'Overview', subtitle: 'The complete demand picture', icon: LayoutDashboard },
  { path: '/demand', title: 'Demand Intelligence', subtitle: 'Understand the history behind demand', icon: Activity },
  { path: '/planning', title: 'Forecast & Planning', subtitle: 'Inspect the horizon. Know the assumptions.', icon: BarChart3 },
  { path: '/evidence', title: 'Data & Evidence', subtitle: 'Trace every decision back to its source', icon: FileSearch },
];

export default function App() {
  const location = useLocation();
  const params = location.searchParams;
  const run = useApi(apiUrl('run', params, false));
  const route = routes.find(r => r.path === location.pathname);
  const knownTabs = tabs[location.pathname] || [];
  const requestedTab = params.get('tab');
  const remembered = sessionStorage.getItem('celeris-tab-' + location.pathname);
  const removedTab = location.pathname === '/planning' && ['scenarios', 'procurement'].includes(requestedTab || remembered || '');
  const [scopeNotice, setScopeNotice] = useState(false);
  const tab = knownTabs.find(([id]) => id === (requestedTab || remembered))?.[0] || knownTabs[0]?.[0];
  const invalidTab = !removedTab && requestedTab && knownTabs.length && !knownTabs.some(([id]) => id === requestedTab);
  const [localDrawer, setLocalDrawer] = useState<'navigation' | 'filters' | null>(null);
  const drawer = params.get('drawer');
  const overlay = drawer === 'downloads' || drawer === 'evidence' ? drawer : localDrawer;
  useEffect(() => {
    const url = new URL(window.location.href);
    let changed = false;
    if (removedTab) {
      url.searchParams.set('tab', 'forecast');
      sessionStorage.setItem('celeris-tab-/planning', 'forecast');
      if (!sessionStorage.getItem('celeris-release-scope-notice')) {
        sessionStorage.setItem('celeris-release-scope-notice', 'shown');
        setScopeNotice(true);
      }
      changed = true;
    }
    for (const key of ['scenario_id', 'procurement_review_id']) {
      if (url.searchParams.has(key)) { url.searchParams.delete(key); changed = true; }
    }
    if (changed) navigate(url, true);
  }, [location.href, removedTab]);
  const opener = useRef<HTMLElement | null>(null);
  useEffect(() => {
    const rememberOpener = (event: Event) => {
      const element = (event as CustomEvent).detail;
      if (element instanceof HTMLElement && element !== document.body) opener.current = element;
    };
    window.addEventListener('celeris:drawer-open', rememberOpener);
    return () => window.removeEventListener('celeris:drawer-open', rememberOpener);
  }, []);
  const downloadsButton = useRef<HTMLButtonElement>(null);
  const pinned = !!params.get('run_id') && run.data?.run_id === params.get('run_id');
  useEffect(() => { if (location.pathname === '/') { const url = new URL(location); url.pathname = '/overview'; navigate(url, true); } }, [location.pathname]);
  useEffect(() => {
    if (run.data && !params.has('run_id')) changeQuery({ run_id: run.data.run_id }, true);
  }, [run.data, params.get('run_id')]);
  useEffect(() => { if (tab && !invalidTab) sessionStorage.setItem('celeris-tab-' + location.pathname, tab); }, [location.pathname, tab, invalidTab]);
  function open(kind: 'downloads' | 'evidence', element: HTMLElement, issue?: string) {
    if (!overlay) opener.current = element;
    setLocalDrawer(null);
    changeQuery({ drawer: kind, ...(issue ? { issue_id: issue } : {}) });
  }
  function close() { setLocalDrawer(null); if (drawer) changeQuery({ drawer: null }); }
  function mobile(kind: 'navigation' | 'filters', element: HTMLElement) { opener.current = element; if (drawer) changeQuery({ drawer: null }); setLocalDrawer(kind); }
  const nav = <nav aria-label="Main workspaces">{routes.map(item => <a href={workspaceUrl(item.path).toString()} key={item.path} className={route?.path === item.path ? 'active' : ''} aria-current={route?.path === item.path ? 'page' : undefined} onClick={e => { if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button !== 0) return; e.preventDefault(); setLocalDrawer(null); workspace(item.path); }}><item.icon size={19}/><span>{item.title}</span></a>)}</nav>;
  return <><a href="#workspace" className="skip-link">Skip to workspace</a><aside className="rail"><div className="brand"><div className="brand-mark">C</div><div><strong>CELERIS</strong><span>PRECISION CONTROL TOWER</span></div></div><p className="rail-label">WORKSPACES</p>{nav}<div className="rail-bottom"><span className="badge">Local workspace</span><p>Auditable forecasts.<br/>Evidence at every step.</p><span>Local planning environment</span></div></aside>
    <div className="app-body"><header className="context-header"><div className="header-top"><div className="breadcrumb"><button className="icon-button mobile-only" aria-label="Open navigation" onClick={e => mobile('navigation', e.currentTarget)}><Menu size={20}/></button><span>Control tower</span><ChevronRight size={14}/><strong>{route?.title || 'Workspace'}</strong></div><div className="header-actions"><span className="badge">{run.data ? runLabel(run.data) : 'Resolving run'}</span><button ref={downloadsButton} disabled={!pinned} onClick={e => open('downloads', e.currentTarget)}><Download size={16}/>Downloads</button></div></div>
      <div className="run-context"><span><strong className="mobile-run-label">{run.data && runLabel(run.data)}</strong>Run <code>{params.get('run_id') || 'Loading active run…'}</code>{run.data && <> · Cutoff {month(run.data.cutoff_month)}</>}</span><RunPicker params={params}/></div>
      {pinned && <><div className="desktop-filters"><FilterBar params={params}/></div><button className="mobile-only" onClick={e => mobile('filters', e.currentTarget)}><SlidersHorizontal size={16}/>Filters</button><Chips params={params}/></>}
    </header>
    <main id="workspace" tabIndex={-1}><div className="workspace-title"><div><span className="eyebrow">{location.pathname === '/demand' || location.pathname === '/evidence' ? 'Historical data' : location.pathname === '/planning' ? 'Predictions & development evidence' : 'History & predictions'}</span><h1>{route?.title || 'Workspace not found'}</h1><p>{route?.subtitle || 'Use one of the four workspaces to return to your analysis.'}</p></div>{location.pathname === '/overview' && pinned && <button className="primary" onClick={() => workspace('/planning', 'forecast')}>Inspect forecast</button>}</div>
      {knownTabs.length > 0 && <nav className="tabs" aria-label="Workspace tabs">{knownTabs.map(([id, title]) => <a key={id} href={'?' + new URLSearchParams([...params.entries()].filter(([k]) => !['tab', 'page'].includes(k)).concat([['tab', id]])).toString()} aria-current={tab === id ? 'page' : undefined} onClick={e => { if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button !== 0) return; e.preventDefault(); changeQuery({ tab: id, page: null }); }}>{title}</a>)}</nav>}
      {scopeNotice && <div className="notice" role="status">What-if and Procurement are not included in this release. Showing Forecast.<button onClick={() => setScopeNotice(false)}>Dismiss notice</button></div>}
      {!!invalidTab && <div className="notice" role="status">Unknown tab “{requestedTab}”. Showing {knownTabs[0][1]}.</div>}
      <Status {...run}>{pinned && route && <div className="workspace-content">{route.path === '/overview' ? <Overview params={params} openEvidence={(id, element) => open('evidence', element, id)}/> : route.path === '/demand' && tab === 'explorer' ? <Demand params={params} openEvidence={(id, element) => open('evidence', element, id)}/> : route.path === '/demand' && tab === 'drivers' ? <Drivers params={params}/> : route.path === '/demand' && tab === 'lifecycle' ? <Lifecycle params={params} openEvidence={(id, element) => open('evidence', element, id)}/> : route.path === '/demand' && tab === 'stockouts' ? <Stockouts params={params} openEvidence={(id, element) => open('evidence', element, id)}/> : route.path === '/planning' && tab === 'forecast' ? <Forecast params={params} manifest={run.data!}/> : route.path === '/planning' && tab === 'accuracy' ? <Accuracy params={params} manifest={run.data!}/> : route.path === '/evidence' ? <Evidence params={params} tab={tab} openEvidence={(id, element) => open('evidence', element, id)}/> : <Unavailable tab={tab}/>}</div>}</Status>
      {!route && <div className="empty"><PanelLeftClose size={32}/><button onClick={() => workspace('/overview')}>Return to Overview</button></div>}
      <footer>CELERIS <span>Saved-run evidence · No automatic model promotion</span></footer>
    </main></div>
    <Dialog.Root open={!!overlay} onOpenChange={value => { if (!value) close(); }}><Dialog.Portal><Dialog.Overlay className="drawer-overlay"/><Dialog.Content className="drawer" onCloseAutoFocus={e => { e.preventDefault(); (opener.current?.isConnected ? opener.current : downloadsButton.current)?.focus(); }}><div className="drawer-heading"><div><Dialog.Title>{overlay === 'downloads' ? 'Downloads' : overlay === 'evidence' ? 'Evidence detail' : overlay === 'filters' ? 'Filter your workspace' : 'Workspaces'}</Dialog.Title><Dialog.Description>{overlay === 'navigation' ? 'Choose one of four workspaces.' : 'Your current run and selection stay in place.'}</Dialog.Description></div><Dialog.Close asChild><button className="icon-button" aria-label="Close drawer"><X size={20}/></button></Dialog.Close></div>
      <div className="drawer-body">{overlay === 'downloads' ? <>{params.get('issue_id') && <button onClick={() => changeQuery({ drawer: 'evidence' })}>Return to selected evidence</button>}<Downloads params={params}/></> : overlay === 'evidence' ? <><button onClick={e => open('downloads', e.currentTarget)}><Download size={16}/>Open Downloads</button><EvidenceDetail params={params}/></> : overlay === 'filters' ? <FilterBar params={params}/> : nav}</div>
    </Dialog.Content></Dialog.Portal></Dialog.Root></>;
}
