import { test, expect } from '@playwright/test';

test('selected exports retain filters, run and all pages while submission stays complete', async ({ page, request }) => {
  await page.goto('/planning?tab=forecast&sku=PMP-001&region=India&page=4&drawer=downloads');
  const selected = page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true });
  await expect(selected).toBeVisible();
  const href = (await selected.getAttribute('href'))!;
  expect(href).toContain('scope=current_filters');
  expect(href).toContain('sku=PMP-001');
  expect(href).toContain('region=India');
  expect(href).toContain('run_id=');
  expect(href).not.toContain('page=');
  const preview = await (await request.get(href.replace('/export/', '/export-preview/'))).json();
  const result = await request.get(href);
  expect(result.status()).toBe(200);
  expect(result.headers()['content-type']).toContain('application/zip');
  expect(result.headers()['x-export-rows']).toBe(String(preview.row_count));
  expect(result.headers()['x-csv-sha256']).toBe(preview.csv_sha256);
  expect(preview.row_count).toBe(19);
  const downloadEvent = page.waitForEvent('download');
  await selected.click();
  const download = await downloadEvent;
  await download.saveAs('../outputs/ui-selected-forecast.zip');
  expect(download.suggestedFilename()).toMatch(/^forecast_.*_selection.zip$/);
  expect(new URL(page.url()).searchParams.get('page')).toBe('4');
  const full = await request.get((await page.getByRole('link', { name: 'Download full submission', exact: true }).getAttribute('href'))!);
  expect(full.headers()['x-export-scope']).toBe('full_run');
  expect((await full.text()).trim().split('\n')).toHaveLength(58220);
});

test('export metrics and detector findings preserve their view selection', async ({ page, request }) => {
  await page.goto('/planning?tab=accuracy&model=B1&origin=2022-12&group_by=horizon&region=India&drawer=downloads');
  await expect(page.getByLabel('Analytical dataset')).toHaveValue('metrics');
  let selected = page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true });
  await expect(selected).toBeVisible();
  let href = (await selected.getAttribute('href'))!;
  const metrics = await (await request.get(href.replace('/export/', '/export-preview/'))).json();
  expect(metrics.view_filters).toEqual({ model_id: 'B1', origin: '2022-12', group_by: 'horizon' });
  expect(metrics.row_count).toBe(19);
  await page.goto('/evidence?tab=anomalies&region=India&detector=supply_constraint&classification=uncertain&drawer=downloads');
  await expect(page.getByLabel('Analytical dataset')).toHaveValue('expert_anomalies');
  selected = page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true });
  await expect(selected).toBeVisible();
  href = (await selected.getAttribute('href'))!;
  expect(href).toContain('detection_id=');
  const anomalies = await (await request.get(href.replace('/export/', '/export-preview/'))).json();
  expect(anomalies.view_filters).toEqual({ detector: 'supply_constraint', classification: 'uncertain' });
  expect(anomalies.detection_id).toBeTruthy();
});

test('mobile empty exports clearly retain headers and metadata', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/overview?customer=No-such-customer&drawer=downloads');
  await expect(page.getByText('No rows match this selection. The download includes CSV headers and the selection metadata.', { exact: true })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: '../outputs/ui-exports-mobile.png' });
  await page.getByLabel('Analytical dataset').selectOption('cleaned_history');
  await expect(page).toHaveURL(/export_kind=cleaned_history/);
  await expect(page.getByText('Canonical history through March 2025;', { exact: false })).toBeVisible();
});

test('planner exceptions rank comparable supply amounts and preserve evidence context', async ({ page }) => {
  await page.goto('/overview?panel=exceptions&region=India&exception_category=supply&exception_sort=supplied_lost_units');
  await expect(page).toHaveURL(/detection_id=/);
  const table = page.getByRole('table', { name: 'Planner exception worklist' });
  await expect(table).toBeVisible();
  await expect(table.locator('tbody tr')).toHaveCount(20);
  await expect(table).toContainText('supplied lost units');
  const pinned = new URL(page.url()).searchParams.get('detection_id');
  await page.getByRole('button', { name: 'Next exception page', exact: true }).click();
  await expect(page).toHaveURL(/page=1/);
  const opener = table.getByRole('button', { name: 'Open evidence', exact: true }).first();
  await opener.click();
  await expect(page.getByRole('heading', { name: 'Stockout balance evidence', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Open Downloads', exact: true }).click();
  await page.getByRole('button', { name: 'Return to selected evidence', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Stockout balance evidence', exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(opener).toBeFocused();
  expect(new URL(page.url()).searchParams.get('page')).toBe('1');
  expect(new URL(page.url()).searchParams.get('detection_id')).toBe(pinned);
  await page.getByLabel('Rank exceptions').selectOption('backordered_units');
  await expect(page).not.toHaveURL(/page=/);
  await expect(table).toContainText('backordered units');
  await page.getByRole('button', { name: 'Collapse exceptions', exact: true }).click();
  await expect(table.locator('tbody tr')).toHaveCount(5);
  await page.getByRole('button', { name: 'Expand exceptions', exact: true }).click();
  await expect(page.getByLabel('Rank exceptions')).toHaveValue('backordered_units');
});

test('planner lifecycle navigation and partial sources retain scope', async ({ page }) => {
  await page.goto('/overview?panel=exceptions&sku=PMP-020&region=India&exception_category=lifecycle');
  const table = page.getByRole('table', { name: 'Planner exception worklist' });
  await expect(table).toContainText('Jun 2027');
  await table.getByRole('button', { name: 'View lifecycle', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Launch and end-of-life timeline', exact: true })).toBeVisible();
  expect(new URL(page.url()).searchParams.get('sku')).toBe('PMP-020');
  await page.goBack();
  await expect(page.getByLabel('Exception category')).toHaveValue('lifecycle');
  await page.getByText('Change run', { exact: true }).click();
  await page.getByLabel('Saved run ID').fill('20261128T063047Z_378d95e8');
  await page.getByRole('button', { name: 'Open saved run', exact: true }).click();
  await expect(page).not.toHaveURL(/detection_id=/);
  await expect(page.getByText('signal unavailable:', { exact: false })).toBeVisible();
  await expect(table).toContainText('PMP-020');
});

test('planner mobile filters and empty worklists remain usable', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/overview?panel=exceptions&exception_category=lifecycle');
  await expect(page.getByRole('table', { name: 'Planner exception worklist' })).toBeVisible();
  await page.getByRole('heading', { name: 'Planner exceptions', exact: true }).scrollIntoViewIfNeeded();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: '../outputs/ui-planner-mobile.png', fullPage: true });
  await page.goto('/overview?panel=exceptions&customer=No-such-customer');
  await expect(page.getByRole('heading', { name: 'No planner exceptions match this selection.' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('stockouts show scoped supplied balances and original inventory evidence', async ({ page }) => {
  await page.goto('/demand?tab=stockouts&region=India');
  await expect(page.getByRole('heading', { name: 'Requested demand and supply balance', exact: true })).toBeVisible();
  const table = page.getByRole('table', { name: 'Supplied monthly stockout balances' });
  const opener = table.getByRole('button').first();
  await opener.click();
  await expect(page.getByRole('heading', { name: 'Stockout balance evidence', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Original inventory rows', exact: true })).toBeVisible();
  await page.getByRole('dialog').locator('details summary').first().click();
  await expect(page.getByRole('dialog').locator('pre')).toContainText('Requested_Units');
  await page.keyboard.press('Escape');
  await expect(opener).toBeFocused();
  await page.getByText('Monthly balances and coverage', { exact: true }).click();
  await expect(page.getByRole('table', { name: 'Monthly inventory coverage' })).toBeVisible();
  const response = await page.request.get('/api/stockouts?region=India');
  const body = await response.json();
  expect(body.months.every((row: { month: string }) => row.month.slice(0, 7) <= '2025-03')).toBe(true);
  expect(new URL(page.url()).searchParams.get('region')).toBe('India');
});

test('stockouts preserve unknown coverage and mobile empty states', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/demand?tab=stockouts&customer=No-such-customer');
  await expect(page.getByRole('heading', { name: 'No supplied inventory records match this selection.' })).toBeVisible();
  await expect(page.getByText('Missing inventory records mean unknown coverage.', { exact: false })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.goto('/demand?tab=stockouts&region=India');
  await expect(page.getByRole('table', { name: 'Supplied monthly stockout balances' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: '../outputs/ui-stockouts-mobile.png', fullPage: true });
});

test('lifecycle shows planned dates and opens the existing pair forecast', async ({ page }) => {
  await page.goto('/demand?tab=lifecycle&sku=PMP-020&region=India');
  await expect(page.getByRole('heading', { name: 'Launch and end-of-life timeline' })).toBeVisible();
  const dates = page.getByRole('table', { name: 'Lifecycle dates and predecessor links' });
  await expect(dates.locator('tbody tr')).toHaveCount(1);
  await expect(dates).toContainText('Jun 2027');
  await expect(dates).toContainText('PMP-003');
  await expect(page.getByRole('img', { name: /PMP-020: launch Jun 2027/ })).toBeVisible();
  await page.getByRole('button', { name: 'Inspect pair forecast', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Forecast detail', exact: true })).toBeVisible();
  expect(new URL(page.url()).searchParams.getAll('sku')).toEqual(['PMP-020', 'PMP-003']);
  expect(new URL(page.url()).searchParams.get('region')).toBe('India');
});

test('launch support pins the audit and shares the evidence drawer', async ({ page }) => {
  await page.goto('/demand?tab=lifecycle&sku=PMP-018&region=India');
  await expect(page).toHaveURL(/launch_audit_id=/);
  const pinned = new URL(page.url()).searchParams.get('launch_audit_id');
  const opener = page.getByRole('table', { name: 'Predecessor launch support' }).getByRole('button', { name: 'PMP-018', exact: true }).first();
  await opener.click();
  await expect(page.getByRole('heading', { name: 'Launch support evidence', exact: true })).toBeVisible();
  await expect(page.getByRole('table', { name: 'Launch evidence observations' })).toBeVisible();
  expect(new URL(page.url()).searchParams.get('launch_audit_id')).toBe(pinned);
  await page.getByRole('button', { name: 'Open Downloads', exact: true }).click();
  await page.getByRole('button', { name: 'Return to selected evidence', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Launch support evidence', exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(opener).toBeFocused();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: '../outputs/ui-lifecycle.png', fullPage: true });
  await page.getByText('Change run', { exact: true }).click();
  await page.getByLabel('Saved run ID').fill('20261128T063047Z_378d95e8');
  await page.getByRole('button', { name: 'Open saved run', exact: true }).click();
  await expect(page).not.toHaveURL(/launch_audit_id=/);
  await expect(page.getByText('No launch support audit for this run. Run celeris launch-audit first.', { exact: true })).toBeVisible();
});

test('lifecycle mobile and empty scope stay readable', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/demand?tab=lifecycle&sku=PMP-020');
  await expect(page.getByRole('table', { name: 'Lifecycle dates and predecessor links' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: '../outputs/ui-lifecycle-mobile.png', fullPage: true });
  await page.goto('/demand?tab=lifecycle&customer=No-such-customer');
  await expect(page.getByRole('heading', { name: 'No lifecycle records match these filters.' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'No origin-known predecessor pairs match this selection.' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('mix panels, seasonal support and monthly evidence use the saved run', async ({ page }) => {
  await page.goto('/overview');
  await expect(page.getByRole('heading', { name: 'Family mix', exact: true })).toBeVisible();
  await page.getByRole('button', { name: /^Apply region filter India\./ }).click();
  await expect(page).toHaveURL(/region=India/);
  await page.getByRole('link', { name: 'Demand Intelligence', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Seasonal profile', exact: true })).toBeVisible();
  await page.getByText('Monthly index values and calendar coverage', { exact: true }).click();
  await expect(page.getByRole('region', { name: 'Seasonal index by calendar month' }).locator('tbody tr')).toHaveCount(12);
  await expect(page.getByRole('list', { name: 'Observation state proportions by month' })).toBeVisible();
  await page.locator('.flag-month').first().click();
  await expect(page.getByRole('heading', { name: 'Original source rows' })).toBeVisible();
  await expect(page).toHaveURL(/region=India/);
});

test('expert findings pin evidence and preserve scope through the shared drawer', async ({ page }) => {
  await page.goto('/evidence?tab=anomalies&region=India&detector=supply_constraint');
  await expect(page).toHaveURL(/detection_id=/);
  const original = new URL(page.url());
  const table = page.getByRole('region', { name: 'Expert anomaly findings', exact: true });
  const opener = table.getByRole('button', { name: 'supply constraint', exact: true }).first();
  await opener.click();
  await expect(page.getByRole('heading', { name: 'Detector evidence', exact: true })).toBeVisible();
  await expect(page.getByRole('dialog').locator('pre')).toContainText('known_requested');
  await page.getByRole('button', { name: 'Open Downloads', exact: true }).click();
  await expect(page.getByRole('link', { name: 'Download full submission', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Return to selected evidence' }).click();
  await expect(page.getByRole('heading', { name: 'Detector evidence', exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(opener).toBeFocused();
  expect(new URL(page.url()).searchParams.get('detection_id')).toBe(original.searchParams.get('detection_id'));
  await page.goto('/evidence?tab=anomalies&customer=nonexistent');
  await expect(page.getByRole('heading', { name: 'No expert findings match this selection.' })).toBeVisible();
});

test('macro view shows measured indicators and support, and filters remain pinned', async ({ page }) => {
  await page.goto('/demand?tab=drivers');
  await expect(page).toHaveURL(/detection_id=/);
  await expect(page.getByRole('heading', { name: 'Macro associations', exact: true })).toBeVisible();
  const evidence = new URL(page.url()).searchParams.get('detection_id');
  await expect(page.getByRole('region', { name: 'Macro association support and stability' })).toBeVisible();
  await page.getByLabel('Cohort type', { exact: true }).selectOption('application');
  await page.getByLabel('Indicator', { exact: true }).selectOption('ISM_Manufacturing_PMI');
  await expect(page.getByRole('cell', { name: 'ISM_Manufacturing_PMI', exact: true }).first()).toBeVisible();
  await page.getByText('Method and limitations', { exact: true }).click();
  await expect(page.getByText(/No interpolation or hold-last/)).toBeVisible();
  expect(new URL(page.url()).searchParams.get('detection_id')).toBe(evidence);
  await page.goto('/demand?tab=drivers&channel=nonexistent');
  await expect(page.getByRole('heading', { name: 'No macro comparisons match this selection.' })).toBeVisible();
});

test('changing forecast run clears the previous evidence bundle', async ({ page }) => {
  await page.goto('/demand?tab=drivers');
  await expect(page).toHaveURL(/detection_id=/);
  await page.getByText('Change run', { exact: true }).click();
  await page.getByLabel('Saved run ID', { exact: true }).fill('20261128T063047Z_378d95e8');
  await page.getByRole('button', { name: 'Open saved run', exact: true }).click();
  await expect(page).not.toHaveURL(/detection_id=/);
  await expect(page.getByRole('alert')).toContainText('No anomaly bundle');
});

test('pins one run, renders real metrics, keeps filters through tabs and history', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto('/overview');
  await expect(page).toHaveURL(/run_id=/);
  const run = new URL(page.url()).searchParams.get('run_id')!;
  await expect(page.getByText('Loading saved run data…')).toHaveCount(0);
  await expect(page.getByRole('heading', { name: 'History into the forecast horizon' })).toBeVisible();
  await page.locator('.facet').filter({ hasText: /^Region/ }).locator('summary').click();
  await page.getByRole('checkbox', { name: 'India', exact: true }).check();
  await expect(page).toHaveURL(/region=India/);
  await page.locator('.facet').filter({ hasText: /^Region/ }).locator('summary').click();
  await page.getByRole('button', { name: 'Inspect forecast', exact: true }).first().click();
  await expect(page).toHaveURL(/planning/);
  await expect(page).toHaveURL(/region=India/);
  await page.getByRole('link', { name: 'Accuracy', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Development accuracy' })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'B1', exact: true })).toBeVisible();
  await page.goBack();
  await expect(page.getByRole('heading', { name: 'Forecast detail' })).toBeVisible();
  await page.goForward();
  await expect(page.getByRole('heading', { name: 'Development accuracy' })).toBeVisible();
  expect(new URL(page.url()).searchParams.get('run_id')).toBe(run);
  await page.getByLabel('Group by').selectOption('horizon');
  await expect(page.getByRole('columnheader', { name: 'horizon', exact: true })).toBeVisible();
  expect(errors).toEqual([]);
});

test('evidence and downloads replace each other, restore focus, and export the pinned full run', async ({ page, request }) => {
  await page.goto('/evidence?tab=health');
  const evidenceButton = page.locator('.link-button').first();
  await evidenceButton.click();
  await expect(page.getByRole('dialog')).toHaveCount(1);
  await expect(page.getByRole('heading', { name: 'Original source rows' })).toBeVisible();
  await page.getByRole('button', { name: 'Open Downloads', exact: true }).click();
  await expect(page.getByRole('dialog')).toHaveCount(1);
  const download = page.getByRole('link', { name: 'Download full submission', exact: true });
  await expect(download).toBeVisible();
  const href = await download.getAttribute('href');
  expect(href).toContain('run_id=');
  const response = await request.get(href!);
  expect(response.status()).toBe(200);
  expect(response.headers()['x-export-scope']).toBe('full_run');
  expect((await response.text()).startsWith('Date,SKU_ID,Region,Units_Sold_Forecast')).toBe(true);
  await page.getByRole('button', { name: 'Return to selected evidence' }).click();
  await expect(page.getByRole('heading', { name: 'Original source rows' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(evidenceButton).toBeFocused();
});

test('empty filters, unknown routes and unknown tabs have recoverable states', async ({ page }) => {
  await page.goto('/overview?region=No-such-region');
  await expect(page.getByRole('heading', { name: 'No records match these filters.' })).toBeVisible();
  await page.getByRole('button', { name: 'Clear all', exact: true }).click();
  await expect(page).not.toHaveURL(/region=/);
  await page.goto('/demand?tab=unknown');
  await expect(page.getByText('Unknown tab “unknown”. Showing Explorer.')).toBeVisible();
  await page.goto('/missing-workspace');
  await expect(page.getByRole('heading', { name: 'Workspace not found' })).toBeVisible();
  await page.getByRole('button', { name: 'Return to Overview' }).click();
  await expect(page).toHaveURL(/overview/);
});

test('mobile navigation and filters use one accessible overlay without page overflow', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/overview');
  await expect(page.getByRole('button', { name: 'Filters', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Open navigation' }).click();
  await page.getByRole('dialog').getByRole('link', { name: 'Demand Intelligence', exact: true }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await page.getByRole('button', { name: 'Filters', exact: true }).click();
  await expect(page.getByRole('dialog')).toHaveCount(1);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('button', { name: 'Filters', exact: true })).toBeFocused();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: '../outputs/ui-mobile.png', fullPage: true });
});

test('request failures can be retried and stale results never replace the new scope', async ({ page }) => {
  await page.route('**/api/overview?*', route => route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'Temporary test outage' }) }));
  await page.goto('/overview');
  await expect(page.getByText('Temporary test outage')).toBeVisible();
  await page.unroute('**/api/overview?*');
  await page.getByRole('button', { name: 'Retry', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'History into the forecast horizon' })).toBeVisible();
  await page.route('**/api/overview?*', async route => {
    if (new URL(route.request().url()).searchParams.get('region') === 'Europe') await new Promise(resolve => setTimeout(resolve, 1200));
    await route.continue();
  });
  await page.evaluate(() => { const url = new URL(location.href); url.searchParams.set('region', 'Europe'); history.pushState({}, '', url); dispatchEvent(new PopStateEvent('popstate')); });
  await page.evaluate(() => { const url = new URL(location.href); url.searchParams.set('region', 'No-such-region'); history.pushState({}, '', url); dispatchEvent(new PopStateEvent('popstate')); });
  await expect(page.getByRole('heading', { name: 'No records match these filters.' })).toBeVisible();
  await page.waitForTimeout(1400);
  await expect(page.getByRole('heading', { name: 'No records match these filters.' })).toBeVisible();
});

test('desktop renders local fonts and charts without network asset dependencies', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  const external: string[] = [];
  page.on('request', request => { if (!request.url().startsWith('http://127.0.0.1:8000')) external.push(request.url()); });
  await page.goto('/overview');
  await expect(page.locator('.chart canvas')).toHaveCount(1);
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.fonts.check('14px "Plus Jakarta Sans Variable"'))).toBe(true);
  await page.screenshot({ path: '../outputs/ui-overview.png', fullPage: true });
  await page.getByRole('button', { name: 'Show data table' }).click();
  await expect(page.getByRole('table', { name: 'Monthly history and forecast' })).toBeVisible();
  expect(external).toEqual([]);
});

test('changing family clears only incompatible SKUs and announces it', async ({ page, request }) => {
  const response = await request.get('/api/filters?sku=PMP-001');
  const available = (await response.json()).filters.family as string[];
  expect(available.length).toBeGreaterThan(1);
  // Determine the current SKU's family from its saved forecast, then select another.
  const forecast = await (await request.get('/api/forecast?sku=PMP-001&limit=1')).json();
  const other = available.find(family => family !== forecast.rows[0].family)!;
  await page.goto('/planning?sku=PMP-001&tab=forecast');
  await page.locator('.facet').filter({ hasText: /^Family/ }).locator('summary').click();
  await page.getByRole('checkbox', { name: other, exact: true }).click();
  await expect(page).not.toHaveURL(/sku=/);
  await expect(page.getByRole('checkbox', { name: other, exact: true })).toBeChecked();
  await expect(page.getByText('SKU selections outside the new family scope were cleared.')).toBeVisible();
  expect(new URL(page.url()).searchParams.getAll('family')).toEqual([other]);
});
