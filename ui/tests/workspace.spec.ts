import { test, expect } from '@playwright/test';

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
