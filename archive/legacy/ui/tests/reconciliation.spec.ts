import { test, expect } from '@playwright/test';

test('reconciled totals retain grouping, export scope and filter pagination', async ({ page, request }) => {
  const loaded = page.waitForResponse(response => response.url().includes('/api/reconciliation?')
    && new URL(response.url()).searchParams.has('run_id') && response.status() === 200);
  await page.goto('/planning?tab=forecast&region=India&reconciliation_level=family');
  await loaded;
  const table = page.getByRole('table', { name: 'Reconciled monthly forecast totals' });
  await expect(table).toBeVisible();
  await expect(table.locator('tbody tr')).toHaveCount(20);
  await page.getByRole('button', { name: 'Next reconciliation page' }).click();
  await expect(page).toHaveURL(/reconciliation_page=1/);
  const regionLoaded = page.waitForResponse(response => response.url().includes('/api/reconciliation?') && new URL(response.url()).searchParams.get('level') === 'region' && response.status() === 200);
  await page.getByLabel('Reconciliation grouping').selectOption('region');
  await regionLoaded;
  await expect(page).not.toHaveURL(/reconciliation_page=/);
  await expect(table.locator('tbody tr')).toHaveCount(19);
  await expect(table).toContainText('India');
  const run = new URL(page.url()).searchParams.get('run_id');
  await page.getByRole('button', { name: 'Export reconciled totals', exact: true }).click();
  await expect(page.getByLabel('Analytical dataset')).toHaveValue('reconciliation');
  await expect(page.getByLabel('Export reconciliation grouping')).toHaveValue('region');
  const href = (await page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true }).getAttribute('href'))!;
  expect(href).toContain('level=region'); expect(href).toContain('region=India'); expect(href).toContain('run_id=' + run);
  const preview = await (await request.get(href.replace('/export/', '/export-preview/'))).json();
  expect(preview.row_count).toBe(19); expect(preview.view_filters).toEqual({ level: 'region' });
  const download = page.waitForEvent('download');
  await page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true }).click();
  await (await download).saveAs('../outputs/ui-reconciled-totals.zip');
  await page.keyboard.press('Escape');
  await page.getByLabel('Reconciliation grouping').selectOption('sku');
  await expect(table).toBeVisible();
  await page.getByRole('button', { name: 'Next reconciliation page' }).click();
  await expect(page).toHaveURL(/reconciliation_page=1/);
  await page.getByRole('button', { name: 'Remove region India', exact: true }).click();
  await expect(page).not.toHaveURL(/reconciliation_page=/);
});

test('mobile reconciliation handles empty filters and source errors explicitly', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const loaded = page.waitForResponse(response => response.url().includes('/api/reconciliation?') && response.status() === 200);
  await page.goto('/planning?tab=forecast&sku=PMP-001&region=India&reconciliation_level=total');
  await loaded;
  await expect(page.getByRole('table', { name: 'Reconciled monthly forecast totals' }).locator('tbody tr')).toHaveCount(19);
  await page.getByRole('heading', { name: 'Reconciled point totals', exact: true }).scrollIntoViewIfNeeded();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: '../outputs/ui-reconciliation-mobile.png' });
  await page.goto('/planning?tab=forecast&customer=No-such-customer');
  await expect(page.getByRole('heading', { name: 'No forecast groups match this selection.', exact: true })).toBeVisible();
  await page.route('**/api/reconciliation?*', route => route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'Artifact integrity failure: forecast' }) }));
  await page.goto('/planning?tab=forecast');
  await expect(page.getByRole('alert')).toContainText('Artifact integrity failure: forecast');
  await expect(page.getByRole('table', { name: 'Reconciled monthly forecast totals' })).toHaveCount(0);
});
