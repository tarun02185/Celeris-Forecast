import { test, expect } from '@playwright/test';

test('interval evidence loads on demand, pins the bundle and exports selected metrics', async ({ page, request }) => {
  const calls: string[] = [];
  page.on('request', req => { if (req.url().includes('/api/intervals?')) calls.push(req.url()); });
  await page.goto('/planning?tab=accuracy&region=India&origin=2023-08&group_by=horizon&model=M1');
  await expect(page.getByRole('button', { name: 'Show interval evidence', exact: true })).toBeVisible();
  expect(calls).toHaveLength(0);
  await page.getByRole('button', { name: 'Show interval evidence', exact: true }).click();
  await expect(page).toHaveURL(/interval_comparison_id=/);
  const comparison = new URL(page.url()).searchParams.get('interval_comparison_id');
  const metrics = page.getByRole('table', { name: 'Selected B1 interval validation metrics' });
  await expect(metrics.locator('tbody tr')).toHaveCount(19);
  await expect(page.getByText('Passed development screens; inactive.', { exact: true })).toBeVisible();
  await page.getByText(/Saved development bounds ·/).click();
  const bounds = page.getByRole('table', { name: 'Saved B1 development intervals' });
  await expect(bounds.locator('tbody tr')).toHaveCount(20);
  await page.getByRole('button', { name: 'Next interval page' }).click();
  await expect(page).toHaveURL(/interval_page=1/);
  await expect(bounds.locator('tbody tr')).toHaveCount(20);
  await page.getByRole('button', { name: 'Export interval metrics', exact: true }).click();
  await expect(page.getByLabel('Analytical dataset')).toHaveValue('interval_metrics');
  const link = page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true });
  await expect(link).toBeVisible();
  const href = (await link.getAttribute('href'))!;
  expect(href).toContain('interval_comparison_id=' + comparison);
  expect(href).toContain('model_id=B1'); expect(href).toContain('group_by=horizon');
  expect(href).not.toContain('interval_page=');
  const preview = await (await request.get(href.replace('/export/', '/export-preview/'))).json();
  expect(preview.row_count).toBe(19);
  expect(preview.view_filters).toEqual({ group_by: 'horizon', origin: '2023-08', model_id: 'B1' });
  const downloaded = page.waitForEvent('download');
  await link.click(); await (await downloaded).saveAs('../outputs/ui-interval-metrics.zip');
  await page.keyboard.press('Escape');
  await page.getByRole('combobox', { name: 'Origin', exact: true }).selectOption('2022-12');
  await expect(page).not.toHaveURL(/interval_page=/);
  await expect(metrics).toContainText('Dec 2022');
  expect(new URL(page.url()).searchParams.get('interval_comparison_id')).toBe(comparison);
  await page.goBack(); await expect(metrics).toContainText('Aug 2023');
});

test('interval mobile empty selection retains the full-cohort decision', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/planning?tab=accuracy&intervals=show&customer=No-such-customer');
  await expect(page.getByRole('heading', { name: 'No interval forecasts match this selection.', exact: true })).toBeVisible();
  await expect(page.getByText('Passed development screens; inactive.', { exact: true })).toBeVisible();
  await page.getByRole('heading', { name: 'B1 interval validation', exact: true }).scrollIntoViewIfNeeded();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: '../outputs/ui-intervals-mobile.png' });
  await page.getByRole('button', { name: 'Export development intervals', exact: true }).click();
  await expect(page.getByText('No rows match this selection. The download includes CSV headers and the selection metadata.', { exact: true })).toBeVisible();
});

test('run changes clear interval pins and explicit invalid pins fail closed', async ({ page }) => {
  await page.goto('/planning?tab=accuracy&intervals=show');
  await expect(page).toHaveURL(/interval_comparison_id=/);
  await page.getByText('Change run', { exact: true }).click();
  await page.getByLabel('Saved run ID').fill('20261128T063047Z_378d95e8');
  await page.getByRole('button', { name: 'Open saved run', exact: true }).click();
  await expect(page).not.toHaveURL(/interval_comparison_id=/);
  await expect(page.getByText('No saved B1 interval comparison for this run.', { exact: true })).toBeVisible();
  await page.goto('/planning?tab=accuracy&intervals=show&interval_comparison_id=absent');
  await expect(page.getByRole('alert')).toContainText('No saved B1 interval comparison for this run.');
  await expect(page.getByRole('table', { name: 'Selected B1 interval validation metrics' })).toHaveCount(0);
});
