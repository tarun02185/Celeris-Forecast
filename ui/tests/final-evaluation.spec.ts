import { test, expect } from '@playwright/test';

test.use({ actionTimeout: 15000 });
test.setTimeout(90000);
test.beforeEach(() => { test.info().annotations.push({ type: 'scope', description: 'saved full-data final refit' }); });

const run = process.env.CELERIS_FINAL_RUN_ID || '20261129T040947597515Z_8310f9cb';

test('final holdout stays separate, pins exports and retains global blocks under filters', async ({ page, request }) => {
  await page.goto(`/planning?run_id=${run}&tab=accuracy&region=India&final_group=horizon&final_page=1`);
  await expect(page.getByRole('heading', { name: 'Frozen final evaluation', exact: true })).toBeVisible();
  await expect(page.getByRole('table', { name: 'Selected final evaluation metrics' }).locator('tbody tr')).toHaveCount(19);
  await page.getByText('Frozen final prediction rows', { exact: true }).click();
  await expect(page.getByRole('table', { name: 'Frozen final predictions' }).locator('tbody tr')).toHaveCount(20);
  await page.getByRole('button', { name: 'Next final rows' }).click();
  await expect(page).toHaveURL(/final_page=2/);
  await page.goBack(); await expect(page).toHaveURL(/final_page=1/);
  await page.getByRole('button', { name: 'Export final metrics', exact: true }).click();
  await expect(page.getByLabel('Analytical dataset')).toHaveValue('final_metrics');
  const link = page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true });
  await expect(link).toBeVisible({ timeout: 15000 });
  const href = (await link.getAttribute('href'))!;
  expect(href).toContain(`run_id=${run}`); expect(href).toContain('group_by=horizon');
  const download = page.waitForEvent('download');
  await link.click(); await (await download).saveAs('../outputs/ui-final-metrics.zip');
  await page.keyboard.press('Escape');
  await expect(page.getByRole('button', { name: 'Export final metrics', exact: true })).toBeFocused();
  const global = await (await request.get(`/api/final-evaluation?run_id=${run}`)).json();
  await page.goto(`/planning?run_id=${run}&tab=accuracy&sku=absent`);
  await expect(page.getByText('No evaluable final labels match this selection.', { exact: true })).toBeVisible();
  await page.getByText('Full-population result and validation blocks', { exact: true }).click();
  await expect(page.getByText('blocked: no validated joint paths', { exact: true })).toBeVisible();
  const empty = await (await request.get(`/api/final-evaluation?run_id=${run}&sku=absent`)).json();
  expect(empty.summary).toEqual(global.summary);
});

test('saved B2 model identity appears in overview, timeline and sensitivity', async ({ page }) => {
  await page.goto(`/overview?run_id=${run}`);
  await expect(page.getByText('Units · B2 saved point forecast', { exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'A frozen point policy', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Show data table', exact: true }).click();
  await expect(page.getByRole('columnheader', { name: 'B2 point', exact: true })).toBeVisible();
  await page.goto(`/planning?run_id=${run}&tab=scenarios&sku=PMP-001&region=India`);
  await expect(page.getByText('B2 has no macro response.', { exact: true })).toBeVisible();
  await page.getByLabel('Scenario name', { exact: true }).fill('B2 browser validation fixture');
  await page.getByRole('button', { name: 'Run sensitivity scenario', exact: true }).click();
  await expect(page.getByText('Scenario status: complete', { exact: true })).toBeVisible({ timeout: 30000 });
  await expect(page.getByText('B2 has no macro inputs', { exact: true })).toBeVisible();
});

test('final evidence fits mobile and run changes remove its pagination', async ({ page }) => {
  const errors: string[] = []; page.on('pageerror', error => errors.push(error.message));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/planning?run_id=${run}&tab=accuracy&final_page=2`);
  await expect(page.getByRole('table', { name: 'Selected final evaluation metrics' })).toBeVisible({ timeout: 15000 });
  await expect(page.getByRole('table', { name: 'Development accuracy by model' })).toBeVisible({ timeout: 15000 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: '../outputs/ui-final-evaluation-mobile.png', fullPage: true });
  await page.getByText('Change run', { exact: true }).click();
  await page.getByLabel('Saved run ID').fill('20261128T054046Z_bb7e304e');
  await page.getByRole('button', { name: 'Open saved run' }).click();
  await expect(page).not.toHaveURL(/final_page=/);
  await expect(page.getByRole('heading', { name: 'Frozen final evaluation', exact: true })).toHaveCount(0);
  expect(errors).toEqual([]);
});
