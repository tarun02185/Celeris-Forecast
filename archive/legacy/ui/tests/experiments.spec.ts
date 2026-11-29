import { test, expect } from '@playwright/test';

test.setTimeout(120000);
const run = '20261129T043541205395Z_433b6a61';
const bundle = '20261129T102153592625Z_1f49b935';
const old = '20261129T061645430894Z_e217ee20';
const digest = 'bc0d440548a37a766feeb6d85154942219386c7bdaef53bd404652e783119a79';

test('verified experiments retain development identity, rejected gates and complete exports', async ({ page, request }) => {
  const active = (await (await request.get('/api/run')).json()).run_id;
  await page.goto(`/planning?run_id=${run}&tab=accuracy&region=India`);
  await page.getByLabel('Experiment bundle', { exact: true }).selectOption(`objective_experiments/${bundle}`);
  await expect(page.getByText('Selected development candidate: V2_A_TW15.', { exact: true })).toBeVisible({ timeout: 30000 });
  await expect(page).toHaveURL(new RegExp(digest));
  await page.getByLabel('Experiment model', { exact: true }).selectOption('V2_A_TW15');
  await expect(page.getByRole('table', { name: 'Saved experiment metrics' }).locator('tbody tr')).toHaveCount(1, { timeout: 30000 });
  await page.getByText('Frozen candidate decisions and failed gates', { exact: true }).click();
  const decisions = page.getByRole('table', { name: 'Frozen experiment decisions' });
  await expect(decisions).toContainText('rejected');
  await expect(decisions).toContainText('skipped_insufficient_prior_c25_oof_support');
  await expect(decisions).toContainText('88/88');
  await page.getByText('Selected development prediction rows', { exact: true }).click();
  await expect(page.getByRole('table', { name: 'Saved experiment predictions' }).locator('tbody tr')).toHaveCount(50);
  await page.getByRole('button', { name: 'Next experiment rows' }).click();
  await expect(page).toHaveURL(/experiment_page=1/);
  const link = page.getByRole('link', { name: 'Download complete experiment selection' });
  const href = (await link.getAttribute('href'))!;
  expect(href).toContain(digest); expect(href).not.toContain('offset');
  const response = await request.get(href);
  expect(response.ok()).toBe(true);
  expect(response.headers()['x-export-rows']).toBe('18259');
  await page.getByLabel('Experiment bundle', { exact: true }).selectOption(`challengers/${old}`);
  await expect(page.getByText('Selected development candidate: C_25.', { exact: true })).toBeVisible({ timeout: 30000 });
  await expect(page.getByRole('heading', { name: 'Frozen final evaluation', exact: true })).toBeVisible();
  expect((await (await request.get('/api/run')).json()).run_id).toBe(active);
});

test('experiment deep links support mobile, empty scopes and hash errors', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 1000 });
  await page.goto(`/planning?run_id=${run}&tab=accuracy&experiment_kind=objective_experiments&experiment_id=${bundle}&experiment_sha256=${digest}&experiment_model=V2_A_TW15&sku=absent`);
  await expect(page.getByText('No development predictions match this selection.', { exact: false })).toBeVisible({ timeout: 30000 });
  await expect(page.getByText('Selected development candidate: V2_A_TW15.', { exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.goto(`/planning?run_id=${run}&tab=accuracy&experiment_kind=objective_experiments&experiment_id=${bundle}&experiment_sha256=wrong`);
  await expect(page.getByText('Experiment manifest pin or verification differs', { exact: false })).toBeVisible({ timeout: 30000 });
  await expect(page.getByRole('link', { name: 'Download complete experiment selection' })).toHaveCount(0);
});

test('missing registered experiment bundles have an explicit empty state', async ({ page }) => {
  await page.route('**/api/experiments?*', route => route.fulfill({ json: { run_id: run, bundles: [], unavailable: [] } }));
  await page.goto(`/planning?run_id=${run}&tab=accuracy`);
  await expect(page.getByText('No verified experiment bundles are registered in this workspace.')).toBeVisible();
});
