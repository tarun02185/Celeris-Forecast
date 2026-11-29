import { test, expect } from '@playwright/test';

// Opt-in against an archived research UI, not the current release.
test.skip(process.env.CELERIS_RESEARCH_UI !== '1', 'Historical research UI only');

test('scenario drafts persist, PMI sensitivity stays honest and frozen exports ignore later filters', async ({ page, request }) => {
  await page.goto('/planning?tab=scenarios&sku=PMP-001&region=India');
  await expect(page.getByRole('heading', { name: 'What-if sensitivity', exact: true })).toBeVisible();
  await expect(page.getByLabel('Scenario start month 1')).toHaveValue('2026-11');
  await page.getByLabel('Scenario name', { exact: true }).fill('Browser PMI minus three');
  await page.getByLabel('Scenario delta 1').fill('-3');
  await page.getByRole('link', { name: 'Accuracy', exact: true }).click();
  await page.getByRole('link', { name: 'What-if', exact: true }).click();
  await expect(page.getByLabel('Scenario name', { exact: true })).toHaveValue('Browser PMI minus three');
  await expect(page.getByLabel('Scenario delta 1')).toHaveValue('-3');
  await page.getByRole('button', { name: 'Run sensitivity scenario', exact: true }).click();
  await expect(page).toHaveURL(/scenario_id=/);
  await expect(page.getByText('Scenario status: complete', { exact: true })).toBeVisible({ timeout: 30000 });
  const id = new URL(page.url()).searchParams.get('scenario_id')!;
  const run = new URL(page.url()).searchParams.get('run_id')!;
  const table = page.getByRole('table', { name: 'Monthly baseline and scenario comparison' });
  await expect(table.locator('tbody tr')).toHaveCount(19);
  const result = await (await request.get(`/api/scenarios/${id}/result?run_id=${run}`)).json();
  expect(result.total).toBe(19); expect(result.summary.point_delta).toBe(0);
  expect(result.summary.scenario_point_units).toBe(result.summary.baseline_point_units);
  expect(result.macro.filter((row: any) => row.indicator === 'ISM_Manufacturing_PMI').every((row: any) => Math.abs(row.baseline_value - row.scenario_value - 3) < 1e-9)).toBe(true);
  await page.getByRole('button', { name: 'Remove region India', exact: true }).click();
  await expect(page.getByText('Current filters differ from this saved scenario.', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: 'Download selected scenario', exact: true }).click();
  const download = page.getByRole('link', { name: 'Download saved scenario + assumptions', exact: true });
  await expect(download).toBeVisible();
  const href = (await download.getAttribute('href'))!;
  expect(href).toContain(id); expect(href).not.toContain('sku=');
  const event = page.waitForEvent('download');
  await download.click(); await (await event).saveAs('../outputs/ui-scenario.zip');
  await page.keyboard.press('Escape');
  await expect(table.locator('tbody tr')).toHaveCount(19);
  await page.getByRole('button', { name: 'Reset deltas to baseline', exact: true }).click();
  await expect(page.getByLabel('Scenario delta 1')).toHaveValue('0');
  await page.goBack();
  expect(new URL(page.url()).searchParams.get('scenario_id')).toBe(id);
});

test('mobile scenario form enforces units and bounds without overflow', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/planning?tab=scenarios&sku=PMP-001&region=India');
  await expect(page.getByLabel('Scenario start month 1')).toHaveValue('2026-11');
  await page.getByLabel('Scenario delta 1').fill('21');
  await page.getByRole('button', { name: 'Run sensitivity scenario', exact: true }).click();
  await expect(page).not.toHaveURL(/scenario_id=/);
  expect(await page.getByLabel('Scenario delta 1').evaluate((node: HTMLInputElement) => node.validity.rangeOverflow)).toBe(true);
  await page.getByLabel('Scenario delta 1').fill('-3');
  await page.getByRole('button', { name: 'Add indicator', exact: true }).click();
  await expect(page.getByLabel('Scenario indicator 2')).toHaveValue('Auto_Production_YoY_Pct');
  await expect(page.getByText('Additive delta · percentage points', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Remove adjustment 2', exact: true }).click();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.getByRole('heading', { name: 'What-if sensitivity', exact: true }).scrollIntoViewIfNeeded();
  await page.screenshot({ path: '../outputs/ui-scenarios-mobile.png' });
});

test('scenario submission errors preserve the editable draft', async ({ page }) => {
  await page.route('**/api/scenarios', route => route.request().method() === 'POST'
    ? route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'Scenario source changed; select a current run.' }) }) : route.continue());
  await page.goto('/planning?tab=scenarios&sku=PMP-001&region=India');
  await expect(page.getByLabel('Scenario start month 1')).toHaveValue('2026-11');
  await page.getByLabel('Scenario name', { exact: true }).fill('Retained failed draft');
  await page.getByRole('button', { name: 'Run sensitivity scenario', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('Scenario source changed; select a current run.');
  await expect(page.getByLabel('Scenario name', { exact: true })).toHaveValue('Retained failed draft');
  await expect(page.getByLabel('Scenario delta 1')).toHaveValue('-3');
});
