import { test, expect } from '@playwright/test';

const reviewed = '20261129T043541205395Z_433b6a61';

test('catalogue exposes frozen B2 and old runs without changing the active default', async ({ page, request }) => {
  const active = await (await request.get('/api/run')).json();
  const catalogue = await (await request.get('/api/runs')).json();
  expect(catalogue.runs.find((row: { run_id: string }) => row.run_id === reviewed)).toMatchObject({ selected_model: 'B2', frozen_point: true, catalogue_correction: true, active: false });
  await page.goto('/planning?tab=accuracy&region=India&model=B1&final_page=2');
  await expect(page).toHaveURL(new RegExp(active.run_id));
  await page.locator('.run-picker summary').click();
  await page.getByLabel('Available saved runs').selectOption(reviewed);
  // Choosing an option previews it; only the explicit open action navigates.
  await expect(page).toHaveURL(new RegExp(active.run_id));
  await expect(page.locator('.run-choice')).toContainText('B2 · Frozen point');
  await page.getByRole('button', { name: 'Open saved run', exact: true }).click();
  await expect(page).toHaveURL(new RegExp(reviewed));
  await expect(page.locator('.run-picker')).not.toHaveAttribute('open', '');
  await expect(page.locator('.run-picker summary')).toBeFocused();
  await expect(page.locator('.header-actions .badge')).toHaveText('B2 · Frozen point');
  await expect(page.getByText('Saved forecast: B2.', { exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Frozen final evaluation', exact: true })).toBeVisible();
  expect(new URL(page.url()).searchParams.get('region')).toBe('India');
  expect(new URL(page.url()).searchParams.get('model')).toBe('B1');
  await expect(page).not.toHaveURL(/final_page=/);
  await page.goBack(); await expect(page).toHaveURL(new RegExp(active.run_id));
  await page.goForward(); await expect(page).toHaveURL(new RegExp(reviewed));
  expect((await (await request.get('/api/run')).json()).run_id).toBe(active.run_id);
});

test('mobile run status, failure recovery and explicit active reset', async ({ page, request }) => {
  const active = await (await request.get('/api/run')).json();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/overview?run_id=${reviewed}&sku=PMP-001`);
  await expect(page.locator('.mobile-run-label')).toHaveText('B2 · Frozen point');
  await page.locator('.run-picker summary').click();
  const bounds = await page.locator('.run-picker .popover-content').boundingBox();
  expect(bounds!.x).toBeGreaterThanOrEqual(0); expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(390);
  await page.getByLabel('Saved run ID').fill('not-a-run');
  await page.getByRole('button', { name: 'Open saved run', exact: true }).click();
  await expect(page.getByRole('alert')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Downloads', exact: true })).toBeDisabled();
  await page.locator('.run-picker summary').click();
  await page.getByRole('button', { name: 'Reload active run', exact: true }).click();
  await expect(page).toHaveURL(new RegExp(active.run_id));
  expect(new URL(page.url()).searchParams.get('sku')).toBe('PMP-001');
  await expect(page.locator('.mobile-run-label')).toContainText(active.selected_model || active.config.baseline);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('run list failure leaves manual selection and retry usable', async ({ page }) => {
  let fail = true;
  await page.route('**/api/runs', route => fail ? route.fulfill({ status: 503, json: { detail: 'Temporarily unavailable' } }) : route.continue());
  await page.goto('/overview');
  await page.locator('.run-picker summary').click();
  await expect(page.getByText('Saved runs could not load.', { exact: false })).toBeVisible();
  await expect(page.getByLabel('Saved run ID')).toBeEditable();
  fail = false; await page.getByRole('button', { name: 'Retry list', exact: true }).click();
  await expect(page.getByLabel('Available saved runs')).toBeVisible();
});

test('a late run catalogue does not steal focus from manual entry', async ({ page }) => {
  let release!: () => void;
  const ready = new Promise<void>(resolve => { release = resolve; });
  await page.route('**/api/runs', async route => { await ready; await route.continue(); });
  await page.goto('/overview');
  await page.locator('.run-picker summary').click();
  const input = page.getByLabel('Saved run ID');
  await expect(input).toBeFocused();
  await input.fill(reviewed);
  release();
  await expect(page.getByLabel('Available saved runs', { exact: true })).toBeVisible();
  await expect(input).toBeFocused();
  await expect(input).toHaveValue(reviewed);
  await page.keyboard.press('Escape');
  await expect(page.locator('.run-picker summary')).toBeFocused();
});

test('initial active pin preserves a typed draft and later navigation synchronizes it', async ({ page, request }) => {
  const active = await (await request.get('/api/run')).json();
  let release!: () => void;
  const ready = new Promise<void>(resolve => { release = resolve; });
  await page.route(/\/api\/run(?:\?|$)/, async route => {
    if (!new URL(route.request().url()).searchParams.has('run_id')) await ready;
    await route.continue();
  });
  await page.goto('/overview');
  await page.locator('.run-picker summary').click();
  const input = page.getByLabel('Saved run ID');
  await input.fill(reviewed);
  release();
  await expect(page).toHaveURL(new RegExp(active.run_id));
  await expect(input).toHaveValue(reviewed);
  await page.getByRole('button', { name: 'Open saved run', exact: true }).click();
  await expect(page).toHaveURL(new RegExp(reviewed));
  await page.goBack();
  await expect(page).toHaveURL(new RegExp(active.run_id));
  await page.locator('.run-picker summary').click();
  await expect(input).toHaveValue(active.run_id);
  expect((await (await request.get('/api/run')).json()).run_id).toBe(active.run_id);
});
