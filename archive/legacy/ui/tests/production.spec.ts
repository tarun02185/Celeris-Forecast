import { test, expect } from '@playwright/test';

test.setTimeout(90000);

test('approved production identity, complete export and development-only evidence agree', async ({ page, request }) => {
  const catalogue = await (await request.get('/api/runs')).json();
  const selected = catalogue.runs.find((run: any) => run.production_refit);
  test.skip(!selected, 'No approved production artifact in this workspace');
  const run = selected.run_id;
  const accuracyRequests: string[] = [];
  page.on('request', request => {
    if (request.url().includes('/api/accuracy?')) accuracyRequests.push(request.url());
  });
  await page.goto(`/overview?run_id=${run}`);
  await expect(page.getByRole('heading', { name: 'An approved production refit', exact: true })).toBeVisible();
  await expect(page.getByText('Units · TW15_PRODUCTION saved point forecast', { exact: true })).toBeVisible();
  await expect(page.getByText('Tweedie 1.5 · See saved experiments in Accuracy', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Retry accuracy', exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'Show data table', exact: true }).click();
  await expect(page.getByRole('columnheader', { name: 'TW15_PRODUCTION point', exact: true })).toBeVisible();
  expect(accuracyRequests).toEqual([]);
  await page.goto(`/planning?run_id=${run}&tab=forecast&region=India`);
  await expect(page.getByText('TW15_PRODUCTION production refit point forecast.', { exact: true })).toBeVisible();
  const href = await page.getByRole('link', { name: /Full submission/ }).getAttribute('href');
  const csv = await (await request.get(href!)).text();
  expect(csv.trim().split('\n')).toHaveLength(58220);
  expect(csv.split('\n')[0].trim()).toBe('Date,SKU_ID,Region,Units_Sold_Forecast');
  await page.goto(`/planning?run_id=${run}&tab=accuracy`);
  await expect(page.getByText('Saved forecast: TW15_PRODUCTION.', { exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Frozen final evaluation', exact: true })).toHaveCount(0);
  const final = await (await request.get(`/api/final-evaluation?run_id=${run}`)).json();
  expect(final.status).toBe('unavailable');
  expect((await (await request.get('/api/runs')).json()).active_run_id).toBe(catalogue.active_run_id);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/overview?run_id=${run}`);
  await expect(page.getByRole('heading', { name: 'An approved production refit' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('fresh workspace follows its explicit default and legacy planning links stay read-only', async ({ page, request }) => {
  const active = await (await request.get('/api/run')).json();
  await page.goto('/overview');
  await expect(page).toHaveURL(new RegExp(`run_id=${active.run_id}`));
  const model = active.selected_model || active.config.baseline;
  await expect(page.getByText(`Units · ${model} saved point forecast`, { exact: true })).toBeVisible();
  await page.goto(`/planning?run_id=${active.run_id}&tab=procurement`);
  await expect(page).toHaveURL(/tab=forecast/);
  await expect(page.getByRole('tab', { name: 'Procurement', exact: true })).toHaveCount(0);
  await expect(page.getByRole('tab', { name: 'What-if', exact: true })).toHaveCount(0);
  expect((await (await request.get('/api/run')).json()).run_id).toBe(active.run_id);
});
