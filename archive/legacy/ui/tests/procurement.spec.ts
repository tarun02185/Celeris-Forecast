import { test, expect } from '@playwright/test';

// Opt-in against an archived research UI, not the current release.
test.skip(process.env.CELERIS_RESEARCH_UI !== '1', 'Historical research UI only');

test('procurement preserves unknowns, explicit inventory assumptions and frozen review downloads', async ({ page, request }) => {
  await page.goto('/planning?tab=procurement&sku=PMP-001&region=India');
  await expect(page.getByLabel('First decision month')).toHaveValue('2026-11');
  await page.getByRole('button', { name: 'Save readiness review', exact: true }).click();
  await expect(page.getByRole('table', { name: 'Procurement readiness by series' })).toContainText('on hand, backlog, lead time months, review period months, lot size, receipts');
  await page.getByLabel('Inventory assumption source').fill('Browser entered fixture assumptions');
  await page.getByLabel('Beginning on-hand units').fill('0');
  await page.getByLabel('Beginning backlog units').fill('0');
  await page.getByLabel('Lead time in months').fill('0');
  await page.getByLabel('Review every N months').fill('1');
  await page.getByLabel('Order lot size in units').fill('10');
  await page.getByLabel('I have entered all existing scheduled receipts', { exact: false }).check();
  await page.getByRole('link', { name: 'Accuracy', exact: true }).click();
  await page.getByRole('link', { name: 'Procurement', exact: true }).click();
  await expect(page.getByLabel('Beginning on-hand units')).toHaveValue('0');
  const previous = new URL(page.url()).searchParams.get('procurement_review_id');
  await page.getByRole('button', { name: 'Save readiness review', exact: true }).click();
  await expect.poll(() => new URL(page.url()).searchParams.get('procurement_review_id')).not.toBe(previous);
  const id = new URL(page.url()).searchParams.get('procurement_review_id')!;
  const run = new URL(page.url()).searchParams.get('run_id')!;
  const report = await (await request.get(`/api/procurement/reviews/${id}?run_id=${run}`)).json();
  expect(report.summary.input_calendar_ready_series).toBe(1);
  expect(report.planning_available).toBe(false);
  expect(report.windows).toHaveLength(19);
  expect(report.windows.every((row: any) => row.net_order === null && row.gross_p90 === null)).toBe(true);
  await expect(page.getByRole('table', { name: 'Saved procurement readiness reviews' })).toContainText('Procurement readiness');
  await page.getByRole('button', { name: 'Remove region India', exact: true }).click();
  await expect(page.getByText('Current filters differ from this saved review.', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: 'Download saved readiness', exact: true }).click();
  const link = page.getByRole('link', { name: 'Download readiness + assumptions', exact: true });
  await expect(link).toBeVisible();
  const download = page.waitForEvent('download'); await link.click();
  await (await download).saveAs('../outputs/ui-procurement-review.json');
  await page.keyboard.press('Escape');
  await page.goBack();
  expect(new URL(page.url()).searchParams.get('procurement_review_id')).toBe(id);
});

test('mobile procurement flags window horizon and retains receipt assumptions', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/planning?tab=procurement&sku=PMP-001&region=India');
  await expect(page.getByLabel('First decision month')).toHaveValue('2026-11');
  await page.getByLabel('Inventory assumption source').fill('Illustrative policy entered for browser validation');
  await page.getByLabel('Lead time in months').fill('2');
  await page.getByLabel('Review every N months').fill('3');
  await page.getByLabel('I have entered all existing scheduled receipts', { exact: false }).check();
  await page.getByRole('button', { name: 'Add existing receipt', exact: true }).click();
  await page.getByLabel('Receipt month 1').fill('2028-06');
  await page.getByLabel('Receipt units 1').fill('15');
  await page.getByRole('button', { name: 'Save readiness review', exact: true }).click();
  await expect(page.getByRole('table', { name: 'Procurement readiness by series' })).toBeVisible();
  await page.getByText('Protection-window calendar checks', { exact: true }).click();
  await expect(page.getByRole('table', { name: 'Procurement protection windows' })).toContainText('2028-06');
  await page.getByText('Saved inventory assumptions and receipts', { exact: true }).click();
  await expect(page.getByRole('table', { name: 'Saved existing receipts' })).toContainText('Beyond forecast horizon');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.getByRole('heading', { name: 'Saved readiness review', exact: true }).scrollIntoViewIfNeeded();
  await page.screenshot({ path: '../outputs/ui-procurement-mobile.png' });
});

test('procurement validates inputs and preserves drafts on save failures', async ({ page }) => {
  await page.route('**/api/procurement/reviews', route => route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'Forecast source integrity failure' }) }));
  await page.goto('/planning?tab=procurement&sku=PMP-001&region=India');
  await expect(page.getByLabel('First decision month')).toHaveValue('2026-11');
  await page.getByLabel('Order lot size in units').fill('0');
  await page.getByRole('button', { name: 'Save readiness review', exact: true }).click();
  expect(await page.getByLabel('Order lot size in units').evaluate((node: HTMLInputElement) => node.validity.rangeUnderflow)).toBe(true);
  await page.getByLabel('Order lot size in units').fill('1');
  await page.getByRole('button', { name: 'Save readiness review', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('Enter an assumption source');
  await page.getByLabel('Inventory assumption source').fill('Retain this draft');
  await page.getByRole('button', { name: 'Save readiness review', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('Forecast source integrity failure');
  await expect(page.getByLabel('Inventory assumption source')).toHaveValue('Retain this draft');
});
