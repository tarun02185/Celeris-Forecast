import { test, expect } from '@playwright/test';
import { observationCounts } from '../src/observations';
import { timelineWindow } from '../src/timeline';

test('coverage partitions observed zeros without double counting and history ends at cutoff', () => {
  const { total, counts } = observationCounts({ calendar_rows: 100, state_observed_rows: 91, state_observed_zero_rows: 5, row_missing_rows: 4, observed_rows: 96 });
  expect(total).toBe(100); expect(counts.reduce((sum, item) => sum + item.count, 0)).toBe(100);
  expect(counts.find(item => item.state === 'row_missing')?.count).toBe(4);
  expect(observationCounts({}).total).toBe(0);
  const data = { timeline: { history_start: '2020-01', history_end: '2026-10', forecast_end: '2028-05' }, history: [], forecast: [] };
  expect(timelineWindow(data, new URLSearchParams(), true).end).toBe('2026-10');
  expect(timelineWindow(data, new URLSearchParams(), false).end).toBe('2028-05');
});

for (const width of [1440, 1024, 1023, 390]) {
  test(`historical proportions, separate request scale and range are clear at ${width}px`, async ({ page, request }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/demand?tab=explorer&start_month=2026-09&end_month=2027-03');
    await expect(page.locator('.chart-split canvas')).toHaveCount(1);
    await expect(page.getByText('Showing Sep 2026 – Oct 2026', { exact: false })).toBeVisible();
    await expect(page.getByText('The lower plot uses its own scale', { exact: false })).toBeVisible();
    const strip = page.getByRole('list', { name: 'Observation state proportions by month' });
    await expect(strip.getByRole('listitem')).toHaveCount(2);
    const params = new URLSearchParams({ run_id: new URL(page.url()).searchParams.get('run_id')! });
    const data = await (await request.get('/api/overview?' + params)).json();
    const row = data.history.at(-1);
    await expect(strip.getByRole('listitem').last()).toHaveAttribute('aria-label', new RegExp(`Row missing: ${row.row_missing_rows}`));
    const segments = strip.getByRole('listitem').last().locator('.state-segment');
    expect(await segments.count()).toBeGreaterThan(1);
    const missing = await strip.getByRole('listitem').last().locator('.state-row_missing').evaluate(node => parseFloat((node as HTMLElement).style.height));
    expect(missing).toBeCloseTo(row.row_missing_rows / row.calendar_rows * 100, 4);
    await page.getByText('Monthly state counts and request coverage', { exact: true }).click();
    await expect(page.getByRole('table', { name: 'Monthly observation coverage' }).locator('tbody tr')).toHaveCount(2);
    await page.getByRole('button', { name: 'Show data table', exact: true }).click();
    const table = page.getByRole('table', { name: 'Monthly history and forecast' });
    await expect(table).toContainText('Rows with requests');
    await expect(table.locator('tbody tr')).toHaveCount(2);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await page.getByRole('button', { name: 'Reset range', exact: true }).click();
    await expect(page.getByLabel('Timeline end month')).toHaveValue('2026-10');
  });
}

test('sparse chart retains zero, unknown requests and a visible single point', async ({ page }) => {
  await page.route('**/api/overview?*', async route => {
    const response = await route.fetch(); const data = await response.json();
    data.history = [{ month: '2026-10', actual_shipments: 0, known_requested: null, calendar_rows: 1, request_rows: 0, state_observed_zero_rows: 1 }];
    await route.fulfill({ json: data });
  });
  await page.goto('/demand?start_month=2026-10&end_month=2026-10');
  await expect(page.locator('.chart-split canvas')).toHaveCount(1);
  await page.getByRole('button', { name: 'Show data table', exact: true }).click();
  const cells = page.getByRole('table', { name: 'Monthly history and forecast' }).locator('tbody tr td');
  await expect(cells.nth(2)).toHaveText('0'); await expect(cells.nth(3)).toHaveText('—');
  await expect(page.getByRole('listitem', { name: /Oct 2026:.*Observed zero shipments: 1/ })).toBeVisible();
});

test('mobile flagged-month table provides touch and keyboard evidence access', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/demand?start_month=2023-01&end_month=2023-03');
  await page.getByText('Monthly flagged counts and evidence', { exact: true }).click();
  const table = page.getByRole('table', { name: 'Monthly quality flags' });
  await expect(table.locator('tbody tr')).toHaveCount(3);
  const opener = table.getByRole('button', { name: 'Open evidence for Jan 2023', exact: true });
  await opener.focus(); await page.keyboard.press('Enter');
  await expect(page.getByRole('dialog')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Original source rows', exact: true })).toBeVisible();
  await page.keyboard.press('Escape'); await expect(opener).toBeFocused();
});
