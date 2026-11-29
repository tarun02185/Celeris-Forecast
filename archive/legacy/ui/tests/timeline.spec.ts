import { test, expect } from '@playwright/test';
import { timelineWindow } from '../src/timeline';

test('calendar windows preserve gaps, measured zero, boundaries and invalid ranges', () => {
  const overview = { timeline: { history_start: '2020-01', history_end: '2022-12', forecast_end: '2024-07' },
    history: [{ month: '2022-10-01', actual_shipments: 0 }, { month: '2022-12-01', actual_shipments: 7 }],
    forecast: [{ month: '2023-01-01', baseline_point: 9 }] };
  const recent = timelineWindow(overview, new URLSearchParams());
  expect(recent.start).toBe('2021-01');
  expect(recent.rows).toHaveLength(43);
  const selected = timelineWindow(overview, new URLSearchParams('start_month=2022-10&end_month=2023-01'));
  expect(selected.rows.map(row => row.month)).toEqual(['2022-10', '2022-11', '2022-12', '2023-01']);
  expect(selected.rows[0].actual_shipments).toBe(0);
  expect(selected.rows[1].actual_shipments).toBeUndefined();
  expect(selected.rows[1].has_saved_row).toBe(false);
  expect(selected.rows[3].part).toBe('Forecast');
  expect(selected.forecastStart).toBe('2023-01');
  expect(timelineWindow(overview, new URLSearchParams('start_month=2023-02&end_month=2023-03'), true).rows).toEqual([]);
  for (const query of ['start_month=2022-13&end_month=2023-01', 'start_month=2023-01', 'start_month=2023-01&end_month=2022-01', 'start_month=0000-01&end_month=2023-01']) {
    const invalid = timelineWindow(overview, new URLSearchParams(query));
    expect(invalid.error).toBeTruthy(); expect(invalid.rows).toEqual([]);
  }
  expect(timelineWindow(overview, new URLSearchParams('start_month=0001-01&end_month=9999-12')).rows).toHaveLength(55);
});

test('inclusive date window persists across workspaces, drawers and browser history', async ({ page }) => {
  await page.goto('/overview?sku=PMP-001&region=India');
  await page.getByLabel('Timeline start month').fill('2027-01');
  await page.getByLabel('Timeline end month').fill('2027-03');
  await page.getByRole('button', { name: 'Apply range', exact: true }).click();
  await page.getByRole('button', { name: 'Show data table', exact: true }).click();
  const table = page.getByRole('table', { name: 'Monthly history and forecast' });
  await expect(table.locator('tbody tr')).toHaveCount(3);
  await expect(table).toContainText('Jan 2027'); await expect(table).toContainText('Mar 2027');
  const run = new URL(page.url()).searchParams.get('run_id');
  await page.getByRole('link', { name: 'Demand Intelligence', exact: true }).click();
  await expect(page.getByText('No saved timeline data intersects this range and selection. Choose another range or reset it.', { exact: true })).toBeVisible();
  await expect(page.getByLabel('Timeline start month')).toHaveValue('2027-01');
  await expect(page.getByRole('list', { name: 'Observation state proportions by month' }).getByRole('listitem')).toHaveCount(0);
  await page.getByRole('link', { name: 'Forecast & Planning', exact: true }).click();
  await page.getByRole('button', { name: 'Show data table', exact: true }).click();
  await expect(table.locator('tbody tr')).toHaveCount(3);
  await page.getByRole('button', { name: 'Downloads', exact: true }).click();
  await expect(page.getByText('The timeline viewport does not restrict downloads.', { exact: false })).toBeVisible();
  const href = await page.getByRole('link', { name: 'Download selected CSV + metadata', exact: true }).getAttribute('href');
  expect(href).not.toContain('start_month'); expect(href).toContain('sku=PMP-001');
  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: 'Reset range', exact: true }).click();
  await expect(page).not.toHaveURL(/start_month=/);
  await page.goBack(); await expect(page.getByLabel('Timeline start month')).toHaveValue('2027-01');
  await page.goForward(); await expect(page).not.toHaveURL(/start_month=/);
  expect(new URL(page.url()).searchParams.get('run_id')).toBe(run);
});

test('invalid and disjoint ranges remain explicit and can be recovered on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/overview?start_month=2027-03&end_month=2027-01');
  await expect(page.getByRole('alert')).toContainText('Start month must be on or before end month.');
  await expect(page.locator('.chart canvas')).toHaveCount(0);
  await page.getByLabel('Timeline start month').fill('2030-01');
  await page.getByLabel('Timeline end month').fill('2030-02');
  await page.getByRole('button', { name: 'Apply range', exact: true }).click();
  await expect(page.getByText('No saved timeline data intersects this range and selection.', { exact: false })).toBeVisible();
  await expect(page.getByLabel('Timeline start month')).toHaveValue('2030-01');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.getByRole('button', { name: 'Reset range', exact: true }).click();
  await expect(page.locator('.chart canvas')).toHaveCount(1);
  await page.screenshot({ path: '../outputs/ui-timeline-mobile.png' });
  await page.getByLabel('Timeline start month').fill('2028-02');
  await page.getByLabel('Timeline end month').fill('2028-01');
  await page.getByRole('button', { name: 'Apply range', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('Start month must be on or before end month.');
  await expect(page).not.toHaveURL(/start_month=/);
});

test('historical strip and flagged months use the inclusive range and reset restores full history', async ({ page }) => {
  await page.goto('/demand?history=full&start_month=2023-01&end_month=2023-03');
  await page.getByRole('button', { name: 'Show data table', exact: true }).click();
  await expect(page.getByRole('table', { name: 'Monthly history and forecast' }).locator('tbody tr')).toHaveCount(3);
  const strip = page.getByRole('list', { name: 'Observation state proportions by month' });
  await expect(strip.getByRole('listitem')).toHaveCount(3);
  await expect(strip.getByRole('listitem').first()).toHaveAttribute('aria-label', /Jan 2023/); await expect(strip.getByRole('listitem').last()).toHaveAttribute('aria-label', /Mar 2023/);
  await expect(page.getByText('Flagged-month viewport: Jan 2023 – Mar 2023.', { exact: false })).toBeVisible();
  const flags = page.locator('.flag-month');
  for (const label of await flags.evaluateAll(nodes => nodes.map(node => node.getAttribute('aria-label')))) expect(label).toMatch(/^(Jan|Feb|Mar) 2023:/);
  await page.getByRole('button', { name: 'Reset range', exact: true }).click();
  await expect(page.getByRole('checkbox', { name: 'Full history', exact: true })).toBeChecked();
  await expect(page.getByLabel('Timeline start month')).toHaveValue('2019-01');
  await expect(strip.getByRole('listitem')).toHaveCount(94);
});
