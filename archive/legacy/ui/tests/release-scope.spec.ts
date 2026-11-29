import { test, expect } from '@playwright/test';

const run = '20261129T043541205395Z_433b6a61';
for (const width of [1440, 1024, 1023, 390]) {
  for (const removed of ['scenarios', 'procurement']) {
    test(`legacy ${removed} preserves scope and opens Forecast at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 1000 });
      const researchRequests: string[] = [];
      const errors: string[] = [];
      page.on('request', request => { if (/\/api\/(scenarios|procurement)/.test(request.url())) researchRequests.push(request.url()); });
      page.on('pageerror', error => errors.push(error.message));
      await page.goto(`/planning?tab=${removed}&run_id=${run}&sku=PMP-001&region=India&scenario_id=old&procurement_review_id=old`);
      await expect(page).toHaveURL(/tab=forecast/);
      await expect(page).not.toHaveURL(/scenario_id|procurement_review_id/);
      const url = new URL(page.url());
      expect(url.searchParams.get('run_id')).toBe(run);
      expect(url.searchParams.get('sku')).toBe('PMP-001');
      expect(url.searchParams.get('region')).toBe('India');
      await expect(page.getByRole('navigation', { name: 'Workspace tabs' }).getByRole('link')).toHaveText(['Forecast', 'Accuracy']);
      await expect(page.getByText('What-if and Procurement are not included in this release. Showing Forecast.')).toBeVisible();
      await expect(page.getByRole('heading', { name: 'Forecast detail', exact: true })).toBeVisible();
      await page.getByRole('button', { name: 'Dismiss notice' }).click();
      await page.getByRole('link', { name: 'Accuracy', exact: true }).click();
      await expect(page.getByRole('heading', { name: 'Development accuracy', exact: true })).toBeVisible();
      await page.goBack(); await expect(page).toHaveURL(/tab=forecast/);
      await page.goForward(); await expect(page).toHaveURL(/tab=accuracy/);
      await page.reload();
      await expect(page.getByRole('button', { name: 'Dismiss notice' })).toHaveCount(0);
      await expect(page.getByRole('link', { name: /^(What-if|Procurement)$/ })).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
      expect(researchRequests).toEqual([]);
      expect(errors).toEqual([]);
    });
  }
}

test('remembered removed tab normalizes once and downloads retain the full submission', async ({ page, request }) => {
  await page.addInitScript(() => sessionStorage.setItem('celeris-tab-/planning', 'procurement'));
  await page.goto(`/planning?run_id=${run}&region=India`);
  await expect(page).toHaveURL(/tab=forecast/);
  await expect(page.getByRole('button', { name: 'Dismiss notice' })).toBeVisible();
  await page.getByRole('button', { name: 'Downloads', exact: true }).click();
  await expect(page.getByRole('heading', { name: /Scenario|Procurement/ })).toHaveCount(0);
  const download = page.getByRole('link', { name: 'Download full submission', exact: true });
  await expect(download).toBeVisible();
  const response = await request.get((await download.getAttribute('href'))!);
  expect(response.ok()).toBe(true);
  expect((await response.text()).trim().split('\n')).toHaveLength(58220);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('button', { name: 'Downloads', exact: true })).toBeFocused();
});
