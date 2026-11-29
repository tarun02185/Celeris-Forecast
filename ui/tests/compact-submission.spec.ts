import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import { createHash } from 'node:crypto';

const routes = [
  ['/overview', 'Overview'], ['/demand?tab=explorer', 'Demand Intelligence'],
  ['/demand?tab=lifecycle', 'Demand Intelligence'], ['/demand?tab=stockouts', 'Demand Intelligence'],
  ['/demand?tab=drivers', 'Demand Intelligence'], ['/planning?tab=forecast', 'Forecast & Planning'],
  ['/planning?tab=accuracy', 'Forecast & Planning'], ['/evidence?tab=health', 'Data & Evidence'],
  ['/evidence?tab=anomalies', 'Data & Evidence'],
];
for (const width of [1440, 1024, 390]) {
  for (const [route, title] of routes) {
    test(`compact submission ${route} at ${width}`, async ({ page }) => {
      const errors: string[] = [];
      const failures: string[] = [];
      page.on('pageerror', e => errors.push(e.message));
      page.on('response', r => { if (r.url().includes('/api/') && r.status() >= 400) failures.push(r.url() + ': ' + r.status()); });
      await page.setViewportSize({ width, height: 1000 });
      await page.goto(route);
      await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
      await expect(page).toHaveURL(/run_id=/);
      await expect(page.locator('.workspace-content .panel').first()).toBeVisible({ timeout: 45000 });
      await expect(page.locator('.loading')).toHaveCount(0, { timeout: 45000 });
      await expect(page.locator('.notice.error')).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
      if (route.includes('accuracy')) {
        await expect(page.getByRole('region', { name: 'Development accuracy by model' })).toContainText('Baseline + CatBoost blend');
        await expect(page.getByRole('region', { name: 'Development accuracy by model' })).toContainText('CatBoost Tweedie 1.5');
        await expect(page.locator('.controls select').nth(1).locator('option')).toHaveText(['Compare all available', 'Recent-average baseline', 'Baseline + CatBoost blend', 'CatBoost Tweedie 1.5']);
      }
      if (route === '/overview' || route.includes('explorer')) {
        await expect(page.locator('canvas').first()).toBeVisible();
      }
      if (width === 1440 && route === '/overview') await page.screenshot({ path: '../outputs/submission-overview.png', fullPage: true });
      if (width === 390 && route.includes('accuracy')) await page.screenshot({ path: '../outputs/submission-accuracy-mobile.png', fullPage: true });
      expect(errors).toEqual([]);
      expect(failures).toEqual([]);
    });
  }
}

test('compact submission downloads the entire official CSV and filtered comparison', async ({ page, request }) => {
  await page.goto('/planning?tab=forecast&region=India');
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('link', { name: /Full submission/ }).click();
  const download = await downloadPromise;
  const path = await download.path();
  const csv = fs.readFileSync(path!);
  expect(csv.toString('utf8').trim().split('\n')).toHaveLength(58220);
  const manifest = await (await request.get('/api/run')).json();
  expect(createHash('sha256').update(csv).digest('hex')).toBe(manifest.artifacts.find((a: any) => a.artifact_kind === 'submission').sha256);
  await page.getByRole('link', { name: 'Accuracy', exact: true }).click();
  await expect(page.getByRole('region', { name: 'Development accuracy by model' })).toContainText('Baseline + CatBoost blend');
  await page.locator('.controls select').nth(1).selectOption('C_25');
  await expect(page.locator('.loading')).toHaveCount(0);
  await page.getByRole('button', { name: 'Downloads', exact: true }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await expect(page.locator('.drawer .loading')).toHaveCount(0, { timeout: 45000 });
  await expect(page.locator('.drawer .notice.error')).toHaveCount(0);
  const exported = page.waitForEvent('download');
  await page.getByRole('link', { name: /Download selected CSV/ }).click();
  expect((await exported).suggestedFilename()).toMatch(/\.zip$/);
});

test('compact submission history evidence opens and filters survive navigation', async ({ page }) => {
  await page.goto('/evidence?tab=health&region=India');
  await expect(page.locator('.loading')).toHaveCount(0, { timeout: 45000 });
  const register = page.getByRole('region', { name: 'Evidence register', exact: true });
  await expect(register).toBeVisible({ timeout: 45000 });
  await register.getByRole('button').first().click();
  await expect(page.getByRole('heading', { name: 'Original source rows' })).toBeVisible();
  await expect(page.locator('.drawer details')).not.toHaveCount(0);
  await page.getByRole('button', { name: 'Close drawer' }).click();
  await page.getByRole('link', { name: 'Demand Intelligence' }).click();
  await expect(page).toHaveURL(/region=India/);
  await expect(page.locator('canvas').first()).toBeVisible({ timeout: 45000 });
});
