import { test, expect } from '@playwright/test';

const routes = [
  '/overview', '/demand?tab=explorer', '/demand?tab=lifecycle', '/demand?tab=stockouts', '/demand?tab=drivers',
  '/planning?tab=forecast', '/planning?tab=accuracy', '/planning?tab=scenarios', '/planning?tab=procurement',
  '/evidence?tab=health', '/evidence?tab=anomalies',
];

for (const width of [1440, 1024, 1023, 390]) {
  test(`all workspace tabs render with no overflow or script errors at ${width}px`, async ({ page }) => {
    test.setTimeout(120000);
    const errors: string[] = []; page.on('pageerror', error => errors.push(error.message));
    await page.setViewportSize({ width, height: 1000 });
    for (const route of routes) {
      await page.goto(route);
      await expect(page).toHaveURL(/run_id=/);
      await expect(page.locator('.workspace-content')).toBeVisible();
      await expect(page.locator('.loading')).toHaveCount(0, { timeout: 30000 });
      await page.evaluate(() => document.fonts.ready);
      if (route === '/overview' || route.includes('explorer') || route.includes('forecast')) await expect(page.locator('.chart canvas').first()).toBeVisible();
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), route).toBe(true);
      await page.screenshot({ path: `../outputs/ui-audit/after-${width}${route.replaceAll(/[/?=]/g, '-')}.png`, fullPage: true });
    }
    expect(errors).toEqual([]);
  });
}
