import { test, expect } from '@playwright/test';

test('keyboard panel exports restore focus after closing Downloads', async ({ page }) => {
  for (const [url, name] of [
    ['/planning?tab=forecast&events=show', 'Export event calendar evidence'],
    ['/planning?tab=accuracy&intervals=show', 'Export interval metrics'],
    ['/planning?tab=forecast', 'Export reconciled totals'],
  ]) {
    await page.goto(url);
    const opener = page.getByRole('button', { name, exact: true });
    await expect(opener).toBeVisible({ timeout: 15000 });
    await opener.focus();
    await page.keyboard.press('Enter');
    await expect(page.getByRole('dialog')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(opener).toBeFocused();
  }
});

test('drawer focus stays contained and returns to its original evidence control', async ({ page }) => {
  await page.goto('/planning?tab=forecast&events=show');
  const opener = page.getByRole('button', { name: 'Export event calendar evidence', exact: true });
  await expect(opener).toBeVisible();
  await opener.focus(); await page.keyboard.press('Enter');
  const dialog = page.getByRole('dialog');
  await expect(dialog).toBeVisible();
  for (let index = 0; index < 8; index++) {
    await page.keyboard.press(index < 4 ? 'Shift+Tab' : 'Tab');
    expect(await dialog.evaluate(element => element.contains(document.activeElement))).toBe(true);
  }
  await page.keyboard.press('Escape');
  await expect(opener).toBeFocused();
});

test('initial run pinning retains dedicated evidence pages in deep links', async ({ page }) => {
  await page.goto('/planning?tab=forecast&events=show&event_page=1&reconciliation_page=1');
  await expect(page).toHaveURL(/run_id=/);
  await expect(page).toHaveURL(/event_page=1/);
  await expect(page).toHaveURL(/reconciliation_page=1/);
  await expect(page.getByRole('table', { name: 'Forecast event calendar', exact: true }).locator('tbody tr')).toHaveCount(5);
  await page.goto('/planning?tab=accuracy&intervals=show&interval_page=1');
  await expect(page).toHaveURL(/run_id=/);
  await expect(page).toHaveURL(/interval_page=1/);
  await expect(page).toHaveURL(/interval_comparison_id=/);
});

test('rail breakpoint, tablet touch controls, reduced motion and skip link remain usable', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  for (const width of [1440, 1366, 1024, 1023, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/planning?tab=forecast&events=show&region=India');
    await expect(page.getByRole('table', { name: 'Forecast event calendar', exact: true })).toBeVisible();
    await expect(page.locator('.rail')).toBeVisible({ visible: width >= 1024 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    if (width < 1024) {
      for (const control of [page.getByRole('button', { name: 'Open navigation', exact: true }),
        page.getByRole('button', { name: 'Remove region India', exact: true }), page.getByLabel('Event forecast population')]) {
        expect((await control.boundingBox())!.height).toBeGreaterThanOrEqual(44);
      }
      await page.getByRole('button', { name: 'Open navigation', exact: true }).click();
      await expect(page.getByRole('dialog')).toBeVisible();
      expect(await page.getByRole('dialog').evaluate(element => getComputedStyle(element).animationName)).toBe('none');
      await page.keyboard.press('Escape');
      await expect(page.getByRole('button', { name: 'Open navigation', exact: true })).toBeFocused();
    }
    if ([1440, 1023, 390].includes(width)) await page.screenshot({ path: `../outputs/ui-accessibility-${width}.png` });
  }
  await page.goto('/overview');
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Skip to workspace', exact: true })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('#workspace')).toBeFocused();
});
