import { test, expect } from '@playwright/test';

for (const width of [1440, 1024, 1023, 390]) {
  test(`filters dismiss, retain selections and fit at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/overview');
    await expect(page).toHaveURL(/run_id=/);
    if (width < 1024) await page.getByRole('button', { name: 'Filters', exact: true }).click();
    const scope = width < 1024 ? page.getByRole('dialog') : page.locator('.desktop-filters');
    const family = scope.locator('.facet').nth(0), region = scope.locator('.facet').nth(2);
    await family.locator('summary').focus(); await page.keyboard.press('ArrowDown');
    await expect(family.getByLabel('Search family')).toBeFocused();
    const choices = family.getByRole('checkbox');
    await expect(choices.first()).toBeVisible();
    await choices.nth(0).check(); await choices.nth(1).check();
    await expect(family.locator('summary')).toContainText('2 selected');
    const selected = new URL(page.url()).searchParams.getAll('family');
    expect(selected).toHaveLength(2);
    await page.keyboard.press('Escape');
    await expect(family).not.toHaveAttribute('open', '');
    await expect(family.locator('summary')).toBeFocused();
    if (width < 1024) await expect(page.getByRole('dialog')).toBeVisible();
    await family.locator('summary').click();
    await expect(family.getByRole('checkbox', { checked: true })).toHaveCount(2);
    await region.locator('summary').click();
    await expect(family).not.toHaveAttribute('open', '');
    await expect(region).toHaveAttribute('open', '');
    const bounds = await region.locator('.popover-content').boundingBox();
    expect(bounds!.x).toBeGreaterThanOrEqual(0); expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(width);
    await (width < 1024 ? scope.getByRole('heading') : page.locator('h1')).click();
    await expect(region).not.toHaveAttribute('open', '');
    expect(new URL(page.url()).searchParams.getAll('family')).toEqual(selected);
    await family.locator('summary').click();
    await family.getByLabel('Search family').fill('no-such-value');
    await expect(family.getByRole('status')).toHaveText('No values match your search.');
    await page.keyboard.press('Escape');
    if (width < 1024) { await page.keyboard.press('Escape'); await expect(page.getByRole('button', { name: 'Filters', exact: true })).toBeFocused(); }
    await page.goBack();
    expect(new URL(page.url()).searchParams.getAll('family')).toHaveLength(1);
    await page.goForward();
    expect(new URL(page.url()).searchParams.getAll('family')).toEqual(selected);
  });
}

test('run picker shares dismissal and Tab leaves a filter without trapping focus', async ({ page }) => {
  await page.goto('/overview');
  await expect(page.getByLabel('Available saved runs', { exact: true })).toBeAttached();
  const family = page.locator('.desktop-filters .facet').first();
  await family.locator('summary').click();
  await page.locator('.run-picker summary').click();
  await expect(family).not.toHaveAttribute('open', '');
  await expect(page.getByLabel('Available saved runs', { exact: true })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.locator('.run-picker summary')).toBeFocused();
  await page.locator('.run-picker summary').click(); await page.locator('h1').click();
  await expect(page.locator('.run-picker')).not.toHaveAttribute('open', '');
  await family.locator('summary').click();
  await family.getByRole('button', { name: 'Clear family', exact: true }).focus();
  await page.keyboard.press('Tab');
  await expect(family).not.toHaveAttribute('open', '');
  await expect(page.locator('.desktop-filters .facet').nth(1).locator('summary')).toBeFocused();
});
