import { expect, test } from './fixtures';

test('SC-1: Correct credentials show Products page', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();
  await expect(page).toHaveURL(/\/products/);
  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();
});
