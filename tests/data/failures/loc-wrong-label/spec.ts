import { expect, test } from './fixtures';

test('SC-1: valid login shows the Products page', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('User name').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();
  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();
});
