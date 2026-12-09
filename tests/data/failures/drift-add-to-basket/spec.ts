import { expect, test } from './fixtures';

test('SC-1: add a product to the cart', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Sign in' }).click();
  await page.getByRole('button', { name: 'Add Coffee Mug to cart' }).click();
  await expect(page.getByRole('button', { name: 'Remove Coffee Mug from cart' })).toBeVisible();
});
