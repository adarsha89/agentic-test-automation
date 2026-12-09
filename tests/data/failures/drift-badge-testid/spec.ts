import { expect, test } from './fixtures';

test('SC-1: cart badge counts one added product', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Sign in' }).click();
  await page.getByRole('button', { name: 'Add Coffee Mug to basket' }).click();
  await expect(page.getByTestId('cart-badge')).toHaveText('1');
});
