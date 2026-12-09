import { expect, test } from './fixtures';

test('SC-1: tax on a 9.99 order is 0.80', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();
  await page.getByRole('button', { name: 'Add Coffee Mug to cart' }).click();
  await page.getByTestId('cart-link').click();
  await page.getByRole('link', { name: 'Checkout' }).click();
  await page.getByLabel('First Name').fill('Ada');
  await page.getByLabel('Last Name').fill('Lovelace');
  await page.getByLabel('Postal Code').fill('10115');
  await page.getByRole('button', { name: 'Continue' }).click();
  await expect(page.getByTestId('tax')).toHaveText('$0.80');
  await expect(page.getByTestId('total')).toHaveText('$10.79');
});
