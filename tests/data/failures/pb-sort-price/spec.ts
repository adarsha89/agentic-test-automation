import { expect, test } from './fixtures';

test('SC-1: sort by price low to high', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();
  await page.getByLabel('Sort by').selectOption('Price (low to high)');
  await page.getByRole('button', { name: 'Apply sort' }).click();
  await expect(
    page.getByRole('region', { name: 'Product list' }).getByRole('heading'),
  ).toHaveText(['Coffee Mug', 'Sticker Pack', 'Baseball Cap', 'Classic T-Shirt', 'Water Bottle', 'Zip Hoodie']);
});
