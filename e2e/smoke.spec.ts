import { expect, test } from './fixtures';

test('standard user adds to cart and logs out', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();

  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible(); // web-first: auto-waits
  await expect(page.getByRole('status')).toHaveText('Welcome, standard_user! You are logged in.');
  await page.getByRole('button', { name: 'Add Coffee Mug to cart' }).click();
  await expect(page.getByTestId('cart-badge')).toHaveText('1');

  await page.getByRole('button', { name: 'Log out' }).click();
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.getByRole('status')).toHaveText('You have been logged out.');
});

test('locked out user sees error', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('locked_out_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();
  await expect(page.getByRole('alert')).toHaveText(
    'Epic sadface: Sorry, this user has been locked out.',
  );
});
