import { expect, test } from './fixtures';

test('SC-1: locked out user cannot log in', async ({ page, demoPassword }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('locked_out_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();
  await expect(page.getByRole('alert')).toHaveText(
    'Epic sadface: Sorry, this user has been locked out.',
  );
});
