import { expect, test } from '../fixtures';

test.describe('Login', () => {
  test('valid login shows products', { tag: '@smoke' }, async ({ page, loginPage, demoUser }) => {
    await loginPage.open();
    await loginPage.login(demoUser, process.env.DEMO_PASSWORD ?? '');
    await expect(page).toHaveURL(/inventory/);
  });
});
