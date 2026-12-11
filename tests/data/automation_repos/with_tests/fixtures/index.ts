import { test as base } from '@playwright/test';
import { LoginPage } from '../pages/login.page';

export const test = base.extend<{ loginPage: LoginPage; demoUser: string }>({
  loginPage: async ({ page }, use) => {
    await use(new LoginPage(page));
  },
  demoUser: ['standard_user', { option: true }],
});

export { expect } from '@playwright/test';
