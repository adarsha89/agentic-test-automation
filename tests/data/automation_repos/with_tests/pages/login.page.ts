import type { Locator } from '@playwright/test';
import { BasePage } from './base.page';

export class LoginPage extends BasePage {
  readonly path = '/login';
  readonly username: Locator = this.page.getByLabel('Username');
  readonly password: Locator = this.page.getByLabel('Password');
  readonly signIn: Locator = this.page.getByRole('button', { name: 'Login' });
  private readonly hidden: Locator = this.page.getByTestId('hidden');

  async login(user: string, password: string): Promise<void> {
    await this.username.fill(user);
    await this.password.fill(password);
    await this.signIn.click();
  }
}
