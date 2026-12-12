import type { Locator, Page } from '@playwright/test';
import { BasePage } from '../base.page';

/**
 * Page object for the ShopFlow products page (`/inventory`), where a
 * successful login lands.
 */
export class ProductsPage extends BasePage {
  readonly heading: Locator;
  readonly productList: Locator;

  constructor(page: Page) {
    super(page);
    this.heading = page.getByRole('heading', { level: 1, name: 'Products' });
    this.productList = page.getByRole('region', { name: 'Product list' });
  }

  async open(): Promise<void> {
    await this.goto('/inventory');
  }
}
