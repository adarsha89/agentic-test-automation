import { test, expect } from '../../../fixtures';
import { LoginPage } from '../../../pages/shopflow/login.page';
import { ProductsPage } from '../../../pages/shopflow/products.page';
import { SHOPFLOW_USERS } from '../../../data/shopflow/shopflow-users.data';
import { applyUiMutation } from '../../../utils/mutation-testing';

test.describe('ShopFlow login', () => {
  test(
    'logs in with valid credentials and lands on the products page',
    { tag: ['@p0', '@smoke', '@mutation-target', '@login-valid-credentials'] },
    async ({ page }) => {
      const loginPage = new LoginPage(page);
      const productsPage = new ProductsPage(page);
      await loginPage.open();

      await loginPage.login(SHOPFLOW_USERS.standard.username, SHOPFLOW_USERS.standard.password);

      await applyUiMutation(productsPage.heading, 'hide');

      await expect(page).toHaveURL(/\/inventory$/);
      await expect(productsPage.heading).toBeVisible();
      await expect(productsPage.productList).toBeVisible();
    },
  );
});
