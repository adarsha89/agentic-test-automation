# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/drift-badge-testid/sc-1.spec.ts >> SC-1: cart badge counts one added product
- Location: sandbox/recording/drift-badge-testid/sc-1.spec.ts:3:1

# Error details

```
Error: expect(locator).toHaveText(expected) failed

Locator: getByTestId('cart-badge')
Expected: "1"
Timeout: 5000ms
Error: element(s) not found

Call log:
  - Expect "toHaveText" getByTestId('cart-badge') with timeout 5000ms
  - waiting for getByTestId('cart-badge')

```

```yaml
- banner:
  - paragraph:
    - strong: ShopFlow
  - navigation "Main":
    - link "Products":
      - /url: /inventory
    - link "Cart 1":
      - /url: /cart
    - link "Orders":
      - /url: /orders
    - button "Log out"
- main:
  - heading "Products" [level=1]
  - text: Sort by
  - combobox "Sort by":
    - option "Name (A to Z)" [selected]
    - option "Name (Z to A)"
    - option "Price (low to high)"
    - option "Price (high to low)"
  - button "Apply sort"
  - region "Product list":
    - article "Baseball Cap":
      - heading "Baseball Cap" [level=2]
      - paragraph: Adjustable cotton cap.
      - paragraph: $12.50
      - button "Add Baseball Cap to basket"
    - article "Classic T-Shirt":
      - heading "Classic T-Shirt" [level=2]
      - paragraph: Organic cotton, unisex fit.
      - paragraph: $15.99
      - button "Add Classic T-Shirt to basket"
    - article "Coffee Mug":
      - heading "Coffee Mug" [level=2]
      - paragraph: A 350 ml stoneware mug.
      - paragraph: $9.99
      - button "Remove Coffee Mug from basket"
    - article "Sticker Pack":
      - heading "Sticker Pack" [level=2]
      - paragraph: Ten vinyl laptop stickers.
      - paragraph: $9.99
      - button "Add Sticker Pack to basket"
    - article "Water Bottle":
      - heading "Water Bottle" [level=2]
      - paragraph: Insulated steel, 750 ml.
      - paragraph: $24.00
      - button "Add Water Bottle to basket"
    - article "Zip Hoodie":
      - heading "Zip Hoodie" [level=2]
      - paragraph: Heavyweight fleece hoodie.
      - paragraph: $49.99
      - button "Add Zip Hoodie to basket"
```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test('SC-1: cart badge counts one added product', async ({ page, demoPassword }) => {
  4  |   await page.goto('/login');
  5  |   await page.getByLabel('Username').fill('standard_user');
  6  |   await page.getByLabel('Password').fill(demoPassword);
  7  |   await page.getByRole('button', { name: 'Sign in' }).click();
  8  |   await page.getByRole('button', { name: 'Add Coffee Mug to basket' }).click();
> 9  |   await expect(page.getByTestId('cart-badge')).toHaveText('1');
     |                                                ^ Error: expect(locator).toHaveText(expected) failed
  10 | });
  11 | 
```