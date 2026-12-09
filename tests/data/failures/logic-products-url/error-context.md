# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/logic-products-url/sc-1.spec.ts >> SC-1: Correct credentials show Products page
- Location: sandbox/recording/logic-products-url/sc-1.spec.ts:3:1

# Error details

```
Error: expect(page).toHaveURL(expected) failed

Expected pattern: /\/products/
Received string:  "http://127.0.0.1:60756/inventory"
Timeout: 5000ms

Call log:
  - Expect "toHaveURL" with timeout 5000ms
    14 × locator resolved to <html lang="en">…</html>
       - unexpected value "http://127.0.0.1:60756/inventory"

```

```yaml
- banner:
  - paragraph:
    - strong: ShopFlow
  - navigation "Main":
    - link "Products":
      - /url: /inventory
    - link "Cart":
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
      - button "Add Baseball Cap to cart"
    - article "Classic T-Shirt":
      - heading "Classic T-Shirt" [level=2]
      - paragraph: Organic cotton, unisex fit.
      - paragraph: $15.99
      - button "Add Classic T-Shirt to cart"
    - article "Coffee Mug":
      - heading "Coffee Mug" [level=2]
      - paragraph: A 350 ml stoneware mug.
      - paragraph: $9.99
      - button "Add Coffee Mug to cart"
    - article "Sticker Pack":
      - heading "Sticker Pack" [level=2]
      - paragraph: Ten vinyl laptop stickers.
      - paragraph: $9.99
      - button "Add Sticker Pack to cart"
    - article "Water Bottle":
      - heading "Water Bottle" [level=2]
      - paragraph: Insulated steel, 750 ml.
      - paragraph: $24.00
      - button "Add Water Bottle to cart"
    - article "Zip Hoodie":
      - heading "Zip Hoodie" [level=2]
      - paragraph: Heavyweight fleece hoodie.
      - paragraph: $49.99
      - button "Add Zip Hoodie to cart"
```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test('SC-1: Correct credentials show Products page', async ({ page, demoPassword }) => {
  4  |   await page.goto('/login');
  5  |   await page.getByLabel('Username').fill('standard_user');
  6  |   await page.getByLabel('Password').fill(demoPassword);
  7  |   await page.getByRole('button', { name: 'Login' }).click();
> 8  |   await expect(page).toHaveURL(/\/products/);
     |                      ^ Error: expect(page).toHaveURL(expected) failed
  9  |   await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();
  10 | });
  11 | 
```