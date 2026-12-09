# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/pb-sort-price/sc-1.spec.ts >> SC-1: sort by price low to high
- Location: sandbox/recording/pb-sort-price/sc-1.spec.ts:3:1

# Error details

```
Error: expect(locator).toHaveText(expected) failed

Locator: getByRole('region', { name: 'Product list' }).getByRole('heading')
Timeout: 5000ms
- Expected  - 4
+ Received  + 4

  Array [
+   "Zip Hoodie",
+   "Water Bottle",
+   "Classic T-Shirt",
+   "Baseball Cap",
    "Coffee Mug",
    "Sticker Pack",
-   "Baseball Cap",
-   "Classic T-Shirt",
-   "Water Bottle",
-   "Zip Hoodie",
  ]

Call log:
  - Expect "toHaveText" getByRole('region', { name: 'Product list' }).getByRole('heading') with timeout 5000ms
  - waiting for getByRole('region', { name: 'Product list' }).getByRole('heading')
    14 × locator resolved to 6 elements

```

# Page snapshot

```yaml
- generic [active] [ref=f2e1]:
  - banner [ref=f2e2]:
    - paragraph [ref=f2e3]:
      - strong [ref=f2e4]: ShopFlow
    - navigation "Main" [ref=f2e5]:
      - link "Products" [ref=f2e6] [cursor=pointer]:
        - /url: /inventory
      - link "Cart" [ref=f2e7] [cursor=pointer]:
        - /url: /cart
      - link "Orders" [ref=f2e8] [cursor=pointer]:
        - /url: /orders
      - button "Log out" [ref=f2e10]
  - main [ref=f2e11]:
    - heading "Products" [level=1] [ref=f2e12]
    - generic [ref=f2e13]:
      - text: Sort by
      - combobox "Sort by" [ref=f2e14]:
        - option "Name (A to Z)"
        - option "Name (Z to A)"
        - option "Price (low to high)" [selected]
        - option "Price (high to low)"
      - button "Apply sort" [ref=f2e15]
    - region "Product list" [ref=f2e16]:
      - article [ref=f2e17]:
        - heading "Zip Hoodie" [level=2] [ref=f2e18]
        - paragraph [ref=f2e19]: Heavyweight fleece hoodie.
        - paragraph [ref=f2e20]: $49.99
        - button "Add Zip Hoodie to cart" [ref=f2e22]
      - article [ref=f2e23]:
        - heading "Water Bottle" [level=2] [ref=f2e24]
        - paragraph [ref=f2e25]: Insulated steel, 750 ml.
        - paragraph [ref=f2e26]: $24.00
        - button "Add Water Bottle to cart" [ref=f2e28]
      - article [ref=f2e29]:
        - heading "Classic T-Shirt" [level=2] [ref=f2e30]
        - paragraph [ref=f2e31]: Organic cotton, unisex fit.
        - paragraph [ref=f2e32]: $15.99
        - button "Add Classic T-Shirt to cart" [ref=f2e34]
      - article [ref=f2e35]:
        - heading "Baseball Cap" [level=2] [ref=f2e36]
        - paragraph [ref=f2e37]: Adjustable cotton cap.
        - paragraph [ref=f2e38]: $12.50
        - button "Add Baseball Cap to cart" [ref=f2e40]
      - article [ref=f2e41]:
        - heading "Coffee Mug" [level=2] [ref=f2e42]
        - paragraph [ref=f2e43]: A 350 ml stoneware mug.
        - paragraph [ref=f2e44]: $9.99
        - button "Add Coffee Mug to cart" [ref=f2e46]
      - article [ref=f2e47]:
        - heading "Sticker Pack" [level=2] [ref=f2e48]
        - paragraph [ref=f2e49]: Ten vinyl laptop stickers.
        - paragraph [ref=f2e50]: $9.99
        - button "Add Sticker Pack to cart" [ref=f2e52]
```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test('SC-1: sort by price low to high', async ({ page, demoPassword }) => {
  4  |   await page.goto('/login');
  5  |   await page.getByLabel('Username').fill('standard_user');
  6  |   await page.getByLabel('Password').fill(demoPassword);
  7  |   await page.getByRole('button', { name: 'Login' }).click();
  8  |   await page.getByLabel('Sort by').selectOption('Price (low to high)');
  9  |   await page.getByRole('button', { name: 'Apply sort' }).click();
  10 |   await expect(
  11 |     page.getByRole('region', { name: 'Product list' }).getByRole('heading'),
> 12 |   ).toHaveText(['Coffee Mug', 'Sticker Pack', 'Baseball Cap', 'Classic T-Shirt', 'Water Bottle', 'Zip Hoodie']);
     |     ^ Error: expect(locator).toHaveText(expected) failed
  13 | });
  14 | 
```