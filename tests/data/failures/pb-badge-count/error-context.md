# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/pb-badge-count/sc-1.spec.ts >> SC-1: cart badge counts one added product
- Location: sandbox/recording/pb-badge-count/sc-1.spec.ts:3:1

# Error details

```
Error: expect(locator).toHaveText(expected) failed

Locator:  getByTestId('cart-badge')
Expected: "1"
Received: "2"
Timeout:  5000ms

Call log:
  - Expect "toHaveText" getByTestId('cart-badge') with timeout 5000ms
  - waiting for getByTestId('cart-badge')
    14 × locator resolved to <span data-testid="cart-badge">2</span>
       - unexpected value "2"

```

```yaml
- text: "2"
```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test('SC-1: cart badge counts one added product', async ({ page, demoPassword }) => {
  4  |   await page.goto('/login');
  5  |   await page.getByLabel('Username').fill('standard_user');
  6  |   await page.getByLabel('Password').fill(demoPassword);
  7  |   await page.getByRole('button', { name: 'Login' }).click();
  8  |   await page.getByRole('button', { name: 'Add Coffee Mug to cart' }).click();
> 9  |   await expect(page.getByTestId('cart-badge')).toHaveText('1');
     |                                                ^ Error: expect(locator).toHaveText(expected) failed
  10 | });
  11 | 
```