# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/pb-tax-rounding/sc-1.spec.ts >> SC-1: tax on a 9.99 order is 0.80
- Location: sandbox/recording/pb-tax-rounding/sc-1.spec.ts:3:1

# Error details

```
Error: expect(locator).toHaveText(expected) failed

Locator:  getByTestId('tax')
Expected: "$0.80"
Received: "$0.79"
Timeout:  5000ms

Call log:
  - Expect "toHaveText" getByTestId('tax') with timeout 5000ms
  - waiting for getByTestId('tax')
    14 × locator resolved to <dd data-testid="tax">$0.79</dd>
       - unexpected value "$0.79"

```

```yaml
- definition: $0.79
```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test('SC-1: tax on a 9.99 order is 0.80', async ({ page, demoPassword }) => {
  4  |   await page.goto('/login');
  5  |   await page.getByLabel('Username').fill('standard_user');
  6  |   await page.getByLabel('Password').fill(demoPassword);
  7  |   await page.getByRole('button', { name: 'Login' }).click();
  8  |   await page.getByRole('button', { name: 'Add Coffee Mug to cart' }).click();
  9  |   await page.getByTestId('cart-link').click();
  10 |   await page.getByRole('link', { name: 'Checkout' }).click();
  11 |   await page.getByLabel('First Name').fill('Ada');
  12 |   await page.getByLabel('Last Name').fill('Lovelace');
  13 |   await page.getByLabel('Postal Code').fill('10115');
  14 |   await page.getByRole('button', { name: 'Continue' }).click();
> 15 |   await expect(page.getByTestId('tax')).toHaveText('$0.80');
     |                                         ^ Error: expect(locator).toHaveText(expected) failed
  16 |   await expect(page.getByTestId('total')).toHaveText('$10.79');
  17 | });
  18 | 
```