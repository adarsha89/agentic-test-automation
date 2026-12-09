# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/env-unreachable/sc-1.spec.ts >> SC-1: valid login shows the Products page
- Location: sandbox/recording/env-unreachable/sc-1.spec.ts:5:1

# Error details

```
Error: page.goto: net::ERR_CONNECTION_REFUSED at http://127.0.0.1:59999/login
Call log:
  - navigating to "http://127.0.0.1:59999/login", waiting until "load"

```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test.use({ baseURL: 'http://127.0.0.1:59999' });
  4  | 
  5  | test('SC-1: valid login shows the Products page', async ({ page, demoPassword }) => {
> 6  |   await page.goto('/login');
     |              ^ Error: page.goto: net::ERR_CONNECTION_REFUSED at http://127.0.0.1:59999/login
  7  |   await page.getByLabel('Username').fill('standard_user');
  8  |   await page.getByLabel('Password').fill(demoPassword);
  9  |   await page.getByRole('button', { name: 'Login' }).click();
  10 |   await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();
  11 | });
  12 | 
```