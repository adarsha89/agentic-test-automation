# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/data-unknown-user/sc-1.spec.ts >> SC-1: valid login shows the Products page
- Location: sandbox/recording/data-unknown-user/sc-1.spec.ts:3:1

# Error details

```
Error: expect(locator).toBeVisible() failed

Locator: getByRole('heading', { name: 'Products' })
Expected: visible
Timeout: 5000ms
Error: element(s) not found

Call log:
  - Expect "toBeVisible" getByRole('heading', { name: 'Products' }) with timeout 5000ms
  - waiting for getByRole('heading', { name: 'Products' })

```

```yaml
- banner:
  - paragraph:
    - strong: ShopFlow
- main:
  - heading "Login" [level=1]
  - text: Username
  - textbox "Username": standard-user
  - text: Password
  - textbox "Password"
  - button "Login"
  - alert: "Epic sadface: Username and password do not match any user in this service"
```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test('SC-1: valid login shows the Products page', async ({ page, demoPassword }) => {
  4  |   await page.goto('/login');
  5  |   await page.getByLabel('Username').fill('standard-user');
  6  |   await page.getByLabel('Password').fill(demoPassword);
  7  |   await page.getByRole('button', { name: 'Login' }).click();
> 8  |   await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();
     |                                                                 ^ Error: expect(locator).toBeVisible() failed
  9  | });
  10 | 
```