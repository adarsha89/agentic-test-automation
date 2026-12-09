# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/drift-sign-in/sc-1.spec.ts >> SC-1: valid login shows the Products page
- Location: sandbox/recording/drift-sign-in/sc-1.spec.ts:3:1

# Error details

```
Test timeout of 30000ms exceeded.
```

```
Error: locator.click: Test timeout of 30000ms exceeded.
Call log:
  - waiting for getByRole('button', { name: 'Login' })

```

# Page snapshot

```yaml
- generic [ref=e1]:
  - banner [ref=e2]:
    - paragraph [ref=e3]:
      - strong [ref=e4]: ShopFlow
  - main [ref=e5]:
    - heading "Login" [level=1] [ref=e6]
    - generic [ref=e7]:
      - text: Username
      - textbox "Username" [ref=e8]: standard_user
      - text: Password
      - textbox "Password" [active] [ref=e9]: e2e-demo-password
      - button "Sign in" [ref=e10]
```

# Test source

```ts
  1  | import { expect, test } from './fixtures';
  2  | 
  3  | test('SC-1: valid login shows the Products page', async ({ page, demoPassword }) => {
  4  |   await page.goto('/login');
  5  |   await page.getByLabel('Username').fill('standard_user');
  6  |   await page.getByLabel('Password').fill(demoPassword);
> 7  |   await page.getByRole('button', { name: 'Login' }).click();
     |                                                     ^ Error: locator.click: Test timeout of 30000ms exceeded.
  8  |   await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();
  9  | });
  10 | 
```