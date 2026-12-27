import { defineConfig, devices } from '@playwright/test';

// The running local stack (deploy/local/up.sh), as two customers see it:
//   npx playwright test -c web/e2e/playwright.config.ts
export default defineConfig({
  testDir: '.',
  outputDir: '../../test-results/web',
  timeout: 90_000,
  expect: { timeout: 30_000 },
  workers: 1,
  reporter: 'list',
  use: {
    ...devices['Desktop Chrome'],
    baseURL: 'http://localhost:8080',
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
});
