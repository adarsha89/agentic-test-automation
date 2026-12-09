import { test as base, expect } from '@playwright/test';

type Fixtures = {
  demoPassword: string;
  sameOriginOnly: void;
};

export const test = base.extend<Fixtures>({
  // Option fixture: tests ask for `demoPassword` instead of hard-coding it.
  demoPassword: [process.env.E2E_DEMO_PASSWORD ?? '', { option: true }],

  // Auto fixture (runs for every test without being named): any request the page
  // makes to another origin is aborted, so a test can't silently call the internet.
  sameOriginOnly: [
    async ({ context, baseURL }, use) => {
      if (!baseURL) throw new Error('baseURL must be set in playwright.config.ts');
      const origin = new URL(baseURL).origin;
      await context.route('**/*', (route) =>
        new URL(route.request().url()).origin === origin
          ? route.continue()
          : route.abort('blockedbyclient'),
      );
      await use();
    },
    { auto: true },
  ],
});

export { expect };
