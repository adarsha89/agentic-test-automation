import { test as base, expect } from '@playwright/test';

type Credentials = Record<string, { username: string; password: string }>;

type Fixtures = {
  demoPassword: string;
  credentials: Credentials;
  sameOriginOnly: void;
  emptyCart: void;
  pageRecorder: void;
};

// --capture-snapshots (D86): the agent's runner sets E2E_CAPTURE_SNAPSHOTS=1.
const CAPTURE = process.env.E2E_CAPTURE_SNAPSHOTS === '1';
const MAX_CAPTURES = 20; // pages per test
const SNAPSHOT_TIMEOUT_MS = 5_000;
type Captured = { url: string; title: string; aria: string };

export const test = base.extend<Fixtures>({
  // Option fixture: tests ask for `demoPassword` instead of hard-coding it.
  demoPassword: [process.env.E2E_DEMO_PASSWORD ?? '', { option: true }],

  // The test users of the app by name: credentials.admin.username (APP_TARGET_USERS).
  credentials: [
    JSON.parse(
      process.env.E2E_CREDENTIALS ??
        JSON.stringify({
          standard: { username: 'standard_user', password: process.env.E2E_DEMO_PASSWORD ?? '' },
        }),
    ) as Credentials,
    { option: true },
  ],

  // Auto fixture (runs for every test without being named): any request the page
  // makes to another origin is aborted, so a test can't silently call the internet.
  // E2E_ALLOWED_ORIGINS adds the origins your own app needs (a login domain, a CDN).
  sameOriginOnly: [
    async ({ context, baseURL }, use) => {
      if (!baseURL) throw new Error('baseURL must be set in playwright.config.ts');
      const extra = (process.env.E2E_ALLOWED_ORIGINS ?? '').split(',').filter(Boolean);
      const allowed = new Set([new URL(baseURL).origin, ...extra]);
      await context.route('**/*', (route) =>
        allowed.has(new URL(route.request().url()).origin)
          ? route.continue()
          : route.abort('blockedbyclient'),
      );
      await use();
    },
    { auto: true },
  ],

  // Auto fixture: every test starts with an empty cart. ShopFlow keeps the cart of a user, and
  // all tests of a run share one ShopFlow: "Add ... to cart" is gone when an earlier test left
  // the product there. Not for an app that already runs (E2E_BASE_URL). Every test user, each
  // in a session of its own, not the page's; for one who can't log in there is nothing to do.
  emptyCart: [
    async ({ playwright, baseURL, credentials }, use) => {
      for (const user of process.env.E2E_BASE_URL ? [] : Object.values(credentials)) {
        const request = await playwright.request.newContext({ baseURL });
        await request.post('/login', { form: user });
        await request.post('/cart/reset');
        await request.dispose();
      }
      await use();
    },
    { auto: true },
  ],

  // Auto fixture: on a failure, the URL the test failed on (annotation `failure-url`: the
  // self-healing looks up the page before by it). With E2E_CAPTURE_SNAPSHOTS=1, an ARIA
  // snapshot of every page load and of the final page, attached as `aria-snapshots` JSON;
  // the agent stores them only for tests that passed. This file never writes files.
  pageRecorder: [
    async ({ page }, use, testInfo) => {
      const captured: Captured[] = [];
      const pending: Promise<void>[] = [];
      const take = async (): Promise<void> => {
        if (captured.length >= MAX_CAPTURES) return;
        const url = page.url();
        try {
          const aria = await page.ariaSnapshot({ mode: 'ai', timeout: SNAPSHOT_TIMEOUT_MS });
          const title = await page.title();
          if (page.url() === url) captured.push({ url, title, aria }); // not mid-navigation
        } catch {
          // the page navigated or closed while being read: skip this one
        }
      };
      if (CAPTURE) {
        page.on('load', () => {
          pending.push(take());
        });
      }
      await use();
      if (testInfo.status !== testInfo.expectedStatus) {
        testInfo.annotations.push({ type: 'failure-url', description: page.url() });
        return;
      }
      if (!CAPTURE) return;
      await Promise.all(pending);
      await take(); // the page as the test left it
      await testInfo.attach('aria-snapshots', {
        body: JSON.stringify(captured),
        contentType: 'application/json',
      });
    },
    { auto: true },
  ],
});

export { expect };
