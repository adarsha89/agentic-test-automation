import { request, type APIRequestContext, type Page } from '@playwright/test';

/** The signed-in person's own token, to prepare settings and read results without clicking. */
export async function apiOf(page: Page): Promise<APIRequestContext> {
  const sent = page.waitForRequest((r) => r.url().includes('/api/') && !!r.headers()['authorization']);
  await page.reload();
  const authorization = (await sent).headers()['authorization']!;
  return request.newContext({ baseURL: 'http://localhost:8080', extraHTTPHeaders: { authorization } });
}
