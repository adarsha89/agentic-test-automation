import { expect, request, test, type Page } from '@playwright/test';

const PASSWORD = 'walk-through-1'; // throwaway accounts in the local Keycloak
const stamp = Date.now();

// What Mailpit's API answers, as far as this test reads it.
type Search = { messages: { ID: string }[] };
type Message = { Text: string };

async function linkFromMail(to: string) {
  const mail = await request.newContext({ baseURL: 'http://localhost:8025' });
  let id = '';
  await expect(async () => {
    const found = (await (await mail.get(`/api/v1/search?query=to:${to}`)).json()) as Search;
    id = found.messages[0].ID;
  }).toPass();
  const { Text } = (await (await mail.get(`/api/v1/message/${id}`)).json()) as Message;
  return /http:\/\/localhost:8081\S+/.exec(Text)![0];
}

async function signUp(page: Page, email: string, org: string) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Create an account' }).click();
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('First name').fill('Test');
  await page.getByLabel('Last name').fill('Person');
  await page.getByRole('button', { name: 'Register' }).click();
  await page.goto(await linkFromMail(email)); // then Keycloak asks for a password
  await page.getByRole('textbox', { name: 'New Password', exact: true }).fill(PASSWORD);
  await page.getByRole('textbox', { name: 'Confirm password' }).fill(PASSWORD);
  await page.getByRole('button', { name: 'Submit' }).click();
  await page.getByLabel('Organisation').fill(org);
  await page.getByRole('button', { name: 'Create' }).click();
  await expect(page.getByRole('heading', { name: 'Set up your workspace' })).toBeVisible();
}

test('from sign-up to a finished dry run, and another customer sees nothing', async ({ page, browser }) => {
  await signUp(page, `a-${stamp}@example.test`, `Org A ${stamp}`);

  await page.getByRole('link', { name: 'Settings' }).click();
  const target = page.getByRole('region', { name: 'Application under test' });
  await target.getByRole('button', { name: 'Save and test connection' }).click();
  await expect(target.locator('.good')).toBeVisible();

  await page.getByRole('link', { name: 'New run' }).click();
  await page.getByLabel('Name (optional)').fill('Walk-through');
  await page.getByLabel('Story', { exact: true }).fill('As a customer I can log in so that I see my orders.');
  await page.getByText('Dry run').click();
  await page.getByRole('button', { name: 'Start run' }).click();
  await page.waitForURL(/\/runs\//);
  const run = page.url();

  // Answer whatever the workflow asks until it ends.
  const status = page.locator('h1 + .row [role=status]');
  for (let i = 0; i < 12; i++) {
    const review = page.locator('section.review');
    await expect(review.or(status.locator('.done, .failed, .rejected, .needs_clarification'))).toBeVisible();
    if (!(await review.isVisible())) break;
    const title = await review.getByRole('heading').first().innerText();
    const answer = review.getByLabel('Your answer');
    if (await answer.isVisible()) await answer.fill('Yes');
    await review.locator('button.main').click();
    await expect(page.getByRole('heading', { name: title, exact: true })).toBeHidden();
  }
  await expect(status.locator('.done')).toBeVisible();
  await expect(page.getByRole('list').last().getByRole('listitem').first()).toBeVisible();
  await page.screenshot({ path: 'test-results/web-run.png', fullPage: true });

  const other = await (await browser.newContext()).newPage();
  await signUp(other, `b-${stamp}@example.test`, `Org B ${stamp}`);
  await other.goto(run);
  await expect(other.getByText('you have no access')).toBeVisible();
});
