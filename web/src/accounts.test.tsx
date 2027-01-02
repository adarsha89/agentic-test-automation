import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { expect, test, vi } from 'vitest';
import { App } from './App';

vi.mock('./auth', () => ({ token: async () => 'token', signOut: vi.fn() }));

const account = (email: string, enabled: boolean, super_admin = false) =>
  ({ id: email, email, name: '', enabled, super_admin, created_at: '2027-01-02T07:40:19Z' });

/** The server, with accounts that really change. */
function open(path: string, super_admin: boolean) {
  const rows = [account('new@example.test', false), account('old@example.test', true), account('me@example.test', true, true)];
  const changes: unknown[] = [];
  vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
    if (url === '/api/me') return Response.json({ email: 'me@example.test', name: '', super_admin, orgs: [] });
    if (init.method === 'PUT') {
      const body = JSON.parse(String(init.body)) as { enabled: boolean };
      changes.push([url, body]);
      for (const row of rows) if (url.endsWith(`/${row.id}`)) row.enabled = body.enabled;
      return new Response(null, { status: 204 });
    }
    return Response.json(rows);
  });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><App /></MemoryRouter>
    </QueryClientProvider>,
  );
  return changes;
}

test('a super admin enables and disables accounts, but not a super admin', async () => {
  const changes = open('/', true); // without an organisation the link must be there too
  await userEvent.click(await screen.findByRole('link', { name: 'Accounts' }));
  await userEvent.click(await screen.findByRole('button', { name: 'Enable new@example.test' }));
  await userEvent.click(await screen.findByRole('button', { name: 'Disable old@example.test' }));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Enable old@example.test' })).toBeInTheDocument());
  expect(screen.getByRole('button', { name: 'Disable new@example.test' })).toBeInTheDocument();
  expect(changes).toEqual([
    ['/api/accounts/new@example.test', { enabled: true }],
    ['/api/accounts/old@example.test', { enabled: false }],
  ]);
  expect(screen.queryByRole('button', { name: /me@example.test/ })).toBeNull();
});

test('anyone else has no link and no page', async () => {
  open('/accounts', false);
  expect(await screen.findByText(/Page not found/)).toBeInTheDocument();
  expect(screen.queryByRole('link', { name: 'Accounts' })).toBeNull();
});

test('without a worker the app says that test runs are off', async () => {
  const org = { id: 'o1', name: 'Ann Inc', role: 'admin' };
  vi.stubGlobal('fetch', async (url: string) =>
    Response.json(url === '/api/me' ? { email: 'a@example.test', name: '', runs_available: false, orgs: [org] } : []),
  );
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><App /></MemoryRouter>
    </QueryClientProvider>,
  );
  expect(await screen.findByText(/Test runs are switched off for now/)).toBeInTheDocument();
});
