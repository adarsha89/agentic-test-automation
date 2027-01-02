import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { afterEach, expect, test, vi } from 'vitest';

const made = vi.hoisted(() => vi.fn());
vi.mock('oidc-client-ts', () => ({
  WebStorageStateStore: class {},
  UserManager: class {
    constructor(settings: unknown) {
      made(settings);
    }
    getUser = async () => null;
  },
}));

import { App } from './App';
import { start } from './auth';

afterEach(() => vi.unstubAllGlobals());

test('the home page needs only the static settings file', async () => {
  const fetched = vi.fn(async (_url: string) =>
    Response.json({ issuer: 'https://login.test', client_id: 'web' }),
  );
  vi.stubGlobal('fetch', fetched);
  expect(await start()).toBeNull();
  expect(fetched.mock.calls.map(([url]) => url)).toEqual(['/config.json']);
  expect(made).toHaveBeenCalledWith(
    expect.objectContaining({ authority: 'https://login.test', client_id: 'web' }),
  );
});

function open(status: number, body: string) {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { status })));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <App />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

test.each([502, 503, 504])('a signed-in person sees that the app is offline (%i)', async (status) => {
  open(status, '<html>Bad gateway</html>');
  expect(await screen.findByRole('status')).toHaveTextContent('offline right now');
  expect(screen.getByRole('button', { name: 'Sign out' })).toBeInTheDocument();
});

test('any other error keeps its own message', async () => {
  open(403, JSON.stringify({ detail: 'Your account is not enabled yet.' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('not enabled yet');
  expect(screen.queryByText(/offline right now/)).toBeNull();
});
