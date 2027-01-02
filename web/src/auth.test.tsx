import { beforeEach, expect, test, vi } from 'vitest';

// The real oidc-client-ts builds the addresses; only the jump to another page is replaced.
const visited = vi.hoisted(() => [] as string[]);
vi.mock('oidc-client-ts', async (original) => {
  const real = await original<typeof import('oidc-client-ts')>();
  const navigator = {
    prepare: async () => ({
      navigate: async ({ url }: { url: string }) => {
        visited.push(url);
        return { url };
      },
      close: () => undefined,
    }),
    callback: async () => undefined,
  };
  return {
    ...real,
    UserManager: class extends real.UserManager {
      constructor(settings: ConstructorParameters<typeof real.UserManager>[0]) {
        super(settings, navigator as never);
      }
    },
  };
});

import { signOut, signUp, start } from './auth';

const LOGIN = 'https://login.test';
const assign = vi.fn((url: string) => void visited.push(url));

async function open(extra: object) {
  const answers: Record<string, object> = {
    '/config.json': { issuer: LOGIN, client_id: 'web', ...extra },
    [`${LOGIN}/.well-known/openid-configuration`]: {
      issuer: LOGIN,
      authorization_endpoint: `${LOGIN}/oauth2/authorize`,
      token_endpoint: `${LOGIN}/oauth2/token`,
      end_session_endpoint: `${LOGIN}/end`,
    },
  };
  vi.stubGlobal('fetch', vi.fn(async (url: string | URL) => Response.json(answers[String(url)])));
  await start();
}

beforeEach(() => {
  visited.length = 0;
  localStorage.clear();
  vi.stubGlobal('location', { origin: 'http://localhost:8080', pathname: '/', assign });
});

const COGNITO = { sign_up_url: `${LOGIN}/signup`, sign_out_url: `${LOGIN}/logout` };

test('Cognito: sign-up is a full sign-in request, sent to its own page', async () => {
  await open(COGNITO);
  await signUp();
  const url = new URL(visited[0] ?? '');
  expect(url.origin + url.pathname).toBe(`${LOGIN}/signup`);
  const query = Object.fromEntries(url.searchParams);
  expect(query).toMatchObject({
    client_id: 'web',
    response_type: 'code',
    redirect_uri: 'http://localhost:8080/signed-in',
    code_challenge_method: 'S256',
  });
  expect(query.prompt).toBeUndefined();
  // where start() looks for the answer: without it the person comes back to an error
  expect(localStorage.getItem(`oidc.${query.state}`)).toContain('code_verifier');
});

test('Cognito: sign-out uses its own parameter names', async () => {
  await open(COGNITO);
  await signOut();
  const url = new URL(visited[0] ?? '');
  expect(url.origin + url.pathname).toBe(`${LOGIN}/logout`);
  expect(Object.fromEntries(url.searchParams)).toEqual({
    client_id: 'web',
    logout_uri: 'http://localhost:8080',
  });
});

test('Keycloak: empty addresses keep the standard way', async () => {
  await open({ sign_up_url: '', sign_out_url: '' });
  await signUp();
  await signOut();
  expect(visited).toHaveLength(2);
  const up = new URL(visited[0] ?? '');
  const out = new URL(visited[1] ?? '');
  expect(up.pathname).toBe('/oauth2/authorize');
  expect(up.searchParams.get('prompt')).toBe('create');
  expect(out.pathname).toBe('/end');
  expect(out.searchParams.get('post_logout_redirect_uri')).toBe('http://localhost:8080');
});
