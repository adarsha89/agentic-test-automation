import { UserManager, WebStorageStateStore, type User } from 'oidc-client-ts';

// Sign-in with any OpenID Connect provider: authorization code + PKCE, no client secret.
// Tokens stay in this tab (sessionStorage) and end with it.
let manager: UserManager | undefined;

export async function start(): Promise<User | null> {
  const config = (await (await fetch('/api/config')).json()) as {
    issuer: string;
    client_id: string;
  };
  manager = new UserManager({
    authority: config.issuer,
    client_id: config.client_id,
    redirect_uri: `${location.origin}/signed-in`,
    post_logout_redirect_uri: location.origin,
    scope: 'openid email profile',
    automaticSilentRenew: true,
    userStore: new WebStorageStateStore({ store: sessionStorage }),
  });
  if (location.pathname === '/signed-in') {
    const user = await manager.signinRedirectCallback();
    const back = typeof user.state === 'string' && /^\/(?!\/)/.test(user.state) ? user.state : '/';
    history.replaceState(null, '', back);
    return user;
  }
  const user = await manager.getUser();
  return user && !user.expired ? user : null;
}

export const signIn = () => manager?.signinRedirect({ state: location.pathname });
export const signUp = () =>
  manager?.signinRedirect({ state: '/', extraQueryParams: { prompt: 'create' } });
export const signOut = () => manager?.signoutRedirect();
export const token = async () => (await manager?.getUser())?.access_token ?? '';
