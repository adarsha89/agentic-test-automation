import { UserManager, WebStorageStateStore, type User } from 'oidc-client-ts';

// Sign-in with any OpenID Connect provider: authorization code + PKCE, no client secret.
// Tokens stay in this tab (sessionStorage) and end with it.
let manager: UserManager | undefined;
let config: Config;

/** /config.json. The two addresses are only for Cognito, which has its own sign-up and sign-out
 * pages; empty or absent = the standard OpenID Connect way (Keycloak). */
type Config = { issuer: string; client_id: string; sign_up_url?: string; sign_out_url?: string };

export async function start(): Promise<User | null> {
  config = (await (await fetch('/config.json')).json()) as Config;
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

export async function signUp() {
  if (!manager) return;
  if (!config.sign_up_url)
    return manager.signinRedirect({ state: '/', extraQueryParams: { prompt: 'create' } });
  // The same request (state, PKCE) sent to the sign-up page; start() finishes it as any sign-in.
  const metadata = await manager.metadataService.getMetadata();
  const signUpManager = new UserManager({
    ...manager.settings,
    automaticSilentRenew: false,
    metadata: { ...metadata, authorization_endpoint: config.sign_up_url },
  });
  return signUpManager.signinRedirect({ state: '/' });
}

export async function signOut() {
  if (!manager) return;
  if (!config.sign_out_url) return manager.signoutRedirect();
  await manager.removeUser();
  const query = new URLSearchParams({ client_id: config.client_id, logout_uri: location.origin });
  location.assign(`${config.sign_out_url}?${query}`);
}

export const token = async () => (await manager?.getUser())?.access_token ?? '';
