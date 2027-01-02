import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { Link, NavLink, Navigate, Outlet, Route, Routes, useNavigate, useOutletContext, useParams } from 'react-router';
import { api, isOffline } from './api';
import { signOut } from './auth';
import { useLogo } from './logo';
import { AccountsPage } from './pages/Accounts';
import { HelpPage } from './pages/Help';
import { KnowledgePage } from './pages/Knowledge';
import { MembersPage } from './pages/Members';
import { NewRunPage } from './pages/NewRun';
import { RunPage } from './pages/Run';
import { RunsPage } from './pages/Runs';
import { SettingsPage } from './pages/Settings';
import type { Me, Role, Summary, Workspace } from './types';
import { Problem, Text } from './ui';

export type Place = { org: string; role: Role; workspace: Workspace; base: string };
export const usePlace = () => useOutletContext<Place>();
const RANK: Record<Role, number> = { viewer: 0, tester: 1, reviewer: 2, admin: 3 };
export const can = (role: Role, needed: Role) => RANK[role] >= RANK[needed];

export function App() {
  const me = useQuery({ queryKey: ['me'], queryFn: () => api<Me>('GET', '/me') });
  if (me.isPending) return <main aria-busy="true">Loading…</main>;
  if (me.error)
    return (
      <main>
        {isOffline(me.error) ? (
          <p role="status">You are signed in, but the app is offline right now. Please come back later.</p>
        ) : (
          <Problem error={me.error} />
        )}
        <button type="button" onClick={() => void signOut()}>Sign out</button>
      </main>
    );
  const first = me.data.orgs[0];
  return (
    <Routes>
      <Route path="/" element={first ? <Navigate to={`/orgs/${first.id}`} replace /> : <NewOrg me={me.data} />} />
      <Route path="/new-organisation" element={<NewOrg me={me.data} />} />
      {me.data.super_admin && <Route path="/accounts" element={<AccountsPage />} />}
      <Route path="/orgs/:org" element={<Shell me={me.data} />}>
        <Route index element={<RunsPage />} />
        <Route path="new" element={<NewRunPage />} />
        <Route path="runs/:run" element={<RunPage />} />
        <Route path="knowledge" element={<KnowledgePage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="members" element={<MembersPage />} />
        <Route path="help" element={<HelpPage />} />
      </Route>
      <Route path="*" element={<main>Page not found. <Link to="/">Go to your runs</Link></main>} />
    </Routes>
  );
}

function NewOrg({ me }: { me: Me }) {
  const [name, setName] = useState('');
  const queries = useQueryClient();
  const navigate = useNavigate();
  const create = useMutation({
    mutationFn: () => api<{ id: string }>('POST', '/orgs', { name }),
    onSuccess: async ({ id }) => {
      await queries.invalidateQueries({ queryKey: ['me'] });
      await navigate(`/orgs/${id}`);
    },
  });
  return (
    <main>
      <form className="card" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <h1>Name your organisation</h1>
        <p className="muted">
          If a colleague invited you, sign in with the email address they used: you then see their
          organisation here.
        </p>
        <Text label="Organisation" value={name} onChange={setName} required maxLength={80} />
        <Problem error={create.error} />
        <div className="row">
          <button className="main" disabled={create.isPending}>Create</button>
          <button type="button" onClick={() => void signOut()}>Sign out</button>
          {me.super_admin && <Link to="/accounts">Accounts</Link>}
        </div>
      </form>
    </main>
  );
}

function Shell({ me }: { me: Me }) {
  const { org = '' } = useParams();
  const navigate = useNavigate();
  const mine = me.orgs.find((o) => o.id === org);
  const [chosen, choose] = useState(() => sessionStorage.getItem(`workspace-${org}`) ?? '');
  const list = useQuery({
    queryKey: ['workspaces', org],
    queryFn: () => api<{ id: string; name: string }[]>('GET', `/orgs/${org}/workspaces`),
    enabled: !!mine,
  });
  const id = list.data?.find((w) => w.id === chosen)?.id ?? list.data?.[0]?.id;
  const base = `/orgs/${org}/workspaces/${id}`;
  const workspace = useQuery({
    queryKey: ['workspace', id],
    queryFn: () => api<Workspace>('GET', base),
    enabled: !!id,
    refetchInterval: (q) =>
      Object.values(q.state.data?.checks ?? {}).some((c) => c.status === 'testing') ? 1500 : false,
  });
  const waiting = useQuery({
    queryKey: ['waiting', org],
    queryFn: () => api<Summary[]>('GET', `/orgs/${org}/waiting`),
    refetchInterval: 15_000,
    enabled: !!mine,
  });
  const logo = useLogo(org, !!mine).data;
  if (!mine) return <main>This organisation does not exist, or you have no access. <Link to="/">Back</Link></main>;
  const count = waiting.data?.length ?? 0;
  return (
    <>
      <a className="skip" href="#content">Skip to content</a>
      <header className="top">
        {logo && <img className="logo" src={logo} alt={mine.name} />}
        <strong>Agentic QA</strong>
        <nav aria-label="Main">
          <NavLink to={`/orgs/${org}`} end>Runs{count > 0 && ` (${count} waiting)`}</NavLink>
          {can(mine.role, 'tester') && <NavLink to={`/orgs/${org}/new`}>New run</NavLink>}
          <NavLink to={`/orgs/${org}/knowledge`}>Additional Knowledge</NavLink>
          <NavLink to={`/orgs/${org}/settings`}>Settings</NavLink>
          <NavLink to={`/orgs/${org}/members`}>Members</NavLink>
          <NavLink to={`/orgs/${org}/help`}>Help</NavLink>
          {me.super_admin && <NavLink to="/accounts">Accounts</NavLink>}
        </nav>
        {me.orgs.length > 1 && (
          <select aria-label="Organisation" style={{ width: 'auto' }} value={org} onChange={(e) => void navigate(`/orgs/${e.target.value}`)}>
            {me.orgs.map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
          </select>
        )}
        {(list.data?.length ?? 0) > 1 && (
          <select
            aria-label="Workspace"
            style={{ width: 'auto' }}
            value={id}
            onChange={(e) => { sessionStorage.setItem(`workspace-${org}`, e.target.value); choose(e.target.value); }}
          >
            {list.data?.map((w) => <option key={w.id} value={w.id}>{w.name}</option>)}
          </select>
        )}
        <span className="muted">{me.email}</span>
        <button onClick={() => void signOut()}>Sign out</button>
      </header>
      <main id="content">
        {me.runs_available === false && <p className="card" role="status">Test runs are switched off for now. You can already set up your application and invite colleagues.</p>}
        <Problem error={list.error ?? workspace.error} />
        {workspace.data ? (
          <Outlet key={id} context={{ org, role: mine.role, workspace: workspace.data, base } satisfies Place} />
        ) : (
          !workspace.error && <p aria-busy="true">Loading…</p>
        )}
      </main>
    </>
  );
}
