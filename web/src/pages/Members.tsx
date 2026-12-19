import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { Link } from 'react-router';
import { can, usePlace } from '../App';
import { api } from '../api';
import type { Org, Role } from '../types';
import { Field, Problem, Text, when } from '../ui';
import { ACTION } from '../words';

const ROLES: Record<Role, string> = {
  viewer: 'Viewer: reads runs and reports',
  tester: 'Tester: also starts runs and answers questions',
  reviewer: 'Reviewer: also approves tests, repairs, bugs and pull requests',
  admin: 'Admin: also manages settings, knowledge, members and budget',
};
type Member = { id: string; email: string; role: Role; joined: boolean };
type Entry = { id: number; at: string; actor: string; action: string; run_id: string | null; detail: Record<string, unknown> };

export function MembersPage() {
  const { org, role } = usePlace();
  const queries = useQueryClient();
  const admin = can(role, 'admin');
  const [email, setEmail] = useState('');
  const [as, setAs] = useState<Role>('reviewer');
  const members = useQuery({ queryKey: ['members', org], queryFn: () => api<Member[]>('GET', `/orgs/${org}/members`) });
  const details = useQuery({ queryKey: ['org', org], queryFn: () => api<Org>('GET', `/orgs/${org}`) });
  const log = useQuery({ queryKey: ['audit', org], queryFn: () => api<Entry[]>('GET', `/orgs/${org}/audit`), enabled: admin });
  const change = useMutation({
    mutationFn: ([method, path, body]: [string, string, unknown?]) => api(method, `/orgs/${org}${path}`, body),
    onSettled: () => queries.invalidateQueries(),
  });
  return (
    <>
      <h1>Members</h1>
      <Problem error={members.error ?? change.error} />
      <div className="card scroll">
        <table>
          <thead><tr><th>Email</th><th>Role</th><th></th></tr></thead>
          <tbody>
            {members.data?.map((m) => (
              <tr key={m.id}>
                <td>{m.email} {!m.joined && <small>(invited, not signed in yet)</small>}</td>
                <td>
                  {admin ? (
                    <select aria-label={`Role of ${m.email}`} value={m.role} onChange={(e) => change.mutate(['PUT', `/members/${m.id}`, { role: e.target.value }])}>
                      {Object.entries(ROLES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                    </select>
                  ) : ROLES[m.role]}
                </td>
                <td>{admin && <button className="danger" aria-label={`Remove ${m.email}`} onClick={() => change.mutate(['DELETE', `/members/${m.id}`])}>Remove</button>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {admin && (
        <form className="card" onSubmit={(e) => { e.preventDefault(); change.mutate(['POST', '/members', { email, role: as }], { onSuccess: () => setEmail('') }); }}>
          <h2>Invite a colleague</h2>
          <p className="muted">They join when they sign in with this email address.</p>
          <div className="grid">
            <Text label="Email" type="email" required value={email} onChange={setEmail} />
            <Field label="Role">
              {(props) => <select {...props} value={as} onChange={(e) => setAs(e.target.value as Role)}>{Object.entries(ROLES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>}
            </Field>
          </div>
          <button className="main">Invite</button>
        </form>
      )}
      {details.data && <Limits key={details.dataUpdatedAt} org={details.data} admin={admin} save={(body) => change.mutate(['PUT', '', body])} />}
      {admin && (
        <section className="card scroll">
          <h2>Audit log</h2>
          <table>
            <thead><tr><th>When</th><th>Who</th><th>What</th><th>Details</th></tr></thead>
            <tbody>
              {log.data?.map((e) => (
                <tr key={e.id}><td>{when(e.at)}</td><td>{e.actor}</td>
                  <td>
                    {ACTION[e.action] ?? e.action}
                    {e.run_id && <> (<Link to={`/orgs/${org}/runs/${e.run_id}`}>view run</Link>)</>}
                  </td>
                  <td>{Object.entries(e.detail).filter(([, v]) => v !== null && v !== '').map(([k, v]) => `${k}: ${String(v)}`).join(', ')}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {admin && details.data && <Data org={details.data} />}
    </>
  );
}

function Limits({ org, admin, save }: { org: Org; admin: boolean; save: (body: unknown) => void }) {
  const [budget, setBudget] = useState(String(org.monthly_token_budget));
  const [runs, setRuns] = useState(String(org.max_active_runs));
  const [days, setDays] = useState(String(org.retention_days));
  return (
    <form className="card" onSubmit={(e) => {
      e.preventDefault();
      save({ name: org.name, monthly_token_budget: Number(budget), max_active_runs: Number(runs), retention_days: Number(days) });
    }}>
      <h2>Limits</h2>
      <p>{org.tokens_this_month.toLocaleString()} of {org.monthly_token_budget.toLocaleString()} tokens used this month.</p>
      <fieldset disabled={!admin} className="grid">
        <Text label="Tokens per month" type="number" min={0} value={budget} onChange={setBudget} />
        <Text label="Runs at the same time" type="number" min={1} max={10} value={runs} onChange={setRuns} />
        <Text label="Keep runs for (days)" type="number" min={1} max={365} value={days} onChange={setDays} />
      </fieldset>
      {admin && <button>Save limits</button>}
    </form>
  );
}

function Data({ org }: { org: Org }) {
  const [name, setName] = useState('');
  const save = useMutation({
    mutationFn: async () => {
      const data = await api<unknown>('GET', `/orgs/${org.id}/export`);
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
      link.download = 'agentic-qa-export.json';
      link.click();
      URL.revokeObjectURL(link.href);
    },
  });
  const remove = useMutation({
    mutationFn: () => api('POST', `/orgs/${org.id}/delete`, { name }),
    onSuccess: () => location.assign('/'),
  });
  return (
    <section className="card">
      <h2>Your data</h2>
      <p><button onClick={() => save.mutate()} disabled={save.isPending}>Download everything</button></p>
      <form onSubmit={(e) => { e.preventDefault(); remove.mutate(); }}>
        <Text label={`Type “${org.name}” to delete the organisation`} hint="Deletes all runs, settings, files and knowledge. This can’t be undone." value={name} onChange={setName} />
        <button className="danger" disabled={name !== org.name || remove.isPending}>Delete organisation</button>
      </form>
      <Problem error={save.error ?? remove.error} />
    </section>
  );
}
