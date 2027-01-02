import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router';
import { api } from '../api';
import { Problem, when } from '../ui';

type Account = { id: string; email: string; name: string; enabled: boolean; super_admin: boolean; created_at: string };

/** For super admins only: App.tsx shows it to them, and the API refuses everyone else. */
export function AccountsPage() {
  const queries = useQueryClient();
  const accounts = useQuery({ queryKey: ['accounts'], queryFn: () => api<Account[]>('GET', '/accounts') });
  const change = useMutation({
    mutationFn: ({ id, enabled }: Account) => api('PUT', `/accounts/${id}`, { enabled: !enabled }),
    onSettled: () => queries.invalidateQueries({ queryKey: ['accounts'] }),
  });
  return (
    <main>
      <p><Link to="/">Back to the app</Link></p>
      <h1>Accounts</h1>
      <p className="muted">
        Everyone who has signed up and opened the app. New accounts can’t use it until you enable them.
        Disabling works at once and deletes nothing.
      </p>
      <Problem error={accounts.error ?? change.error} />
      {accounts.isPending && <p aria-busy="true">Loading…</p>}
      {accounts.data && (
        <div className="card scroll">
          <table>
            <thead><tr><th>Email</th><th>Name</th><th>First sign-in</th><th>Status</th><th></th></tr></thead>
            <tbody>
              {accounts.data.map((a) => (
                <tr key={a.id}>
                  <td>{a.email}</td>
                  <td>{a.name}</td>
                  <td>{when(a.created_at)}</td>
                  <td><span className={`status ${a.enabled ? 'ok' : 'waiting'}`}>{a.enabled ? 'Enabled' : 'Disabled'}</span></td>
                  <td>
                    {a.super_admin ? 'Super admin' : (
                      <button
                        className={a.enabled ? 'danger' : 'main'}
                        aria-label={`${a.enabled ? 'Disable' : 'Enable'} ${a.email}`}
                        disabled={change.isPending}
                        onClick={() => change.mutate(a)}
                      >
                        {a.enabled ? 'Disable' : 'Enable'}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}
