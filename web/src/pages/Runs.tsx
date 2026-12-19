import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router';
import { can, usePlace } from '../App';
import { api } from '../api';
import type { Knowledge, Summary, Workspace } from '../types';
import { Problem, Status, when } from '../ui';
import { GATE, MODE } from '../words';

export function Checklist({ workspace, knowledge, runs, link }: {
  workspace: Workspace;
  knowledge: number;
  runs: number;
  link: (page: string) => string;
}) {
  const ok = (name: string) => workspace.checks[name]?.status === 'ok';
  const c = workspace.config;
  const steps = [
    { text: 'Set the application to test', done: ok('target'), to: 'settings', note: 'Required. The demo shop works at once.' },
    { text: 'Add knowledge about the application', done: knowledge > 0 || c.chroma.some((s) => ok(`chroma.${s.name}`)), to: 'knowledge', note: 'Optional' },
    { text: 'Connect Jira or Confluence', done: ok('jira') || ok('confluence'), to: 'settings', note: 'Optional' },
    { text: 'Choose your test repository', done: ok('repository'), to: 'settings', note: 'Optional. Use your own, or create one from our sample. Without either, download the tests from each run.' },
    { text: 'Start the first run', done: runs > 0, to: 'new', note: '' },
  ];
  if (runs > 0 && ok('target')) return null;
  return (
    <section className="card" aria-labelledby="setup">
      <h2 id="setup">Set up your workspace</h2>
      <ol className="steps">
        {steps.map((s) => (
          <li key={s.text}>
            <span className={`status ${s.done ? 'ok' : ''}`}>{s.done ? 'Done' : 'To do'}</span>
            <span><Link to={link(s.to)}>{s.text}</Link> <small>{s.note}</small></span>
          </li>
        ))}
      </ol>
    </section>
  );
}

export function RunsPage() {
  const { org, base, workspace, role } = usePlace();
  const runs = useQuery({
    queryKey: ['runs', workspace.id],
    queryFn: () => api<Summary[]>('GET', `${base}/runs`),
    refetchInterval: 5_000,
  });
  const knowledge = useQuery({
    queryKey: ['knowledge', workspace.id],
    queryFn: () => api<Knowledge[]>('GET', `${base}/uploads`),
  });
  const waiting = runs.data?.filter((r) => r.status === 'waiting') ?? [];
  return (
    <>
      <div className="row between">
        <h1>{workspace.name}</h1>
        {can(role, 'tester') && <Link className="button main" to={`/orgs/${org}/new`}>New run</Link>}
      </div>
      <Problem error={runs.error} />
      {runs.data && (
        <Checklist
          workspace={workspace}
          knowledge={knowledge.data?.filter((k) => k.status === 'ready').length ?? 0}
          runs={runs.data.length}
          link={(page) => `/orgs/${org}/${page}`}
        />
      )}
      {waiting.length > 0 && (
        <section className="card review" aria-labelledby="waiting">
          <h2 id="waiting">Waiting for a person</h2>
          {waiting.map((r) => (
            <p key={r.id}>
              <Link to={`/orgs/${org}/runs/${r.id}`}>{r.title}</Link>: {GATE[r.waiting_for ?? '']?.title}
            </p>
          ))}
        </section>
      )}
      {runs.data && runs.data.length > 0 && (
        <div className="card scroll">
          <table>
            <thead><tr><th>Run</th><th>Kind</th><th>Status</th><th>Result</th><th>Started</th></tr></thead>
            <tbody>
              {runs.data.map((r) => (
                <tr key={r.id}>
                  <td><Link to={`/orgs/${org}/runs/${r.id}`}>{r.title}</Link></td>
                  <td>{MODE[r.mode]}</td>
                  <td><Status value={r.status} /></td>
                  <td>{r.dry_run ? 'Dry run, sample answers' : r.result}</td>
                  <td>{when(r.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
