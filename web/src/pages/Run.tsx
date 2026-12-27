import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router';
import { can, usePlace } from '../App';
import { api, follow } from '../api';
import type { Run } from '../types';
import { Code, Problem, Status, when } from '../ui';
import { CAUSE, GATE, MODE, NEXT, STEP } from '../words';
import { Review } from './Review';

type Step = { id: number; at: string; step: string; detail: string };
const ENDED = ['done', 'failed', 'cancelled', 'rejected', 'needs_clarification'];

export function RunPage() {
  const { org, role } = usePlace();
  const { run: id = '' } = useParams();
  const queries = useQueryClient();
  const [steps, setSteps] = useState<Step[]>([]);
  const [lost, setLost] = useState(false);
  const run = useQuery({
    queryKey: ['run', id],
    queryFn: () => api<Run>('GET', `/orgs/${org}/runs/${id}`),
    refetchInterval: (q) => (ENDED.includes(q.state.data?.status ?? '') ? false : 20_000),
  });
  const reload = () => void queries.invalidateQueries({ queryKey: ['run', id] });

  useEffect(() => {
    const stop = new AbortController();
    let last = 0;
    let ended = false;
    setSteps([]);
    void (async () => {
      while (!stop.signal.aborted && !ended) {
        try {
          await follow(`/orgs/${org}/runs/${id}/events?after=${last}`, (kind, data) => {
            setLost(false);
            if (kind === 'step') {
              const step = data as Step;
              last = step.id;
              setSteps((s) => [...s, step]);
            } else if (kind === 'end') ended = true;
            if (kind !== 'step') void queries.invalidateQueries({ queryKey: ['run', id] });
          }, stop.signal);
        } catch {
          if (!stop.signal.aborted) setLost(true);
        }
        if (!ended) await new Promise((r) => setTimeout(r, 2_000)); // then go on after `last`
      }
    })();
    return () => stop.abort();
  }, [org, id, queries]);

  const cancel = useMutation({
    mutationFn: () => api('POST', `/orgs/${org}/runs/${id}/cancel`),
    onSuccess: reload,
  });
  if (run.error) return <Problem error={run.error} />;
  if (!run.data) return <p aria-busy="true">Loading…</p>;
  const r = run.data;
  const active = !ENDED.includes(r.status);
  return (
    <>
      <div className="row between">
        <h1>{r.title}</h1>
        <div className="row">
          <span role="status"><Status value={r.status} /></span>
          {active && can(role, 'tester') && (
            <button className="danger" onClick={() => cancel.mutate()} disabled={cancel.isPending}>Cancel run</button>
          )}
        </div>
      </div>
      <p className="muted">
        {MODE[r.mode]}, started by {r.created_by}, {when(r.created_at)}. {r.tokens.toLocaleString()} tokens
        {r.cost_usd > 0 ? `, about $${r.cost_usd.toFixed(2)}` : ''}.
      </p>
      <Problem error={cancel.error} />
      {lost && active && <p className="problem" role="alert">Connection lost. Trying again; the run goes on.</p>}
      {r.dry_run && <p className="card"><strong>Dry run.</strong> These are sample answers to show the steps. No test was written or run for your story.</p>}
      {r.error && <Problem error={r.error} />}
      {r.status === 'running' && (
        <p className="card" role="status">{NEXT[r.step] ?? 'Working'}…</p>
      )}
      {r.status === 'waiting' && r.question && <Review key={r.question_id} org={org} run={r} onDone={reload} />}
      <RunReport run={r} />
      <Results run={r} org={org} />
      <section className="card" aria-labelledby="timeline">
        <h2 id="timeline">Timeline</h2>
        <ol className="timeline">
          {steps.map((s) => (
            <li key={s.id}>
              <time className="time" dateTime={s.at}>{new Date(s.at).toLocaleTimeString()}</time>
              <span>{STEP[s.step] ?? s.step}{said(s) && <><br /><small className="story">{said(s)}</small></>}</span>
            </li>
          ))}
        </ol>
      </section>
    </>
  );
}

/** The engine's short notes, in the reader's words. */
const said = ({ step, detail }: Step) =>
  step === 'waiting' ? (GATE[detail]?.title ?? detail)
  : detail === 'stub' ? 'Sample answer'
  : detail
    .replace(/^approved=True/, 'Approved')
    .replace(/^approved=False/, 'Rejected')
    .replace(/^file_bugs=(\d+)/, 'Bugs approved to file: $1')
    .replace(/^filed=-/, 'Nothing filed')
    .replace(/^filed=/, 'Filed: ')
    .replace(/ error=/, step.startsWith('file_') ? '. Jira answered: ' : ' error=');

/** The short run report: two questions, each answered yes, or no with the reason. */
function RunReport({ run }: { run: Run }) {
  const items = run.outcome.run_report;
  if (!items?.length) return null;
  const page = run.files.find((f) => f.path === 'run-report.html');
  return (
    <section className="card" aria-labelledby="run-report">
      <h2 id="run-report">Run report</h2>
      <ul>
        {items.map((i) => (
          <li key={i.question}><strong>{i.question}</strong> {i.done ? 'Yes' : 'No'}. {i.detail}</li>
        ))}
      </ul>
      {page && <p><a href={safe(page.url)}>{page.label}</a></p>}
    </section>
  );
}

function Results({ run, org }: { run: Run; org: string }) {
  const o = run.outcome;
  if (!o.outcomes?.length && (!ENDED.includes(run.status) || !(o.tests?.length || o.questions?.length))) return null;
  return (
    <section className="card" aria-labelledby="results">
      <h2 id="results">Results{o.summary && `: ${o.summary}`}</h2>
      {o.pull_request && <p className="good">Pull request: <a href={safe(o.pull_request)} target="_blank" rel="noreferrer">{o.pull_request}</a></p>}
      {!!o.defects?.length && <p>Jira: {o.defects.map((d) => `${d.key}${d.created ? '' : ' (existed)'}`).join(', ')}</p>}
      {run.status === 'needs_clarification' && <><p>The story can’t be tested until this is answered. Add it to the story and start again:</p><ul>{o.questions?.map((q) => <li key={q}>{q}</li>)}</ul></>}
      {!!o.sources?.length && <p>Sources: {o.sources.map((s) => (s.ref === 'inline' ? 'typed story' : `${s.kind} ${s.title || s.ref}`)).join(', ')}</p>}
      {o.outcomes?.map((t) => {
        const why = o.diagnoses?.find((d) => d.test_id === t.test_id);
        return (
          <details key={t.test_id} open={t.status !== 'passed'}>
            <summary><span className={`status ${t.status}`}>{t.status === 'passed' ? 'Passed' : t.status === 'skipped' ? 'Skipped' : 'Failed'}</span> {t.title || t.test_id} <small>{(t.duration_ms / 1000).toFixed(1)} s</small></summary>
            {why && <p>{CAUSE[why.category] ?? why.category}. {why.root_cause} <br />Suggestion: {why.suggested_fix}</p>}
            {t.error && <Code label="Error">{t.error}</Code>}
          </details>
        );
      })}
      {o.repo_check && <p>In your repository: {o.repo_check.ran ? `${o.repo_check.outcomes.filter((x) => x.status === 'passed').length} of ${o.repo_check.outcomes.length} passed` : 'not run'}. {o.repo_check.detail}</p>}
      {!!run.files.length && <><h3>Files</h3><ul>{run.files.map((f) => <li key={f.path}><a href={safe(f.url)}>{f.label}</a></li>)}</ul></>}
      {!!o.tests?.length && run.status === 'done' && !run.dry_run && <p><Link className="button" to={`/orgs/${org}/new?source=${run.id}`}>Run these tests again</Link></p>}
    </section>
  );
}

/** Only web links: a value from a run never becomes a javascript: address. */
export const safe = (url: string) => (/^https?:\/\//.test(url) ? url : undefined);
