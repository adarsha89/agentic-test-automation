import { useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router';
import { usePlace } from '../App';
import { api, upload } from '../api';
import type { Run, Summary } from '../types';
import { Field, Problem, Text, when } from '../ui';
import { MODE } from '../words';

type Mode = keyof typeof MODE;
const ABOUT: Record<Mode, string> = {
  create: 'From a story to reviewed, running tests',
  rerun: 'All or some tests of an earlier run',
  repo_tests: 'Existing tests from your repository',
};
const words = (text: string) => text.split(/[\n,]/).map((w) => w.trim()).filter(Boolean);

export function NewRunPage() {
  const { org, base, workspace } = usePlace();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const ok = (name: string) => workspace.checks[name]?.status === 'ok';
  const [mode, setMode] = useState<Mode>(params.get('source') ? 'rerun' : 'create');
  const [title, setTitle] = useState('');
  const [story, setStory] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [jira, setJira] = useState('');
  const [pages, setPages] = useState('');
  const [focus, setFocus] = useState('');
  const [most, setMost] = useState(String(workspace.default_scenarios));
  const [useRepo, setUseRepo] = useState(ok('repository'));
  const [pr, setPr] = useState(false);
  const [bugs, setBugs] = useState(false);
  const [dry, setDry] = useState(false);
  const [source, setSource] = useState(params.get('source') ?? '');
  const [chosen, setChosen] = useState<string[]>([]);
  const [patterns, setPatterns] = useState('');
  const [branch, setBranch] = useState('');
  const canPr = ok('repository') && !!workspace.config.repository?.installation_id;

  const earlier = useQuery({
    queryKey: ['runs', workspace.id],
    queryFn: () => api<Summary[]>('GET', `${base}/runs`),
    enabled: mode === 'rerun',
  });
  const selected = useQuery({
    queryKey: ['run', source],
    queryFn: () => api<Run>('GET', `/orgs/${org}/runs/${source}`),
    enabled: mode === 'rerun' && !!source,
  });

  const start = useMutation({
    mutationFn: async () => {
      const uploads: string[] = [];
      if (mode === 'create')
        for (const file of files) uploads.push((await upload(base, file, 'story')).id);
      const common = { mode, title, file_bugs: bugs && !dry };
      const body =
        mode === 'create'
          ? {
              ...common,
              story,
              uploads,
              jira: jira.trim() || null,
              confluence: words(pages),
              focus: focus.trim(),
              max_scenarios: Number(most),
              use_repository: useRepo && !dry,
              open_pull_request: useRepo && pr && !dry,
              dry_run: dry,
            }
          : mode === 'rerun'
            ? { ...common, source_run: source, tests: chosen }
            : { ...common, tests: words(patterns), branch: branch || null, open_pull_request: pr };
      return api<{ id: string }>('POST', `${base}/runs`, body);
    },
    onSuccess: ({ id }) => navigate(`/orgs/${org}/runs/${id}`),
  });

  return (
    <form onSubmit={(e) => { e.preventDefault(); start.mutate(); }}>
      <h1>New run</h1>
      {!ok('target') && (
        <p className="problem">
          First set and test the application in <Link to={`/orgs/${org}/settings`}>Settings</Link>. Until
          then only a dry run works.
        </p>
      )}
      <fieldset className="card">
        <legend>What do you want to do?</legend>
        <div className="choices">
          {(Object.keys(MODE) as Mode[]).map((m) => (
            <label key={m}>
              <input type="radio" name="mode" checked={mode === m} onChange={() => setMode(m)} /> {MODE[m]}
              <span>{ABOUT[m]}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <section className="card">
        <Text label="Name (optional)" value={title} onChange={setTitle} maxLength={200} />
        {mode === 'create' && (
          <>
            <p className="muted">Give one to four sources. If they disagree, you are asked.</p>
            <Field label="Story">
              {(props) => (
                <textarea {...props} value={story} maxLength={20000} onChange={(e) => setStory(e.target.value)}
                  placeholder="As a customer I can … so that …" />
              )}
            </Field>
            <Field label="Story files" hint="Markdown, text or PDF, up to 1 MB each">
              {(props) => (
                <input {...props} type="file" multiple accept=".md,.txt,.pdf" onChange={(e) => setFiles([...(e.target.files ?? [])])} />
              )}
            </Field>
            {ok('jira') && <Text label="Jira issue" hint={`From project ${workspace.config.jira?.project}`} value={jira} onChange={setJira} placeholder={`${workspace.config.jira?.project}-7`} />}
            {ok('confluence') && (
              <Field label="Confluence pages" hint="Page links or ids, one per line">
                {(props) => <textarea {...props} style={{ minHeight: '4rem' }} value={pages} onChange={(e) => setPages(e.target.value)} />}
              </Field>
            )}
            <Field label="What to cover (optional)" hint="Part of the story, for example: only the required-field errors. Empty: every acceptance criterion.">
              {(props) => <textarea {...props} style={{ minHeight: '4rem' }} maxLength={500} value={focus} onChange={(e) => setFocus(e.target.value)} />}
            </Field>
            <Text label="Maximum test cases" hint={`1 to ${workspace.max_scenarios}. Each one adds to the time a run takes; every criterion chosen above is covered whatever the number.`}
              type="number" required min={1} max={workspace.max_scenarios} step={1} value={most} onChange={setMost} />
            {ok('repository') && (
              <label className="check">
                <input type="checkbox" checked={useRepo} onChange={(e) => setUseRepo(e.target.checked)} />
                Plan and write for {workspace.config.repository?.full_name}
              </label>
            )}
            {!ok('repository') && (
              <p className="muted">
                You can download the finished tests from the run. To reuse your own test code or get a
                pull request, choose a repository or create one from our sample in <Link to={`/orgs/${org}/settings`}>Settings</Link>.
              </p>
            )}
          </>
        )}
        {mode === 'rerun' && (
          <>
            <Field label="Earlier run">
              {(props) => (
                <select {...props} required value={source} onChange={(e) => { setSource(e.target.value); setChosen([]); }}>
                  <option value="">Choose a run</option>
                  {earlier.data?.filter((r) => r.mode !== 'repo_tests' && !r.dry_run && r.result).map((r) => (
                    <option key={r.id} value={r.id}>{r.title}, {when(r.created_at)}</option>
                  ))}
                </select>
              )}
            </Field>
            {selected.data?.outcome.tests && (
              <fieldset>
                <legend>Tests (none chosen: all)</legend>
                {selected.data.outcome.tests.flatMap((t) => t.scenarios).map((id) => (
                  <label className="check" key={id}>
                    <input type="checkbox" checked={chosen.includes(id)}
                      onChange={(e) => setChosen(e.target.checked ? [...chosen, id] : chosen.filter((c) => c !== id))} />
                    {id}: {selected.data.outcome.scenarios?.find((s) => s.id === id)?.title}
                  </label>
                ))}
              </fieldset>
            )}
          </>
        )}
        {mode === 'repo_tests' && (
          <>
            {!ok('repository') && <p className="problem">Choose and test your repository in <Link to={`/orgs/${org}/settings`}>Settings</Link> first.</p>}
            <Field label="Which tests" hint="Folders, files, tags or titles, one per line. Empty: all.">
              {(props) => <textarea {...props} style={{ minHeight: '4rem' }} value={patterns} onChange={(e) => setPatterns(e.target.value)} placeholder="@smoke" />}
            </Field>
            <Text label="Branch" value={branch} onChange={setBranch} placeholder={workspace.config.repository?.branch ?? 'main'} />
          </>
        )}
        {mode !== 'rerun' && ok('repository') && (useRepo || mode === 'repo_tests') && (
          <label className="check">
            <input type="checkbox" disabled={!canPr} checked={pr && canPr} onChange={(e) => setPr(e.target.checked)} />
            <span>Open a pull request with approved changes {!canPr && <small>(needs the GitHub App, see Settings)</small>}</span>
          </label>
        )}
        {ok('jira') && !dry && (
          <label className="check">
            <input type="checkbox" checked={bugs} onChange={(e) => setBugs(e.target.checked)} />
            Draft Jira bugs for failures (you approve each text)
          </label>
        )}
        {mode === 'create' && (
          <label className="check">
            <input type="checkbox" checked={dry} onChange={(e) => setDry(e.target.checked)} />
            <span>Dry run <small>Sample answers, no model and no browser: shows you the steps in seconds.</small></span>
          </label>
        )}
      </section>
      <Problem error={start.error} />
      <button className="main" disabled={start.isPending}>{start.isPending ? 'Starting…' : 'Start run'}</button>
    </form>
  );
}
