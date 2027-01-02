import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import { can, usePlace } from '../App';
import { api } from '../api';
import { MapHelp, SETUP, SetupSteps } from '../help';
import { LogoCard } from '../logo';
import type { Chroma, Config, Workspace } from '../types';
import { Code, Field, Problem, Text, when } from '../ui';

const NEW_CHROMA: Chroma = {
  name: '', host: '', port: 443, ssl: true, tenant: 'default_tenant', database: 'default_database',
  collection: '', embedding_model: 'nomic-embed-text', token_header: 'Authorization', unlabelled_is_internal: false,
};

const MAX_MAP = 20_000; // characters, as the server's AppMap

const NEW_REPOSITORY = { full_name: '', branch: 'main', project: 'chromium', installation_id: null };

export function SettingsPage() {
  const { org, workspace, base, role } = usePlace();
  const queries = useQueryClient();
  const [name, setName] = useState(workspace.name);
  const [c, setC] = useState<Config>(workspace.config);
  const [added, setAdded] = useState(-1); // the knowledge server just added: show it
  const [secrets, setSecrets] = useState<Record<string, string>>({});
  const [mapProblem, setMapProblem] = useState('');
  const saved = workspace.config.repository;
  const [savedOwner = '', savedName = ''] = saved?.from_sample ? saved.full_name.split('/') : ['', 'agentic-qa-tests'];
  const [owner, setOwner] = useState(savedOwner);
  const [newName, setNewName] = useState(savedName);
  const admin = can(role, 'admin');
  const t = c.target;
  const target = (part: Partial<Config['target']>) => setC({ ...c, target: { ...t, ...part } });

  // The settings, then the typed secrets (write-only).
  const store = async (config: Config) => {
    const current = queries.getQueryData<Workspace>(['workspace', workspace.id]) ?? workspace;
    await api('PUT', base, { name, version: current.version, config });
    for (const [key, value] of Object.entries(secrets))
      if (value) await api('PUT', `${base}/secrets/${encodeURIComponent(key)}`, { value });
    setSecrets({});
  };
  // Save, then test this one connection.
  const save = useMutation({
    mutationFn: async (connection: string | null) => {
      await store(c);
      if (connection && connection !== 'app_map') await api('POST', `${base}/checks/${encodeURIComponent(connection)}`);
    },
    onSettled: () => queries.invalidateQueries({ queryKey: ['workspace', workspace.id] }),
  });
  const install = useMutation({
    mutationFn: () => api<{ url: string }>('GET', `${base}/github`),
    onSuccess: ({ url }) => location.assign(url),
  });

  // The person agrees on GitHub's page; the server then creates the repository and comes back here.
  const create = useMutation({
    mutationFn: async () => {
      await store({ ...c, repository: null }); // the page is left: keep what was typed elsewhere
      return api<{ url: string }>('POST', `${base}/github/repository`, { full_name: `${owner}/${newName}` });
    },
    onSuccess: ({ url }) => location.assign(url),
    onSettled: () => queries.invalidateQueries({ queryKey: ['workspace', workspace.id] }),
  });

  const secret = (key: string, label: string) => {
    const set = workspace.secrets[key];
    return (
      <Text
        label={label}
        type="password"
        autoComplete="new-password"
        value={secrets[key] ?? ''}
        onChange={(v) => setSecrets({ ...secrets, [key]: v })}
        hint={set ? `Set on ${when(set.set_at)}. Type a new one to replace it.` : 'Not set. Stored encrypted; nobody can read it back.'}
      />
    );
  };
  const section = (connection: string, title: string, about: string, children: ReactNode, remove?: () => void, key = connection) => {
    // the result of the repository that a new one replaces would only confuse
    const check = connection === 'repository' && creating && saved ? undefined : workspace.checks[connection];
    const empty = !remove && connection !== 'target'; // not set up: nothing to test
    return (
      <section className="card" key={key} aria-label={title}>
        <h2>{title}</h2>
        <p className="muted">{about}</p>
        {/* in place, not a link: leaving the page would lose what was typed */}
        <details className="how"><summary>How to set this up</summary><SetupSteps of={SETUP[connection.split('.')[0] as keyof typeof SETUP]} /></details>
        <fieldset disabled={!admin}>{children}</fieldset>
        <div role="status">
          {check?.status === 'testing' && <p>Testing the connection…</p>}
          {check?.status === 'ok' && <p className="good">{check.message}</p>}
          {check?.status === 'failed' && <p className="problem">{check.message}</p>}
        </div>
        {admin && !empty && (
          <div className="row">
            <button className="main" disabled={save.isPending} onClick={() => save.mutate(connection)}>Save and test connection</button>
            {remove && <button className="danger" onClick={remove}>Remove</button>}
          </div>
        )}
        {save.variables === connection && <Problem error={save.error} />}
      </section>
    );
  };

  const readMap = async (file: File | undefined) => {
    if (!file) return;
    const text = (await file.text()).trim();
    const problem = !/\.(md|txt)$/i.test(file.name) ? 'is not a Markdown (.md) or text file'
      : !text ? 'is empty'
      : /[\0\uFFFD]/.test(text) ? 'is not plain text in UTF-8'
      : text.length > MAX_MAP ? `has ${text.length.toLocaleString()} characters; the most is ${MAX_MAP.toLocaleString()}. Keep pages, elements and journeys, and leave out code`
      : '';
    setMapProblem(problem && `${file.name} ${problem}.`);
    if (!problem) setC((now) => ({ ...now, app_map: { name: file.name, text } }));
  };
  const map = c.app_map;
  const savedMap = workspace.config.app_map;
  const mapChanged = map?.text !== savedMap?.text || map?.name !== savedMap?.name;

  const users = t.users;
  // "I don't have a repository": we create one from the sample. Once it is connected, it is
  // shown like any other repository.
  const fromSample = !c.repository || !!c.repository.from_sample;
  const creating = fromSample && !(c.repository && saved?.installation_id);
  const unreachable = creating && saved?.from_sample && !saved.installation_id ? saved.full_name : '';
  const hasApp = workspace.github.available;
  const repository = (part: Partial<NonNullable<Config['repository']>>) =>
    setC({ ...c, repository: { ...(c.repository ?? NEW_REPOSITORY), ...part } });
  const addChroma = () => {
    let n = 1;
    while (c.chroma.some((s) => s.name === `server-${n}`)) n++;
    setAdded(c.chroma.length);
    setC({ ...c, chroma: [...c.chroma, { ...NEW_CHROMA, name: `server-${n}` }] });
  };
  const chroma = (i: number, part: Partial<Chroma>) =>
    setC({ ...c, chroma: c.chroma.map((s, n) => (n === i ? { ...s, ...part } : s)) });
  return (
    <>
      <h1>Settings</h1>
      {!admin && <p className="muted">Only an admin can change settings.</p>}
      {section('target', 'Application under test', 'Required. Use a test environment, never production: the tests create and change data.', (
        <>
          <div className="choices" style={{ marginBottom: '1rem' }}>
            <label><input type="radio" name="kind" checked={t.kind === 'demo'} onChange={() => target({ kind: 'demo', name: 'Demo shop', description: 'a web shop', start_path: '/login' })} /> Demo shop<span>A sample application, started for each run</span></label>
            <label><input type="radio" name="kind" checked={t.kind === 'external'} onChange={() => target({ kind: 'external', name: t.kind === 'demo' ? '' : t.name, description: 'a web application' })} /> My application<span>A test URL we can reach</span></label>
          </div>
          {t.kind === 'demo' ? (
            <label className="check"><input type="checkbox" checked={t.demo_variant === 'v2'} onChange={(e) => target({ demo_variant: e.target.checked ? 'v2' : 'v1' })} /> <span>Use the redesigned shop <small>Run an earlier run’s tests again to see broken locators being repaired.</small></span></label>
          ) : (
            <>
              <div className="grid">
                <Text label="Name" value={t.name} onChange={(v) => target({ name: v })} maxLength={40} />
                <Text label="What it is" value={t.description} onChange={(v) => target({ description: v })} maxLength={40} hint="For example: a help desk" />
                <Text label="Test URL" type="url" value={t.base_url} onChange={(v) => target({ base_url: v })} placeholder="https://test.example.com" />
                <Text label="Start page" value={t.start_path} onChange={(v) => target({ start_path: v })} hint="Usually the sign-in page" />
              </div>
              <Field label="Other allowed sites" hint="Sign-in domains or CDNs your pages need, one per line. Everything else is blocked.">
                {(props) => <textarea {...props} style={{ minHeight: '4rem' }} value={t.allowed_origins.join('\n')} onChange={(e) => target({ allowed_origins: e.target.value.split('\n') })} onBlur={() => target({ allowed_origins: t.allowed_origins.map((o) => o.trim()).filter(Boolean) })} />}
              </Field>
              <h3>Test users</h3>
              {users.map((u, i) => (
                <div className="grid" key={i}>
                  <Text label="Short name" value={u.name} pattern="[a-z][a-z0-9_]*" hint="For example: admin" onChange={(v) => target({ users: users.map((x, n) => (n === i ? { ...x, name: v } : x)) })} />
                  <Text label="Sign-in name" value={u.username} onChange={(v) => target({ users: users.map((x, n) => (n === i ? { ...x, username: v } : x)) })} />
                  {u.name && secret(`target.${u.name}`, `Password of ${u.name}`)}
                  <p><button type="button" className="danger" onClick={() => target({ users: users.filter((_, n) => n !== i) })}>Remove {u.name || 'user'}</button></p>
                </div>
              ))}
              <p><button type="button" onClick={() => target({ users: [...users, { name: '', username: '' }] })}>Add a test user</button></p>
              {workspace.proof.required && <p>Show that the site is yours: publish <code>/.well-known/agentic-qa.txt</code> with only <code>{workspace.proof.token}</code></p>}
              <Field label="Variables for your repository’s tests" hint="One per line: NAME=value. {{user:admin}} and {{secret:admin}} insert a test user. BASE_URL is always set.">
                {(props) => (
                  <textarea {...props} style={{ minHeight: '4rem' }} defaultValue={Object.entries(t.repo_env).map(([k, v]) => `${k}=${v}`).join('\n')}
                    onBlur={(e) => target({ repo_env: Object.fromEntries(e.target.value.split('\n').filter((l) => l.includes('=')).map((l) => [l.slice(0, l.indexOf('=')).trim(), l.slice(l.indexOf('=') + 1).trim()])) })} />
                )}
              </Field>
            </>
          )}
        </>
      ))}
      <section className="card" aria-label="App map">
        <h2>App map</h2>
        <p className="muted">
          Optional. A Markdown file made from your application’s knowledge graph: its pages, elements, where they lead, and user
          journeys. It helps the explorer find its way. It is a hint only: what the page shows wins.
        </p>
        <details className="how"><summary>What to put in the file</summary><MapHelp /></details>
        {workspace.app_map?.used === false && <p className="problem">This server’s settings don’t use the map. Ask the person who runs it to turn on SERVER_EXPLORE_SUBGRAPH.</p>}
        {map ? (
          <>
            <p><strong>{map.name}</strong> <span className="muted">({map.text.length.toLocaleString()} characters{mapChanged && ', not saved yet'})</span></p>
            <details><summary>Show the map</summary><Code label={`Content of ${map.name}`}>{map.text}</Code></details>
          </>
        ) : (
          <p>{t.kind === 'demo' ? 'No file added: the demo shop’s own map is used.' : 'No file added.'}</p>
        )}
        <fieldset disabled={!admin}>
          <Field label={map ? 'Replace the file' : 'Add a file'} hint={`.md or .txt, up to ${MAX_MAP.toLocaleString()} characters. Don’t include passwords: everyone in this organisation can read it, and it is sent to the AI model.`}>
            {(props) => <input {...props} type="file" accept=".md,.txt" onChange={(e) => { const input = e.target; void readMap(input.files?.[0]).finally(() => { input.value = ''; }); }} />}
          </Field>
        </fieldset>
        <Problem error={mapProblem} />
        {admin && (map || mapChanged) && (
          <div className="row">
            <button className="main" disabled={save.isPending || !mapChanged} onClick={() => save.mutate('app_map')}>Save app map</button>
            {map && <button className="danger" onClick={() => { setMapProblem(''); setC({ ...c, app_map: null }); }}>Remove</button>}
          </div>
        )}
        {save.variables === 'app_map' && <Problem error={save.error} />}
        {save.variables === 'app_map' && save.isSuccess && !mapChanged && <p role="status" className="good">Saved. New runs use it.</p>}
      </section>
      {c.chroma.map((s, i) => section(`chroma.${s.name}`, `Knowledge server ${s.name}`, 'A Chroma index you already have. It is only read.', (
        <>
          <div className="grid">
            <Text label="Name" value={s.name} autoFocus={i === added} onChange={(v) => chroma(i, { name: v })} />
            <Text label="Host" value={s.host} onChange={(v) => chroma(i, { host: v })} placeholder="chroma.example.com" />
            <Text label="Port" type="number" value={String(s.port)} onChange={(v) => chroma(i, { port: Number(v) })} />
            <Text label="Tenant" value={s.tenant} onChange={(v) => chroma(i, { tenant: v })} />
            <Text label="Database" value={s.database} onChange={(v) => chroma(i, { database: v })} />
            <Text label="Collection" value={s.collection} onChange={(v) => chroma(i, { collection: v })} />
            <Text label="Embedding model" value={s.embedding_model} onChange={(v) => chroma(i, { embedding_model: v })} hint="The one that built the collection. OpenAI: openai:text-embedding-3-small" />
            <Field label="Token header">{(p) => <select {...p} value={s.token_header} onChange={(e) => chroma(i, { token_header: e.target.value as Chroma['token_header'] })}><option>Authorization</option><option>X-Chroma-Token</option></select>}</Field>
            {s.name && secret(`chroma.${s.name}`, 'Token')}
          </div>
          <label className="check"><input type="checkbox" checked={s.ssl} onChange={(e) => chroma(i, { ssl: e.target.checked })} /> Use TLS</label>
          <label className="check"><input type="checkbox" checked={s.unlabelled_is_internal} onChange={(e) => chroma(i, { unlabelled_is_internal: e.target.checked })} /> <span>Treat unlabelled chunks as internal <small>Only if every chunk may be used in tests and reports.</small></span></label>
        </>
      ), () => { setAdded(-1); setC({ ...c, chroma: c.chroma.filter((_, n) => n !== i) }); }, `chroma-${i}`))}
      {admin && (
        <section className="card" aria-label="Add a knowledge server">
          <h2>Knowledge servers</h2>
          <p className="muted">Connect a Chroma index you already have. To use files instead, upload them on the Additional Knowledge page.</p>
          <button type="button" onClick={addChroma}>Add a knowledge server</button>
        </section>
      )}
      {section('jira', 'Jira', 'Read stories from one project and file approved bugs in it. Use the API token of a user made for this.', c.jira ? (
        <div className="grid">
          <Text label="Site" type="url" value={c.jira.url} onChange={(v) => setC({ ...c, jira: { ...c.jira!, url: v } })} placeholder="https://your-site.atlassian.net" />
          <Text label="Email" type="email" value={c.jira.email} onChange={(v) => setC({ ...c, jira: { ...c.jira!, email: v } })} />
          <Text label="Project key" value={c.jira.project} onChange={(v) => setC({ ...c, jira: { ...c.jira!, project: v.toUpperCase() } })} placeholder="KAN" />
          {secret('jira', 'API token')}
        </div>
      ) : <button type="button" onClick={() => setC({ ...c, jira: { url: '', email: '', project: '' } })}>Set up Jira</button>, c.jira ? () => setC({ ...c, jira: null }) : undefined)}
      {section('confluence', 'Confluence', 'Read pages as story sources, only from the spaces you list.', c.confluence ? (
        <div className="grid">
          <Text label="Site" type="url" value={c.confluence.url} onChange={(v) => setC({ ...c, confluence: { ...c.confluence!, url: v } })} placeholder="https://your-site.atlassian.net" />
          <Text label="Email" type="email" value={c.confluence.email} onChange={(v) => setC({ ...c, confluence: { ...c.confluence!, email: v } })} />
          <Text label="Space keys" value={c.confluence.spaces.join(',')} onChange={(v) => setC({ ...c, confluence: { ...c.confluence!, spaces: v.split(',').map((s) => s.trim()) } })} hint="Separated by commas" />
          {secret('confluence', 'API token')}
        </div>
      ) : <button type="button" onClick={() => setC({ ...c, confluence: { url: '', email: '', spaces: [] } })}>Set up Confluence</button>, c.confluence ? () => setC({ ...c, confluence: null }) : undefined)}
      {section('repository', 'Test repository', 'Optional. A Playwright (TypeScript) repository on GitHub for your tests. It adds: reuse of page objects and style, runs of existing tests, and pull requests. Results arrive as a branch and a pull request, never on the main branch.', (
        <>
          <div className="choices" style={{ marginBottom: '1rem' }}>
            <label><input type="radio" name="repository" checked={fromSample} onChange={() => setC({ ...c, repository: null })} /> Create one from our sample<span>I don’t have a repository</span></label>
            <label><input type="radio" name="repository" checked={!fromSample} onChange={() => setC({ ...c, repository: NEW_REPOSITORY })} /> Use my own repository<span>One you already have on GitHub</span></label>
          </div>
          {creating ? (
            <>
              <p>
                A sample repository will be cloned into your GitHub account or organisation for creating your automation testcases.
                It is a private copy of <a href={`https://github.com/${workspace.sample.repository}`} target="_blank" rel="noreferrer">{workspace.sample.repository}</a>, with a
                sample login test written for the demo shop. The copy belongs to you.
              </p>
              {hasApp ? (
                <>
                  <div className="grid">
                    <Text label="GitHub account or organisation" value={owner} onChange={(v) => setOwner(v.trim().replace(/^https:\/\/github\.com\//, '').replace(/\/$/, ''))} maxLength={60} placeholder="your-organisation" />
                    <Text label="Repository name" value={newName} onChange={(v) => setNewName(v.trimStart().replace(/\s+/g, '-'))} maxLength={100} />
                  </div>
                  <p>{owner && newName ? <>Will be created as <strong>{owner}/{newName}</strong>.</> : 'Enter where to create it, and its name.'}</p>
                  <p><button type="button" className="main" disabled={!owner || !newName || create.isPending || create.isSuccess} onClick={() => create.mutate()}>Create repository</button> <small>GitHub asks you to confirm, then brings you back here.</small></p>
                  <Problem error={create.error} />
                  {unreachable && <p>{unreachable} is saved here, but the GitHub App isn’t connected to it. If it already exists on GitHub: <button type="button" onClick={() => install.mutate()}>Install the GitHub App</button></p>}
                </>
              ) : <p className="problem">This server has no GitHub App, so it can’t create repositories. Use a public repository of your own instead.</p>}
            </>
          ) : (
            <>
              <div className="grid">
                <Text label="Repository" value={c.repository?.full_name ?? ''} onChange={(v) => repository({ full_name: v.trim().replace(/^https:\/\/github\.com\//, '').replace(/\.git$/, '').replace(/^([^/]+\/[^/]+)\/.*$/, '$1') })} placeholder="owner/name" />
                <Text label="Branch" value={c.repository?.branch ?? ''} onChange={(v) => repository({ branch: v })} />
                <Text label="Playwright project" value={c.repository?.project ?? ''} onChange={(v) => repository({ project: v })} />
              </div>
              {saved?.installation_id && saved.full_name === c.repository?.full_name ? <p className="good">The GitHub App is installed on this repository.</p>
                : hasApp ? <p><button type="button" onClick={() => install.mutate()}>Install the GitHub App</button> <small>Needed for private repositories and pull requests. Save first.</small></p>
                : <p className="muted">This server has no GitHub App: public repositories can be read, but no pull requests opened.</p>}
            </>
          )}
          <Problem error={install.error} />
        </>
      ), creating ? undefined : () => setC({ ...c, repository: null }))}
      <LogoCard org={org} admin={admin} />
      {admin && (
        <section className="card">
          <h2>Workspace</h2>
          <Text label="Name" value={name} onChange={setName} maxLength={80} />
          <div className="row">
            <button className="main" disabled={save.isPending} onClick={() => save.mutate(null)}>Save all settings</button>
          </div>
          {save.variables === null && <Problem error={save.error} />}
          {save.isSuccess && save.variables === null && <p role="status" className="good">Saved.</p>}
        </section>
      )}
    </>
  );
}
