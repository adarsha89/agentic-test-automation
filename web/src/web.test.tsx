import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { ReactNode } from 'react';
import { MemoryRouter, Outlet, Route, Routes } from 'react-router';
import { beforeEach, expect, test, vi } from 'vitest';
import { follow } from './api';
import { App } from './App';
import { signOut } from './auth';
import { SETUP } from './help';
import { CHECK, HelpPage } from './pages/Help';
import { NewRunPage } from './pages/NewRun';
import { codeOf, Review } from './pages/Review';
import { RunPage, safe } from './pages/Run';
import { Checklist } from './pages/Runs';
import { SettingsPage } from './pages/Settings';
import type { Question, Run, Workspace } from './types';
import { GATE } from './words';

vi.mock('./auth', () => ({ token: async () => 'token', signOut: vi.fn() }));
const sent = vi.fn();
const answer = (status: number, body: unknown) =>
  vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
    sent(url, init.body ? JSON.parse(String(init.body)) : undefined);
    return new Response(JSON.stringify(body), { status });
  });
const show = (ui: ReactNode) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  client.setQueryData(['logo', 'o1'], null); // no logo, and no request for one
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
};
const HASH = 'a'.repeat(64);
const run = (extra: Partial<Run> = {}) =>
  ({
    id: 'r1',
    status: 'waiting',
    question_id: 'q1',
    content_hash: HASH,
    can_answer: true,
    question: {
      kind: 'approve_scripts',
      files: [
        {
          path: 'sc-1.spec.ts',
          code: "<img src=x onerror=alert(1)> test('SC-1')",
          scenarios: [{ id: 'SC-1', title: 'Log in' }],
        },
      ],
    },
    ...extra,
  }) as Run;

beforeEach(() => sent.mockClear());

test('an account that is not enabled sees why, and can sign out', async () => {
  answer(403, { detail: 'Your account is not enabled yet.' });
  show(<App />);
  expect(await screen.findByRole('alert')).toHaveTextContent('Your account is not enabled yet.');
  await userEvent.click(screen.getByRole('button', { name: 'Sign out' }));
  expect(signOut).toHaveBeenCalled();
});

test('an approval names exactly what was on the screen', async () => {
  answer(202, null);
  const done = vi.fn();
  show(<Review org="o1" run={run()} onDone={done} />);
  await userEvent.type(screen.getByLabelText('Comment (optional)'), 'fine');
  await userEvent.click(screen.getByRole('button', { name: 'Approve and run' }));
  await waitFor(() => expect(done).toHaveBeenCalled());
  expect(sent).toHaveBeenCalledWith('/api/orgs/o1/runs/r1/decision', {
    question_id: 'q1',
    content_hash: HASH,
    approved: true,
    request_changes: false,
    answer: null,
    comment: 'fine',
  });
});

const CODE = 'SECRET_CODE';
const diff = `--- a/x.ts\n+++ b/x.ts\n@@ -1 +1 @@\n+${CODE}\n`;
const patch = { test_id: 'SC-1', rationale: 'renamed', confidence: 0.9, rerun: {}, old_locator: CODE, new_locator: CODE, diff };
test.each<Question>([
  { kind: 'approve_scripts', files: [{ path: 'sc-1.spec.ts', code: CODE, scenarios: [{ id: 'SC-1', title: 'Log in' }] }] },
  { kind: 'approve_heal', patches: [patch], assertion_patches: [{ test_id: 'SC-2', old: [CODE], new: [CODE], proof: ['seen'], diff }] },
  { kind: 'approve_repo_changes', branch: 'b', files: [{ path: 'x.ts', added: 1, removed: 0 }], diff },
  { kind: 'approve_pull_request', diff },
])('$kind: the code is in the download, never on the page', async (question) => {
  const saved: Blob[] = [];
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: (b: Blob) => (saved.push(b), 'blob:x'), revokeObjectURL: vi.fn() }));
  const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(document.body.textContent).not.toContain(CODE);
  await userEvent.click(screen.getByRole('button', { name: 'Download the code to review' }));
  expect(click).toHaveBeenCalledOnce();
  expect(saved).toHaveLength(1);
  expect(codeOf(question)).toContain(CODE);
  click.mockRestore();
});

test('the review of the tests shows the relative priority, when the plan has one', () => {
  const files = [{ path: 'sc-1.spec.ts', scenarios: [{ id: 'SC-1', title: 'Log in', relative_priority: 1 }, { id: 'SC-2', title: 'Old', relative_priority: null }] }];
  show(<Review org="o1" run={run({ question: { kind: 'approve_scripts', files } })} onDone={vi.fn()} />);
  expect(screen.getAllByText(/^Relative priority:/).map((p) => p.textContent)).toEqual(['Relative priority: 1']);
});

test('a finished run offers its files and shows no code', async () => {
  vi.stubGlobal('fetch', async (url: string) => String(url).includes('/events')
    ? new Response('event: end\ndata: {}\n\n')
    : new Response(JSON.stringify({
        id: 'r1', title: 'T', mode: 'create', status: 'done', step: '', tokens: 0, cost_usd: 0, created_by: 'a', created_at: '2026-12-14T00:00:00Z',
        error: '', dry_run: false, files: [{ label: 'Tests (ZIP)', path: 'tests.zip', url: 'https://s3/tests.zip' }],
        outcome: { tests: [{ path: 'sc-1.spec.ts', scenarios: ['SC-1'], code: CODE }], outcomes: [] },
      })));
  const place = { org: 'o1', role: 'admin' };
  show(<Routes><Route element={<Outlet context={place} />}><Route path="/" element={<RunPage />} /></Route></Routes>);
  expect(await screen.findByRole('link', { name: 'Tests (ZIP)' })).toHaveAttribute('href', 'https://s3/tests.zip');
  expect(document.body.textContent).not.toContain(CODE);
  expect(screen.getByText(/started by/).textContent).toBe('Create or update tests, started by a.'); // no time, no tokens
});

test('a failed run shows its run report', async () => {
  vi.stubGlobal('fetch', async (url: string) => String(url).includes('/events')
    ? new Response('event: end\ndata: {}\n\n')
    : new Response(JSON.stringify({
        id: 'r1', title: 'T', mode: 'create', status: 'failed', step: '', tokens: 0, cost_usd: 0, created_by: 'a', created_at: '2026-12-14T00:00:00Z',
        error: 'The runner stopped.', dry_run: false, files: [{ label: 'Run report', path: 'run-report.html', url: 'https://s3/run-report.html' }],
        outcome: { run_report: [
          { question: 'Were test cases created?', done: false, detail: 'The run failed before its first step.' },
          { question: 'Were bugs logged?', done: false, detail: '"File bugs" was off for this run.' },
        ] },
      })));
  const place = { org: 'o1', role: 'admin' };
  show(<Routes><Route element={<Outlet context={place} />}><Route path="/" element={<RunPage />} /></Route></Routes>);
  const report = await screen.findByRole('region', { name: 'Run report' });
  expect(report.textContent).toContain('Were test cases created? No. The run failed before its first step.');
  expect(report.textContent).toContain('Were bugs logged? No. "File bugs" was off for this run.');
  expect(screen.getByRole('link', { name: 'Run report' })).toHaveAttribute('href', 'https://s3/run-report.html');
});

test.each([[{}, true], [{ repository: { status: 'ok' } }, false]])('a new run says what a repository adds only without one', (checks, shown) => {
  const workspace = { id: 'w1', checks, max_scenarios: 20, default_scenarios: 4, config: { repository: { full_name: 'a/b' } } } as unknown as Workspace;
  const place = { workspace, org: 'o1', base: '/b', role: 'admin' };
  show(<Routes><Route element={<Outlet context={place} />}><Route path="/" element={<NewRunPage />} /></Route></Routes>);
  expect(screen.queryByText(/download the finished tests/) !== null).toBe(shown);
});

test('the number of test cases starts at the default and goes up to the server limit', async () => {
  const sent = vi.fn(async (_url: string, _init: RequestInit) => new Response(JSON.stringify({ id: 'r1' }), { status: 201 }));
  vi.stubGlobal('fetch', sent);
  const workspace = { id: 'w1', checks: { target: { status: 'ok' } }, max_scenarios: 20, default_scenarios: 4, config: {} } as unknown as Workspace;
  const place = { workspace, org: 'o1', base: '/b', role: 'admin' };
  show(<Routes><Route element={<Outlet context={place} />}><Route path="*" element={<NewRunPage />} /></Route></Routes>);
  const most = screen.getByLabelText('Maximum test cases');
  expect(most).toHaveValue(4);
  expect(most).toHaveAttribute('max', '20');
  await userEvent.clear(most);
  await userEvent.type(most, '12');
  await userEvent.type(screen.getByLabelText('What to cover (optional)'), 'only the errors ');
  await userEvent.click(screen.getByRole('button', { name: 'Start run' }));
  await vi.waitFor(() => expect(sent).toHaveBeenCalled());
  expect(JSON.parse(String(sent.mock.calls[0]?.[1].body))).toMatchObject({ max_scenarios: 12, focus: 'only the errors' });
});

test('a stale approval says so and loads the new content', async () => {
  answer(409, { detail: 'this was already answered' });
  const done = vi.fn();
  show(<Review org="o1" run={run()} onDone={done} />);
  await userEvent.click(screen.getByRole('button', { name: 'Reject' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('already answered');
  expect(done).toHaveBeenCalled();
});

test('someone who may not decide sees who can', () => {
  show(<Review org="o1" run={run({ can_answer: false })} onDone={vi.fn()} />);
  expect(screen.queryByRole('button', { name: 'Approve and run' })).toBeNull();
  expect(screen.getByText(/reviewer or admin/)).toBeInTheDocument();
});

test('only web addresses become links', () => {
  expect(safe('javascript:alert(1)')).toBeUndefined();
  expect(safe('https://github.com/a/b/pull/1')).toBe('https://github.com/a/b/pull/1');
});

test('the checklist needs only the target app', () => {
  const workspace = { checks: { target: { status: 'ok' } }, config: { chroma: [] } } as unknown as Workspace;
  const link = (p: string) => p;
  const { rerender } = render(<MemoryRouter><Checklist workspace={workspace} knowledge={0} runs={0} link={link} /></MemoryRouter>);
  expect(screen.getAllByText('To do')).toHaveLength(4);
  rerender(<MemoryRouter><Checklist workspace={workspace} knowledge={0} runs={1} link={link} /></MemoryRouter>);
  expect(screen.queryByText('Set up your workspace')).toBeNull();
});

test('events survive being cut into pieces', async () => {
  const pieces = ['id: 1\nevent: st', 'ep\ndata: {"id":1}\n', '\n: still here\n\nevent: end\ndata: {}\n\n'];
  vi.stubGlobal('fetch', async () =>
    new Response(new ReadableStream({
      start(c) { pieces.forEach((p) => c.enqueue(new TextEncoder().encode(p))); c.close(); },
    })));
  const seen: unknown[] = [];
  await follow('/x', (kind, data) => seen.push([kind, data]), new AbortController().signal);
  expect(seen).toEqual([['step', { id: 1 }], ['end', {}]]);
});

test('a new knowledge server is shown at once, and its name can be typed', async () => {
  const workspace = {
    id: 'w1', name: 'Main', version: 1, secrets: {}, checks: {}, github: { available: false }, sample: { repository: 'o/sample' },
    proof: { token: 't', required: false },
    config: {
      target: { kind: 'demo', name: 'Demo shop', description: '', base_url: '', start_path: '/login', allowed_origins: [], users: [], repo_env: {}, demo_variant: 'v1' },
      chroma: [], jira: null, confluence: null, repository: null,
    },
  } as unknown as Workspace;
  const place = { org: 'o1', workspace, base: '/b', role: 'admin' };
  show(<Routes><Route element={<Outlet context={place} />}><Route path="/" element={<SettingsPage />} /></Route></Routes>);
  await userEvent.click(screen.getByRole('button', { name: 'Add a knowledge server' }));
  const name = document.activeElement as HTMLInputElement; // focused, so it is in view
  expect(name.value).toBe('server-1');
  await userEvent.clear(name);
  await userEvent.type(name, 'shopflow-knowledge');
  expect(screen.getByRole('heading', { name: 'Knowledge server shopflow-knowledge' })).toBeTruthy();
  expect(document.activeElement).toBe(name);
});

const workspaceWith = (repository: unknown, app = true) =>
  ({
    id: 'w1', name: 'Main', version: 1, secrets: {}, checks: {}, github: { available: app },
    sample: { repository: 'owner/sample' }, proof: { token: 't', required: false },
    config: {
      target: { kind: 'demo', name: 'Demo shop', description: '', base_url: '', start_path: '/login', allowed_origins: [], users: [], repo_env: {}, demo_variant: 'v1' },
      chroma: [], jira: null, confluence: null, repository,
    },
  }) as unknown as Workspace;
const settings = (repository: unknown, app = true) => {
  const place = { org: 'o1', workspace: workspaceWith(repository, app), base: '/b', role: 'admin' };
  return <Routes><Route element={<Outlet context={place} />}><Route path="/" element={<SettingsPage />} /></Route></Routes>;
};

test('without a repository the account and a name are asked, and it is created', async () => {
  answer(200, { version: 2 });
  const stale = { full_name: 'acme/not-there', branch: 'main', project: 'chromium', installation_id: null, from_sample: true };
  show(settings(stale));
  expect(screen.getByRole('radio', { name: /I don’t have a repository/ })).toBeChecked();
  expect(screen.getByText(/will be cloned into your GitHub account or organisation/)).toBeInTheDocument();
  expect(screen.queryByLabelText('Branch')).toBeNull();
  const card = within(screen.getByRole('region', { name: 'Test repository' }));
  expect(card.queryByRole('button', { name: 'Save and test connection' })).toBeNull();
  const owner = screen.getByLabelText('GitHub account or organisation');
  expect(owner).toHaveValue('acme');
  await userEvent.clear(owner);
  expect(card.getByRole('button', { name: 'Create repository' })).toBeDisabled();
  await userEvent.type(owner, 'other');
  const field = screen.getByLabelText('Repository name');
  await userEvent.clear(field);
  await userEvent.type(field, 'my tests');
  expect(card.getByText('other/my-tests')).toBeInTheDocument();
  await userEvent.click(card.getByRole('button', { name: 'Create repository' }));
  await waitFor(() => expect(sent).toHaveBeenCalledTimes(2));
  expect(sent.mock.calls[0]![1].config.repository).toBeNull();
  expect(sent.mock.calls[1]).toEqual(['/api/b/github/repository', { full_name: 'other/my-tests' }]);
});

test('a created repository is shown as connected', () => {
  show(settings({ full_name: 'acme/qa', branch: 'main', project: 'chromium', installation_id: 7, from_sample: true }));
  expect(screen.getByLabelText('Repository')).toHaveValue('acme/qa');
  expect(screen.getByText('The GitHub App is installed on this repository.')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Create repository' })).toBeNull();
});

test('your own repository can be given instead', async () => {
  answer(200, { version: 2 });
  show(settings(null));
  await userEvent.click(screen.getByRole('radio', { name: /Use my own repository/ }));
  expect(screen.queryByText(/will be cloned/)).toBeNull();
  await userEvent.type(screen.getByLabelText('Repository'), 'acme/mine');
  await userEvent.click(screen.getByRole('button', { name: 'Save all settings' }));
  await waitFor(() => expect(sent).toHaveBeenCalled());
  expect(sent.mock.calls[0]![1].config.repository.full_name).toBe('acme/mine');
  expect(sent.mock.calls[0]![1].config.repository.from_sample).toBeFalsy();
});

test('without a GitHub App nothing can be created, and the page says so', () => {
  show(settings(null, false));
  expect(screen.getByText(/can’t create repositories/)).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Create repository' })).toBeNull();
});


test('approve_repo_changes: the draft pull request is shown with what the decision does', () => {
  const pull_request = { url: 'https://github.com/acme/tests/pull/7', title: 'Tests for SHOP-11', draft: true };
  const question = { kind: 'approve_repo_changes', branch: 'agentic-qa/shop-11-fe3a1ba5', files: [], diff: '', pull_request };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(screen.getByRole('status')).toHaveTextContent('A draft pull request has been created');
  expect(screen.getByRole('link', { name: 'Tests for SHOP-11' })).toHaveAttribute('href', pull_request.url);
  expect(document.body.textContent).toContain('marked ready for review when you approve');
  expect(document.body.textContent).toContain('Rejecting closes it.');
  expect(document.body.textContent).not.toContain('GitHub does not change yet');
});

test('approve_repo_changes: tests that fail only because of known bugs are named with their bugs', () => {
  const question = { kind: 'approve_repo_changes', branch: 'b', files: [], notes: '', known_bugs: { 'SC-3': 'KAN-50', 'SC-5': 'KAN-50' } };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('Some tests fail, only because of known bugs.');
  expect(note.textContent).toContain('SC-3: bug KAN-50');
  expect(note.textContent).toContain('SC-5: bug KAN-50');
});

test('approve_repo_changes: without a draft pull request nothing on GitHub changes yet', () => {
  const question = { kind: 'approve_repo_changes', branch: 'b', files: [], diff: '' };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(screen.queryByRole('status')).toBeNull();
  expect(document.body.textContent).toContain('GitHub does not change yet');
});


test('approve_change_plan: the story tag is stated by the app, whatever the plan lists', () => {
  const question = { kind: 'approve_change_plan', repo: 'acme/tests @ abc', items: [], conventions: '', story_tag: '@SHOP-11' };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(document.body.textContent).toContain('Every test this plan adds or ports is tagged @SHOP-11');
});

test('approve_change_plan: it can be sent back, and shows its test cases', async () => {
  const question = {
    kind: 'approve_change_plan', repo: 'r', items: [], conventions: '', changes_left: 1, change_requests: ['use login.spec.ts'],
    scenarios: [{ id: 'SC-1', title: 'Valid login', steps: ['Open /login'], expected: ['Products is shown'] }],
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(screen.getByRole('status').textContent).toContain('Corrected as requested.');
  expect(document.body.textContent).toContain('SC-1: Valid login');
  expect(document.body.textContent).toContain('sends the plan back to be corrected');
  await userEvent.click(screen.getByRole('button', { name: 'Request changes (1 left)' }));
  expect(screen.getByRole('alert').textContent).toContain('Say in the comment what to change');
});

test('approve_change_plan: a request that changed nothing says why', () => {
  const question = {
    kind: 'approve_change_plan', repo: 'r', items: [], changes_left: 0, change_requests: ['x'], change_problem: 'The agent answered with the same plan.',
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(screen.getByRole('status').textContent).toContain('The plan was not changed. The agent answered with the same plan.');
  expect(screen.queryByRole('button', { name: /Request changes/ })).toBeNull();
});

test('approve_scripts: changes can be requested with a comment while some are left', async () => {
  const question = { kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 1, change_requests: ['use the menu'] };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(document.body.textContent).toContain('use the menu');
  await userEvent.click(screen.getByRole('button', { name: 'Request changes (1 left)' }));
  expect(screen.getByRole('alert').textContent).toContain('Say in the comment what to change');
});

test('approve_scripts: no request button once none are left', () => {
  const question = { kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 0, change_requests: ['a', 'b'] };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(screen.queryByRole('button', { name: /Request changes/ })).toBeNull();
});

test('approve_scripts: where the app contradicts the story is shown before approving', () => {
  const question = {
    kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 0,
    mismatches: [{ scenario_id: 'SC-3', expected: '$5.99', observed: '$9.99' }],
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('The app does not match the story.');
  expect(note.textContent).toContain('SC-3: the story expects $5.99; the app shows $9.99');
});

test('approve_scripts: a test case that skips a page is shown before approving', () => {
  const problem = 'Step 18 uses "Remove", which is on /cart, but after the steps before it the test is on /checkout.';
  const question = {
    kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 0,
    step_problems: [{ scenario_id: 'SC-2', problems: [problem] }],
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('A step may be missing.');
  expect(within(note).getByRole('listitem').textContent).toBe(`SC-2: ${problem}`);
});

test('approve_scripts: actions the test case leaves out are shown', () => {
  const question = {
    kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 0,
    left_out: [{ scenario_id: 'SC-2', steps: ['"Add Coffee Mug to cart" was used before "Checkout"'] }],
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('An action may be missing.');
  expect(within(note).getByRole('listitem').textContent).toBe('SC-2: "Add Coffee Mug to cart" was used before "Checkout"');
});

test('approve_scripts: planned tests that could not be written are shown', () => {
  const question = {
    kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 2,
    dropped_tests: [
      { scenario_id: 'SC-3', title: 'First Name', stage: 'explore' as const, reason: 'Step 2 was not seen' },
      { scenario_id: 'SC-2', title: 'Cancel', stage: 'write' as const, reason: 'after 5 tries: no check' },
    ],
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('Some planned tests are missing.');
  expect(note.textContent).toContain('those that could not be written are tried again');
  expect(note.textContent).toContain('Those that could not be explored need a new run');
  expect(within(note).getAllByRole('listitem').map((i) => i.textContent)).toEqual([
    'SC-3: First NameCould not be explored in your app: Step 2 was not seen',
    'SC-2: CancelCould not be written: after 5 tries: no check',
  ]);
});

test('approve_scripts: checks that exploring did not confirm are shown', () => {
  const question = {
    kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 0,
    unproven_checks: [{ scenario_id: 'SC-1', steps: ['Step 7: Verify the cart count shows 1'] }],
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('Some checks were not confirmed while exploring.');
  expect(within(note).getByRole('listitem').textContent).toBe('SC-1: Step 7: Verify the cart count shows 1');
});

test('approve_scripts: what was not reached and what was not asked for are shown', () => {
  const question = {
    kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 0,
    not_reached: [{ scenario_id: 'SC-1', steps: ['Empty the cart'] }], not_covered: ['The total has tax'],
  };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('These tests do not check the whole scenario.');
  expect(within(note).getByRole('listitem').textContent).toBe('SC-1: Empty the cart');
  expect(screen.getByText(/Not covered, because of/).textContent).toContain('1 acceptance criterion');
  expect(screen.getByText('The total has tax')).toBeInTheDocument();
});

test('approve_scripts: a re-run says why changes cannot be requested', () => {
  const question = { kind: 'approve_scripts', scripts: [], pages: [], files: [], changes_left: 0, rerun: true };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(screen.queryByRole('button', { name: /Request changes/ })).toBeNull();
  expect(screen.getByText(/start a new run that creates tests/)).toBeInTheDocument();
});

const MUG = 'After price low-to-high sort, the first product (Coffee Mug) shows $9.99 on the page snapshot';
const MISMATCH = {
  kind: 'approve_scripts', scripts: [], pages: [], changes_left: 0,
  files: [{ path: 'sort.spec.ts', scenarios: [
    { id: 'SC-3', title: 'Sort by price', steps: ['Open the products page', 'Sort by price, low to high'], expected: ['$5.99 first'] },
    { id: 'SC-5', title: 'Cheapest first' },
  ] }],
  mismatches: [
    { scenario_id: 'SC-3', expected: 'The first product in the list displays a price of $5.99', observed: MUG },
    { scenario_id: 'SC-5', expected: 'The first product price is $5.99', observed: `${MUG}.` },
    { scenario_id: 'SC-6', expected: 'Free delivery', observed: 'Delivery $4' },
  ],
};
const filing = { request: { file_bugs: true, jira: 'SHOP-20' } };

test('approve_scripts: each issue has its own "File this as a bug", below it, one per cause', async () => {
  answer(202, null);
  const done = vi.fn();
  show(<Review org="o1" run={run({ question: MISMATCH, ...filing })} onDone={done} />);
  const issues = within(screen.getByRole('note')).getAllByRole('listitem');
  expect(issues).toHaveLength(2);  // SC-3 and SC-5 are one cause
  expect(issues[0]!.textContent).toMatch(/^SC-3: .*SC-5: .*File this as a bug$/);
  expect(issues[1]!.textContent).toMatch(/^SC-6: .*File this as a bug$/);
  await userEvent.click(within(issues[0]!).getByRole('button', { name: 'File this as a bug' }));
  const dialog = screen.getByRole('dialog', { name: 'File bugs in Jira' });
  expect(dialog.textContent).toContain('Each bug is linked to the story SHOP-20 in Jira');
  expect(dialog.textContent).toContain('One bug for SC-3, SC-5');
  expect(within(dialog).queryByRole('checkbox')).toBeNull();
  const summary = within(dialog).getByLabelText('Summary of SC-3, SC-5') as HTMLInputElement;
  expect(summary).toHaveFocus();
  expect(summary.value).toBe(MUG);  // no scenario ids in what is filed
  const description = within(dialog).getByLabelText('Description of SC-3, SC-5') as HTMLTextAreaElement;
  expect(description.value).toBe([
    'Story: SHOP-20', '',
    `Actual result: ${MUG}`, '',
    'Expected result (from the story):',
    '- Sort by price: The first product in the list displays a price of $5.99',
    '- Cheapest first: The first product price is $5.99', '',
    'Steps to reproduce (Sort by price):',
    '1. Open the products page\n2. Sort by price, low to high',
  ].join('\n'));
  expect(description.value).not.toMatch(/SC-\d/);
  expect(description.rows).toBeGreaterThanOrEqual(description.value.split('\n').length);
  await userEvent.clear(summary);
  await userEvent.type(summary, 'Cheapest mug costs $9.99');
  await userEvent.click(within(dialog).getByRole('button', { name: 'Approve and file 1 bug' }));
  await waitFor(() => expect(done).toHaveBeenCalled());
  expect(sent.mock.calls[0]?.[1]).toMatchObject({
    question_id: 'q1', content_hash: HASH, approved: false, request_changes: false,
    file_bugs: [{ scenario_ids: ['SC-3', 'SC-5'], summary: 'Cheapest mug costs $9.99' }],
  });
  expect(sent.mock.calls[0]?.[1].file_bugs).toHaveLength(1);
  expect(screen.queryByRole('dialog')).toBeNull();
});

test('approve_scripts: the bug dialog files nothing when cancelled or with an empty summary', async () => {
  answer(202, null);
  show(<Review org="o1" run={run({ question: MISMATCH, ...filing })} onDone={vi.fn()} />);
  const [, second] = within(screen.getByRole('note')).getAllByRole('listitem');
  const button = within(second!).getByRole('button', { name: 'File this as a bug' });
  await userEvent.click(button);
  expect(screen.getByRole('dialog').textContent).toContain('One bug for SC-6');
  await userEvent.clear(screen.getByLabelText('Summary of SC-6'));
  expect(screen.getByRole('button', { name: 'Approve and file 1 bug' })).toBeDisabled();
  await userEvent.keyboard('{Escape}');
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(button).toHaveFocus();
  expect(sent).not.toHaveBeenCalled();
});

test('approve_scripts: a filed bug shows its key and story under its issue; the others keep their button', () => {
  const question = { ...MISMATCH, story_key: 'SHOP-20', filed_bugs: [{ scenario_ids: ['SC-3', 'SC-5'], key: 'KAN-50', created: true }] };
  show(<Review org="o1" run={run({ question, ...filing })} onDone={vi.fn()} />);
  const [first, second] = within(screen.getByRole('note')).getAllByRole('listitem');
  expect(first!.textContent).toMatch(/Bug KAN-50 filed, linked to SHOP-20$/);
  expect(within(first!).queryByRole('button')).toBeNull();
  expect(within(second!).getByRole('button', { name: 'File this as a bug' })).toBeTruthy();
});

test('approve_scripts: a Jira error is shown; without "File bugs" no button is offered', () => {
  const question = { ...MISMATCH, bug_error: 'Jira is down' };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(screen.getByRole('alert').textContent).toContain('The bugs were not filed. Jira answered: Jira is down');
  expect(screen.queryByRole('button', { name: 'File this as a bug' })).toBeNull();
  expect(document.body.textContent).toContain('start the run with “File bugs” on');
});

const FAILED_RUN = {
  kind: 'review_failures', run_number: 1, passed: 1, total: 3, changes_left: 2, change_requests: [],
  failures: [
    { test_id: 'SC-3', title: 'SC-3: Mug costs $5.99', status: 'failed', error: 'Error: strict mode violation', diagnosis: 'script_logic', root_cause: 'two paragraphs match', suggested_fix: 'use the price badge' },
  ],
};

test('review_failures: the failures with the analysis; approve, never reject', async () => {
  answer(202, null);
  const done = vi.fn();
  show(<Review org="o1" run={run({ question: FAILED_RUN })} onDone={done} />);
  const note = screen.getByRole('note');
  expect(note.textContent).toContain('Error: strict mode violation');
  expect(note.textContent).toContain('Analysis: script logic. two paragraphs match Suggested fix: use the price badge');
  expect(document.body.textContent).toContain('No repair can be tried for these failures');
  expect(screen.queryByRole('button', { name: 'Try a repair' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Reject' })).toBeNull();
  await userEvent.click(screen.getByRole('button', { name: 'Approve failing tests' }));
  await waitFor(() => expect(done).toHaveBeenCalled());
  expect(sent.mock.calls[0]?.[1]).toMatchObject({ approved: true, request_changes: false });
});

test('review_failures: a repair is tried only when the reviewer asks for it', async () => {
  answer(202, null);
  const done = vi.fn();
  show(<Review org="o1" run={run({ question: { ...FAILED_RUN, healable: ['SC-3'] } })} onDone={done} />);
  expect(document.body.textContent).toContain('It can be tried for SC-3');
  await userEvent.click(screen.getByRole('button', { name: 'Try a repair' }));
  await waitFor(() => expect(done).toHaveBeenCalled());
  expect(sent.mock.calls[0]?.[1]).toMatchObject({ approved: false, request_changes: false, try_healing: true });
});

test('review_failures: why the last repair did not help', () => {
  const question = { ...FAILED_RUN, repair_tried: true, healable: [], heal_failures: [{ test_id: 'SC-3', stage: 'predicate', reason: 'only a missing element is healed' }] };
  show(<Review org="o1" run={run({ question })} onDone={vi.fn()} />);
  expect(document.body.textContent).toContain('A repair was already tried');
  expect(document.body.textContent).toContain('SC-3: only a missing element is healed');
});

test.each([
  [true, true, 'a draft pull request that names the failing tests is opened'],
  [true, false, 'started without a pull request'],
  [false, true, 'no changes for a repository'],
])('review_failures: what approving does (repository %s, pull request %s)', (to_repository, open_pull_request, says) => {
  show(<Review org="o1" run={run({ question: { ...FAILED_RUN, to_repository }, request: { open_pull_request } })} onDone={vi.fn()} />);
  expect(document.body.textContent).toContain(says);
});

test('approve_repo_changes: names the tests approved although they fail', () => {
  show(<Review org="o1" run={run({ question: { kind: 'approve_repo_changes', branch: 'b', files: [], failing_tests: ['SC-1', 'SC-2'] } })} onDone={vi.fn()} />);
  expect(screen.getByRole('note').textContent).toContain('approved as they are: SC-1, SC-2');
});

test('review_failures: the tests can be sent back with a comment', async () => {
  answer(202, null);
  const done = vi.fn();
  show(<Review org="o1" run={run({ question: FAILED_RUN })} onDone={done} />);
  await userEvent.type(screen.getByLabelText('Comment (required to request changes)'), 'use the price badge');
  await userEvent.click(screen.getByRole('button', { name: 'Request changes (2 left)' }));
  await waitFor(() => expect(done).toHaveBeenCalled());
  expect(sent.mock.calls[0]?.[1]).toMatchObject({ approved: false, request_changes: true, comment: 'use the price badge' });
});

test.each([[true, 'You review those changes next'], [false, 'in the Tests (ZIP) download']])('approve_failing_tests: each failure with its bug (repository: %s)', async (to_repository, says) => {
  answer(202, null);
  const done = vi.fn();
  const question = {
    kind: 'approve_failing_tests', run_number: 1, passed: 1, total: 2, to_repository,
    failing_tests: [{ test_id: 'SC-3', title: 'SC-3: Mug costs $5.99', error: 'Received: "$9.99"', root_cause: 'wrong price', bug: 'KAN-50' }],
  };
  show(<Review org="o1" run={run({ question })} onDone={done} />);
  expect(screen.getByRole('note').textContent).toContain('SC-3: Mug costs $5.99: bug KAN-50');
  expect(document.body.textContent).toContain(says);
  expect(screen.getByRole('button', { name: 'Approve tests' })).toBeTruthy();
  await userEvent.click(screen.getByRole('button', { name: 'Reject' }));
  await waitFor(() => expect(done).toHaveBeenCalled());
  expect(sent.mock.calls[0]?.[1]).toMatchObject({ approved: false });
});

test('review_failures: none left, only approve', () => {
  show(<Review org="o1" run={run({ question: { ...FAILED_RUN, changes_left: 0 } })} onDone={vi.fn()} />);
  expect(screen.queryByRole('button', { name: /Request changes/ })).toBeNull();
  expect(screen.getByRole('button', { name: 'Approve failing tests' })).toBeTruthy();
});

test('the help page covers every review and every connection', () => {
  expect(Object.keys(CHECK).sort()).toEqual(Object.keys(GATE).sort()); // a new review needs its help
  const place = { org: 'o1', role: 'viewer' };
  show(<Routes><Route element={<Outlet context={place} />}><Route path="/" element={<HelpPage />} /></Route></Routes>);
  for (const g of Object.values(GATE)) expect(screen.getByRole('cell', { name: g.title })).toBeInTheDocument();
  expect(within(screen.getByRole('region', { name: 'What this app does' })).getByText('Self-healing:')).toBeInTheDocument();
  for (const s of Object.values(SETUP)) expect(screen.getByText(s.title, { selector: 'summary' })).toBeInTheDocument();
  for (const a of within(screen.getByRole('navigation', { name: 'On this page' })).getAllByRole('link'))
    expect(document.querySelector(a.getAttribute('href')!)).not.toBeNull();
});

test('the setup steps open in place and keep what was typed', async () => {
  show(settings({ full_name: 'acme/tests', branch: 'main', project: 'chromium', installation_id: null }));
  const card = within(screen.getByRole('region', { name: 'Test repository' }));
  await userEvent.type(card.getByLabelText('Branch'), '-2');
  await userEvent.click(card.getByText('How to set this up'));
  expect(card.getByText(/often chromium/)).toBeInTheDocument();
  expect(card.getByLabelText('Branch')).toHaveValue('main-2');
});

test('an app map file can be added, read and removed in Settings', async () => {
  answer(200, { version: 2 });
  show(settings(null));
  const card = within(screen.getByRole('region', { name: 'App map' }));
  expect(card.getByText(/the demo shop’s own map is used/)).toBeInTheDocument();
  await userEvent.upload(card.getByLabelText('Add a file'), new File(['Page home: /\n'], 'graph.md'));
  expect(await card.findByText('graph.md')).toBeInTheDocument();
  expect(card.getByText(/not saved yet/)).toBeInTheDocument();
  expect(card.getByRole('region', { name: 'Content of graph.md', hidden: true })).toHaveTextContent('Page home: /');
  await userEvent.click(card.getByRole('button', { name: 'Save app map' }));
  await waitFor(() => expect(sent).toHaveBeenCalled());
  expect(sent.mock.calls[0]![1].config.app_map).toEqual({ name: 'graph.md', text: 'Page home: /' });
  expect(sent).toHaveBeenCalledTimes(1); // saved, no connection to test

  // a bad file is explained and does not replace the good one
  await userEvent.upload(card.getByLabelText('Replace the file'), new File(['x'.repeat(20_001)], 'big.md'));
  expect(await card.findByRole('alert')).toHaveTextContent('big.md has 20,001 characters');
  expect(card.getByText('graph.md')).toBeInTheDocument();
  await userEvent.click(card.getByRole('button', { name: 'Remove' }));
  expect(card.queryByText('graph.md')).toBeNull();
});

test('a company logo is added, shown in the header and removed', async () => {
  let logo: string | null = null;
  const calls: string[] = [];
  vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
    const json = (body: unknown) => new Response(JSON.stringify(body));
    if (url === '/api/me') return json({ email: 'a@b.test', name: 'A', orgs: [{ id: 'o1', name: 'Acme', role: 'admin' }] });
    if (url.endsWith('/logo')) {
      if (init.method !== 'GET') calls.push(init.method!);
      if (init.method === 'PUT') logo = JSON.parse(String(init.body)).logo;
      if (init.method === 'DELETE') logo = null;
      return init.method === 'GET' ? json({ logo }) : new Response(null, { status: 204 });
    }
    if (url.endsWith('/workspaces')) return json([{ id: 'w1', name: 'W' }]);
    if (url.endsWith('/waiting')) return json([]);
    return json(workspaceWith(null));
  });
  // jsdom loads no images
  vi.stubGlobal('Image', class { onload?: () => void; onerror?: () => void; set src(url: string) { setTimeout(() => (url.includes(btoa('broken')) ? this.onerror?.() : this.onload?.())); } });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={['/orgs/o1/settings']}><App /></MemoryRouter>
    </QueryClientProvider>,
  );
  const card = within(await screen.findByRole('region', { name: 'Company logo' }));
  expect(await card.findByText('No logo added.')).toBeInTheDocument();
  const user = userEvent.setup({ applyAccept: false });
  for (const [file, why] of [
    [new File(['<svg/>'], 'a.svg', { type: 'image/svg+xml' }), 'a.svg is not a PNG, JPEG or WebP image.'],
    [new File(['x'.repeat(150_001)], 'big.png', { type: 'image/png' }), 'big.png has 151 KB; the most is 150 KB.'],
    [new File(['broken'], 'bad.png', { type: 'image/png' }), 'bad.png is not an image that can be shown.'],
  ] as const) {
    await user.upload(card.getByLabelText('Add a logo'), file);
    expect(await card.findByText(why)).toBeInTheDocument();
  }
  await user.upload(card.getByLabelText('Add a logo'), new File(['fine'], 'acme.png', { type: 'image/png' }));
  expect(await card.findByText('(not saved yet)')).toBeInTheDocument();
  expect(card.queryByRole('alert')).toBeNull();
  expect(screen.queryByRole('img', { name: 'Acme' })).toBeNull(); // the header waits for "Save"
  await user.click(card.getByRole('button', { name: 'Save logo' }));
  expect(await screen.findByRole('img', { name: 'Acme' })).toHaveAttribute('src', `data:image/png;base64,${btoa('fine')}`);
  await user.click(card.getByRole('button', { name: 'Remove logo' }));
  await waitFor(() => expect(screen.queryByRole('img', { name: 'Acme' })).toBeNull());
  expect(calls).toEqual(['PUT', 'DELETE']);
});
