import { useMutation } from '@tanstack/react-query';
import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { api, ApiError } from '../api';
import type { Question, Run } from '../types';
import { Field, Problem } from '../ui';
import { GATE } from '../words';

/** One gate: everything that will happen, then the decision. The decision names the question
 *  and the hash of exactly this content, so nothing else can be approved by accident. */
export function Review({ org, run, onDone }: { org: string; run: Run; onDone: () => void }) {
  const q = run.question as Question;
  const words = GATE[q.kind] ?? { title: 'Review', approve: 'Approve', effect: '' };
  // a draft pull request is already on GitHub: the decision settles it
  const effect = q.kind === 'approve_repo_changes' && q.pull_request
    ? 'Approving marks the pull request ready for review, then the changes are tested in a private copy. Rejecting closes it.'
    : q.kind === 'review_failures' ? afterFailures(q, run) : words.effect;
  const [answer, setAnswer] = useState('');
  const [comment, setComment] = useState('');
  const asks = q.kind === 'clarify_requirement';
  // the change plan and the tests can be sent back with a comment, also after a run of them failed
  const isPlan = q.kind === 'approve_change_plan';
  const changesLeft = isPlan || q.kind === 'approve_scripts' || q.kind === 'review_failures' ? (q.changes_left ?? 0) : 0;
  const goesOn = q.kind === 'review_failures';  // nothing to reject: approve, repair, or send back
  const canRepair = goesOn && (q.healable?.length ?? 0) > 0;
  const [needComment, setNeedComment] = useState(false);
  // "File this as a bug" under an issue opens the dialog for that bug; focus returns there
  const [filing, setFiling] = useState<{ drafts: BugDraft[]; opener: HTMLElement } | null>(null);
  const drafts = q.kind === 'approve_scripts' && mayFileBugs(run) ? bugDrafts(q, storyKeyOf(run)) : [];
  const fileBugAction = (ids: string[]) => {
    const draft = drafts.find((d) => d.scenario_ids.some((i) => ids.includes(i)));
    if (!draft) return null;
    return (
      <button type="button" className="file-bug" onClick={(e) => setFiling({ drafts: [draft], opener: e.currentTarget })}>
        File this as a bug
      </button>
    );
  };
  const decide = useMutation({
    mutationFn: (approved: boolean | 'changes' | 'repair' | null) =>
      api('POST', `/orgs/${org}/runs/${run.id}/decision`, {
        question_id: run.question_id,
        content_hash: run.content_hash,
        approved: approved === 'changes' || approved === 'repair' ? false : approved,
        request_changes: approved === 'changes',
        ...(approved === 'repair' && { try_healing: true }),
        answer: asks ? answer : null,
        comment,
      }),
    onSettled: (_, error) => {
      if (!error || (error instanceof ApiError && error.status === 409)) onDone();
    },
  });
  return (
    <section className="card review" aria-labelledby="review">
      <h2 id="review">
        {words.title}
        {asks && (q.total ?? 1) > 1 && ` (${q.index} of ${q.total})`}
      </h2>
      <Content q={q} bugAction={q.kind === 'approve_scripts' ? fileBugAction : undefined} />
      {q.kind === 'approve_scripts' && <FilingNote run={run} />}
      {filing && (
        <BugDialog org={org} run={run} start={filing.drafts} onDone={onDone}
          onClose={() => { setFiling(null); filing.opener.focus(); }} />
      )}
      <CodeFile q={q} />
      {!run.can_answer ? (
        <p className="muted">
          {asks ? 'A tester, reviewer or admin' : 'A reviewer or admin'} of your organisation has to answer.
        </p>
      ) : (
        <form onSubmit={(e) => { e.preventDefault(); decide.mutate(asks ? null : true); }}>
          {asks ? (
            <Field label="Your answer">
              {(props) => <textarea {...props} required maxLength={500} value={answer} onChange={(e) => setAnswer(e.target.value)} />}
            </Field>
          ) : (
            <Field
              label={changesLeft > 0 ? 'Comment (required to request changes)' : 'Comment (optional)'}
              hint={changesLeft > 0
                ? `Request changes sends the ${isPlan ? 'plan back to be corrected' : 'tests back to be rewritten'} as your comment says. ${changesLeft} of 2 requests left. Kept in the audit log with your name.`
                : 'Kept in the audit log with your name'}
            >
              {(props) => changesLeft > 0
                ? <textarea {...props} maxLength={1000} value={comment} onChange={(e) => { setComment(e.target.value); setNeedComment(false); }} />
                : <input {...props} maxLength={1000} value={comment} onChange={(e) => setComment(e.target.value)} />}
            </Field>
          )}
          {q.rerun && !q.repo_tests && (
            <p className="muted">
              This run repeats tests that are already written, so it can’t change them. To change a
              test, start a new run that creates tests.
            </p>
          )}
          {needComment && <p className="problem" role="alert">Say in the comment what to change.</p>}
          {effect && <p>{effect}</p>}
          <Problem error={decide.error} />
          <div className="row">
            <button className="main" disabled={decide.isPending}>{words.approve}</button>
            {canRepair && (
              <button type="button" disabled={decide.isPending} onClick={() => decide.mutate('repair')}>
                Try a repair
              </button>
            )}
            {changesLeft > 0 && (
              <button
                type="button"
                disabled={decide.isPending}
                onClick={() => (comment.trim() ? decide.mutate('changes') : setNeedComment(true))}
              >
                Request changes ({changesLeft} left)
              </button>
            )}
            {!asks && !goesOn && (
              <button type="button" className="danger" disabled={decide.isPending} onClick={() => decide.mutate(false)}>
                Reject
              </button>
            )}
          </div>
        </form>
      )}
    </section>
  );
}

/** What "Approve failing tests" does next, for this run. */
function afterFailures(q: Question, run: Run) {
  if (!q.to_repository)
    return 'Approving accepts the tests although they fail. This run has no changes for a repository, so the report and bugs follow.';
  return `Approving accepts the tests although they fail. They are rewritten for your repository, and ${
    run.request?.open_pull_request
      ? 'a draft pull request that names the failing tests is opened. You review it next.'
      : 'you review those changes next. This run was started without a pull request, so none is opened.'}`;
}

type BugDraft = { scenario_ids: string[]; file: boolean; summary: string; description: string };

/** Two mismatches with the same text on the page are one cause, so one bug (as the engine's
 *  jira.cause_of). */
const causeOf = (observed: string) => observed.toLowerCase().split(/\s+/).filter(Boolean).join(' ').replace(/[ .]+$/, '');

/** The issues at the top of the review: the mismatches, those of one cause together. */
function issuesOf(q: Question): NonNullable<Question['mismatches']>[] {
  const groups = new Map<string, NonNullable<Question['mismatches']>>();
  for (const m of q.mismatches ?? []) groups.set(causeOf(m.observed), [...(groups.get(causeOf(m.observed)) ?? []), m]);
  return [...groups.values()];
}

/** The scenarios a bug was filed for (older questions named one). */
const filedFor = (b: NonNullable<Question['filed_bugs']>[number]) => b.scenario_ids ?? (b.scenario_id ? [b.scenario_id] : []);

/** The Jira story a filed bug is linked to, if the story came from Jira. */
export const storyKeyOf = (run: Run) => (run.question as Question).story_key ?? run.request?.jira ?? null;

/** The mismatches that have no bug yet, one draft per cause, as the dialog starts them: the
 *  reviewer edits them. The steps and expected results come from the scenarios. */
export function bugDrafts(q: Question, storyKey: string | null = q.story_key ?? null): BugDraft[] {
  const filed = new Set((q.filed_bugs ?? []).flatMap(filedFor));
  const scenarios = new Map((q.files ?? []).flatMap((f) => f.scenarios ?? []).map((s) => [s.id, s]));
  const groups = new Map<string, NonNullable<Question['mismatches']>>();
  for (const m of q.mismatches ?? []) {
    if (filed.has(m.scenario_id)) continue;
    const key = causeOf(m.observed);
    groups.set(key, [...(groups.get(key) ?? []), m]);
  }
  return [...groups.values()].map((ms) => {
    const ids = ms.map((m) => m.scenario_id);
    const first = scenarios.get(ids[0]!);
    const steps = first?.steps?.length ? first.steps.map((t, i) => `${i + 1}. ${t}`).join('\n') : '1. ';
    // the reader's words only: no scenario ids in what is filed
    const expected = [...new Set(ms.map((m) => {
      const title = scenarios.get(m.scenario_id)?.title;
      return `- ${title ? `${title}: ` : ''}${m.expected}`;
    }))];
    return {
      scenario_ids: ids,
      file: true,
      summary: ms[0]!.observed.slice(0, 120),
      description: [
        ...(storyKey ? [`Story: ${storyKey}`, ''] : []),
        `Actual result: ${ms[0]!.observed}`,
        '',
        `Expected result (from the story):`,
        ...expected,
        '',
        `Steps to reproduce${first?.title ? ` (${first.title})` : ''}:`,
        steps,
      ].join('\n'),
    };
  });
}

/** A text box as tall as its text (up to 30 lines), so the whole description is visible. */
const rowsFor = (text: string) =>
  Math.min(30, Math.max(6, text.split('\n').reduce((n, line) => n + Math.max(1, Math.ceil(line.length / 70)), 0) + 1));

/** Bugs can be filed at "Review the tests" by someone who may decide, in a run that files bugs. */
const mayFileBugs = (run: Run) => run.can_answer && !!run.request?.file_bugs && !run.request.dry_run;

/** Under the issues: what "File this as a bug" does, or why it is not offered. */
function FilingNote({ run }: { run: Run }) {
  const q = run.question as Question;
  if (!run.can_answer || !bugDrafts(q).length) return null;
  if (!mayFileBugs(run))
    return <p className="muted">To file these in Jira from here, start the run with “File bugs” on.</p>;
  return <p><small>“File this as a bug” lets you edit the bug before it is filed. It does not approve the tests.</small></p>;
}

function BugDialog({
  org, run, start, onClose, onDone,
}: { org: string; run: Run; start: BugDraft[]; onClose: () => void; onDone: () => void }) {
  const [bugs, setBugs] = useState(start);
  const title = useId();
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    box.current?.querySelector<HTMLElement>('input:not([type=checkbox]), textarea')?.focus();
  }, []);
  const change = (i: number, patch: Partial<BugDraft>) =>
    setBugs((all) => all.map((b, n) => (n === i ? { ...b, ...patch } : b)));
  const chosen = bugs.filter((b) => b.file);
  const file = useMutation({
    mutationFn: () =>
      api('POST', `/orgs/${org}/runs/${run.id}/decision`, {
        question_id: run.question_id,
        content_hash: run.content_hash,
        approved: false,
        request_changes: false,
        answer: null,
        comment: '',
        file_bugs: chosen.map(({ scenario_ids, summary, description }) => ({ scenario_ids, summary: summary.trim(), description })),
      }),
    onSettled: (_, error) => {
      if (!error || (error instanceof ApiError && error.status === 409)) {
        onClose();
        onDone();
      }
    },
  });
  const ready = chosen.length > 0 && chosen.every((b) => b.summary.trim() && b.description.trim());
  return (
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && !file.isPending && onClose()}>
      <div
        className="card dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={title}
        ref={box}
        onKeyDown={(e) => e.key === 'Escape' && !file.isPending && onClose()}
      >
        <h2 id={title}>File bugs in Jira</h2>
        <p>
          One bug for each cause, however many tests show it. Each is filed as you write it here;
          the run, the reviewer and what the story expects are added at the end.
        </p>
        {storyKeyOf(run)
          ? <p className="good">Each bug is linked to the story <strong>{storyKeyOf(run)}</strong> in Jira (“relates to”).</p>
          : <p className="muted">Not linked to a story: this run’s story did not come from Jira.</p>}
        <form onSubmit={(e) => { e.preventDefault(); if (ready) file.mutate(); }}>
          {bugs.map((b, i) => (
            <fieldset key={b.scenario_ids.join()}>
              <legend>
                {bugs.length > 1 ? (
                  <label>
                    <input type="checkbox" checked={b.file} onChange={(e) => change(i, { file: e.target.checked })} />{' '}
                    File one bug for {b.scenario_ids.join(', ')}
                  </label>
                ) : `One bug for ${b.scenario_ids.join(', ')}`}
              </legend>
              <Field label={`Summary of ${b.scenario_ids.join(', ')}`}>
                {(props) => (
                  <input {...props} required={b.file} disabled={!b.file} maxLength={120} value={b.summary}
                    onChange={(e) => change(i, { summary: e.target.value })} />
                )}
              </Field>
              <Field label={`Description of ${b.scenario_ids.join(', ')}`}>
                {(props) => (
                  <textarea {...props} required={b.file} disabled={!b.file} maxLength={3000} rows={rowsFor(b.description)} value={b.description}
                    onChange={(e) => change(i, { description: e.target.value })} />
                )}
              </Field>
            </fieldset>
          ))}
          <Problem error={file.error} />
          <div className="row">
            <button className="main" disabled={!ready || file.isPending}>
              {file.isPending ? 'Filing…' : `Approve and file ${chosen.length === 1 ? '1 bug' : `${chosen.length} bugs`}`}
            </button>
            <button type="button" disabled={file.isPending} onClick={onClose}>Cancel</button>
          </div>
        </form>
      </div>
    </div>
  );
}

/** Everything of this question that is code, as one text. The page itself never shows code. */
export function codeOf(q: Question): string {
  const parts = [
    ...(q.files ?? []).filter((f) => f.code).map((f) => `// ===== ${f.path} =====\n${f.code}`),
    ...(q.patches ?? []).map((p) => `# ${p.test_id}\n# Old: ${p.old_locator}\n# New: ${p.new_locator}\n${p.diff}`),
    ...(q.assertion_patches ?? []).map((p) => `# ${p.test_id}: the check itself changes\n${p.diff}`),
    ...(q.diff ? [q.diff] : []),
  ];
  return parts.join('\n\n');
}

/** The decision covers this code, so a reviewer can always read it before deciding. */
function CodeFile({ q }: { q: Question }) {
  const code = codeOf(q);
  if (!code) return null;
  const save = () => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([code], { type: 'text/plain' }));
    link.download = `${q.kind.replace(/^approve_/, '')}-to-review.txt`;
    link.click();
    URL.revokeObjectURL(link.href);
  };
  return <p><button type="button" onClick={save}>Download the code to review</button> <small>Your decision covers exactly this code.</small></p>;
}

/** What the customer's own "What to cover" left out of the story. */
function NotCovered({ criteria }: { criteria?: string[] | undefined }) {
  if (!criteria?.length) return null;
  return (
    <details>
      <summary>Not covered, because of “What to cover”: {criteria.length} acceptance {criteria.length === 1 ? 'criterion' : 'criteria'}</summary>
      <ul>{criteria.map((c) => <li key={c}>{c}</li>)}</ul>
    </details>
  );
}

/** The reviewer can read the same changes on GitHub; nobody can merge a draft by accident. */
function DraftPullRequest({ pr }: { pr: NonNullable<Question['pull_request']> }) {
  return (
    <p className="good" role="status">
      A draft pull request has been created:{' '}
      <a href={pr.url} target="_blank" rel="noreferrer">{pr.title}</a>.{' '}
      {pr.draft
        ? 'It is marked ready for review when you approve the changes.'
        : 'GitHub has no draft pull requests for this repository, so its title starts with “[Draft]” until you approve the changes.'}
    </p>
  );
}

export function Content({ q, bugAction }: { q: Question; bugAction?: ((scenarioIds: string[]) => ReactNode) | undefined }) {
  switch (q.kind) {
    case 'clarify_requirement':
      return (
        <>
          <p className="story"><strong>{q.question}</strong></p>
          <details><summary>The story and its sources</summary><div className="code story" tabIndex={0}>{q.story}</div></details>
        </>
      );
    case 'approve_change_plan':
      return (
        <>
          <p>Repository: <code>{q.repo}</code></p>
          {(q.change_requests?.length ?? 0) > 0 && (
            <div className={q.change_problem ? 'problem' : 'good'} role="status">
              <p>
                {q.change_problem
                  ? <><strong>The plan was not changed.</strong> {q.change_problem}</>
                  : 'Corrected as requested.'}{' '}
                Your change requests so far:
              </p>
              <ol>{q.change_requests!.map((c, i) => <li key={i}>{c}</li>)}</ol>
            </div>
          )}
          <NotCovered criteria={q.not_covered} />
          {(q.scenarios?.length ?? 0) > 0 && (
            <details>
              <summary>The {q.scenarios!.length === 1 ? 'test case' : `${q.scenarios!.length} test cases`} this plan is for</summary>
              <ul>
                {q.scenarios!.map((s) => (
                  <li key={s.id}>
                    <strong>{s.id}: {s.title}</strong>
                    <ol>{s.steps?.map((t, i) => <li key={i}>{t}</li>)}</ol>
                    {(s.expected?.length ?? 0) > 0 && <p>Expected: {s.expected!.join('; ')}</p>}
                  </li>
                ))}
              </ul>
            </details>
          )}
          {q.story_tag && (
            <p className="good">
              Every test this plan adds or ports is tagged <code>{q.story_tag}</code>, next to your repository’s own tags.
            </p>
          )}
          <div className="scroll">
            <table>
              <thead><tr><th>Action</th><th>File</th><th>Why</th></tr></thead>
              <tbody>
                {q.items?.map((i, n) => (
                  <tr key={n}><td>{i.action}</td><td><code>{i.path}</code></td><td>{i.reason}{i.details && <><br /><small className="story">{i.details}</small></>}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      );
    case 'approve_scripts':
      return (
        <>
          {(q.mismatches?.length ?? 0) > 0 && (
            <div className="problem" role="note">
              <p>
                <strong>The app does not match the story.</strong> These tests check what the story
                says, so they will fail until the app or the story is fixed:
              </p>
              <ul>
                {issuesOf(q).map((ms) => {
                  const ids = ms.map((m) => m.scenario_id);
                  const bug = q.filed_bugs?.find((b) => filedFor(b).some((i) => ids.includes(i)));
                  return (
                    <li key={ids.join()} className="issue">
                      {ms.map((m) => (
                        <div key={m.scenario_id}>
                          {m.scenario_id}: the story expects <q>{m.expected}</q>; the app shows <q>{m.observed}</q>
                        </div>
                      ))}
                      {bug ? (
                        <strong>Bug {bug.key}{bug.created ? ' filed' : ' (already in Jira)'}{q.story_key && bug.created ? `, linked to ${q.story_key}` : ''}</strong>
                      ) : bugAction?.(ids)}
                    </li>
                  );
                })}
              </ul>
              {q.bug_error && <p role="alert">The bugs were not filed. Jira answered: {q.bug_error}</p>}
            </div>
          )}
          {(q.dropped_tests?.length ?? 0) > 0 && (
            <div className="problem" role="note">
              <p>
                <strong>Some planned tests are missing.</strong> They are not in this run or in
                the pull request.
                {(q.changes_left ?? 0) > 0 && q.dropped_tests!.some((d) => d.stage === 'write')
                  && ' If you request changes, those that could not be written are tried again.'}
                {q.dropped_tests!.some((d) => d.stage === 'explore')
                  && ' Those that could not be explored need a new run.'}
              </p>
              <ul>
                {q.dropped_tests!.map((d) => (
                  <li key={d.scenario_id}>
                    {d.scenario_id}: {d.title}
                    <br />
                    <small>
                      {d.stage === 'explore' ? 'Could not be explored in your app' : 'Could not be written'}
                      {d.reason && `: ${d.reason}`}
                    </small>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {(q.step_problems?.length ?? 0) > 0 && (
            <div className="problem" role="note">
              <p>
                <strong>A step may be missing.</strong> The test case for these tests uses something
                that is on another page. Check that the test opens that page first; if not, request
                changes:
              </p>
              <ul>
                {q.step_problems!.flatMap((c) => c.problems.map((p) => <li key={`${c.scenario_id} ${p}`}>{c.scenario_id}: {p}</li>))}
              </ul>
            </div>
          )}
          {(q.left_out?.length ?? 0) > 0 && (
            <div className="problem" role="note">
              <p>
                <strong>An action may be missing.</strong> These were done in your app while
                exploring, but the test case does not have them. Check that the test does them; if it
                needs them and does not, request changes:
              </p>
              <ul>
                {q.left_out!.flatMap((c) => c.steps.map((s) => <li key={`${c.scenario_id} ${s}`}>{c.scenario_id}: {s}</li>))}
              </ul>
            </div>
          )}
          {(q.unproven_checks?.length ?? 0) > 0 && (
            <div className="problem" role="note">
              <p>
                <strong>Some checks were not confirmed while exploring.</strong> Nothing recorded
                from your app matches them. Look at how the tests check these steps:
              </p>
              <ul>
                {q.unproven_checks!.flatMap((c) => c.steps.map((s) => <li key={`${c.scenario_id} ${s}`}>{c.scenario_id}: {s}</li>))}
              </ul>
            </div>
          )}
          {(q.not_reached?.length ?? 0) > 0 && (
            <div className="problem" role="note">
              <p>
                <strong>These tests do not check the whole scenario.</strong> Exploring your app
                stopped early, so this part was never seen and is left out:
              </p>
              <ul>
                {q.not_reached!.flatMap((c) => c.steps.map((s) => <li key={`${c.scenario_id} ${s}`}>{c.scenario_id}: {s}</li>))}
              </ul>
            </div>
          )}
          <NotCovered criteria={q.not_covered} />
          {(q.change_requests?.length ?? 0) > 0 && (
            <div className="good" role="status">
              <p>Rewritten as requested. Your change requests so far:</p>
              <ol>{q.change_requests!.map((c, i) => <li key={i}>{c}</li>)}</ol>
            </div>
          )}
          {q.repo_tests && (
            <>
              <p>{q.repo_tests.length} tests of <code>{q.repo}</code>. They run in an isolated copy.</p>
              <ul>{q.repo_tests.map((t) => <li key={t}>{t}</li>)}</ul>
            </>
          )}
          {q.files?.map((f) => (
            <details key={f.path} open={(f.scenarios?.length ?? 0) > 0}>
              <summary><code>{f.path}</code></summary>
              {f.scenarios?.map((s) => (
                <div key={s.id}>
                  <h3>{s.id}: {s.title}</h3>
                  {s.relative_priority && <p>Relative priority: {s.relative_priority}</p>}
                  {s.steps && <ol>{s.steps.map((t, i) => <li key={i}>{t}</li>)}</ol>}
                  {s.expected && <p>Expected: {s.expected.join('; ')}</p>}
                </div>
              ))}
            </details>
          ))}
        </>
      );
    case 'review_failures': {
      return (
        <>
          <p>
            Run {q.run_number}: {q.passed} of {q.total} tests passed. Decide what happens with the
            failures.
          </p>
          <div className="problem" role="note">
            <ul>
              {q.failures?.map((f) => (
                <li key={f.test_id}>
                  <strong>{f.title || f.test_id}</strong>
                  {f.error && <><br /><small><code>{f.error}</code></small></>}
                  {f.diagnosis && (
                    <><br /><small>Analysis: {f.diagnosis.replace(/_/g, ' ')}. {f.root_cause}{f.suggested_fix && ` Suggested fix: ${f.suggested_fix}`}</small></>
                  )}
                </li>
              ))}
            </ul>
          </div>
          <p>
            {q.healable?.length
              ? `A repair looks for moved or renamed elements. It can be tried for ${q.healable.join(', ')}. You review it before it is used, then all tests run again.`
              : q.repair_tried
                ? 'A repair was already tried, and no other can be.'
                : 'No repair can be tried for these failures.'}
          </p>
          {!!q.heal_failures?.length && (
            <>
              <p>Not repaired in the last try:</p>
              <ul>{q.heal_failures.map((f) => <li key={f.test_id}>{f.test_id}: {f.reason}</li>)}</ul>
            </>
          )}
          {(q.change_requests?.length ?? 0) > 0 && (
            <div className="good" role="status">
              <p>Your change requests after failed runs so far:</p>
              <ol>{q.change_requests!.map((c, i) => <li key={i} className="story">{c}</li>)}</ol>
            </div>
          )}
        </>
      );
    }
    case 'approve_heal':
      return (
        <>
          {q.patches?.map((p, i) => (
            <div key={i}>
              <h3>{p.test_id}</h3>
              <p>{p.rationale}</p>
              <p>Confidence {Math.round(p.confidence * 100)} %. Trial run: {Object.entries(p.rerun).map(([t, s]) => `${t} ${s}`).join(', ') || 'not run'}.</p>
            </div>
          ))}
          {q.assertion_patches?.map((p, i) => (
            <div key={`a${i}`}>
              <h3>{p.test_id}: the check itself changes</h3>
              <p>{p.proof.join(' ')}</p>
            </div>
          ))}
        </>
      );
    case 'approve_repo_changes':
      return (
        <>
          <p>Branch <code>{q.branch}</code></p>
          {q.pull_request && <DraftPullRequest pr={q.pull_request} />}
          {Object.keys(q.known_bugs ?? {}).length > 0 && (
            <div className="problem" role="note">
              <p><strong>Some tests fail, only because of known bugs.</strong> They check what the story says and are marked as expected to fail until the app is fixed:</p>
              <ul>{Object.entries(q.known_bugs!).map(([test, key]) => <li key={test}>{test}: bug {key}</li>)}</ul>
            </div>
          )}
          {!!q.failing_tests?.length && (
            <div className="problem" role="note">
              <p><strong>These tests fail, and were approved as they are:</strong> {q.failing_tests.map((f) => (typeof f === 'string' ? f : f.test_id)).join(', ')}</p>
            </div>
          )}
          {q.notes && <p className="story">{q.notes}</p>}
          {!!q.files?.length && <ul>{q.files.map((f) => <li key={f.path}><code>{f.path}</code>{f.added !== undefined && ` (+${f.added} −${f.removed ?? 0} lines)`}</li>)}</ul>}
        </>
      );
    case 'approve_defects':
      return (
        <>
          {q.defects?.map((d, i) => (
            <div key={i}><h3>{d.summary}</h3><div className="code story" tabIndex={0}>{d.description}</div></div>
          ))}
        </>
      );
    case 'approve_failing_tests':
      return (
        <>
          <p>
            Run {q.run_number}: {q.passed} of {q.total} tests passed. Every failure now has a bug.
            Approve the tests if they check what the story says and the app is wrong.
          </p>
          <div className="problem" role="note">
            <ul>
              {q.failing_tests?.map((f) => typeof f !== 'string' && (
                <li key={f.test_id}>
                  <strong>{f.title || f.test_id}</strong>: bug {f.bug}
                  {f.error && <><br /><small><code>{f.error}</code></small></>}
                  {f.root_cause && <><br /><small>{f.root_cause}</small></>}
                </li>
              ))}
            </ul>
          </div>
          <p>
            {q.to_repository
              ? 'If you approve, these tests are marked as expected to fail, with their bug, and prepared for your repository. You review those changes next.'
              : 'If you approve, these tests are marked as expected to fail, with their bug, in the Tests (ZIP) download. This run has no changes for a repository.'}
          </p>
        </>
      );
    case 'approve_pull_request': {
      const pr = q.commit?.pull_request;
      return (
        <>
          <p><strong>{pr?.title}</strong><br /><code>{q.commit?.branch}</code> into <code>{pr?.base}</code> of {pr?.repository}</p>
          <p>Tests in your repository: {q.repo_check}</p>
          <div className="code story" tabIndex={0}>{pr?.body}</div>
        </>
      );
    }
    default:
      return <p>This question can’t be shown here. Reject it, or contact support.</p>;
  }
}
