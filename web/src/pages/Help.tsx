import { Link } from 'react-router';
import { usePlace } from '../App';
import { SETUP, SetupSteps } from '../help';
import { GATE, MODE, ROLES } from '../words';

// In the order a run can reach them. Titles, buttons and effects come from GATE, so a change of
// the app's words changes them here too.
export const CHECK: Record<string, { check: string; effect?: string }> = {
  clarify_requirement: { check: 'The story leaves something open. Answer as the product should behave.', effect: 'The story is read again with your answer.' },
  approve_change_plan: { check: 'Only with a repository. Do the test cases match the story? Are the right files reused?' },
  approve_scripts: { check: 'Does each test check what the story asks, and not only what the app does today? Look at mismatches and missing tests first.' },
  approve_heal: { check: 'Does the new locator point to the same element as before? If it says the check itself changes, does the test still check what the story asks?' },
  review_failures: { check: 'Is each failure a bug in your application, or a mistake in the test?', effect: 'Accepts the tests although they fail. You may also be offered a repair.' },
  approve_repo_changes: { check: 'Do the files fit your repository?' },
  approve_defects: { check: 'Is it a real bug, and would a colleague understand the text?' },
  approve_failing_tests: { check: 'Should tests that fail because of a filed bug be kept?' },
  approve_pull_request: { check: 'Are these the changes you want your team to see?' },
};

const CONTENTS = [
  ['what', 'What this app does'], ['start', 'Start in four steps'], ['reviews', 'What you review'],
  ['connections', 'Set up each connection'], ['roles', 'Who can do what'], ['questions', 'Common questions'],
] as const;

export function HelpPage() {
  const { org } = usePlace();
  const settings = <Link to={`/orgs/${org}/settings`}>Settings</Link>;
  return (
    <>
      <h1>Help</h1>
      <nav className="card" aria-label="On this page">
        <ul className="contents">{CONTENTS.map(([id, title]) => <li key={id}><a href={`#${id}`}>{title}</a></li>)}</ul>
      </nav>

      <section className="card" id="what" aria-label="What this app does">
        <h2>What this app does</h2>
        <p>
          Give it a user story. It plans test cases, tries them in your test application, writes
          Playwright tests, runs them and explains the failures. You get tests to download, and,
          if you connect them, a pull request in GitHub and bugs in Jira.
        </p>
        <p>
          You decide along the way: written tests run only after you approve them, and nothing is ever merged for you.
          To learn how your application works, the agent signs in, clicks and fills in forms before
          that, so always give it a <strong>test environment</strong>.
        </p>
        <p>
          <strong>Self-healing:</strong> when a page changes, for example a button is renamed or moved, a
          test may no longer find it. If the failure looks like that, the review of the failed run
          offers <strong>Try a repair</strong>. The agent finds the element on the changed page,
          corrects the test and tries it out. You see the result, and the repair is used only if you
          approve it. It is not meant to hide bugs: a wrong result in your application stays a failure.
        </p>
      </section>

      <section className="card" id="start" aria-label="Start in four steps">
        <h2>Start in four steps</h2>
        <ol>
          <li>In {settings}, choose the application to test and press “Save and test connection”. The demo shop works at once.</li>
          <li>Start a <Link to={`/orgs/${org}/new`}>new run</Link> with “Dry run” ticked. It shows every step in seconds, with sample answers.</li>
          <li>Start a real run with one short story and a few test cases.</li>
          <li>Answer each review. The run waits for you, and the number next to “Runs” shows how many are waiting.</li>
        </ol>
      </section>

      <section className="card" id="reviews" aria-label="What you review">
        <h2>What you review</h2>
        <p>A run stops only at the reviews it needs, so you will rarely see all of these.</p>
        <div className="scroll" tabIndex={0} role="region" aria-label="Reviews">
          <table>
            <thead><tr><th>Review</th><th>What to check</th><th>If you approve</th></tr></thead>
            <tbody>
              {Object.entries(CHECK).map(([kind, c]) => (
                <tr key={kind}><td>{GATE[kind]!.title}</td><td>{c.check}</td><td><strong>{GATE[kind]!.approve}</strong>: {c.effect ?? GATE[kind]!.effect}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          <strong>Request changes</strong> sends the work back with your comment. The change plan and
          the tests can each go back twice. Name the test case and say what it should do, for
          example: “SC-5: fill in all three fields first, then expect the empty cart message.”
        </p>
        <p><strong>Reject</strong> refuses what the review proposes. For the change plan and the tests, that ends the run.</p>
      </section>

      <section className="card" id="connections" aria-label="Set up each connection">
        <h2>Set up each connection</h2>
        <p>Only the application under test is required. An admin sets these up in {settings}, where each card has the same steps.</p>
        {Object.entries(SETUP).map(([key, s]) => (
          <details key={key}><summary>{s.title}</summary><SetupSteps of={s} /></details>
        ))}
      </section>

      <section className="card" id="roles" aria-label="Who can do what">
        <h2>Who can do what</h2>
        <ul>{Object.values(ROLES).map((r) => <li key={r}>{r}</li>)}</ul>
        <p>An admin invites people and changes roles on the <Link to={`/orgs/${org}/members`}>Members</Link> page.</p>
      </section>

      <section className="card" id="questions" aria-label="Common questions">
        <h2>Common questions</h2>
        <h3>Why does a run take so long?</h3>
        <p>The agent tries every test case in a real browser before it writes the test. How long that takes depends on the model this server uses. To make a run shorter, lower “Maximum test cases” or fill in “What to cover”.</p>
        <h3>Why does my run not go on?</h3>
        <p>If it says “Waiting for your review”, someone has to answer it. A reviewer or admin can answer every review; a tester can answer questions about the story.</p>
        <h3>Where are my tests?</h3>
        <p>Open a finished run and choose “Tests (ZIP)” under Files. Its README says how to run them.</p>
        <h3>Can I run the same tests again?</h3>
        <p>Yes. Start a new run and choose “{MODE.rerun}”. With a repository connected, “{MODE.repo_tests}” runs the tests that are already there.</p>
        <h3>Who can see the passwords and tokens I enter?</h3>
        <p>Nobody can read them back in the app, admins included. They are stored encrypted. To change one, type a new one over it.</p>
      </section>
    </>
  );
}
