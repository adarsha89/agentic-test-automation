import type { Role } from './types';

// The customer's words for what the engine calls things.
export const STEP: Record<string, string> = {
  start: 'Started',
  note: 'Note',
  requirement: 'Read the story',
  clarify_requirement: 'Question answered',
  test_design: 'Planned the test scenarios',
  repo_analysis: 'Compared the plan with your repository',
  approve_change_plan: 'Change plan reviewed',
  explore_scenarios: 'Tried each scenario in the app and wrote its steps',
  automation: 'Explored the app and wrote the tests',
  approve_scripts: 'Tests reviewed',
  file_mismatch_bugs: 'Filed bugs in Jira from the test review',
  execution: 'Ran the tests',
  seed_facts: 'Checked the test data',
  failure_analysis: 'Looked for the cause of each failure',
  self_healing: 'Looked for moved or renamed elements',
  approve_heal: 'Repair reviewed',
  apply_heal: 'Applied the repair',
  review_failures: 'Failed run reviewed',
  evaluation: 'Scored the run',
  repo_write: 'Rewrote the tests in the style of your repository',
  open_pull_request: 'Opened a draft pull request',
  approve_repo_changes: 'Repository changes reviewed',
  settle_pull_request: 'Updated the draft pull request',
  apply_repo_changes: 'Wrote the changes to a copy of your repository',
  check_repo_changes: 'Ran the changed tests in your repository',
  draft_defects: 'Drafted bugs',
  approve_defects: 'Bugs reviewed',
  file_defects: 'Filed bugs in Jira',
  approve_failing_tests: 'Failing tests reviewed',
  draft_commit: 'Prepared the pull request',
  approve_pull_request: 'Pull request reviewed',
  approve_commit: 'Commit reviewed',
  commit_tests: 'Opened the pull request',
  waiting: 'Waiting for a person',
  done: 'Finished',
  failed: 'Stopped with a problem',
  cancelled: 'Cancelled',
  rejected: 'Stopped: rejected',
  needs_clarification: 'Stopped: the story is unclear',
  stopped: 'Stopped',
};

// What runs next, after the step that just finished
export const NEXT: Record<string, string> = {
  '': 'Preparing',
  requirement: 'Planning test scenarios',
  clarify_requirement: 'Reading the story again',
  test_design: 'Exploring the app and writing tests',
  approve_change_plan: 'Going on as you decided: exploring the app, or correcting the plan',
  approve_scripts: 'Going on as you decided: running the tests, or filing the bugs you approved',
  file_mismatch_bugs: 'Asking you to review the tests again',
  execution: 'Looking at the results',
  failure_analysis: 'Asking you what to do about the failures',
  self_healing: 'Asking you to review the result',
  approve_heal: 'Applying the repair',
  apply_heal: 'Running the tests again',
  review_failures: 'Going on as you decided about the failed run',
  evaluation: 'Preparing the result',
  repo_write: 'Opening a draft pull request',
  approve_repo_changes: 'Updating the draft pull request',
  settle_pull_request: 'Writing to a copy of your repository',
  apply_repo_changes: 'Running the changed tests in your repository',
  approve_defects: 'Filing bugs in Jira',
  approve_failing_tests: 'Going on as you decided about the failing tests',
  approve_pull_request: 'Opening the pull request',
};

export const GATE: Record<string, { title: string; approve: string; effect: string }> = {
  clarify_requirement: { title: 'A question about the story', approve: 'Send answer', effect: '' },
  approve_change_plan: {
    title: 'Review the change plan',
    approve: 'Approve plan',
    effect: 'The tests are then written to this plan. Nothing in GitHub changes. Rejecting ends the run.',
  },
  approve_scripts: {
    title: 'Review the tests',
    approve: 'Approve and run',
    effect: 'Exactly this code then runs against your test application.',
  },
  approve_heal: {
    title: 'Review the repair',
    approve: 'Approve repair',
    effect: 'The new locators replace the old ones, and all tests run again.',
  },
  review_failures: {
    title: 'Review the failed run',
    approve: 'Approve failing tests',
    effect: '',
  },
  approve_repo_changes: {
    title: 'Review the repository changes',
    approve: 'Approve changes',
    effect: 'They are written to a private copy and tested there. GitHub does not change yet.',
  },
  approve_defects: {
    title: 'Review the bugs',
    approve: 'File in Jira',
    effect: 'Each bug is created in your Jira project exactly as shown.',
  },
  approve_failing_tests: {
    title: 'Review the failing tests',
    approve: 'Approve tests',
    effect: 'Rejecting keeps the tests out of your repository. The bugs stay filed either way.',
  },
  approve_pull_request: {
    title: 'Review the pull request',
    approve: 'Open pull request',
    effect: 'The branch is pushed and the pull request opened on GitHub. Nothing is merged.',
  },
};

export const STATUS: Record<string, string> = {
  queued: 'Starting',
  running: 'Running',
  waiting: 'Waiting for your review',
  done: 'Finished',
  failed: 'Problem',
  cancelled: 'Cancelled',
  rejected: 'Rejected',
  needs_clarification: 'Story unclear',
};

export const MODE = {
  create: 'Create or update tests',
  rerun: 'Run tests again',
  repo_tests: 'Run my repository’s tests',
} as const;

export const CAUSE: Record<string, string> = {
  product_bug: 'A bug in the application',
  ui_drift: 'The page changed: an element moved or was renamed',
  locator_issue: 'The test looked for the wrong element',
  script_logic: 'A mistake in the test',
  timing: 'The page was too slow for the test',
  test_data: 'Test data is missing or different',
  environment: 'The test environment had a problem',
};

export const ACTION: Record<string, string> = {
  'org.created': 'Created the organisation',
  'org.changed': 'Changed the organisation settings',
  'org.exported': 'Downloaded all organisation data',
  'member.invited': 'Invited a member',
  'member.role': 'Changed a member’s role',
  'member.removed': 'Removed a member',
  'workspace.created': 'Created a workspace',
  'workspace.changed': 'Changed workspace settings',
  'secret.set': 'Set a secret',
  'knowledge.added': 'Added a knowledge file',
  'knowledge.deleted': 'Deleted a knowledge file',
  'github.install_started': 'Started connecting GitHub',
  'github.installed': 'Connected GitHub',
  'github.create_started': 'Started creating a test repository',
  'github.repository_created': 'Created a test repository from the sample',
  'github.pr': 'Opened a pull request',
  'jira.bug': 'Filed a bug in Jira',
  'run.started': 'Started a run',
  'run.answered': 'Answered a question',
  'run.decided': 'Reviewed a run',
  'run.repair_requested': 'Asked for a repair',
  'run.changes_requested': 'Asked for changes',
  'run.cancelled': 'Cancelled a run',
};

export const ROLES: Record<Role, string> = {
  viewer: 'Viewer: reads runs and reports',
  tester: 'Tester: also starts runs and answers questions',
  reviewer: 'Reviewer: also approves tests, repairs, bugs and pull requests',
  admin: 'Admin: also manages settings, knowledge, members and budget',
};
