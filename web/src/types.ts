export type Role = 'viewer' | 'tester' | 'reviewer' | 'admin';
export type Uploaded = { id: string; name: string };
export type Me = { email: string; name: string; super_admin?: boolean; runs_available?: boolean; orgs: { id: string; name: string; role: Role }[] };
export type Org = {
  id: string;
  name: string;
  role: Role;
  monthly_token_budget: number;
  tokens_this_month: number;
  max_active_runs: number;
  retention_days: number;
};
export type Check = { status: 'testing' | 'ok' | 'failed'; message: string; at: string | null };
export type Chroma = {
  name: string;
  host: string;
  port: number;
  ssl: boolean;
  tenant: string;
  database: string;
  collection: string;
  embedding_model: string;
  token_header: 'Authorization' | 'X-Chroma-Token';
  unlabelled_is_internal: boolean;
};
export type Config = {
  target: {
    kind: 'demo' | 'external';
    name: string;
    description: string;
    base_url: string;
    start_path: string;
    allowed_origins: string[];
    users: { name: string; username: string }[];
    repo_env: Record<string, string>;
    demo_variant: 'v1' | 'v2';
  };
  app_map?: { name: string; text: string } | null;
  chroma: Chroma[];
  jira: { url: string; email: string; project: string } | null;
  confluence: { url: string; email: string; spaces: string[] } | null;
  repository: {
    full_name: string;
    branch: string;
    project: string;
    installation_id: number | null;
    from_sample?: boolean;
  } | null;
  max_heal_rounds: number;
  max_clarification_rounds: number;
};
export type Workspace = {
  id: string;
  name: string;
  version: number;
  config: Config;
  secrets: Record<string, { set_at: string; set_by: string }>;
  checks: Record<string, Check>;
  proof: { token: string; required: boolean };
  github: { available: boolean };
  sample: { repository: string };
  app_map?: { used: boolean };
  max_scenarios: number;
  default_scenarios: number;
};
export type Summary = {
  id: string;
  workspace_id?: string;
  title: string;
  mode: 'create' | 'rerun' | 'repo_tests';
  status: string;
  step: string;
  waiting_for: string | null;
  created_by: string;
  created_at: string;
  finished_at: string | null;
  tokens: number;
  result: string | null;
  dry_run: boolean;
};
export type Scenario = { id: string; title?: string; relative_priority?: number | null; steps?: string[]; expected?: string[] };
export type Question = {
  kind: string;
  question?: string;
  index?: number;
  total?: number;
  story?: string;
  repo?: string;
  items?: { action: string; kind: string; path: string; details?: string; reason?: string }[];
  conventions?: string;
  files?: {
    path: string;
    code?: string;
    scenarios?: Scenario[];
    action?: string;
    added?: number;
    removed?: number;
  }[];
  repo_tests?: string[];
  repo_files?: number;
  patches?: {
    test_id: string;
    old_locator: string;
    new_locator: string;
    diff: string;
    confidence: number;
    rationale: string;
    rerun: Record<string, string>;
  }[];
  assertion_patches?: { test_id: string; old: string[]; new: string[]; proof: string[]; diff: string }[];
  branch?: string;
  // approve_repo_changes: the draft pull request opened for this review
  pull_request?: { url: string; title: string; draft: boolean };
  // approve_repo_changes: tests that fail only because of bugs that are filed
  known_bugs?: Record<string, string>;
  // approve_change_plan: every test the plan adds or ports carries it
  story_tag?: string;
  // review_failures: the run that failed, each failure with its error and the analysis
  // (total: the tests that ran, as for clarify_requirement it is the questions asked)
  run_number?: number;
  passed?: number;
  failures?: {
    test_id: string;
    title: string;
    status: string;
    error: string;
    diagnosis: string;
    root_cause: string;
    suggested_fix: string;
  }[];
  // review_failures: the tests a repair may be tried for, and what the last try could not repair
  healable?: string[];
  heal_failures?: { test_id: string; stage: string; reason: string }[];
  repair_tried?: boolean;
  // approve_failing_tests: every failure with the bug filed for it, and whether a repository follows
  // approve_repo_changes: the ids of the tests approved although they fail
  failing_tests?: ({ test_id: string; title: string; error: string; root_cause: string; bug: string } | string)[];
  to_repository?: boolean;
  // approve_change_plan: the test cases the files are for, and why the last request changed nothing
  scenarios?: Scenario[];
  change_problem?: string;
  // approve_change_plan / approve_scripts / review_failures: change requests still allowed, and those sent so far
  changes_left?: number;
  change_requests?: string[];
  // approve_scripts: tests of an earlier run or of the repository, run again: never rewritten
  rerun?: boolean;
  // approve_scripts: a page contradicted a value the story expects (the test checks the story's)
  mismatches?: { scenario_id: string; expected: string; observed: string }[];
  // approve_scripts: test cases whose steps use a page the test is not on
  step_problems?: { scenario_id: string; problems: string[] }[];
  // approve_scripts: exploring ended early, so these tests leave out the rest of their scenario
  not_reached?: { scenario_id: string; steps: string[] }[];
  // approve_scripts: checks of the test cases that match nothing exploring captured
  unproven_checks?: { scenario_id: string; steps: string[] }[];
  // approve_scripts: what exploring did in the app on the way and the test case does not say
  left_out?: { scenario_id: string; steps: string[] }[];
  // approve_scripts: planned tests that could not be explored or written, and why
  dropped_tests?: { scenario_id: string; title: string; stage: 'explore' | 'write'; reason: string }[];
  // approve_change_plan / approve_scripts: criteria that "What to cover" left out
  not_covered?: string[];
  // approve_scripts: the bugs filed for the mismatches from this screen, and Jira's answer if filing failed
  filed_bugs?: { scenario_ids?: string[]; scenario_id?: string; key: string; created: boolean }[];
  bug_error?: string;
  // approve_scripts: the Jira story a filed bug is linked to (null: not from Jira)
  story_key?: string | null;
  notes?: string;
  diff?: string;
  defects?: { test_id: string; summary: string; description: string; story_key?: string | null }[];
  commit?: {
    branch: string;
    message: string;
    files: { path: string }[];
    pull_request?: { repository: string; base: string; title: string; body: string };
  };
  repo_check?: string;
};
export type Outcome = {
  summary?: string;
  sources?: { kind: string; ref: string; title: string }[];
  scenarios?: Scenario[];
  tests?: { path: string; scenarios: string[]; code: string }[];
  outcomes?: { test_id: string; title: string; status: string; duration_ms: number; error: string | null }[];
  diagnoses?: { test_id: string; category: string; root_cause: string; suggested_fix: string }[];
  heals?: { test_id: string; old: string; new: string }[];
  heal_approved?: boolean;
  repo_check?: { ran: boolean; detail: string; outcomes: { test_id: string; status: string }[] } | null;
  defects?: { key: string; created: boolean }[];
  pull_request?: string;
  questions?: string[];
  run_report?: { question: string; done: boolean; detail: string }[];
};
export type Run = Summary & {
  workspace_id: string;
  // what the run was started with (only what the page reads)
  request?: { file_bugs?: boolean; dry_run?: boolean; open_pull_request?: boolean; jira?: string | null };
  question: Question | null;
  question_id: string | null;
  content_hash: string | null;
  error: string;
  outcome: Outcome;
  files: { label: string; path: string; url: string }[];
  cost_usd: number;
  can_answer: boolean;
};
export type Knowledge = {
  id: string;
  name: string;
  size: number;
  status: 'waiting' | 'indexing' | 'ready' | 'failed';
  error: string;
  chunks: number;
};
