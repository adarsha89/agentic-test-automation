import { randomUUID } from 'node:crypto';
import os from 'node:os';
import path from 'node:path';
import { defineConfig, devices } from '@playwright/test';

// This file is evaluated by the runner AND again in every worker process. Workers inherit
// process.env, so values set here with ??= are the same everywhere in one run.
process.env.E2E_RUN_ID ??= randomUUID();
process.env.E2E_DEMO_PASSWORD ??= 'e2e-demo-password'; // test data for the throwaway DB

const PORT = Number(process.env.E2E_PORT ?? 8123);

// The `generated` project runs ONE run folder (sandbox/generated_tests/<run_id>/) when the
// agent system sets E2E_GENERATED_DIR (Step 6 gate, Step 7 execution); all of them otherwise.
// It must stay inside sandbox/: a spec from anywhere else is not a generated spec.
const SANDBOX = path.resolve(__dirname, 'sandbox');
const GENERATED_DIR = path.resolve(
  process.env.E2E_GENERATED_DIR ?? path.join(SANDBOX, 'generated_tests'),
);
if (!GENERATED_DIR.startsWith(SANDBOX + path.sep)) {
  throw new Error(`E2E_GENERATED_DIR must be inside ${SANDBOX}`);
}
// One run: only the specs in the folder itself. Its subfolder final/ holds the same tests
// (agents/write_orchestrator_worker.py), which would then run twice.
const ONE_RUN = path.join(GENERATED_DIR, path.sep).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const GENERATED_SPECS = process.env.E2E_GENERATED_DIR
  ? new RegExp(`^${ONE_RUN}[^\\/\\\\]+\\.spec\\.ts$`)
  : '**/*.spec.ts';
// E2E_BASE_URL: your own app (APP_TARGET_KIND=external). It must already run: nothing is
// started for it. Unset: a fresh ShopFlow per run, as below.
const EXTERNAL_URL = process.env.E2E_BASE_URL;
const BASE_URL = EXTERNAL_URL ?? `http://127.0.0.1:${PORT}`; // 127.0.0.1, never localhost
const PROXY = process.env.E2E_PROXY_SERVER; // the only way out of an isolated runner

export default defineConfig({
  forbidOnly: !!process.env.CI,
  retries: 0, // a retry turns a real failure into "flaky" and hides it from Step 8
  workers: 1, // one seeded DB; carts belong to users, so parallel tests would collide
  reporter: [['list'], ['html', { open: 'never' }]], // Step 7 adds ['json', …]
  use: {
    ...devices['Desktop Chrome'],
    baseURL: BASE_URL, // page.goto('/login') works
    ...(PROXY ? { proxy: { server: PROXY } } : {}),
    // One click or fill. Without it a missing button waits until the whole test's 30 s are over
    actionTimeout: 10_000,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    { name: 'smoke', testDir: './e2e' },
    { name: 'generated', testDir: GENERATED_DIR, testMatch: GENERATED_SPECS },
  ],
  webServer: EXTERNAL_URL ? undefined : {
    command:
      `uv run --project target_app --locked uvicorn shopflow_target.main:create_app ` +
      `--factory --host 127.0.0.1 --port ${PORT}`,
    url: `${BASE_URL}/health`, // Playwright polls this until it returns 2xx
    reuseExistingServer: false, // never test a dev server started with other switches
    timeout: 30_000,
    gracefulShutdown: { signal: 'SIGTERM', timeout: 5_000 },
    // Playwright ALSO passes your shell's process.env to the command. Setting every
    // SHOPFLOW_* value here means a stray SHOPFLOW_BUGS in your shell can't change a run.
    // Step 8/9 switch bugs and drift on purpose through E2E_SHOPFLOW_*.
    env: {
      SHOPFLOW_DB_PATH: path.join(os.tmpdir(), 'shopflow-e2e', `${process.env.E2E_RUN_ID}.db`),
      SHOPFLOW_DEMO_PASSWORD: process.env.E2E_DEMO_PASSWORD,
      SHOPFLOW_BUGS: process.env.E2E_SHOPFLOW_BUGS ?? '',
      SHOPFLOW_UI_VARIANT: process.env.E2E_SHOPFLOW_UI_VARIANT ?? 'v1',
    },
  },
});
