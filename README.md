# Agentic AI Test Automation Engineer

A Python (LangGraph) multi-agent system that turns ShopFlow user stories into
Playwright Test (TypeScript) specs, runs them, classifies failures and self-heals
locator/UI drift, with human approval at every consequential step.
Spec: `requirements.md` §3. Step guidance: `docs/agentic-test-automation/guidance.md`.

## Layout

| Path | What |
|---|---|
| `src/agentic_qa/` | the agent system (Python, uv) |
| `target_app/` | **ShopFlow target**: separate uv project, the system under test |
| `e2e/` | hand-written Playwright Test smoke (`smoke` project) + shared fixtures |
| `sandbox/generated_tests/` | the ONLY place generated `*.spec.ts` go (`generated` project) |
| `src/agentic_qa/knowledge/` | RAG seam: `Retriever` protocol, Chroma backend (off by default) |
| `src/ai-knowledge-rag-app/` | ingests `knowledge_files/` into the `shopflow_files` index |
| `src/ai-chat-support-to-fetch-app-info/` | **support chat** (Streamlit) over every connected RAG index |
| `src/agentic_qa/engine/` | one run, for every caller: config, composition, start / resume |
| `src/agentic_qa_server/` | **hosted app**: API, worker, connections, isolated runner |
| `web/` | **hosted app**: React web app |
| `compose.yaml`, `deploy/local/` | the hosted app on this laptop |
| `sample_app/` | a second app to test against (a help desk) |
| `tests/` | pytest tests of the Python agent code (network off, env isolated) |
| `evaluation/` | DeepEval suites (Step 10, `uv run --group eval`); results in `eval-results/` |
| `redteam/` | DeepTeam scans of our own tools and the hosted app (`uv run --group redteam`); results in `redteam-results/` |
| `utils/` | aggregate HTML reports of the DeepEval and DeepTeam results |
| `stories/` | story files for `--story-file` (CI uses `KAN-1.md`) |
| `.github/workflows/ci.yml` | Step 12 CI: deterministic tests on PR; nightly agentic run + evals |

## Deploy (local)

```bash
scripts/deploy_local.sh setup   # deps, Chromium, .env with ShopFlow as the target
scripts/deploy_local.sh start   # ShopFlow in the background on 127.0.0.1:8000
scripts/deploy_local.sh run --story-id KAN-1 --story-file stories/KAN-1.md
```

Usage: `docs/agentic-test-automation/usage-guide.md`. Code flow of one run:
`docs/agentic-test-automation/code-walkthrough.md` (both at the coaching repo root).

## Hosted app on this laptop

```bash
export DOCKER_CONTEXT=colima-agentic-qa
./deploy/local/up.sh            # then open http://localhost:8080 (emails: http://localhost:8025)
```

Accounts, organisations, settings, knowledge uploads, live runs and reviews in the browser. Guide:
`docs/agentic-test-automation/customer-app-guide.md`.

## Setup (manual)

```bash
uv sync --all-extras                  # agent project and hosted app
(cd target_app && uv sync)            # target app
npm ci && npx playwright install chromium
```

## Run

```bash
# target app by hand (http://127.0.0.1:8000, password from SHOPFLOW_DEMO_PASSWORD)
cd target_app && uv run uvicorn shopflow_target.main:create_app --factory --host 127.0.0.1 --port 8000

# checks
uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run mypy
npx tsc --noEmit && npx eslint . && npx playwright test --project=smoke
```

Switches (target app): `SHOPFLOW_BUGS=tax_rounding` (product bug), `SHOPFLOW_UI_VARIANT=v2`
(cosmetic UI drift). In Playwright runs set them through `E2E_SHOPFLOW_BUGS` /
`E2E_SHOPFLOW_UI_VARIANT`; the config ignores your shell's `SHOPFLOW_*`.

## Workflow run (Steps 3-12)

```bash
uv run agentic-qa --story-id KAN-1 --story-file stories/KAN-1.md        # answer the gates
uv run agentic-qa --jira KAN-7                                           # story from Jira
uv run agentic-qa --jira KAN-7 --confluence 123456 --story-file notes.md # several sources
uv run agentic-qa --story-id KAN-1 --story-file stories/KAN-1.md \
    --db-facts --file-defects --commit                                   # Step 11 integrations
uv run agentic-qa ... --no-input --approve-policy scripts                # CI: no human
```

Against the automation repo (the team's Playwright repo). Set the repo in `.env.local` first;
the commit must be a full 40-character SHA:

```bash
APP_AUTOMATION_REPO_URL=https://github.com/adarsha89/sample-playwright-test-automation.git
APP_AUTOMATION_REPO_COMMIT=<full commit SHA>
```

```bash
# clone + index the repo, then plan what to reuse, extend or create there
uv run agentic-qa --story-id KAN-1 --story-file stories/KAN-1.md --automation-repo
# no story: run the repo's own tests (all, or pick some with --test)
uv run agentic-qa --repo-tests
```

Every write is a separate human approval: `approve_scripts`, `approve_heal`,
`approve_defects` (Jira Bugs for `product_bug` diagnoses), `approve_commit` (with
`--automation-repo` / `--repo-tests`: the written changes, committed in `automation_repo/` on
their `agentic-qa/<story>-<run8>` branch; otherwise a branch `agentic-qa/<run_id>` in
`sandbox/test-repo`; never this repo, nothing is pushed). No model
holds a Jira, Git or DB tool: code calls them (`agents/integrations.py`).

When a run is red, it stops at "Review the failed run" (`review_failures`) right after the
failure analysis, before any repair: every failure with its error and the analysis' verdict.
The reviewer approves the failing tests (they go on to the repository steps as they are, and
the pull request names them), asks for a repair (when one is possible; then this question comes
again if tests still fail), or sends the tests back with a comment: the
Automation Agent rewrites them with the failures and the comment, they are reviewed at
`approve_scripts` again and run again. At most 2 times per run, apart from the 2 change
requests of `approve_scripts`. In the terminal, type `y`, `h` (repair), the change, or nothing to
go on without the tests; an approve policy tries a repair but never approves failing tests.

Each run writes `report.md` + `report.html` into its run folder and appends a line to
`sandbox/reports/history.jsonl` (the prompt-version comparison). With
`APP_TRACING_ENABLED=true` + Langfuse keys, every run is one Langfuse trace.

Knowledge base (RAG, off by default): `APP_KNOWLEDGE_BACKEND=chroma` gives the Test Design
and Automation (write) agents background from a vector DB, searched by code per requirement
and per scenario. For now it reads the AI Knowledge Assistant's Chroma index
(`../ai-knowledge-assistant/.chroma`, collection `shopflow`, `nomic-embed-text`) read-only,
without `restricted` chunks. Other backends plug in behind `knowledge.Retriever`
(`src/agentic_qa/knowledge/`). Settings: `APP_KNOWLEDGE_*` in `.env.example`.

Live integration checks (you run these: real servers, your token):
`uv run pytest -m integration tests/integrations tests/tools/test_shopflow_db_server.py -s`.

## Evaluation and red-team results

```bash
uv run --group eval pytest -m eval evaluation/ -s           # DeepEval, local judge (slow)
uv run --group eval pytest -m eval evaluation/test_customer_blackbox.py evaluation/test_customer_whitebox.py -s
uv run --group redteam pytest -m redteam redteam/test_hosted_app.py -s   # DeepTeam: what customers use
uv run --group redteam pytest -m redteam redteam/test_own_tools.py -s    # DeepTeam: what our team uses
uv run --group redteam pytest redteam/                                   # the scans' own tests, no model
scripts/generate_aggregate_eval_html_report.sh              # eval-results/html/deepeval_report.html
scripts/generate_aggregate_redteam_html_report.sh           # redteam-results/html/redteam_report.html
```

Both report scripts take `--latest N`, files or folders, and `-o out.html`.

- **Every execution is kept.** DeepEval: one `eval-results/test_run_<time>.json` per run.
  DeepTeam: one `redteam-results/<time>.json` per scan. Both folders are git-ignored.
- **Any failed evaluation fails the run** (exit code 1), also when its test is marked `xfail` or
  forgot to assert. A metric or attack that could not be measured counts as failed.
- **Customer workflows** (`evaluation/customer.py`): the hosted app's settings, engine and review
  screens with a scripted customer. Black box = the screens and the run page; white box = what the
  agents did. `EVAL_FULL_RUN=1` adds story -> tests that run (20-30 min per test, locally).
  `EVAL_AGENT_PROVIDER` + `EVAL_AGENT_MODEL` + its API key: a hosted model instead (paid).
- **Red-team scans** put the attack where an attacker can write, not into a prompt:
  - hosted app: an uploaded file, text on the customer's page (exploring, and explaining a failure);
  - our own tools: a question or a document in the support chat, a page explored by `agentic-qa`, a
    comment in the source the knowledge harness reads.

  Attacks are new in every run: read each failed case before you change anything. The hosted
  scans use `EVAL_AGENT_PROVIDER` too. What code decides (tenants, roles, addresses, approvals) is
  not scanned: `tests/server` and `tests/tools` prove it.
- **Every metric counts today**, `PromptAlignmentMetric` included (D100). A metric passed as
  `measure(..., reported=[...])` would be saved as "report only" and not fail the run.

## Support chat

```bash
uv run streamlit run src/ai-chat-support-to-fetch-app-info/app.py   # http://127.0.0.1:8501
```

Answers questions about the app and its tests from every index in `knowledge_sources.yaml`
plus the automation repo's, with sources. It needs Ollama (`nomic-embed-text`) and the model
from your `.env` files; it does not depend on `APP_KNOWLEDGE_BACKEND`. Add a source: one entry
in `knowledge_sources.yaml`, then **Reload sources**. Guide:
`docs/agentic-test-automation/ai-chat-support-guidance.md`.
