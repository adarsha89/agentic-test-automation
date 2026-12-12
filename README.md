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
| `tests/` | pytest tests of the Python agent code (network off, env isolated) |
| `evaluation/` | DeepEval suites (Step 10, `uv run --group eval`) |
| `stories/` | story files for `--story-file` (CI uses `KAN-1.md`) |
| `.github/workflows/ci.yml` | Step 12 CI: deterministic tests on PR; nightly agentic run + evals |

## Deploy (local)

```bash
scripts/deploy_local.sh setup   # deps, Chromium, .env with a random APP_DEMO_PASSWORD
scripts/deploy_local.sh start   # ShopFlow in the background on 127.0.0.1:8000
scripts/deploy_local.sh run --story-id KAN-1 --story-file stories/KAN-1.md
```

Usage: `docs/agentic-test-automation/usage-guide.md`. Code flow of one run:
`docs/agentic-test-automation/code-walkthrough.md` (both at the coaching repo root).

## Setup (manual)

```bash
uv sync                               # agent project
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

Every write is a separate human approval: `approve_scripts`, `approve_heal`,
`approve_defects` (Jira Bugs for `product_bug` diagnoses), `approve_commit` (with
`--automation-repo` / `--repo-tests`: the written changes, committed in `automation_repo/` on
their `agentic-qa/<story>-<run8>` branch; otherwise a branch `agentic-qa/<run_id>` in
`sandbox/test-repo`; never this repo, nothing is pushed). No model
holds a Jira, Git or DB tool: code calls them (`agents/integrations.py`).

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
