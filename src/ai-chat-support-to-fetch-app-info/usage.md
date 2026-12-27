# Using the ShopFlow support chat

A local web page that answers questions about ShopFlow and its test automation. It searches
the connected document indexes, answers only from what it finds, and shows the passages it
used. It never changes the documents.

Run every command from `projects/agentic-test-automation/`. For the design, the tests and how
to change the code, see the
[guidance](../../../../docs/agentic-test-automation/ai-chat-support-guidance.md).

## 1. Set up (once)

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), with Ollama
running. Ollama is required whichever model answers, because it embeds every question.

```bash
uv sync
ollama pull nomic-embed-text
```

Set these in `.env.local`:

```bash
APP_KNOWLEDGE_SOURCES_FILE=knowledge_sources.yaml   # if missing: copy knowledge_sources.example.yaml

# Optional: also search the Playwright automation repo. Set both or neither.
APP_AUTOMATION_REPO_URL=https://github.com/adarsha89/sample-playwright-test-automation.git
APP_AUTOMATION_REPO_COMMIT=<full 40-character commit SHA>
```

Build the indexes:

```bash
uv run python src/ai-knowledge-rag-app/ingest.py   # app documents -> shopflow_files
uv run python -m agentic_qa.automation_repo sync   # only if the repo is set above
```

## 2. Choose the model that answers

The chat uses the model already configured in `.env` / `.env.local`:

| Option | Settings | Where questions and excerpts go |
|---|---|---|
| Hosted API | `APP_LLM_PROVIDER`, `APP_CHAT_MODEL` and that provider's API key | To the provider; each question is paid |
| Claude CLI | `USE_CLAUDE_CLI_MODEL=true` | To Anthropic, through your Claude Code login |
| Local | `USE_OLLAMA_MODEL=true` and `APP_OLLAMA_CHAT_MODEL_WHEN_MOSTLY_OLLAMA_IS_USED=<model>` | Nowhere: free and private, but slower |

`USE_CLAUDE_CLI_MODEL` and `USE_OLLAMA_MODEL` can't both be true. The bottom of the sidebar
shows which model is in use.

To use a local model for one session without editing any file:

```bash
USE_OLLAMA_MODEL=true USE_CLAUDE_CLI_MODEL=false \
APP_OLLAMA_CHAT_MODEL_WHEN_MOSTLY_OLLAMA_IS_USED=qwen2.5:14b-instruct \
uv run streamlit run src/ai-chat-support-to-fetch-app-info/app.py
```

## 3. Start and stop

```bash
uv run streamlit run src/ai-chat-support-to-fetch-app-info/app.py
```

Open http://127.0.0.1:8501. Each working source has a ✅ and its chunk count in the sidebar.
Press `Ctrl+C` in the terminal to stop.

If port 8501 is taken, add `--server.port 8502`. Don't change the address: the app has no
login, so it refuses to run on anything but this machine.

## 4. Ask questions

Type a question of up to 1,000 characters. Exact names, messages and file names help.

- What tax rate does the checkout use, and how is it rounded?
- Which message does locked_out_user see with the correct password?
- How much does the Zip Hoodie cost before tax?
- Which page object covers the login page, and in which file is it? *(needs the automation repo)*

Follow-ups work: ask "What is the total for one Coffee Mug, tax included?", then "And for a
Water Bottle?". The chat remembers the last three questions and answers.

| Control | What it does |
|---|---|
| **Sources** (under an answer) | Shows the passages the answer cites as `[S1]`, `[S2]`… |
| **Search in** | Limits the search to the sources you pick |
| **Reload sources** | Reopens the indexes and rereads the `.env` files |
| **New conversation** | Clears the history; refreshing the page does too |

## 5. Read the answer

| You see | It means |
|---|---|
| "I could not find this in the connected sources." | The search worked, but the answer wasn't in the passages found |
| "The sources disagree: …" | Documents contradict each other; both versions are shown |
| "The answer cites no source" or "cites sources that don't exist" | Check it yourself before relying on it |
| "Not searched: …" | That source failed; the answer uses only the others |
| A red error | Something is broken, so the question was not answered |

Check the cited passages before you rely on an answer:

- The model sees at most 12 passages, so lists and counts can be incomplete.
- It can miss a contradiction between documents.
- It knows only what was indexed, so rebuild after documents change.

## 6. Update or add documents

**Change the app documents:** edit the files in `src/ai-knowledge-rag-app/knowledge_files/`
(`.md`, `.txt`, `.pdf`, `.json`, `.html`, `.csv`) and run `ingest.py` again. Only new and
changed files are processed.

**Move to a newer automation repo commit:** update `APP_AUTOMATION_REPO_COMMIT` and run the
`sync` command again.

**Add another Chroma index:** add an entry to `knowledge_sources.yaml`:

```yaml
sources:
  - name: my_docs                # unique, and not "automation_repo"
    path: path/to/chroma_folder  # relative to this YAML file
    collection: my_collection
```

It must be built with an Ollama embedding model (add `embedding_model:` if that isn't
`nomic-embed-text`), and its chunks need `access` metadata of `public` or `internal`.

Click **Reload sources** after any of these.

## 7. Fix problems

| Problem | Fix |
|---|---|
| "No source is connected" | Set `APP_KNOWLEDGE_SOURCES_FILE` in `.env.local`, then **Reload sources** |
| "The sources could not be searched" | Start Ollama and check that `ollama list` shows `nomic-embed-text` |
| "no Chroma index at …" or "the index is empty" | Build the index (section 1) |
| "was built with …, but the query model is …" | Set that source's `embedding_model` to the model that built it |
| "none of its … chunks is readable" | Rebuild that index with `access` metadata |
| "The settings in .env / .env.local are not valid" | Fix the setting named in the message |
| "The model could not answer" | Read the error after it: usually the API key, the model name or a timeout |
| Local model times out | Raise `APP_REQUEST_TIMEOUT_S` (seconds) in `.env.local` |
| "This app has no login…" | Start it from the command in section 3, without `--server.address` |
| Git shows `chroma_db/` as changed | Opening an index does this. Commit it only after an ingest you want to keep |
