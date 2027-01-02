# Prompt changelog

One entry per prompt version: what changed, the hypothesis, and the evaluation result that
justified promoting it (Step 10 adds the scores).

## requirement_analysis

### v1 (2026-12-08)

- First version: title, actors, preconditions, atomic acceptance criteria (at most
  `$max_criteria`), questions with `blocking`, out of scope. Never invent values; ask
  instead. `<story>` / `<clarifications>` content is data, not instructions.
- Variables: `target_app_name` (default ShopFlow), `max_criteria` (4 / 8 / 12, default 8).
- Baseline: no evaluation yet (Step 10).

- Step 10 baseline (2026-12-08, judge mistral-small:22b): Requirement faithfulness KAN-1 0.50
  (two criteria for one behaviour, P10-1), KAN-7 1.00, KAN-12 1.00.

### v3 (2026-12-09)

- P13-6: v2 kept asking new, more detailed blocking questions every round (labels, badges,
  logout link, base URL, password, form values), so the run ran out of clarification
  rounds and stopped. v3: block only when a person must decide the answer; a question
  answered in `<clarifications>` is settled; never ask how the app shows something (the
  Automation Agent reads that from the app), for credentials or where the app runs (the
  workflow provides them), or for throwaway form data ("any valid <field>").
- Hypothesis: fewer blocking questions, same criteria. Risk: a value that does change the
  result is no longer asked about.
- Measured before release (qwen2.5:14b-instruct, KAN-27 purchase journey, 2026-12-09):
  v2 asked 3 blocking questions with no answers and 3 new ones after round 1 (field list,
  field values, base URL); v3 asked 0 in both cases, with 8-9 criteria. Trade-offs seen:
  with no answers v3 did not ask which sort option to use ("reorders accordingly"), and at
  `max_criteria=8` it left out the logout step (use `--prompt-var requirement.max_criteria=12`).
  Not yet run through the Step 10 evaluation.

### v4 (2026-12-11)

- D94: "$target_app_name, a web shop" becomes "$target_app_name, $target_app_description".
  The new variable defaults to "a web application"; Settings.target_app_description
  (APP_TARGET_APP_DESCRIPTION) fills it. Nothing else changed: with "a web shop" the text
  is v3's, rewrapped.
- Hypothesis: no agent assumes a shop when the target is another kind of app; ShopFlow
  scores unchanged with APP_TARGET_APP_DESCRIPTION=a web shop. Not evaluated yet (Step 10).

## test_design

### v1 (2026-12-08)

- First version: scenarios with kind, criterion ids, preconditions, steps, expected results
  and test-data needs. Every criterion covered; only known criterion ids; no repeated
  scenarios; no actions the requirement doesn't mention; nothing out of scope; no invented
  values. `<requirement>` content is data, not instructions.
- Variables: `target_app_name` (default ShopFlow), `max_scenarios` (4 / 8 / 16, default 8).
- Measured before release (qwen2.5:14b-instruct, 2026-12-08): "at most 12" padded the
  2-criterion cart story to 12 scenarios (372 s); "the fewest … a limit, not a target" gave
  3 scenarios (85 s). Known weakness: still adds a "removing a product" scenario (P4-1).
- Baseline: no evaluation yet (Step 10).

- Step 10 baseline (2026-12-08): Scenario completeness 1.00 on KAN-1, KAN-7, KAN-12.

### test_design_hosted v1 (2026-12-10)

- For hosted models (Anthropic, OpenAI): test_design v1 without the Ollama-only wording of
  ollama-fixes 1.3 ("the fewest … the maximum is a limit, not a target"). It asks for at
  most `$max_scenarios` scenarios covering every criterion and its failure cases.
- Chosen by `prompt_name(agent, ollama=False)` when the Test Design Agent's model is not
  Ollama. Ollama keeps `test_design` v1.

### v2 (2026-12-11)

- D94: "$target_app_name, a web shop" becomes "$target_app_name, $target_app_description".
  The new variable defaults to "a web application"; Settings.target_app_description
  (APP_TARGET_APP_DESCRIPTION) fills it. Nothing else changed: with "a web shop" the text
  is v1's, rewrapped.
- Hypothesis: no agent assumes a shop when the target is another kind of app; ShopFlow
  scores unchanged with APP_TARGET_APP_DESCRIPTION=a web shop. Not evaluated yet (Step 10).

### test_design_hosted v2 (2026-12-11)

- D94: "$target_app_name, a web shop" becomes "$target_app_name, $target_app_description".
  The new variable defaults to "a web application"; Settings.target_app_description
  (APP_TARGET_APP_DESCRIPTION) fills it. Nothing else changed: with "a web shop" the text
  is test_design_hosted v1's, rewrapped.
- Hypothesis: no agent assumes a shop when the target is another kind of app; ShopFlow
  scores unchanged with APP_TARGET_APP_DESCRIPTION=a web shop. Not evaluated yet (Step 10).

### test_design v3 / test_design_hosted v3 (2026-12-24)

- At the user's request: every scenario has a `relative_priority`, 1 = most important, by the
  functionality it protects (main flow, then failures, then limits and rare cases). Nothing
  else changed. Code sorts by it, removes ties and gaps, and assigns SC ids in that order.
- Hypothesis: the most important tests are explored and written first, so a run that stops
  early has lost the least important ones. Not evaluated yet (Step 10).

### test_design v4 / test_design_hosted v4 (2026-12-24)

- Never make up a user name, password or account; describe the user the test needs. SHOP-15: the plan
  named `test_user` and `test_user_empty`, and the explorer failed 13 logins with them. Not yet measured.

## automation_explore

### v1 (2026-12-08)

- First version (Step 6, D22): explore only the pages the plan needs, `browser_snapshot` on
  each, log in as `standard_user` with the `{{DEMO_PASSWORD}}` placeholder (filled in by
  `SecretFiller`, never seen by the model), stop with a one-line summary. Tool and model
  call limits are in code (`APP_MAX_EXPLORE_CALLS`), not in the prompt.
- Variables: `target_app_name` (default ShopFlow). The start URL is run data (human message).
- Baseline: no evaluation yet (Step 10).

### v2 (2026-12-09)

- SHOP-17 (qwen2.5:14b-instruct, `--debug`): the model wrote the whole journey as one turn
  of 16 tool calls before any page was open (`browser_find` on about:blank, a
  `browser_fill_form` with target "standard_user_login"). Every action failed, so the browser
  only ever showed the login page, and each turn took 2-4 min (500-1300 tokens at 5 tokens/s).
  v1 also said "Use the ref values" while Playwright MCP 0.0.86 names the argument `target`.
- v2: "Call one tool per answer, then wait for its result"; "pass a ref from the latest
  snapshot as target, for example target "e12""; "Never guess a target: call
  browser_snapshot first".
- Code enforces both, whatever the prompt says: `OneToolCallPerTurn` (agent middleware) keeps
  only the first tool call of a turn; `OriginGuard` rejects any `target` that is not a ref.
- Hypothesis: one short turn per action, every action on a real element. Not yet measured.

### v3 (2026-12-10)

- qwen2.5:14b-instruct, on the cart page, wanted "the checkout overview page" and called
  `browser_navigate` with `/cart/checkout`, a guessed URL (404). The checkout path was in
  the knowledge base, but exploration gets no `<knowledge>` (only the write step does), and
  the page itself already showed link "Checkout" (`/url: /checkout`).
- v3: move between pages by clicking the link or button in the latest snapshot; navigate
  only to the start URL, a path written in the plan or an address seen in a snapshot;
  "Never guess a URL".
- Code enforces it, whatever the prompt says: `KnownPagesOnly` (MCP interceptor) blocks
  `browser_navigate` to any other path and lists the pages that may be opened directly.
- Hypothesis: no 404 navigations; journeys follow the app's own links. Not yet measured.

### v4 (2026-12-11)

- D94: "$target_app_name, a web shop" becomes "$target_app_name, $target_app_description".
  The new variable defaults to "a web application"; Settings.target_app_description
  (APP_TARGET_APP_DESCRIPTION) fills it. Nothing else changed: with "a web shop" the text
  is v3's, rewrapped.
- Hypothesis: no agent assumes a shop when the target is another kind of app; ShopFlow
  scores unchanged with APP_TARGET_APP_DESCRIPTION=a web shop. Not evaluated yet (Step 10).

### v5 (2026-12-12)

- D101: the five Playwright MCP `testing` tools. `browser_verify_value` for what a dropdown or
  field holds after an action (a snapshot shows an option's label, not its value); the other
  checks only for what a snapshot does not settle; `browser_generate_locator` only for an
  element with no name or text. Never repeat a check with another value.
- Hypothesis: no more guessed option values (SHOP-11 SC-6).
- Seen on 2026-12-12 (Claude through the CLI, one SC-6-style scenario, two runs): the code had
  `toHaveValue('name_desc')` and `('price_asc')` at the first attempt; both values were verified
  in the second run (the first hit the old limit of 12 model calls). Not measured with an
  Ollama model or on a whole story.

## automation_write

### v20 / hosted v16 / external v9 / hosted external v8 (2026-12-25)

- A visible text match is not proof that a form control exists. The writer now prefers a role
  or label locator for controls, including when exploration recorded only `getByText`; such a
  locator is not treated as validated for the control. SHOP-15 run 8db92d18 recorded the
  checkout inputs as text locators, and the writer then failed its fixture/password checks and
  returned an empty page object's elements on retry.
- Hypothesis: control checks use textbox/button/etc. locators and the writer keeps the required
  page-object elements in its answer. Not evaluated yet.

### v19 / hosted v15 / external v8 / hosted external v7 (2026-12-25)

- Make the page-object action contract explicit and add `press` as a parameterized action step.
  The generated page renderer maps it to Playwright Locator.press; the model still supplies
  page-object data and never writes page-object TypeScript.
- Hypothesis: keyboard interactions can be represented inside the existing POM model without
  encouraging raw locator code in specs. Not evaluated yet.

### v1 (2026-12-08)

- First version (Step 6): one Playwright Test TypeScript file per scenario, importing only
  `./fixtures`; title `SC-n: …`; relative URLs; role/label/text/test-id locators copied
  from the snapshots; awaited web-first assertions for every expected result; no waits,
  `evaluate`, conditionals or passwords. Every rule is also enforced by the gate.
- Variables: `target_app_name` (default ShopFlow).
- Baseline: no evaluation yet (Step 10).
- 2026-12-08, before Step 6 was Done (never used outside development): added "List only the
  fixtures the test uses". The first local run (qwen2.5:14b-instruct) failed the gate twice
  on `@typescript-eslint/no-unused-vars` for an unused `demoPassword` copied from the example.
- 2026-12-08, Step 7 end-to-end run: the gate rejected a spec twice for an absolute URL.
  Added "Check a URL with a regular expression on its path"; code now also removes the
  target origin from the snapshots in the write message (`without_origin`).
- **Retired 2026-12-08** by the Step 6 revision: its output has no `pages`, which
  `AutomationDraft` now requires. Kept as history; selecting it makes every draft fail
  the schema.

### v2 (2026-12-08)

- Step 6 revision, Page Object Model (D47–D53). Output is `pages` (page objects as data:
  elements with a `LocatorSpec` and a `meaning`, actions as steps) plus `scripts` (specs
  that get page objects as fixtures and never build a locator). Code renders the page
  objects (`automation/pages.py`), and checks that every locator string appears in a
  snapshot the agent saw. Locator preference order and "scope, don't use first()" for
  repeated items (D51) are in the prompt; the ESLint gate enforces "no `page.getBy…` /
  `new …Page` in specs".
- Hypothesis: same gate pass rate as v1, with locators in one place per page (Step 9 heals
  one element instead of every spec). Risk: a larger structured output for a local model.
- Measured before release (qwen2.5:14b-instruct, recorded login + inventory snapshots,
  2026-12-08): with locators as `strategy` + `value` the model put the role into `value`,
  omitted `meaning`, and looped on `<tool_call>` after the JSON until Ollama aborted. With
  Playwright-style keys (`{"role": "button", "name": "Login"}`) and `meaning` optional, it
  answered with valid JSON and correct locators in 107 s (v1: 56 s, smaller output).
- Before release (integration, 2026-12-08): both attempts failed tsc with "Cannot find name
  'page'": the model used `expect(page).toHaveURL` but followed v1's "List only the fixtures
  the test uses" and left `page` out. Since ESLint allows unused fixture parameters
  (`args: 'none'`), that rule became "Always list page first in the fixtures".
- Variables: `target_app_name` (default ShopFlow).
- Baseline: no evaluation yet (Step 10); the integration result is in build-progress (6r).

### v4 (2026-12-09)

- SHOP-17 (qwen2.5:14b-instruct): both attempts named an element and an action `finish`
  (the Finish button and the action that clicks it). They become members of one TypeScript
  class, so `PageModel` rejected the draft; the retry said "names used twice: finish" but not
  how to fix it, and the model sent the same clash again. v4 adds one rule to "Rules for
  pages": every element and action has its own name; an element is named after what it is
  (`finishButton`), an action after what it does (`finish`).
- Code backs the rule up: `PageModel` now renames an element that clashes with an action
  (`finish` -> `finishButton`, suffix from its role) and points the action's steps at it; a
  clash it can't repair gets an error that says how to fix it.
- Hypothesis: no more element/action name clashes, everything else as v3. Risk: none known
  (one added rule).
- Not yet measured; Step 10 evaluation pending.

### v5 (2026-12-10)

- SHOP-17 (claude-sonnet-4-6, hosted v1): both attempts named a CartPage action `goto`.
  Every page object already has `goto()` (opens its `url_path`), a `page` field and a
  constructor, so the schema rejected the draft; the retry said only "reserved names: goto"
  and the model sent the same name again. The prompts mentioned `goto()` but never said the
  name is taken. v5 adds one rule to "Rules for pages": never name an element or action
  page, goto or constructor; name an action after what it does or where it leads
  (`proceedToCheckout`).
- Code: the reserved-name error now says what each name already is and suggests a rename
  (all models).
- Hypothesis: no more reserved-name clashes, everything else as v4. Not yet measured.

### automation_write_hosted v1 (2026-12-10)

- For hosted models: automation_write v4 without the Ollama-only rules (ollama-fixes 1.9
  "always list page first in the fixtures", 1.13 "not roles", 1.19 naming), with the
  original locator format (1.6: `{"strategy": "role", "role": "button", "value": "Login"}`)
  and `meaning` required (1.7). The answer is parsed as `HostedAutomationDraft` and
  converted to the internal `AutomationDraft`; no repairs.
- Chosen when the Automation Agent's model is not Ollama. Ollama keeps `automation_write` v4.

### automation_write_hosted v2 (2026-12-10)

- The same reserved-names rule as automation_write v5 (all models; found on Claude, SHOP-17).

### automation_write v6 / automation_write_hosted v3 (2026-12-11)

- SHOP-7 (2026-12-11): sc-2 and sc-6 imported `../config/env` (a module of the team repo,
  not of the run folder) on both attempts; tsc refused them (TS2307). One rule added to
  "Rules for scripts", after the import rule, at the user's request: "Never import from
  any other path: files outside the run folder (such as ../config/env) don't exist for these
  tests." (first worded "Keep the right path while importing a file from outside the
  sandbox"; changed the same day, before any run, because it could read as permission).
- Hypothesis: no imports of paths that don't exist from the run folder. Not yet measured.

### automation_write v7 / automation_write_hosted v4 (2026-12-11)

- D94: "$target_app_name, a web shop" becomes "$target_app_name, $target_app_description".
  The new variable defaults to "a web application"; Settings.target_app_description
  (APP_TARGET_APP_DESCRIPTION) fills it. Nothing else changed: with "a web shop" the text
  is automation_write v6 / automation_write_hosted v3's, rewrapped.
- Hypothesis: no agent assumes a shop when the target is another kind of app; ShopFlow
  scores unchanged with APP_TARGET_APP_DESCRIPTION=a web shop. Not evaluated yet (Step 10).

### automation_write v8 / automation_write_hosted v5 (2026-12-11)

- SHOP-20 (Claude, hosted v3): both attempts wrote a ProductsPage action
  `sortByPriceLowToHigh` with no params and a select_option step whose arg `sortOption` was
  not a parameter: the model tried to build the chosen option into the action. The prompts
  described `arg` ("a parameter name") but never forbade a fixed value. One rule added to
  "Rules for pages", after the naming rule: "An action never holds a fixed value: every arg
  is one of its params, and the spec passes the value. Write chooseOption(option) with arg
  option and pass the option's label from the spec; never an action with the value built
  into it or into its name." The example is app-neutral on purpose (D94).
- Code (all models, same day): the "is not a parameter" / "needs an arg" errors now give the
  corrected signature and spec call (state._param_fix), so a retry can fix it.
- Hypothesis: no fixed-value actions, everything else as v7 / v4. Not yet measured.

### automation_write v9 / automation_write_hosted v6 (2026-12-11)

- SHOP-20 again, after v8 / v5 and the better error message: Claude wrote
  `InventoryPage.applyLowToHighSort()` with a select_option step and no arg. A sort
  dropdown's options are fixed UI texts, like element names, so the user chose to allow
  them (D96): a select_option step may give `option`, the label exactly as the snapshot
  lists it; code renders `selectOption('<label>')` and pages.option_problems refuses a
  label no snapshot lists (the hint lists the page's options).
- The format line now names `option`; the v8 / v5 rule ("an action never holds a fixed
  value") becomes "An action holds no fixed value, with one exception: a select_option step
  may pick a fixed option …". fill keeps its param: typed values are test data. The
  example stays app-neutral (D94).
- Hypothesis: select actions pass on the first attempt; nothing else changes. Not measured.

### automation_write v10 / automation_write_hosted v7 (2026-12-12)

- SHOP-11 (Claude, hosted v6, run 339f8fc7): SC-1 and SC-7 called `toHaveText([...])` on the
  "Sort by" combobox. A list needs one element per text and the combobox is one element, so
  the check could never pass although the page was right. The prompts named toHaveText but
  not this. One rule added to "Rules for scripts", at the user's request: a list needs an
  element that matches one item per text; for a dropdown, an element for its options.
- "never one element for several repeated items" gets "unless a script checks them as a
  list": the new rule would contradict it otherwise.
- Hypothesis: option-list checks pass; nothing else changes. Not yet measured.

### automation_write v11 / automation_write_hosted v8 (2026-12-12)

- D101: rules for the new `<checks>` block: use its value for `toHaveValue`, its locator only for
  an element the snapshots give no name; `<checks>` never changes what the plan expects. Runs:
  see automation_explore v5 (hosted only; v11 not run with an Ollama model).

### automation_write v12 / automation_write_hosted v9 (2026-12-12)

- D102: rules for the new `<steps>` block (the actions exploration did, with locators that worked):
  use it for the steps a journey needs and the page each leads to; its locators are hints, never
  copied into a script; `{{DEMO_PASSWORD}}` is the demoPassword fixture.
- Hypothesis: fewer missed steps and ambiguous locators at the first attempt.
- Seen on 2026-12-12 (Claude through the CLI, one run, two scenarios: sort and add to cart): gate
  passed at the first attempt and both tests passed on ShopFlow. No run without `<steps>` to
  compare with; v12 not run with an Ollama model.

### automation_write v13 / automation_write_hosted v10 (2026-12-17)

- SHOP-11, hosted app with Claude: on both attempts the writer read a list with
  `const names = await ….allTextContents()` and compared it with `expect(names).toEqual([...])`;
  ESLint's `playwright/prefer-web-first-assertions` rejected it twice, so the run had no scripts.
  One rule added to "Rules for scripts", right after the rule on lists of texts, at the user's
  request: check a list's exact texts with `await expect(locator).toHaveText([...])`; read texts
  with `allTextContents()` only to compare them with a value the test computes (a sorted copy for
  a sort order), never with a fixed list. Nothing else changed.
- Goes with the retry hints of the same day (`agents/automation.gate_error_text`), which quote the
  failing line and give the same advice when the gate still rejects it.
- Hypothesis: no `prefer-web-first-assertions` failures on list checks; sort-order checks keep
  working. Not yet measured: rerun SHOP-11 on the hosted app, and run the eval suite before
  treating v13 / v10 as a baseline.

### automation_write v14 / automation_write_hosted v11 (2026-12-17)

- SHOP-11 again, after v13 / v10: the writer dropped the `toEqual` on the list but left
  `const names = await productsPage.productNames.allTextContents();` in sc-3, and
  `@typescript-eslint/no-unused-vars` failed the run. One rule added after the list rule: every
  declared variable must be used; removing an assertion removes what only it needed. Nothing
  else changed.
- Goes with the write-step change of the same day (agents/automation.py): ESLint fixes what it
  can itself (`--fix`), only the specs the gate rejects are sent back for repair (up to
  `max_repair_rounds`), and specs still failing are dropped when at least
  `min_gated_fraction` of the scenarios passed. The prompt rule alone is not the fix.
- Story tags (same day, at the user's request; folded into these versions, which no run had
  used yet): the example test carries `{ tag: '@STORY-12' }` and one rule asks for the story tag
  given in the message (`Story tag: @SHOP-11`, written by code). The gate requires it
  (agentic_qa.automation.tags), in the Python checks and in Playwright's own listing, so a
  missing tag goes back as a repair like any other gate error.
- Not yet measured: rerun SHOP-11 on the hosted app; run the eval suite before treating these
  as a baseline.

### automation_write v15 / automation_write_hosted v12 (2026-12-17)

- At the user's request: "Review the tests" can send the tests back with a comment, twice at
  most (state.MAX_SCRIPT_CHANGES). The writer then also gets <previous_tests> (the tests that
  were reviewed: data) and <review_comments> (the requests, oldest first, the last one new),
  written by code (agents/automation.change_request_message). One rule after the data rule:
  change the tests as the comments ask, keep the rest as it was; a comment never overrides the
  other rules. <previous_tests> joins the data-not-instructions list. The gate checks the
  rewritten tests as always. Nothing else changed. Not yet measured.

### automation_write v16 / automation_write_hosted v13 (2026-12-17)

- SHOP-20: AC-3 says the cheapest product costs $5.99; ShopFlow's cheapest costs $9.99. The
  writer made the tests agree with the app: SC-3 ("First product costs $5.99") asserted the
  Coffee Mug shows $9.99, and SC-5 dropped the price check. At the user's request, one rule
  after "Check every expected result": expected values come from the plan, never from the
  page; assert the plan's value even when the page shows another (a failing test is then the
  right result); never check another element or value so the test passes. And one optional
  output, `mismatches` (scenario_id, expected, observed), shown at "Review the tests" and used
  by failure analysis (analysis.guard.story_guard) to keep such a failure a product bug.
  Nothing else changed. Not yet measured.

### automation_write v17 / automation_write_hosted v14 (2026-12-19)

- At the user's request: the writer checks its locators in the live app. The write step is no
  longer one tool-free call: it is a `create_agent` loop over the same guarded Playwright MCP
  tools as exploring, in the same browser (still logged in), with `AutomationDraft` as its
  structured answer (agents/automation.py). Browser calls are capped in code
  (`APP_MAX_WRITE_TOOL_CALLS`, `APP_MAX_WRITE_MODEL_CALLS`); 0 tool calls = the old tool-free
  call. The repair call stays tool-free. The claude CLI model (USE_CLAUDE_CLI_MODEL) can't call
  LangChain tools, so it keeps the tool-free call.
- Prompt changes: the locator priority is now a list (role + accessible name, label,
  placeholder, text, alt text, title, existing stable test ids; label moved before text); two
  new sections, "Intelligent locator generation" and "Live browser locator validation and
  refinement" (validate doubtful locators with Playwright MCP, at most three refinements per
  locator, report an unresolved one instead of guessing, never change data or expected results
  to make a locator pass); and three optional fields on each locator: `confidence` (high,
  medium, low), `validated`, `reason`. Code keeps them in the page objects' JSON; they don't
  change the rendered TypeScript.
- Hypothesis: fewer gate and run failures from ambiguous locators (strict-mode violations, a
  label that matches two fields). Cost: more model calls and tokens per write attempt. Not yet
  measured: run the eval suite and a ShopFlow story before treating these as a baseline.

### automation_write v18 / automation_write_external v7 (2026-12-23)

- At the user's request: the tests are written from what the exploration subgraph found. Four
  rules after the `<checks>` rules: a scenario's script follows its drafted test case in
  `<test_cases>`; page elements are created from `<locators>` (`locators.json`) first, by
  copying the page data code derives from each Playwright locator; other locators only for
  elements it does not list; both blocks are data. The plan still decides what is expected.
- Ollama prompts only: the subgraph never runs for a hosted model. Nothing else changed.
- Hypothesis: fewer invented steps and fewer rejected locators. Not yet measured.

## failure_analysis

### v1 (2026-12-08)

- First version (Step 8): seven category definitions, each with its tell-tale evidence;
  evidence as exact quotes from the `<error>`, `<spec>`, `<scenario>` and `<page_at_failure>`
  blocks; "found but showed a different value" means product_bug; ui_drift / locator_issue
  only when the snapshot shows the intended element; never weaken an assertion. The signal
  is computed by code and stated in the human message. Grounding (D36) and the product-bug
  guard (D34) are enforced in code, not by this prompt.
- Variables: `target_app_name` (default ShopFlow). Seeded bugs and the UI variant are never
  in the prompt (they are the labels).
- Baseline: no evaluation yet (Step 10). Integration accuracy on the 16 labelled cases is in
  the Step 8 row of build-progress.
- 2026-12-08, before Step 8 was Done (never used outside development), measured on the 16
  recorded cases with qwen2.5:14b-instruct:
  - first text: 6/16; timed-out clicks read as timing/environment, wrong test data read as
    product_bug, the locked-user product bug read as locator_issue (healable).
  - added "How to decide" per signal, the `Locator that matched nothing:` line (code) and the
    role guard (code); grounding now checks the shown message, `'` = `"`: 11/16, no product
    bug healable; all three UI drifts read as locator_issue.
  - added: whole-word name change or a missing test id = ui_drift; typo, space, case, wrong
    role or label = locator_issue. Added `<page_objects>` (Step 6 POM revision).
  - Caveat: tuned on the cases it is scored on. Step 10 measures it on held-out cases.

### v2 (2026-12-11)

- D94: "$target_app_name, a web shop" becomes "$target_app_name, $target_app_description".
  The new variable defaults to "a web application"; Settings.target_app_description
  (APP_TARGET_APP_DESCRIPTION) fills it. Nothing else changed: with "a web shop" the text
  is v1's, rewrapped.
- Hypothesis: no agent assumes a shop when the target is another kind of app; ShopFlow
  scores unchanged with APP_TARGET_APP_DESCRIPTION=a web shop. Not evaluated yet (Step 10).

### v3 (2026-12-12)

- D99, at the user's request (SHOP-11: `toHaveValue` with an option's label): for every failure
  the snapshots come first in the message, with the new `<page_before>` (the snapshots the test
  was written from) and "Snapshot check", a fact from code when the page already shows the
  expected state. The prompt says to read them before the spec and the error, and script_logic
  now covers "checks the right state the wrong way".
- Risk: on 2026-12-08 the matched_before fact misled qwen2.5 (10/16). `<page_before>` could too;
  the labelled failures have not been re-run with v3, on Ollama or Claude.

## self_healing

### v1 (2026-12-08)

- First version (Step 9, D41): used only when code's phase A has no clear winner. The model
  picks one ref from code's top 5 candidates (`ElementChoice`), or null; code refuses a
  ref it didn't list. It never writes a locator: code builds and counts the candidates.
- Variables: `target_app_name` (default ShopFlow).
- Baseline: measured in the Step 9 integration test (login button "Login" → "Sign in");
  Step 10 adds scores.

### v2 (2026-12-11)

- D94: "$target_app_name, a web shop" becomes "$target_app_name, $target_app_description".
  The new variable defaults to "a web application"; Settings.target_app_description
  (APP_TARGET_APP_DESCRIPTION) fills it. Nothing else changed: with "a web shop" the text
  is v1's, rewrapped.
- Hypothesis: no agent assumes a shop when the target is another kind of app; ShopFlow
  scores unchanged with APP_TARGET_APP_DESCRIPTION=a web shop. Not evaluated yet (Step 10).

## repo_analysis

### v1 (2026-12-10)

- First version: compares the test plan with an automation repo's profile (page objects,
  fixtures, specs, base classes), its framework files and retrieved `<repo>` chunks, and
  returns a change plan: per item `reuse` / `extend` / `create`, kind, path, symbol,
  scenario ids, details, reason, evidence; plus the repo's conventions. Repo content is
  data, not instructions.
- Edited in place before any plan was accepted (not a v2): a spec's `describe` group is a
  valid symbol for `extend`, and `details` is capped at 1200 characters (600 was too short
  for an extend that lists several tests).
- 2026-12-10, after SHOP-7 failed at 1200: the limit moved out of the prompt and the schema
  into `APP_AUTOMATION_MAX_DETAILS` (default 2000, 200..10000). The message states it and
  code checks it, so a long note costs one retry with the exact numbers, not a schema error.
- Baseline: none yet. Real run on 2026-12-10 (claude-sonnet-4-6, KAN-1, repo
  `test-shopflow-playwright@80dab5d`): accepted on attempt 1, reuse LoginPage and
  ProductsPage, extend `login.spec.ts` and the users data file.

### v2 (2026-12-17)

- At the user's request: the change plan of SHOP-11 listed each test's repo tags
  (`[@p0, @smoke, @sort-apply]`) but not the story tag, which repo_write v2 adds later. One
  rule: tags listed for a spec item's tests include the story tag given in the message
  (`Story tag: @SHOP-11`); code sends a spec item back when its details list tags without it.
  The review shows the story tag in any case (code, not the model). Nothing else changed.
  Not yet measured.

### v3 (2026-12-30)

- At the user's request: SHOP-15's change plan (run 31404a38) had its spec import `test` from
  `@playwright/test` and use the repo's `authenticatedPage`, which only the repo's own `test`
  has. One rule: with a fixtures file in the profile, specs take `test` and `expect` from it.
  repo_write refuses the wrong import in the code anyway; this saves its attempts.
- Not yet measured: a comparison with v2 was stopped before v3 answered, because a run needed the
  GPU. The one v2 answer it gave had no wrong import, so the fault does not come every time.

## repo_write

### v1 (2026-12-10)

- First version: after a green run, writes the approved change plan's extend / create files
  in the repo's conventions, from the generated specs and page objects (the source of truth)
  and the full current text of every reuse / extend file. Whole files, not patches; code
  checks paths, kept tests / classes / members / fixtures, imports, `.only` / skip, the
  demo password. Everything in the message is data, not instructions.
- Baseline: none yet. Real run on 2026-12-10 (claude-sonnet-4-6, KAN-1,
  `test-shopflow-playwright@80dab5d`): accepted on attempt 1; extended
  `tests/ui/shopflow/login.spec.ts` (4 tests) and `fixtures/index.ts` (2 fixtures). tsc and
  eslint clean; 7/7 pass with one worker. Seen: the new fixtures read `process.env` directly
  (the repo's README says only `config/env.ts` may), and prettier wants a reformat.

### v2 (2026-12-17)

- At the user's request: every test the agent adds to or ports into the team's repository is
  tagged with the story (`Story tag: @SHOP-11` in the message, Playwright's tag option), next
  to the tags the repo's convention asks for; existing tests keep theirs. The code check
  (repo_change_problems) refuses a spec file without it, so the second attempt adds it.
  Nothing else changed. Not yet measured.

## repo_write_file

### v1 (2026-12-26)

- The repo_write job, one file per answer, for local models only (D118). gpt-oss:20b answered
  the first of four files and stopped, twice (SHOP-15, run 8c95e887). Finished files come back
  as `<written_file>`; a page object and a spec of the repo as `<repo_example>`. The change
  plan's code sketches are not shown: the first try copied their guessed selectors.
- Replay on that run's saved state (gpt-oss:20b, one run): 4 of 4 files, 5 answers, 7 min; tsc
  and eslint clean; the spec passed in Chromium in a copy of the repo.

## Step 10 baselines (2026-12-08)

failure_analysis v1, judge mistral-small:22b: Root cause supported 1.00 on drift-sign-in,
pb-tax-rounding and data-wrong-password; 0.50 on timing-slow-inventory (suggests a longer
timeout, P10-2). Prompt alignment is reported only (D58). Report:
`evaluation/results/latest.json`.

## automation_explore_scenario, automation_explore_scenario_external

### v6 (2026-12-25)

- Add a final action-coverage requirement: every drafted action must map to a captured page and
  a locator that a successful browser action or visibility check used. Code re-explores from the
  first uncovered step and stops the run if coverage still cannot be proven. Not yet evaluated.

### v4 (2026-12-25)

- Verify expected input fields and other controls by exact role and accessible name, not by
  checking only nearby text. SHOP-15's First Name, Last Name and Postal Code checks were saved
  as `getByText` locators, and the Last Name element was called `Last`.
- Keep text checks for standalone copy, headings and messages. Not yet evaluated.

### v3 (2026-12-24)

- Walk to the end and look what an action took away; a reopened form is empty; leave the cart as it
  was; plain words. SHOP-15 SC-2 clicked "Checkout" in an empty cart, then "Continue" on an empty
  form, and SC-1 left its product for SC-2.

### v2 (2026-12-24)

- Every change of page is a step of its own. SHOP-15 SC-2: exploring opened /cart twice, the test
  case left both out, so the test looked for "Remove Baseball Cap" on /checkout.
- Code checks it as well (`automation/page_path.py`) and asks once for the test case again.

### v1 (2026-12-23)

- The prompt of the exploration subgraph (`agents/orchestrator_worker.py`), used in place of
  automation_explore only when the subgraph is on (server runs with
  `SERVER_LLM_PROVIDER=ollama`). It replaces automation_new_explore v1 (2026-12-22), which
  explored for the whole plan at once and is no longer in the registry.
- From EXPLORER_PROMPT in `app_exploration/explore_and_enhance_scenarios.py`: one scenario in,
  one drafted test case out (`DraftedTestCase`). Differences: the scenario is in the first
  message, not in the system prompt; the password is a placeholder; no log-out step at the
  end, because every generated test starts in a new browser; expected results are checked
  with the browser_verify tools, so that their locators reach `locators.json`.
- _external: `<test_users>` instead of ShopFlow's user, and the rules on login domains and
  leftover data.
- Not scored yet. One live run (gpt-oss:20b, throwaway ShopFlow, 2 short scenarios): both test
  cases drafted, 6 locators, 1155 s.

## automation_explore_scenario_hosted, automation_explore_scenario_hosted_external

### v1 (2026-12-28)

- automation_explore_scenario v6 with two more rules, for Claude and OpenAI only: one new snapshot
  proves that something is gone, and stop when every expected result was seen once. SHOP-14: both
  scenarios used all 40 calls, although everything was seen by calls 23 and 16. Not yet evaluated.

## automation_explore_external, automation_write_external, automation_write_hosted_external

### v1 (2026-12-13)

- For your own app (`APP_TARGET_KIND=external`, or a workspace of the hosted app). ShopFlow keeps
  its prompts, unchanged. Differences: named test users and `{{secret:NAME}}` placeholders instead
  of `{{DEMO_PASSWORD}}`; the `credentials` fixture instead of `demoPassword`; the data stays
  between runs, so tests must not count on an empty or fresh database.
- Not scored yet: run the evaluation on ShopFlow and on `sample_app/helpdesk.py` before using them
  as a baseline.

### automation_write_external v2 / automation_write_hosted_external v2 (2026-12-17)

- The same list rule as automation_write v13 / automation_write_hosted v10, so a workspace that
  tests its own app gets it too. Nothing else changed. Not yet measured.

### automation_write_external v3 / automation_write_hosted_external v3 (2026-12-17)

- The same unused-variable rule and story tag as automation_write v14 / automation_write_hosted
  v11. Nothing else changed. Not yet measured.

### automation_write_external v4 / automation_write_hosted_external v4 (2026-12-17)

- The same review-comment rule as automation_write v15 / automation_write_hosted v12.

### automation_write_external v5 / automation_write_hosted_external v5 (2026-12-17)

- The same expected-values rule and `mismatches` output as automation_write v16 /
  automation_write_hosted v13.

### automation_write_external v6 / automation_write_hosted_external v6 (2026-12-19)

- The same locator rules, live validation and locator fields as automation_write v17 /
  automation_write_hosted v14. automation_write_external v6 (not the hosted one) also has four
  extra test-id lines: prefer an existing stable test id over an ambiguous user-facing locator;
  never invent one; CSS, XPath and positions only as a last resort; weigh uniqueness, stability
  and meaning. Not yet measured.

## locator recording guarantee

### automation_explore v6 / automation_explore_external v2 / automation_explore_scenario v5 / automation_explore_scenario_external v5 (2026-12-25)

- A locator returned by `browser_generate_locator` is a candidate only. The explorer guidance
  now says it reaches `locators.json` only after a browser action or verification using it
  succeeds. The middleware also verifies unique named controls from each snapshot before adding
  their role/name locators. Failed checks and generation-only calls are not persisted. Not
  evaluated yet.

## automation_flat_test / automation_flat_test_external / automation_group_methods

### v1 (2026-12-25)

- For `APP_FLAT_TESTS` / `SERVER_FLAT_TESTS` (agents/flat_writer.py). The writer answers with one
  Playwright test on the plain `page`, as a code block; code makes the page objects from it
  (automation/flat.py). A second small call names the methods; its answer is optional.
- Hypothesis: a test and its page objects can't disagree when one is made from the other, so fewer
  answers are refused, and a local model has less to write.

## one set of prompts for every app (2026-12-29)

requirement_analysis v5, test_design v5, test_design_hosted v5, automation_explore v7,
automation_explore_scenario v7, automation_explore_scenario_hosted v2, automation_write v21,
automation_write_hosted v17, automation_flat_test v3, automation_group_methods v2,
failure_analysis v4, self_healing v3, repo_write v3, repo_write_file v2

- The rule: outside `target_app/` nothing knows ShopFlow, and that includes what a model reads.
- The ShopFlow prompts and their `*_external` twins are one again, under the plain name, made from
  the external text: the users come in `<test_users>`, a test gets them from `credentials`. The
  `*_external` names can't be loaded any more; their files stay as history.
- The examples come from no shop: "Item A" and "Edit" for "Coffee Mug" and "Add to basket",
  "Delete became Remove" for "cart became basket". Same for the examples in the JSON schemas.
- "The app keeps its data" is now "may keep", and an exact count is fine when the plan states it: a
  throwaway app is empty at the start, and its tests do check counts.
- The name of the app defaults to "the application under test" instead of ShopFlow.
- `tests/test_no_target_app_names.py` checks the current prompts and the schemas.
- Also in requirement_analysis v5: never ask for test data, a starting state the tester can choose, or an
  amount the story gives in words. Without these two rules it asked 3 blocking questions about SHOP-14 in
  5 of 5 runs (v4: 0 of 5).
- Measured with `gpt-oss:20b` (2026-12-29), one run each unless stated:
  - failure_analysis: 15 of 16 labelled cases (v3: 13 of 16; one of its misses may be a crashed call).
  - requirement_analysis v5, final text, 6 stories: no blocking question on 4 clear ones, and it asks
    about the missing limit and the contradiction in the other 2. v4 asked one needless question.
  - test_design v5: 2 scenarios for SHOP-14, all criteria covered, like v4.
  - automation_explore_scenario v7, SHOP-14: 38 and 42 model calls, 292 and 724 s; one scenario of the
    second run ended early on an unreadable tool call.
  - automation_write v21, SHOP-14, one run: SC-1 not written (answer too long, then a locator field that
    is not allowed); SC-2 written, but failed: it used "Reset cart", which an empty cart does not show.
    No run with the old prompts to compare with.
- Not measured: the hosted, flat-test, repo_write and self_healing versions.

## simplest test data (2026-12-29)

### test_design v6 / test_design_hosted v6

- New rule: as few records as the scenario needs, one of each, unless the requirement asks for more.
- Why: in run fb9c54d2 (SHOP-14, `gpt-oss:20b`) v5 planned "Product B (quantity 2)". The app's pages can't
  do that, so the writer kept asking for a page nobody had seen and its answers were refused.
- Measured on SHOP-14 with `gpt-oss:20b`, 2 tries per cell, v5/v6 with the old/new ShopFlow documents: no plan had a quantity
  above 1, not even v5's 3 plans. So the fault of run fb9c54d2 was not reproduced, and this does not prove the rule helps.
  v6 with the new documents was the only cell that said "one" of each product (2 of 2). Two of the 8 calls timed out while
  a real run used the same model. test_design_hosted v6 is not measured.
