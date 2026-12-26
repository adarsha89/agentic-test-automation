import { defineConfig } from 'eslint/config';
import playwright from 'eslint-plugin-playwright';
import tseslint from 'typescript-eslint';

export default defineConfig(
  {
    ignores: ['node_modules/', 'test-results/', 'playwright-report/', 'blob-report/', '.venv/',
              'target_app/', 'src/', 'tests/', 'evaluation/', 'eslint.config.mjs',
              'automation_repo/'],  // the team's cloned repo: its own lint rules, read as data
  },
  {
    files: ['**/*.ts'],
    extends: [tseslint.configs.recommendedTypeChecked], // type-aware: no-floating-promises
    languageOptions: { parserOptions: { projectService: true } },
  },
  {
    files: ['e2e/**/*.ts', 'web/e2e/**/*.ts', 'sandbox/**/*.ts'],
    extends: [playwright.configs['flat/recommended']],
  },
  // Generated specs (Step 6 gate, D25): the AST ban list. `sandbox/**`, not only
  // generated_tests/, so APP_SANDBOX_DIR can't move specs out from under these rules.
  // Not fixtures.ts (code-written, imports e2e/ and constructs page objects) and not
  // pages/*.page.ts (code-rendered; own block below).
  {
    files: ['sandbox/**/*.spec.ts'],
    rules: {
      'no-restricted-imports': [
        'error',
        {
          patterns: [
            { regex: '^(?!\\./fixtures$)', message: 'Generated tests import only ./fixtures.' },
          ],
        },
      ],
      'no-restricted-globals': [
        'error',
        { name: 'process', message: 'No environment access: use fixtures.' },
        { name: 'require', message: 'No require: import only ./fixtures.' },
        { name: 'fetch', message: 'No network calls from a test.' },
        { name: 'eval', message: 'No eval.' },
        { name: 'Function', message: 'No new Function.' },
        { name: 'globalThis', message: 'No globalThis.' },
      ],
      'no-restricted-syntax': [
        'error',
        { selector: 'ImportExpression', message: 'No dynamic import().' },
        {
          selector:
            "CallExpression[callee.property.name=/^(evaluate|evaluateHandle|evaluateAll|addInitScript|addScriptTag|route|routeFromHAR|exposeFunction|exposeBinding|setExtraHTTPHeaders|waitForTimeout|pause)$/]",
          message: 'Not allowed in generated tests (runs code in the page, changes traffic, or waits blindly).',
        },
        {
          selector: "ObjectPattern > Property[key.name=/^(request|browser|context|playwright)$/]",
          message: 'Generated tests use the page and demoPassword fixtures only.',
        },
        {
          selector: "CallExpression[callee.object.name='test'][callee.property.name=/^(only|skip|fixme|fail|describe|use|beforeAll|beforeEach|afterAll|afterEach)$/]",
          message: 'One plain test(...) per file.',
        },
        // Page Object Model (D47, D53): locators live only in page objects.
        {
          selector: "CallExpression[callee.object.name='page'][callee.property.name=/^(getBy[A-Za-z]+|locator|frameLocator)$/]",
          message: 'Use a page object fixture (loginPage.signIn) instead of building a locator in the spec.',
        },
        {
          selector: 'NewExpression[callee.name=/Page$/]',
          message: 'Page objects come from fixtures: ask for loginPage, never new LoginPage(page).',
        },
      ],
      // An unused fixture in the parameter list ({ page, demoPassword }) is harmless; the
      // local model kept it in every spec and failed the gate (Step 6 integration, 2026-12-08).
      // Unused variables in the body are still errors.
      '@typescript-eslint/no-unused-vars': ['error', { args: 'none' }],
      'playwright/no-raw-locators': 'error',
      'playwright/no-element-handle': 'error',
      'playwright/no-eval': 'error',
      'playwright/no-force-option': 'error',
      'playwright/no-wait-for-timeout': 'error',
      'playwright/no-wait-for-selector': 'error',
      'playwright/no-networkidle': 'error',
      'playwright/no-page-pause': 'error',
      'playwright/no-focused-test': 'error',
      'playwright/no-skipped-test': 'error',
      'playwright/no-conditional-in-test': 'error',
      'playwright/prefer-web-first-assertions': 'error',
      'playwright/missing-playwright-await': 'error',
      'playwright/expect-expect': 'error',
    },
  },
  // Page objects (Step 6 revision, D48/D50): rendered by code from pages.json, so these
  // rules are a backup. A page object finds elements and acts on them: types only from
  // @playwright/test, no assertions, nothing that runs code in the page.
  {
    files: ['sandbox/**/pages/*.page.ts'],
    rules: {
      'no-restricted-imports': [
        'error',
        {
          patterns: [
            { regex: '^(?!@playwright/test$)', message: 'Page objects import only types from @playwright/test.' },
          ],
        },
      ],
      'no-restricted-globals': [
        'error',
        { name: 'process', message: 'No environment access in page objects.' },
        { name: 'fetch', message: 'No network calls from a page object.' },
        { name: 'eval', message: 'No eval.' },
        { name: 'Function', message: 'No new Function.' },
        { name: 'globalThis', message: 'No globalThis.' },
      ],
      'no-restricted-syntax': [
        'error',
        { selector: "ImportDeclaration[importKind!='type']", message: 'Page objects import only types (import type …).' },
        { selector: 'ImportExpression', message: 'No dynamic import().' },
        { selector: "Identifier[name='expect']", message: 'No assertions in page objects: assert in the spec.' },
        {
          selector:
            "CallExpression[callee.property.name=/^(evaluate|evaluateHandle|evaluateAll|addInitScript|addScriptTag|route|routeFromHAR|exposeFunction|exposeBinding|setExtraHTTPHeaders|waitForTimeout|pause)$/]",
          message: 'Not allowed in page objects (runs code in the page, changes traffic, or waits blindly).',
        },
      ],
      'playwright/no-raw-locators': 'error',
      'playwright/no-element-handle': 'error',
      'playwright/no-force-option': 'error',
      'playwright/no-wait-for-timeout': 'error',
      'playwright/no-wait-for-selector': 'error',
      'playwright/no-networkidle': 'error',
    },
  },
);
