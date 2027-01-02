import type { ReactNode } from 'react';
import { Code } from './ui';

// How to set up each connection: shown on the Help page and, in place, on its Settings card.
// What a field means belongs to the field's own hint in Settings; here is only what does not
// fit there: what to have ready, where to get it, and what to do when the test fails.
export type Setup = { title: string; need: ReactNode; steps: ReactNode[]; problems: [string, ReactNode][] };

const TOKEN = (
  <>
    Signed in to Atlassian as that user, open{' '}
    <a href="https://id.atlassian.com/manage-profile/security/api-tokens" target="_blank" rel="noreferrer">API tokens</a>{' '}
    and create a token <strong>without scopes</strong>. Tokens with scopes do not work here.
  </>
);
const EXPIRED: [string, ReactNode] = [
  'It worked before and now the email or token is wrong',
  'Atlassian tokens expire, after a year at most by default. Create a new one and type it over the old one.',
];

export const SETUP: Record<'target' | 'chroma' | 'jira' | 'confluence' | 'repository', Setup> = {
  target: {
    title: 'Application under test',
    need: 'Nothing for the demo shop. For your own application: a test address that can be reached from the internet, and users made for testing.',
    steps: [
      <>To try the app, keep <strong>Demo shop</strong>. For your own, choose <strong>My application</strong> and enter its test address and sign-in page.</>,
      'Add a test user for each kind of user your stories mention, for example a customer and an admin, with their passwords.',
      'If your pages need other sites, such as a sign-in service, list them under “Other allowed sites”.',
      'If the card asks you to show that the site is yours, publish the small text file it names on that site.',
      <>Press <strong>Save and test connection</strong>.</>,
    ],
    problems: [
      ['The address does not answer', 'Open it from a network outside your company. Private addresses and localhost can’t be used.'],
      ['The start page answers with an error', 'Check the start page: it is the part after the address, such as /login.'],
      ['The site can’t be shown to be yours', 'The file must hold only the text shown in Settings, and open without signing in.'],
    ],
  },
  chroma: {
    title: 'Knowledge server',
    need: 'Only if you already have a Chroma index. Otherwise upload files on the Additional Knowledge page: that needs no setup.',
    steps: [
      'Ask whoever runs the Chroma server for its host, port, tenant, database, collection and token.',
      'Ask which embedding model built the collection, and enter that same one.',
      <>Press <strong>Save and test connection</strong>. It shows how many chunks were found.</>,
    ],
    problems: [
      ['The vectors have a different size', 'The embedding model is not the one that built the collection.'],
      ['The chunks have no access metadata', 'If every chunk may appear in tests and reports, tick “Treat unlabelled chunks as internal”.'],
    ],
  },
  jira: {
    title: 'Jira',
    need: 'A Jira user made for this app, who can see the project and create bugs in it.',
    steps: [
      TOKEN,
      'Enter the site, that user’s email and the project key: the letters before the number in KAN-7.',
      <>Paste the token and press <strong>Save and test connection</strong>.</>,
      'In a new run, enter an issue under “Jira issue”. Bugs are filed only in runs started with “File bugs” on, after you approve them.',
    ],
    problems: [
      EXPIRED,
      ['The project was not found', 'Check the key, and that this user can open the project in Jira.'],
    ],
  },
  confluence: {
    title: 'Confluence',
    need: 'A Confluence user who can read the pages your stories are on.',
    steps: [
      TOKEN,
      'Enter the site, the email and the keys of the spaces that may be read. The key is in the address of the space, after /spaces/.',
      <>Paste the token and press <strong>Save and test connection</strong>.</>,
      'In a new run, enter the page links under “Confluence pages”.',
    ],
    problems: [
      EXPIRED,
      ['A space was not found', 'Check its key, and that this user can open the space in Confluence.'],
    ],
  },
  repository: {
    title: 'Test repository',
    need: 'Optional. A GitHub account. Without a repository you can still download the tests from each run.',
    steps: [
      <>No repository yet: choose <strong>Create one from our sample</strong>, enter your GitHub account and a name, and confirm on GitHub.</>,
      <>You have one: choose <strong>Use my own repository</strong>. The Playwright project is a name from “projects” in its playwright.config.ts, often chromium.</>,
      <>Press <strong>Save and test connection</strong>. For a private repository, or to get pull requests, then press <strong>Install the GitHub App</strong> and choose that repository on GitHub.</>,
    ],
    problems: [
      ['The branch can’t be read', 'Check the owner, name and branch. A private repository needs the GitHub App.'],
      ['It says “read only: no pull requests”', 'The GitHub App is not installed on this repository.'],
      ['There is no button to install the GitHub App', 'This server has none. Public repositories can still be read; ask the person who runs this server.'],
    ],
  },
};

export function SetupSteps({ of }: { of: Setup }) {
  return (
    <>
      <p><strong>What you need:</strong> {of.need}</p>
      <ol>{of.steps.map((s, i) => <li key={i}>{s}</li>)}</ol>
      <p><strong>If the test fails</strong></p>
      <ul>{of.problems.map(([what, fix]) => <li key={what}>{what}: {fix}</li>)}</ul>
    </>
  );
}

const MAP_EXAMPLE = `Page cart: /cart
- heading "Your cart"
- link "Checkout" -> GET /checkout

Journey: Buy a product
1. Add a product: button "Add to cart"
2. Open the cart: link "Cart"`;

export function MapHelp() {
  return (
    <>
      <p>Any clear Markdown works. For each page: its address, its buttons, links and fields as people see them, and where they lead.</p>
      <Code label="Example of an app map">{MAP_EXAMPLE}</Code>
      <ul>
        <li>Leave out code, known bugs and expected results: a test should check your story, not repeat what the code does.</li>
        <li>Add the file again when your application changes. An old map can mislead the explorer.</li>
        <li>Documents about how your application should work belong on the Additional Knowledge page instead.</li>
      </ul>
    </>
  );
}
