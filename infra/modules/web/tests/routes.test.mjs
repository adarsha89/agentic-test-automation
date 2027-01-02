// node --test infra/modules/web/tests/routes.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const code = readFileSync(new URL('../routes.js', import.meta.url), 'utf8');
const handler = new Function(`${code}; return handler;`)();
const ask = (uri, method = 'GET') => handler({ request: { uri, method, headers: {} } });

test('page addresses get index.html', () => {
  for (const uri of ['/', '/signed-in', '/orgs/0f8d7a52-4c1e/runs/1', '/orgs/1/', '/apiary'])
    assert.equal(ask(uri).uri, '/index.html', uri);
});

test('files keep their address, so a missing one is a 404', () => {
  for (const uri of ['/config.json', '/assets/index-Ab1.js']) assert.equal(ask(uri).uri, uri);
});

test('the API answers 503 while it is off', () => {
  for (const [uri, method] of [['/api/me', 'GET'], ['/api/orgs', 'POST'], ['/api', 'GET']]) {
    const answer = ask(uri, method);
    assert.equal(answer.statusCode, 503);
    assert.ok(JSON.parse(answer.body).detail);
  }
});
