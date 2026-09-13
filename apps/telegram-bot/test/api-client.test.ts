import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiClient } from '../src/api-client';

test('postInternal sends a JSON body and keeps the internal secret in a header', async () => {
  const originalFetch = globalThis.fetch;
  let requestedUrl = '';
  let requestedInit: RequestInit | undefined;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    requestedUrl = String(input);
    requestedInit = init;
    return new Response(JSON.stringify({ success: true, data: { intentId: 'fixture' }, error: null }), {
      status: 200,
      headers: { 'content-type': 'application/json' }
    });
  }) as typeof fetch;

  try {
    const client = new ApiClient('http://localhost:4000/', 'fixture-internal-secret');
    const result = await client.postInternal<{ intentId: string }>('/settings/intents', { key: 'maxOpenPositions', proposedValue: 2 });

    assert.deepEqual(result, { intentId: 'fixture' });
    assert.equal(requestedUrl, 'http://localhost:4000/v1/settings/intents');
    assert.equal(requestedInit?.method, 'POST');
    assert.equal((requestedInit?.headers as Record<string, string>)['content-type'], 'application/json');
    assert.equal((requestedInit?.headers as Record<string, string>)['x-internal-secret'], 'fixture-internal-secret');
    assert.deepEqual(JSON.parse(String(requestedInit?.body)), { key: 'maxOpenPositions', proposedValue: 2 });
    assert.equal(String(requestedInit?.body).includes('fixture-internal-secret'), false);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('internal requests fail before fetch when the secret is missing', async () => {
  const client = new ApiClient('http://localhost:4000', undefined);
  await assert.rejects(client.postInternal('/settings/actions', { action: 'rl_training' }), /API_INTERNAL_SECRET_MISSING/);
});
