import assert from 'node:assert/strict';
import test from 'node:test';
import { buildFixedApiTarget, validateReadProxyRequest } from '../lib/read-proxy-security';

test('read proxy permits only the dashboard GET allowlist and canonical query values', () => {
  assert.deepEqual(
    validateReadProxyRequest('GET', ['v1', 'system', 'status'], new URLSearchParams()),
    { ok: true, target: '/v1/system/status' }
  );
  assert.deepEqual(
    validateReadProxyRequest('GET', ['v1', 'execution', 'viewer'], new URLSearchParams('candles=240')),
    { ok: true, target: '/v1/execution/viewer?candles=240' }
  );
  assert.equal(
    validateReadProxyRequest('GET', ['v1', 'execution', 'viewer'], new URLSearchParams('candles=501')).ok,
    false
  );
  assert.deepEqual(
    validateReadProxyRequest('GET', ['v1', 'models', 'unified-market', 'analytics'], new URLSearchParams('limit=60')),
    { ok: true, target: '/v1/models/unified-market/analytics?limit=60' }
  );
  assert.equal(validateReadProxyRequest('GET', ['v1', 'orders'], new URLSearchParams()).ok, false);
  assert.equal(validateReadProxyRequest('GET', ['v1', 'system', 'status'], new URLSearchParams('url=https://evil.test')).ok, false);
  assert.deepEqual(
    validateReadProxyRequest('GET', ['v1', 'research', 'status'], new URLSearchParams()),
    { ok: false, status: 400, error: 'READ_PROXY_QUERY_REQUIRED' }
  );
});

test('read proxy rejects mutations, path tricks, duplicate query values, and abusive limits', () => {
  assert.deepEqual(
    validateReadProxyRequest('POST', ['v1', 'system', 'status'], new URLSearchParams()),
    { ok: false, status: 405, error: 'READ_PROXY_METHOD_NOT_ALLOWED' }
  );
  assert.equal(validateReadProxyRequest('DELETE', ['v1', 'execution', 'status'], new URLSearchParams()).ok, false);
  assert.equal(validateReadProxyRequest('GET', ['v1', '..', 'system', 'status'], new URLSearchParams()).ok, false);
  assert.equal(validateReadProxyRequest('GET', ['v1', 'reports', 'news'], new URLSearchParams('limit=10&limit=11')).ok, false);
  assert.equal(validateReadProxyRequest('GET', ['v1', 'reports', 'news'], new URLSearchParams('limit=101')).ok, false);
  assert.equal(validateReadProxyRequest('GET', ['v1', 'reports', 'news'], new URLSearchParams('limit=1e2')).ok, false);
  assert.equal(validateReadProxyRequest('GET', ['v1', 'research', 'status'], new URLSearchParams('compact=false')).ok, false);
});

test('fixed target builder preserves the configured upstream origin', () => {
  const target = buildFixedApiTarget('http://127.0.0.1:4000', '/v1/system/status');
  assert.equal(target?.href, 'http://127.0.0.1:4000/v1/system/status');

  const prefixed = buildFixedApiTarget('https://api.internal.test/base/', '/v1/reports/news?limit=12');
  assert.equal(prefixed?.href, 'https://api.internal.test/base/v1/reports/news?limit=12');

  assert.equal(buildFixedApiTarget('file:///etc/passwd', '/v1/system/status'), null);
  assert.equal(buildFixedApiTarget('http://user:secret@127.0.0.1:4000', '/v1/system/status'), null);
  assert.equal(buildFixedApiTarget('http://127.0.0.1:4000', '//evil.test/v1/system/status'), null);
  assert.equal(buildFixedApiTarget('http://127.0.0.1:4000', 'https://evil.test/v1/system/status'), null);
});
