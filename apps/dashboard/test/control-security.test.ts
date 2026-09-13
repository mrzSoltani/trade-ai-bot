import test from 'node:test';
import assert from 'node:assert/strict';
import {
  constantTimeSecretEqual,
  createActionPreviewToken,
  createCsrfToken,
  isOriginAllowed,
  verifyActionPreviewToken,
  verifyCsrfToken
} from '../lib/control-security';

test('PIN and CSRF comparisons require exact non-empty values', () => {
  assert.equal(constantTimeSecretEqual('123456', '123456'), true);
  assert.equal(constantTimeSecretEqual('123456', '123457'), false);
  assert.equal(constantTimeSecretEqual('', ''), false);

  const token = createCsrfToken();
  assert.ok(token.length >= 32);
  assert.equal(verifyCsrfToken(token, token), true);
  assert.equal(verifyCsrfToken(token, `${token}x`), false);
  assert.equal(verifyCsrfToken(undefined, token), false);
});

test('origin validation uses exact URL origins and rejects prefix tricks', () => {
  const allowed = ['https://trader.example.com', 'http://127.0.0.1:3000'];
  assert.equal(isOriginAllowed('https://trader.example.com/settings', allowed), true);
  assert.equal(isOriginAllowed('http://127.0.0.1:3000', allowed), true);
  assert.equal(isOriginAllowed('https://trader.example.com.evil.test', allowed), false);
  assert.equal(isOriginAllowed('https://trader.example.com@evil.test', allowed), false);
  assert.equal(isOriginAllowed(null, allowed), false);
  assert.equal(isOriginAllowed('not-a-url', allowed), false);
});

test('Train Now preview token is scoped, signed, expiring, and tamper evident', () => {
  const now = Date.parse('2026-07-21T17:00:00.000Z');
  const secret = 'fixture-internal-secret-that-never-enters-client-code';
  const preview = createActionPreviewToken('fast_scalp_training', secret, now, 60_000);

  assert.equal(verifyActionPreviewToken(preview.token, 'fast_scalp_training', secret, now + 30_000), true);
  assert.equal(verifyActionPreviewToken(preview.token, 'rl_training', secret, now + 30_000), false);
  assert.equal(verifyActionPreviewToken(preview.token, 'fast_scalp_training', `${secret}-wrong`, now + 30_000), false);
  assert.equal(verifyActionPreviewToken(preview.token, 'fast_scalp_training', secret, now + 60_001), false);

  const [payload, signature] = preview.token.split('.');
  assert.equal(verifyActionPreviewToken(`${payload}x.${signature}`, 'fast_scalp_training', secret, now + 1), false);
});
