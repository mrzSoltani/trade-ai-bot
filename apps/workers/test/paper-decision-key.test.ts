import assert from 'node:assert/strict';
import test from 'node:test';
import { unifiedPaperDecisionKey } from '../src/unified-market-inference';

test('unified paper decision key is stable and separates bundles and candles', () => {
  const timestamp = '2026-07-22T12:00:00.000Z';
  const first = unifiedPaperDecisionKey('bundle-1', 'EURUSD', timestamp);
  assert.equal(first, unifiedPaperDecisionKey('bundle-1', 'EURUSD', timestamp));
  assert.notEqual(first, unifiedPaperDecisionKey('bundle-2', 'EURUSD', timestamp));
  assert.notEqual(first, unifiedPaperDecisionKey('bundle-1', 'EURUSD', '2026-07-22T12:01:00.000Z'));
  assert.match(first, /^[A-Za-z0-9_.:+-]+$/);
});
