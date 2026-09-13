import assert from 'node:assert/strict';
import test from 'node:test';
import { isConservativeForexSessionClosed, unifiedBundleGateReasons, unifiedHorizonGateReasons, unifiedNewsGateReasons, unifiedStateFreshnessReasons } from '../src/unified-market-inference';

test('unified news gate treats an empty but healthy feed as neutral', () => {
  assert.deepEqual(unifiedNewsGateReasons({
    required: true,
    quality: 'empty',
    actionableDirectionalScore: 0,
    actionableConfidence: 0,
    blockingConflict: false,
    blockingRecentHighImpact: false,
    calendarBlackout: false,
    chosen: 'buy'
  }), []);
});

test('unified news gate blocks missing, conflicting and opposing high-confidence news', () => {
  const reasons = unifiedNewsGateReasons({
    required: true,
    quality: 'observed',
    actionableDirectionalScore: -0.8,
    actionableConfidence: .9,
    blockingConflict: true,
    blockingRecentHighImpact: true,
    calendarBlackout: false,
    chosen: 'buy'
  });
  assert.deepEqual(reasons, [
    'NEWS_CLUSTER_DIRECTION_CONFLICT',
    'NEWS_RECENT_HIGH_IMPACT_REQUIRES_CONFIRMATION',
    'NEWS_DIRECTION_CONFLICT_WITH_MODEL'
  ]);
  assert.ok(unifiedNewsGateReasons({
    required: true,
    quality: 'missing',
    actionableDirectionalScore: 0,
    actionableConfidence: 0,
    blockingConflict: false,
    blockingRecentHighImpact: false,
    calendarBlackout: false,
    chosen: 'sell'
  }).includes('NEWS_FEED_STATE_MISSING'));
});

test('unified news gate does not veto raw non-actionable observations', () => {
  assert.deepEqual(unifiedNewsGateReasons({
    required: true,
    quality: 'observed',
    actionableDirectionalScore: 0,
    actionableConfidence: 0,
    blockingConflict: false,
    blockingRecentHighImpact: false,
    calendarBlackout: false,
    chosen: 'buy'
  }), []);
});

test('unified horizon gate requires all heads to make the same directional decision', () => {
  const coherent = [5, 15, 30].map((horizonMinutes) => ({ horizonMinutes, prediction: 1 as const, status: 'predicted' as const, detail: 'HEAD_PREDICTED' }));
  assert.deepEqual(unifiedHorizonGateReasons(coherent), []);

  const conflicted = coherent.map((head) => head.horizonMinutes === 30 ? { ...head, prediction: -1 as const } : head);
  assert.ok(unifiedHorizonGateReasons(conflicted).includes('HORIZON_DIRECTION_CONFLICT'));
});

test('unified horizon gate blocks a classifier abstention or a missing head', () => {
  const abstained = [
    { horizonMinutes: 5, prediction: 1 as const, status: 'predicted' as const, detail: 'HEAD_PREDICTED' },
    { horizonMinutes: 15, prediction: 0 as const, status: 'predicted' as const, detail: 'MODEL_ABSTAINED' },
    { horizonMinutes: 30, prediction: 1 as const, status: 'predicted' as const, detail: 'HEAD_PREDICTED' }
  ];
  assert.ok(unifiedHorizonGateReasons(abstained).includes('HORIZON_HEAD_ABSTAINED'));
  assert.ok(unifiedHorizonGateReasons(abstained.slice(0, 2)).includes('HORIZON_HEAD_NOT_READY'));
});

test('unified bundle gate rejects mixed or legacy heads', () => {
  assert.deepEqual(unifiedBundleGateReasons([{ bundleId: 'bundle-a' }, { bundleId: 'bundle-a' }, { bundleId: 'bundle-a' }]), []);
  assert.deepEqual(unifiedBundleGateReasons([{ bundleId: 'bundle-a' }, { bundleId: 'bundle-b' }, { bundleId: 'bundle-a' }]), ['HEAD_BUNDLE_MISMATCH']);
  assert.deepEqual(unifiedBundleGateReasons([{ bundleId: 'bundle-a' }, {}, { bundleId: 'bundle-a' }]), ['HEAD_BUNDLE_ID_MISSING']);
  assert.deepEqual(unifiedBundleGateReasons([{ bundleId: 'bundle-a' }, null, { bundleId: 'bundle-a' }]), ['HEAD_MODEL_MISSING']);
});

test('unified coordinator refuses a future or stale market state', () => {
  const now = Date.parse('2026-07-22T12:00:00Z');
  assert.deepEqual(unifiedStateFreshnessReasons('2026-07-22T11:59:00Z', now, 180), []);
  assert.deepEqual(unifiedStateFreshnessReasons('2026-07-22T11:55:00Z', now, 180), ['UNIFIED_STATE_STALE']);
  assert.deepEqual(unifiedStateFreshnessReasons('2026-07-22T12:00:10Z', now, 180), ['UNIFIED_STATE_FROM_FUTURE']);
});

test('unified freshness follows New York summer weekend boundaries', () => {
  const stale = '2026-07-24T20:00:00Z';
  const fridayBeforeClose = Date.parse('2026-07-24T20:59:59Z');
  const fridayClose = Date.parse('2026-07-24T21:00:00Z');
  const saturday = Date.parse('2026-07-25T12:00:00Z');
  const sundayBeforeOpen = Date.parse('2026-07-26T20:59:59Z');
  const sundayOpen = Date.parse('2026-07-26T21:00:00Z');

  assert.equal(isConservativeForexSessionClosed(fridayBeforeClose), false);
  assert.equal(isConservativeForexSessionClosed(fridayClose), true);
  assert.equal(isConservativeForexSessionClosed(saturday), true);
  assert.equal(isConservativeForexSessionClosed(sundayBeforeOpen), true);
  assert.equal(isConservativeForexSessionClosed(sundayOpen), false);
  assert.deepEqual(unifiedStateFreshnessReasons(stale, fridayBeforeClose, 180), ['UNIFIED_STATE_STALE']);
  assert.deepEqual(unifiedStateFreshnessReasons(stale, fridayClose, 180), ['MARKET_SESSION_CLOSED']);
  assert.deepEqual(unifiedStateFreshnessReasons(stale, saturday, 180), ['MARKET_SESSION_CLOSED']);
  assert.deepEqual(unifiedStateFreshnessReasons(stale, sundayBeforeOpen, 180), ['MARKET_SESSION_CLOSED']);
  assert.deepEqual(unifiedStateFreshnessReasons(stale, sundayOpen, 180), ['UNIFIED_STATE_STALE']);
});
