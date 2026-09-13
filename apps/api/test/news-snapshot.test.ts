import assert from 'node:assert/strict';
import test from 'node:test';
import { buildNewsSnapshot, NEWS_BLOCKING_POLICY, NEWS_SNAPSHOT_FEATURE_NAMES } from '../src/research/news-snapshot';

test('news snapshot is point-in-time and ignores a future cluster', () => {
  const decisionAt = new Date('2026-07-22T12:00:00Z');
  const snapshot = buildNewsSnapshot('EURUSD', decisionAt, [
    { affectedSymbols: ['EURUSD'], expectedBias: { EURUSD: 'bullish' }, confidence: .9, impactLevel: 'high', firstSeenAt: '2026-07-22T12:01:00Z', sourceCount: 3 },
    { affectedSymbols: ['EURUSD'], expectedBias: { EURUSD: 'bearish' }, confidence: .8, impactLevel: 'medium', firstSeenAt: '2026-07-22T11:55:00Z', sourceCount: 2 }
  ]);
  assert.equal(snapshot.relevantClusterCount, 1);
  assert.equal(snapshot.features.length, NEWS_SNAPSHOT_FEATURE_NAMES.length);
  assert.ok(snapshot.features[0] < 0);
});

test('news snapshot exposes conflict and recent high-impact state', () => {
  const snapshot = buildNewsSnapshot('USDJPY', new Date('2026-07-22T12:05:00Z'), [
    {
      affectedSymbols: ['USDJPY'],
      expectedBias: { USDJPY: 'bullish' },
      biasVotes: { USDJPY: { bullish: 3, bearish: 1 } },
      confidence: .7,
      impactLevel: 'high',
      firstSeenAt: '2026-07-22T12:00:00Z',
      sourceCount: 4,
      conflicting: true
    }
  ]);
  assert.equal(snapshot.features[3], 1);
  assert.equal(snapshot.features[5], 1);
  assert.equal(snapshot.quality, 'observed');
  assert.equal(snapshot.recentHighImpact, true);
  assert.equal(snapshot.conflicting, true);
  assert.equal(snapshot.blockingConflict, true);
  assert.equal(snapshot.blockingRecentHighImpact, true);
  assert.equal(snapshot.conflictPolicy.blockingConflictCount, 1);
  assert.equal(snapshot.directionalScore, 1);
});

test('raw conflict feature remains stable while non-actionable conflicts cannot veto', () => {
  const decisionAt = new Date('2026-07-22T12:00:00Z');
  const cases = [
    { impactLevel: 'low', confidence: .95, firstSeenAt: '2026-07-22T11:55:00Z' },
    { impactLevel: 'medium', confidence: .59, firstSeenAt: '2026-07-22T11:55:00Z' },
    { impactLevel: 'medium', confidence: .9, firstSeenAt: '2026-07-22T08:59:00Z' }
  ];

  for (const cluster of cases) {
    const snapshot = buildNewsSnapshot('XAUUSD', decisionAt, [{
      affectedSymbols: ['XAUUSD'],
      expectedBias: { XAUUSD: 'bullish' },
      biasVotes: { XAUUSD: { bullish: 1, bearish: 1 } },
      sourceCount: 2,
      conflicting: true,
      ...cluster
    }]);
    assert.equal(snapshot.features[5], 1);
    assert.equal(snapshot.conflicting, true);
    assert.equal(snapshot.blockingConflict, false);
    assert.equal(snapshot.conflictPolicy.blockingConflictCount, 0);
  }
});

test('neutral or unrelated aggregate conflict cannot become a symbol veto', () => {
  const snapshot = buildNewsSnapshot('XAUUSD', new Date('2026-07-22T12:00:00Z'), [{
    affectedSymbols: ['EURUSD', 'XAUUSD'],
    expectedBias: { EURUSD: 'bullish', XAUUSD: 'bullish' },
    biasVotes: {
      EURUSD: { bullish: 1, bearish: 1 },
      XAUUSD: { bullish: 2 }
    },
    confidence: .9,
    impactLevel: 'high',
    firstSeenAt: '2026-07-22T11:55:00Z',
    sourceCount: 2,
    conflicting: true
  }]);

  assert.equal(snapshot.features[5], 1);
  assert.equal(snapshot.conflicting, true);
  assert.equal(snapshot.blockingConflict, false);
  assert.equal(snapshot.conflictPolicy.symbolDirectionalConflictCount, 0);

  const neutral = buildNewsSnapshot('XAUUSD', new Date('2026-07-22T12:00:00Z'), [{
    affectedSymbols: ['XAUUSD'],
    expectedBias: { XAUUSD: 'unknown' },
    biasVotes: { XAUUSD: { bullish: 1, bearish: 1 } },
    confidence: .9,
    impactLevel: 'high',
    firstSeenAt: '2026-07-22T11:55:00Z',
    sourceCount: 2,
    conflicting: true
  }]);
  assert.equal(neutral.blockingConflict, false);
  assert.equal(neutral.blockingRecentHighImpact, false);
  assert.equal(neutral.actionableDirectionalScore, 0);
});

test('blocking conflict boundary is explicit and bounded', () => {
  const snapshot = buildNewsSnapshot('EURUSD', new Date('2026-07-22T12:00:00Z'), [{
    affectedSymbols: ['EURUSD'],
    expectedBias: { EURUSD: 'bearish' },
    biasVotes: { EURUSD: { bullish: 1, bearish: 2 } },
    confidence: NEWS_BLOCKING_POLICY.minimumConfidence,
    impactLevel: 'medium',
    firstSeenAt: '2026-07-22T09:00:00Z',
    sourceCount: NEWS_BLOCKING_POLICY.minimumConflictSourceCount,
    conflicting: true
  }]);

  assert.equal(snapshot.blockingConflict, true);
  assert.equal(snapshot.actionableDirectionalScore, -1);
  assert.ok(snapshot.conflictPolicy.strongestActionableWeight >= NEWS_BLOCKING_POLICY.minimumEffectiveWeight);
  assert.equal(snapshot.conflictPolicy.version, NEWS_BLOCKING_POLICY.version);
});

test('news snapshot distinguishes a quiet feed from a missing feed', () => {
  const decisionAt = new Date('2026-07-22T12:05:00Z');
  const empty = buildNewsSnapshot('EURUSD', decisionAt, [{ affectedSymbols: ['GBPUSD'], firstSeenAt: '2026-07-22T12:00:00Z' }]);
  const missing = buildNewsSnapshot('EURUSD', decisionAt, []);
  assert.equal(empty.quality, 'empty');
  assert.equal(missing.quality, 'missing');
  assert.equal(empty.features.at(-1), 0);
  assert.equal(missing.features.at(-1), 1);
});

test('news snapshot does not backdate a late-collected headline to publication time', () => {
  const snapshot = buildNewsSnapshot('EURUSD', new Date('2026-07-22T12:00:00Z'), [{
    affectedSymbols: ['EURUSD'],
    expectedBias: { EURUSD: 'bullish' },
    confidence: .95,
    impactLevel: 'high',
    publishedAt: '2026-07-22T11:30:00Z',
    availableTime: '2026-07-22T12:02:00Z'
  }]);

  assert.equal(snapshot.relevantClusterCount, 0);
  assert.equal(snapshot.quality, 'empty');
});

test('publication time alone is not accepted as point-in-time availability', () => {
  const snapshot = buildNewsSnapshot('EURUSD', new Date('2026-07-22T12:00:00Z'), [{
    affectedSymbols: ['EURUSD'],
    expectedBias: { EURUSD: 'bullish' },
    publishedAt: '2026-07-22T11:30:00Z'
  }]);

  assert.equal(snapshot.relevantClusterCount, 0);
});

test('later cluster enrichment is not backdated to first observation', () => {
  const enriched = {
    affectedSymbols: ['EURUSD'],
    expectedBias: { EURUSD: 'bullish' },
    confidence: .9,
    impactLevel: 'high',
    sourceCount: 4,
    firstSeenAt: '2026-07-22T11:55:00Z',
    availableTime: '2026-07-22T11:55:00Z',
    lastSeenAt: '2026-07-22T12:02:00Z',
    processingTime: '2026-07-22T12:02:05Z'
  };

  const beforeEnrichment = buildNewsSnapshot(
    'EURUSD',
    new Date('2026-07-22T12:00:00Z'),
    [enriched]
  );
  const afterEnrichment = buildNewsSnapshot(
    'EURUSD',
    new Date('2026-07-22T12:03:00Z'),
    [enriched]
  );

  assert.equal(beforeEnrichment.relevantClusterCount, 0);
  assert.equal(afterEnrichment.relevantClusterCount, 1);
  assert.equal(afterEnrichment.sourceCount, 4);
});
