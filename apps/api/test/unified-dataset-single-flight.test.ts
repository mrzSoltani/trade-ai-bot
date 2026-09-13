import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ResearchService,
  UNIFIED_NEWS_KNOWLEDGE_CLOCK_FIELDS,
  unifiedDatasetBuildKey,
  unifiedNewsClusterKnowledgeQuery
} from '../src/research/research.module';
import { buildNewsSnapshot } from '../src/research/news-snapshot';
import { SingleFlightTtlCache } from '../src/research/single-flight-ttl-cache';

const emptyService = (): ResearchService => new ResearchService(
  {} as never,
  {} as never,
  {} as never,
  {} as never,
  {} as never,
  {} as never,
  {} as never,
  {} as never,
  {} as never
);

test('unified news prefetch covers the final decision minute and recent enrichment without future leakage', () => {
  const oldestCandleMs = Date.parse('2026-08-18T11:00:00.000Z');
  const newestCandleMs = Date.parse('2026-08-18T11:59:00.000Z');
  const decisionAt = new Date('2026-08-18T12:00:00.000Z');
  const query = unifiedNewsClusterKnowledgeQuery(
    ['eurusd'],
    oldestCandleMs,
    newestCandleMs
  );
  const clusters = [
    {
      id: 'first-seen-in-final-minute',
      affectedSymbols: ['EURUSD'],
      expectedBias: { EURUSD: 'bullish' },
      firstSeenAt: '2026-08-18T11:59:30.000Z'
    },
    {
      id: 'old-cluster-enriched-recently',
      affectedSymbols: ['EURUSD'],
      expectedBias: { EURUSD: 'bearish' },
      firstSeenAt: '2026-08-15T09:00:00.000Z',
      processingTime: '2026-08-18T11:59:45.000Z'
    },
    {
      id: 'future-mutation',
      affectedSymbols: ['EURUSD'],
      expectedBias: { EURUSD: 'bullish' },
      firstSeenAt: '2026-08-18T11:58:00.000Z',
      processingTime: '2026-08-18T12:00:05.000Z'
    }
  ];
  const prefetched = clusters.filter((cluster) => query.$or.some((condition) => {
    const [field, bounds] = Object.entries(condition)[0]!;
    const observedMs = new Date((cluster as Record<string, unknown>)[field] as string).getTime();
    return Number.isFinite(observedMs)
      && observedMs >= bounds.$gte.getTime()
      && observedMs <= bounds.$lte.getTime();
  }));

  assert.deepEqual(
    query.$or.map((condition) => Object.keys(condition)[0]),
    [...UNIFIED_NEWS_KNOWLEDGE_CLOCK_FIELDS]
  );
  assert.equal(query.$or[0]!.availableTime.$lte.toISOString(), decisionAt.toISOString());
  assert.deepEqual(prefetched.map((cluster) => cluster.id), [
    'first-seen-in-final-minute',
    'old-cluster-enriched-recently',
    'future-mutation'
  ]);

  const snapshot = buildNewsSnapshot('EURUSD', decisionAt, prefetched);
  assert.equal(snapshot.relevantClusterCount, 2);
  assert.equal(snapshot.latestObservedAt, '2026-08-18T11:59:45.000Z');
  assert.equal(
    buildNewsSnapshot('EURUSD', decisionAt, [clusters[2]!]).relevantClusterCount,
    0
  );
});

test('unified dataset keeps one producer alive for identical overlapping callers', async () => {
  const service = emptyService();
  let builds = 0;
  let release: ((value: Record<string, unknown>) => void) | undefined;
  const producerResult = new Promise<Record<string, unknown>>((resolve) => {
    release = resolve;
  });
  Object.defineProperty(service, 'buildUnifiedMarketDataset', {
    value: async () => {
      builds += 1;
      return producerResult;
    }
  });

  // The first promise represents an HTTP caller that can disconnect without
  // owning or cancelling the service-level build.
  const abandonedCaller = service.unifiedMarketDataset(20_000, false, undefined, 5);
  await new Promise<void>((resolve) => setImmediate(resolve));
  const follower = service.unifiedMarketDataset(20_000, false, undefined, 5);
  assert.equal(builds, 1);

  const value = { datasetVersion: 'immutable-dataset-v1' };
  release?.(value);
  assert.equal(await abandonedCaller, value);
  assert.equal(await follower, value);
  assert.equal(
    await service.unifiedMarketDataset(20_000, false, undefined, 5),
    value
  );
  assert.equal(builds, 1);
});

test('unified dataset as-of clock is valid, immutable, and never future-dated', () => {
  const service = emptyService();
  assert.throws(
    () => service.unifiedMarketDataset(2_000, false, undefined, 5, 'not-a-date'),
    /UNIFIED_DATASET_AS_OF_INVALID/
  );
  assert.throws(
    () => service.unifiedMarketDataset(2_000, false, undefined, 5, '2999-01-01T00:00:00.000Z'),
    /UNIFIED_DATASET_AS_OF_IN_FUTURE/
  );
});

test('unified dataset key separates every effective request and builder control', () => {
  const previousWindows = process.env.UNIFIED_MARKET_HISTORY_WINDOWS;
  try {
    process.env.UNIFIED_MARKET_HISTORY_WINDOWS = '4';
    const base = unifiedDatasetBuildKey({
      limit: 20_000,
      includeUnlabeled: false,
      requestedSymbol: 'eurusd',
      requestedHorizonMinutes: 5
    });
    assert.equal(base, unifiedDatasetBuildKey({
      limit: 20_000,
      includeUnlabeled: false,
      requestedSymbol: 'EURUSD',
      requestedHorizonMinutes: 5
    }));
    assert.notEqual(base, unifiedDatasetBuildKey({
      limit: 19_999,
      includeUnlabeled: false,
      requestedSymbol: 'EURUSD',
      requestedHorizonMinutes: 5
    }));
    assert.notEqual(base, unifiedDatasetBuildKey({
      limit: 20_000,
      includeUnlabeled: true,
      requestedSymbol: 'EURUSD',
      requestedHorizonMinutes: 5
    }));
    assert.notEqual(base, unifiedDatasetBuildKey({
      limit: 20_000,
      includeUnlabeled: false,
      requestedSymbol: 'GBPUSD',
      requestedHorizonMinutes: 5
    }));
    assert.notEqual(base, unifiedDatasetBuildKey({
      limit: 20_000,
      includeUnlabeled: false,
      requestedSymbol: 'EURUSD',
      requestedHorizonMinutes: 15
    }));
    assert.notEqual(base, unifiedDatasetBuildKey({
      limit: 20_000,
      includeUnlabeled: false,
      requestedSymbol: 'EURUSD',
      requestedHorizonMinutes: 5,
      requestedAsOf: '2026-08-08T12:00:00.000Z'
    }));
    process.env.UNIFIED_MARKET_HISTORY_WINDOWS = '8';
    assert.notEqual(base, unifiedDatasetBuildKey({
      limit: 20_000,
      includeUnlabeled: false,
      requestedSymbol: 'EURUSD',
      requestedHorizonMinutes: 5
    }));
  } finally {
    if (previousWindows === undefined) {
      delete process.env.UNIFIED_MARKET_HISTORY_WINDOWS;
    } else {
      process.env.UNIFIED_MARKET_HISTORY_WINDOWS = previousWindows;
    }
  }
});

test('single-flight cache never retains failures and expires completed values', async () => {
  const cache = new SingleFlightTtlCache<number>({
    ttlMs: 20,
    maxEntries: 1
  });
  let attempts = 0;
  await assert.rejects(cache.run('failed', async () => {
    attempts += 1;
    throw new Error('BUILD_FAILED');
  }), /BUILD_FAILED/);
  assert.equal(await cache.run('failed', async () => {
    attempts += 1;
    return 7;
  }), 7);
  assert.equal(attempts, 2);

  let expiringBuilds = 0;
  assert.equal(await cache.run('expiring', async () => {
    expiringBuilds += 1;
    return 1;
  }), 1);
  assert.equal(await cache.run('expiring', async () => {
    expiringBuilds += 1;
    return 2;
  }), 1);
  await new Promise<void>((resolve) => setTimeout(resolve, 30));
  assert.equal(await cache.run('expiring', async () => {
    expiringBuilds += 1;
    return 2;
  }), 2);
  assert.equal(expiringBuilds, 2);
});

test('bounded completed cache evicts the least-recently-used large result', async () => {
  const cache = new SingleFlightTtlCache<string>({
    ttlMs: 60_000,
    maxEntries: 2
  });
  let firstBuilds = 0;
  await cache.run('first', async () => {
    firstBuilds += 1;
    return 'first-v1';
  });
  await cache.run('second', async () => 'second-v1');
  // Refresh first, making second the LRU entry.
  assert.equal(await cache.run('first', async () => 'unexpected'), 'first-v1');
  await cache.run('third', async () => 'third-v1');
  assert.equal(await cache.run('first', async () => {
    firstBuilds += 1;
    return 'first-v2';
  }), 'first-v1');
  assert.equal(firstBuilds, 1);
  assert.equal(await cache.run('second', async () => 'second-v2'), 'second-v2');
});
