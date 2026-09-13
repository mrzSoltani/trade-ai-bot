import assert from 'node:assert/strict';
import test from 'node:test';
import { ResearchService } from '../src/research/research.module';

const model = (document: Record<string, unknown>, count = 10) => {
  let estimatedCalls = 0;
  return {
    value: {
      estimatedDocumentCount: async () => {
        estimatedCalls += 1;
        return count;
      },
      findOne: () => ({
        sort: () => ({ lean: async () => document })
      })
    },
    calls: () => estimatedCalls
  };
};

test('research status coalesces concurrent scans and serves the short TTL cache', async () => {
  const priorSymbols = process.env.MARKET_DATA_SYMBOLS;
  const priorTtl = process.env.RESEARCH_STATUS_CACHE_SECONDS;
  process.env.MARKET_DATA_SYMBOLS = 'EURUSD';
  process.env.RESEARCH_STATUS_CACHE_SECONDS = '30';
  const now = new Date();
  const candles = model({ timestamp: now }, 120_000);
  const ticks = model({ eventTime: now }, 400_000);
  const features = model({}, 100_000);
  const clusters = model({}, 4_000);
  const reactions = model({ eventAt: now }, 3_000);
  const manifests = model({}, 20);
  const metadata = model({}, 4);
  const unusedEvents = model({}, 0);
  const unusedReactions = model({}, 0);
  const service = new ResearchService(
    candles.value as never,
    features.value as never,
    clusters.value as never,
    reactions.value as never,
    unusedEvents.value as never,
    unusedReactions.value as never,
    metadata.value as never,
    manifests.value as never,
    ticks.value as never,
    undefined
  );

  try {
    const [first, concurrent] = await Promise.all([
      service.status(),
      service.status()
    ]);
    const cached = await service.status();
    const compact = await service.status(true);
    assert.equal(first, concurrent);
    assert.equal(first, cached);
    assert.equal(compact.compact, true);
    assert.equal(compact.candles, first.candles);
    for (const item of [
      candles,
      ticks,
      features,
      clusters,
      reactions,
      manifests,
      metadata
    ]) {
      assert.equal(item.calls(), 1);
    }
  } finally {
    if (priorSymbols === undefined) delete process.env.MARKET_DATA_SYMBOLS;
    else process.env.MARKET_DATA_SYMBOLS = priorSymbols;
    if (priorTtl === undefined) delete process.env.RESEARCH_STATUS_CACHE_SECONDS;
    else process.env.RESEARCH_STATUS_CACHE_SECONDS = priorTtl;
  }
});
