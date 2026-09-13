import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateMarketFreshness, evaluateResearchReadiness } from '../src/research/research-readiness';

const thresholds = {
  minimumCandles: 100,
  minimumTechnicalFeatures: 50,
  minimumDatasetManifests: 1,
  minimumBrokerMetadataVersions: 1,
  minimumNewsClusters: 1,
  minimumNewsReactions: 1_000
};

test('market training readiness does not depend on the optional news-reaction corpus', () => {
  const result = evaluateResearchReadiness({
    candles: 500,
    technicalFeatures: 400,
    datasetManifests: 3,
    brokerMetadataVersions: 4,
    newsClusters: 10,
    newsReactions: 20
  }, thresholds);

  assert.equal(result.marketDatasetReady, true);
  assert.equal(result.unifiedTrainingDataReady, true);
  assert.equal(result.datasetReady, true);
  assert.equal(result.newsContextReady, true);
  assert.equal(result.newsReactionDatasetReady, false);
});

test('a large news corpus cannot hide a missing market-data contract', () => {
  const result = evaluateResearchReadiness({
    candles: 0,
    technicalFeatures: 0,
    datasetManifests: 0,
    brokerMetadataVersions: 0,
    newsClusters: 2_000,
    newsReactions: 2_000
  }, thresholds);

  assert.equal(result.datasetReady, false);
  assert.equal(result.newsReactionDatasetReady, true);
});

const freshnessThresholds = {
  maximumM1AgeSeconds: 180,
  maximumTickAgeSeconds: 120,
  maximumTickBehindM1Seconds: 90
};

test('fresh M1 and tick clocks satisfy the per-symbol operational SLO', () => {
  const freshness = evaluateMarketFreshness([{
    symbol: 'EURUSD',
    latestM1CandleAt: '2026-08-03T12:00:00.000Z',
    latestTickAt: '2026-08-03T12:01:25.000Z'
  }], freshnessThresholds, new Date('2026-08-03T12:01:30.000Z'));

  assert.equal(freshness.marketFreshnessReady, true);
  assert.equal(freshness.marketFreshnessState, 'ready');
  assert.equal(freshness.marketFreshnessBySymbol.EURUSD?.tickBehindLatestM1Seconds, 0);
});

test('a tick far behind the latest M1 degrades readiness even when volume counts pass', () => {
  const freshness = evaluateMarketFreshness([{
    symbol: 'EURUSD',
    latestM1CandleAt: '2026-08-03T12:00:00.000Z',
    latestTickAt: '2026-08-03T11:58:20.000Z'
  }], freshnessThresholds, new Date('2026-08-03T12:01:30.000Z'));
  const result = evaluateResearchReadiness({
    candles: 500,
    technicalFeatures: 400,
    datasetManifests: 3,
    brokerMetadataVersions: 4,
    newsClusters: 10,
    newsReactions: 2_000
  }, thresholds, freshness);

  assert.equal(freshness.marketFreshnessState, 'degraded');
  assert.equal(freshness.marketFreshnessBySymbol.EURUSD?.tickM1GapWithinSlo, false);
  assert.ok(freshness.marketFreshnessReasons.includes('EURUSD:LATEST_TICK_BEHIND_LATEST_M1'));
  assert.equal(result.historicalUnifiedTrainingDataReady, true);
  assert.equal(result.unifiedTrainingDataReady, false);
  assert.equal(result.datasetReady, false);
});

test('stale candles or a missing symbol feed fail readiness instead of being hidden globally', () => {
  const stale = evaluateMarketFreshness([
    {
      symbol: 'EURUSD',
      latestM1CandleAt: '2026-08-03T11:50:00.000Z',
      latestTickAt: '2026-08-03T12:01:25.000Z'
    },
    {
      symbol: 'XAUUSD',
      latestM1CandleAt: '2026-08-03T12:00:00.000Z',
      latestTickAt: null
    }
  ], freshnessThresholds, new Date('2026-08-03T12:01:30.000Z'));

  assert.equal(stale.marketFreshnessReady, false);
  assert.equal(stale.marketFreshnessState, 'missing');
  assert.deepEqual(stale.marketFreshnessBySymbol.EURUSD?.reasons, ['LATEST_M1_STALE']);
  assert.deepEqual(stale.marketFreshnessBySymbol.XAUUSD?.reasons, ['LATEST_TICK_MISSING']);
});
