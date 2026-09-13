import test from 'node:test';
import assert from 'node:assert/strict';
import { PositionSchema } from '../src/database/schemas';
import {
  buildTradeChannelEntryTechnicalAnalysis,
  persistedTradeChannelEntryTechnicalAnalysis,
  type TradeChannelTechnicalCandle
} from '../src/execution/trade-channel-technical';

const openedAt = new Date('2026-08-10T10:00:30.000Z');

test('position schema persists one immutable entry technical snapshot for later exit replies', () => {
  assert.ok(PositionSchema.path('tradeChannelEntryTechnicalAnalysis'));
});

function candles(count = 40): TradeChannelTechnicalCandle[] {
  const entryBucket = Math.floor(openedAt.getTime() / 60_000) * 60_000;
  return Array.from({ length: count }, (_, index) => {
    const close = 100 + (index * .1);
    return {
      timestamp: new Date(entryBucket - (count - index) * 60_000),
      open: close - .04,
      high: close + .08,
      low: close - .10,
      close
    };
  });
}

const auditLineage = {
  decisionKey: 'unified:decision:entry-1',
  factorSnapshot: {
    schemaVersion: 'trade-factor-snapshot-v4',
    direction: 'buy',
    factors: {
      trendSupport: .7,
      momentumSupport: .6,
      horizonAgreement: .5,
      volumeConfirmation: .3,
      crossMarketConfirmation: .2,
      liquiditySweepSupport: .4,
      entryTimingQuality: .35
    },
    context: { session: 'london' }
  }
};

test('entry technical snapshot combines immutable decision factors with bounded pre-entry candles', () => {
  const result = buildTradeChannelEntryTechnicalAnalysis({
    direction: 'buy',
    entryPrice: 104,
    openedAt,
    auditLineage,
    candles: candles()
  });

  assert.equal(result.version, 'entry-technical-snapshot-v1');
  assert.equal(result.basis, 'entry_time_only');
  assert.equal(result.status, 'available');
  assert.equal(result.provenance, 'decision_snapshot_plus_pre_entry_closed_candles');
  assert.equal(result.asOf, openedAt.toISOString());
  assert.equal(result.trend, 'aligned');
  assert.equal(result.momentum, 'aligned');
  assert.equal(result.volatility, 'normal');
  assert.equal(result.session, 'london');
  assert.equal(result.confluence, 'strong_aligned');
  assert.equal(result.candleCount, 40);
  assert.ok(result.support !== null && result.support < result.resistance!);
});

test('entry analysis ignores the forming entry candle and every future candle', () => {
  const causal = candles();
  const baseline = buildTradeChannelEntryTechnicalAnalysis({
    direction: 'buy',
    entryPrice: 104,
    openedAt,
    auditLineage,
    candles: causal
  });
  const withFuture = buildTradeChannelEntryTechnicalAnalysis({
    direction: 'buy',
    entryPrice: 104,
    openedAt,
    auditLineage,
    candles: [
      ...causal,
      {
        timestamp: '2026-08-10T10:00:00.000Z',
        open: 104,
        high: 9_999,
        low: .01,
        close: 9_000
      },
      {
        timestamp: '2026-08-10T11:00:00.000Z',
        open: 104,
        high: 10_000,
        low: .01,
        close: 1
      }
    ]
  });

  assert.deepEqual(withFuture, baseline);
});

test('stale candle context cannot be labelled as current entry analysis', () => {
  const stale = candles().map((candle) => ({
    ...candle,
    timestamp: new Date(new Date(candle.timestamp).getTime() - (24 * 60 * 60_000))
  }));
  const result = buildTradeChannelEntryTechnicalAnalysis({
    direction: 'buy',
    entryPrice: 104,
    openedAt,
    auditLineage,
    candles: stale
  });
  assert.equal(result.provenance, 'immutable_decision_snapshot');
  assert.equal(result.status, 'partial');
  assert.equal(result.candleCount, 0);
  assert.equal(result.volatility, 'unavailable');
  assert.equal(result.support, null);
  assert.equal(result.resistance, null);
});

test('persisted entry technical snapshot is reusable only for the exact opening clock', () => {
  const snapshot = buildTradeChannelEntryTechnicalAnalysis({
    direction: 'buy',
    entryPrice: 104,
    openedAt,
    auditLineage,
    candles: candles()
  });
  assert.deepEqual(
    persistedTradeChannelEntryTechnicalAnalysis(snapshot, openedAt),
    snapshot
  );
  assert.equal(
    persistedTradeChannelEntryTechnicalAnalysis(
      { ...snapshot, asOf: '2026-08-10T10:01:00.000Z' },
      openedAt
    ),
    null
  );
});

test('closed-candle fallback is explicit and invalid decision snapshots cannot masquerade as evidence', () => {
  const result = buildTradeChannelEntryTechnicalAnalysis({
    direction: 'sell',
    entryPrice: 104,
    openedAt,
    auditLineage,
    candles: candles()
  });
  assert.equal(result.provenance, 'bounded_pre_entry_closed_candles');
  assert.equal(result.trend, 'opposed');
  assert.equal(result.momentum, 'opposed');
  assert.equal(result.confluence, 'opposed');
});

test('missing entry evidence stays unavailable instead of inventing indicator values', () => {
  const result = buildTradeChannelEntryTechnicalAnalysis({
    direction: 'buy',
    entryPrice: 104,
    openedAt,
    auditLineage: {},
    candles: []
  });
  assert.equal(result.status, 'unavailable');
  assert.equal(result.provenance, 'unavailable');
  assert.equal(result.trend, 'unavailable');
  assert.equal(result.momentum, 'unavailable');
  assert.equal(result.volatility, 'unavailable');
  assert.equal(result.support, null);
  assert.equal(result.resistance, null);
  assert.equal(result.confluence, 'unavailable');
  assert.equal(result.confluenceScore, null);
  assert.equal(result.evidenceCount, 0);
});
