import assert from 'node:assert/strict';
import test from 'node:test';
import { buildCalendarSnapshot } from '../src/research/calendar-snapshot';
import {
  buildUnifiedInstrumentIdentity,
  buildUnifiedMarketState,
  prepareUnifiedMarketSeries,
  UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES,
  UNIFIED_MARKET_FEATURE_NAMES,
  UNIFIED_MARKET_STATE_VERSION
} from '../src/research/multi-timeframe-state';

const candles = (minutes: number, count: number, start = '2026-07-22T10:00:00Z') => Array.from({ length: count }, (_, index) => {
  const timestamp = new Date(new Date(start).getTime() + index * minutes * 60_000);
  const close = 100 + index * .01;
  return { timestamp, open: close - .005, high: close + .01, low: close - .01, close, tickVolume: 100 + index, spread: 2, spreadPrice: .00002 };
});

test('shared state uses only closed M1/M5/M15/H1/H4/D1 bars', () => {
  const decisionAt = new Date('2026-07-22T11:00:00Z');
  const calendar = buildCalendarSnapshot('EURUSD', decisionAt, []);
  const state = buildUnifiedMarketState('EURUSD', decisionAt, {
    M1: candles(1, 140, '2026-07-22T08:30:00Z'),
    M5: candles(5, 40, '2026-07-22T07:30:00Z'),
    M15: candles(15, 30, '2026-07-22T03:30:00Z'),
    H1: candles(60, 30, '2026-07-21T04:00:00Z'),
    H4: candles(240, 30, '2026-07-17T04:00:00Z'),
    D1: candles(1_440, 30, '2026-06-20T00:00:00Z')
  }, calendar);
  assert.equal(state.features.length, UNIFIED_MARKET_FEATURE_NAMES.length);
  assert.deepEqual(state.validTimeframes, ['M1', 'M5', 'M15', 'H1', 'H4', 'D1']);
  const spreadIndex = UNIFIED_MARKET_FEATURE_NAMES.indexOf('m1_spread_pct');
  assert.ok(state.features[spreadIndex] > 0 && state.features[spreadIndex] < .000001, 'spread must be price-normalized, not saturated raw broker points');
  const withFuture = buildUnifiedMarketState('EURUSD', decisionAt, {
    M1: [...candles(1, 140, '2026-07-22T08:30:00Z'), { timestamp: new Date('2026-07-22T10:59:30Z'), open: 999, high: 999, low: 999, close: 999, tickVolume: 999, spread: 999, spreadPrice: 999 }],
    M5: candles(5, 40, '2026-07-22T07:30:00Z'),
    M15: candles(15, 30, '2026-07-22T03:30:00Z'),
    H1: candles(60, 30, '2026-07-21T04:00:00Z'),
    H4: candles(240, 30, '2026-07-17T04:00:00Z'),
    D1: candles(1_440, 30, '2026-06-20T00:00:00Z')
  }, calendar);
  assert.deepEqual(withFuture.features, state.features);
  assert.deepEqual(withFuture.marketStructure, state.marketStructure);

  const delayedPastBar = buildUnifiedMarketState('EURUSD', decisionAt, {
    M1: candles(1, 140, '2026-07-22T08:30:00Z'),
    M5: [
      ...candles(5, 40, '2026-07-22T07:30:00Z'),
      {
        timestamp: new Date('2026-07-22T10:50:00Z'),
        availableTime: new Date('2026-07-22T11:05:00Z'),
        open: 500,
        high: 600,
        low: 400,
        close: 550,
        tickVolume: 999,
        spreadPrice: .00002
      }
    ],
    M15: candles(15, 30, '2026-07-22T03:30:00Z'),
    H1: candles(60, 30, '2026-07-21T04:00:00Z'),
    H4: candles(240, 30, '2026-07-17T04:00:00Z'),
    D1: candles(1_440, 30, '2026-06-20T00:00:00Z')
  }, calendar);
  assert.deepEqual(delayedPastBar.features, state.features, 'a delayed observation must not rewrite an earlier state');

  const prepared = prepareUnifiedMarketSeries({
    M1: candles(1, 140, '2026-07-22T08:30:00Z'),
    M5: candles(5, 40, '2026-07-22T07:30:00Z'),
    M15: candles(15, 30, '2026-07-22T03:30:00Z'),
    H1: candles(60, 30, '2026-07-21T04:00:00Z'),
    H4: candles(240, 30, '2026-07-17T04:00:00Z'),
    D1: candles(1_440, 30, '2026-06-20T00:00:00Z')
  });
  const preparedState = buildUnifiedMarketState(
    'EURUSD',
    decisionAt,
    prepared,
    calendar,
    undefined,
    { seriesPrepared: true }
  );
  assert.deepEqual(preparedState.features, state.features, 'prepared batch state must preserve causal feature semantics');

  const internallyDelayedM5 = candles(5, 40, '2026-07-22T07:30:00Z');
  internallyDelayedM5[38] = {
    ...internallyDelayedM5[38],
    close: 999,
    availableTime: new Date('2026-07-22T11:05:00Z')
  };
  const delayedSeries = {
    M1: candles(1, 140, '2026-07-22T08:30:00Z'),
    M5: internallyDelayedM5,
    M15: candles(15, 30, '2026-07-22T03:30:00Z'),
    H1: candles(60, 30, '2026-07-21T04:00:00Z'),
    H4: candles(240, 30, '2026-07-17T04:00:00Z'),
    D1: candles(1_440, 30, '2026-06-20T00:00:00Z')
  };
  const filteredDelayedState = buildUnifiedMarketState('EURUSD', decisionAt, delayedSeries, calendar);
  const preparedDelayedState = buildUnifiedMarketState(
    'EURUSD',
    decisionAt,
    prepareUnifiedMarketSeries(delayedSeries),
    calendar,
    undefined,
    { seriesPrepared: true }
  );
  assert.deepEqual(
    preparedDelayedState.features,
    filteredDelayedState.features,
    'prepared state must still exclude a delayed observation inside its lookback window'
  );
});

test('liquidity structure sidecar detects only closed-bar sweep/reclaim and equal pools without changing v6 features', () => {
  const start = new Date('2026-07-22T10:00:00Z').getTime();
  const history = Array.from({ length: 25 }, (_, index) => ({
    timestamp: new Date(start + index * 60_000),
    open: 100,
    high: index === 24 ? 102 : 101,
    low: 99,
    close: index === 24 ? 100.5 : 100,
    tickVolume: index === 24 ? 300 : 100,
    spreadPrice: .01
  }));
  const decisionAt = new Date(start + 25 * 60_000);
  const state = buildUnifiedMarketState(
    'EURUSD',
    decisionAt,
    { M1: history },
    buildCalendarSnapshot('EURUSD', decisionAt, [])
  );
  const structure = state.marketStructure.timeframes.M1!;
  assert.equal(state.features.length, UNIFIED_MARKET_FEATURE_NAMES.length);
  assert.equal(state.marketStructure.schemaVersion, 'unified-liquidity-structure-sidecar-v1');
  assert.ok(structure.quality > .9);
  assert.ok(structure.equalHighPoolStrength > 0);
  assert.ok(structure.upperSweepReclaimAtr > 0);
  assert.equal(structure.lowerSweepReclaimAtr, 0);
  assert.ok(structure.upperRejectionWickAtr > 0);
  assert.ok(structure.tickActivityExpansion > 1);

  const withUnavailableFuture = buildUnifiedMarketState(
    'EURUSD',
    decisionAt,
    { M1: [...history, {
      timestamp: new Date(start + 24 * 60_000),
      availableTime: new Date(start + 26 * 60_000),
      open: 1,
      high: 500,
      low: 1,
      close: 499,
      tickVolume: 9_999,
      spreadPrice: 1
    }] },
    buildCalendarSnapshot('EURUSD', decisionAt, [])
  );
  assert.deepEqual(withUnavailableFuture.marketStructure, state.marketStructure);
});

test('missing higher timeframe history is explicit instead of silently imputed as valid', () => {
  const state = buildUnifiedMarketState('EURUSD', new Date('2026-07-22T11:00:00Z'), { M1: candles(1, 80) }, buildCalendarSnapshot('EURUSD', new Date('2026-07-22T11:00:00Z'), []));
  assert.deepEqual(state.validTimeframes, ['M1']);
  const m5ValidIndex = UNIFIED_MARKET_FEATURE_NAMES.indexOf('m5_valid_history');
  assert.equal(state.features[m5ValidIndex], 0, 'M5 valid_history mask');
});

test('v7 appends one stable symbol and asset-class identity without broker metadata', () => {
  assert.equal(UNIFIED_MARKET_STATE_VERSION, 'unified-market-v7');
  assert.equal(UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length, 10);
  assert.equal(UNIFIED_MARKET_FEATURE_NAMES.length, 242);

  const xau = buildUnifiedInstrumentIdentity(' xauusd ');
  assert.equal(xau.symbol, 'XAUUSD');
  assert.equal(xau.assetClass, 'metal');
  assert.equal(xau.features.slice(0, 6).reduce((sum, value) => sum + value, 0), 1);
  assert.equal(xau.features[3], 1);
  assert.deepEqual(xau.features.slice(6), [0, 1, 0, 0]);

  const other = buildUnifiedInstrumentIdentity('BTCUSD');
  assert.equal(other.knownSymbol, false);
  assert.equal(other.assetClass, 'other');
  assert.deepEqual(other.features.slice(0, 6), [0, 0, 0, 0, 0, 1]);
  assert.deepEqual(other.features.slice(6), [0, 0, 0, 1]);
  assert.throws(() => buildUnifiedInstrumentIdentity('  '), /UNIFIED_SYMBOL_REQUIRED/);
});
