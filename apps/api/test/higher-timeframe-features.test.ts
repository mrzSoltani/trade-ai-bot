import assert from 'node:assert/strict';
import test from 'node:test';
import { buildH1ContextFeatures, createH1ContextSeries, H1_CONTEXT_FEATURE_NAMES } from '../src/research/higher-timeframe-features';

const candle = (timestamp: string, close: number): Record<string, unknown> => ({ timestamp, close });
const feature = (timestamp: string, rsi: number): Record<string, unknown> => ({
  timestamp,
  rsi,
  atr: 2,
  emaFast: 101,
  emaSlow: 100,
  macd: .4,
  macdSignal: .2,
  volatility: .01,
  trendStrength: 1.5,
  regime: 'trend'
});

const series = createH1ContextSeries(
  [
    candle('2026-07-20T14:00:00.000Z', 999),
    candle('2026-07-20T12:00:00.000Z', 100),
    candle('2026-07-20T13:00:00.000Z', 102)
  ],
  [
    feature('2026-07-20T13:00:00.000Z', 60),
    feature('2026-07-20T14:00:00.000Z', 99),
    feature('2026-07-20T12:00:00.000Z', 40)
  ]
);

test('M15 decision cannot use an H1 candle that is still forming', () => {
  const context = buildH1ContextFeatures(new Date('2026-07-20T14:15:00.000Z'), series);

  assert.ok(context);
  assert.equal(context.candleTimestamp, '2026-07-20T13:00:00.000Z');
  assert.equal(context.closedAt, '2026-07-20T14:00:00.000Z');
  assert.equal(context.features[0], .2, 'RSI must come from the closed 13:00 candle, not the forming 14:00 candle');
  assert.equal(context.features.length, H1_CONTEXT_FEATURE_NAMES.length);
});

test('H1 candle becomes available exactly at its close boundary', () => {
  const beforeClose = buildH1ContextFeatures(new Date('2026-07-20T14:59:59.999Z'), series);
  const atClose = buildH1ContextFeatures(new Date('2026-07-20T15:00:00.000Z'), series);

  assert.equal(beforeClose?.candleTimestamp, '2026-07-20T13:00:00.000Z');
  assert.equal(atClose?.candleTimestamp, '2026-07-20T14:00:00.000Z');
  assert.equal(atClose?.features[0], .98);
});

test('no H1 context is emitted before the first source candle has closed', () => {
  assert.equal(buildH1ContextFeatures(new Date('2026-07-20T12:30:00.000Z'), series), null);
});
