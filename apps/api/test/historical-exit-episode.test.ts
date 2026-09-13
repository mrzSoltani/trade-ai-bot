import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildHistoricalExitEpisode,
  HISTORICAL_EXIT_REPLAY_CONTRACT_VERSION,
  HISTORICAL_EXIT_REPLAY_SOURCE,
  type HistoricalExitCandle,
  type HistoricalExitTrade
} from '../src/execution/historical-exit-episode';

const minute = 60_000;

const candle = (openedAt: string, close: number, spread = 10): HistoricalExitCandle => {
  const opened = new Date(openedAt);
  return {
    timestamp: opened,
    eventTime: opened,
    availableTime: new Date(opened.getTime() + minute),
    ingestionTime: new Date(opened.getTime() + minute + 500),
    open: close - .05,
    high: close + .15,
    low: close - .20,
    close,
    spread,
    isClosed: true,
    schemaVersion: 'market-observation-v2',
    source: 'MT5'
  };
};

const baseTrade = (overrides: Partial<HistoricalExitTrade> = {}): HistoricalExitTrade => ({
  positionId: 'paper-position-1',
  tradeId: 'paper-trade-1',
  paperDecisionKey: 'paper-decision-1',
  symbol: 'XAUUSD',
  strategy: 'unified_candidate',
  source: 'paper',
  direction: 'buy',
  lot: .01,
  entryPrice: 100,
  initialStopLoss: null,
  positionStopLoss: 99,
  orderStopLoss: 99,
  tradeStopLoss: 99,
  takeProfit: 102.5,
  initialRisk: 1.02,
  openedAt: '2026-07-27T12:00:00.000Z',
  closedAt: '2026-07-27T12:08:00.000Z',
  finalExitPrice: 100.5,
  finalPnl: .5,
  finalR: .5 / 1.02,
  finalReason: 'paper_max_hold',
  factorSnapshot: null,
  stateVersion: 'unified-market-state-v3',
  mt5OrderAllowed: false,
  ...overrides
});

const path = (): HistoricalExitCandle[] => [
  candle('2026-07-27T12:00:00.000Z', 100.20),
  candle('2026-07-27T12:01:00.000Z', 100.50),
  candle('2026-07-27T12:02:00.000Z', 100.80),
  candle('2026-07-27T12:03:00.000Z', 100.55),
  candle('2026-07-27T12:04:00.000Z', 100.30),
  candle('2026-07-27T12:05:00.000Z', 100.70),
  candle('2026-07-27T12:06:00.000Z', 100.45),
  // This bar becomes available exactly at the terminal decision clock and
  // must not be exposed to an earlier exit decision.
  candle('2026-07-27T12:07:00.000Z', 90)
];

test('historical paper replay builds a complete PIT episode with immutable stop and causal costs', () => {
  const result = buildHistoricalExitEpisode(baseTrade(), path());

  assert.equal(result.eligible, true);
  assert.equal(result.immutableInitialStopSource, 'paper_order_position_trade_consensus');
  assert.equal(result.observations.length, 7);
  assert.deepEqual(result.reasons, []);
  assert.equal(new Set(result.observations.map((row) => row.observationKey)).size, 7);
  for (const observation of result.observations) {
    assert.equal(observation.source, HISTORICAL_EXIT_REPLAY_SOURCE);
    assert.equal(observation.transactionCostEstimateComplete, true);
    assert.equal(observation.currentStopR, -1);
    assert.equal(observation.labelAvailableAt.toISOString(), '2026-07-27T12:08:00.000Z');
    assert.ok(observation.observedAt < observation.labelAvailableAt);
    assert.equal(
      (observation.historicalReplay as Record<string, unknown>).contractVersion,
      HISTORICAL_EXIT_REPLAY_CONTRACT_VERSION
    );
    assert.equal((observation.historicalReplay as Record<string, unknown>).executionAllowed, false);
    assert.ok(Number(observation.executionCostR) > 0);
  }
  assert.equal(result.observations.some((row) => Number(row.executableClose) < 95), false);
});

test('legacy stop consensus is never accepted for Demo because its stop may have trailed', () => {
  const result = buildHistoricalExitEpisode(baseTrade({ source: 'demo' }), path());

  assert.equal(result.eligible, false);
  assert.ok(result.reasons.includes('SOURCE_NOT_HISTORICAL_PAPER'));
  assert.ok(result.reasons.includes('IMMUTABLE_INITIAL_STOP_UNPROVEN'));
});

test('one missing closed M1 rejects the whole episode rather than interpolating a path', () => {
  const incomplete = path().filter((_, index) => index !== 3);
  const result = buildHistoricalExitEpisode(baseTrade(), incomplete);

  assert.equal(result.eligible, false);
  assert.deepEqual(result.observations, []);
  assert.ok(result.reasons.includes('M1_PATH_NOT_CONTIGUOUS'));
});

test('a terminal R ledger mismatch rejects the episode', () => {
  const result = buildHistoricalExitEpisode(baseTrade({ finalR: 8 }), path());

  assert.equal(result.eligible, false);
  assert.ok(result.reasons.includes('TERMINAL_R_LEDGER_MISMATCH'));
});

test('partial opening minute and terminal decision bar are excluded', () => {
  const trade = baseTrade({
    openedAt: '2026-07-27T12:00:30.000Z',
    closedAt: '2026-07-27T12:05:00.000Z'
  });
  const result = buildHistoricalExitEpisode(trade, path());

  assert.equal(result.eligible, true);
  assert.equal(result.observations.length, 3);
  assert.equal(result.observations[0]?.observedAt.toISOString(), '2026-07-27T12:02:00.000Z');
  assert.equal(result.observations.at(-1)?.observedAt.toISOString(), '2026-07-27T12:04:00.000Z');
});

test('episodes above the bounded complete-path limit are rejected, never sampled', () => {
  const result = buildHistoricalExitEpisode(baseTrade(), path(), { maximumBars: 4 });

  assert.equal(result.eligible, false);
  assert.ok(result.reasons.includes('EPISODE_EXCEEDS_BOUNDED_BAR_LIMIT'));
  assert.deepEqual(result.observations, []);
});
