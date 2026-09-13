import assert from 'node:assert/strict';
import test from 'node:test';
import {
  brokerMinimumDistancePrice,
  buildEntryTimingReplay
} from '../src/experiences/entry-timing-replay';

const MINUTE = 60_000;
const baseAt = Date.parse('2026-08-12T10:00:00.000Z');

const candle = (
  timestamp: number,
  prices: Partial<{ open: number; high: number; low: number; close: number }> = {}
) => ({
  timestamp: new Date(timestamp),
  eventTime: new Date(timestamp),
  availableTime: new Date(timestamp + MINUTE),
  open: prices.open ?? 100,
  high: prices.high ?? 100.2,
  low: prices.low ?? 99.8,
  close: prices.close ?? 100,
  spread: 12,
  isClosed: true,
  schemaVersion: 'market-observation-v2',
  source: 'MT5'
});

const candles = () => Array.from({ length: 90 }, (_, index) =>
  candle(baseAt - 25 * MINUTE + index * MINUTE)
);

const trade = (overrides: Record<string, unknown> = {}) => ({
  experienceId: 'demo_exp_entry-replay-1',
  signalId: 'entry-replay-1',
  symbol: 'XAUUSD',
  trainingSymbol: 'XAUUSD',
  direction: 'buy',
  entryPrice: 100,
  stopLoss: 99,
  takeProfit: 102,
  exitPrice: 99,
  pnl: -1,
  rMultiple: -1,
  result: 'loss',
  openedAt: new Date(baseAt + 15_000),
  closedAt: new Date(baseAt + 5 * MINUTE + 30_000),
  exitReasonCategory: 'initial_stop_loss',
  exitReasonEvidence: {
    schemaVersion: 'mt5-public-exit-reason-v1',
    source: 'mt5_immutable_exit_deal_history',
    reasonCodes: [4],
    lastReasonCode: 4,
    initialStopLoss: 99,
    finalStopLoss: 99
  },
  auditLineage: {
    factorSnapshot: { factors: { liquidityCostR: .05 } }
  },
  ...overrides
});

const variants = (result: Record<string, any>) =>
  Object.fromEntries(result.variants.map((item: Record<string, unknown>) => [item.id, item]));

test('partial fill minute is never reused as an exact immediate candle, while wait-one-bar fills at next open', () => {
  const values = candles();
  const waitFillIndex = 27; // 10:02, after the fully closed 10:01 trigger.
  values[waitFillIndex] = candle(baseAt + 2 * MINUTE, {
    open: 100, high: 102.1, low: 99.7, close: 101.8
  });
  const result = buildEntryTimingReplay(trade(), values) as Record<string, any>;
  const byId = variants(result);

  assert.deepEqual(result.exclusionReasons, []);
  assert.equal(byId.immediate.status, 'insufficient_path');
  assert.equal(byId.immediate.filled, true);
  assert.equal(byId.immediate.entryPrice, 100);
  assert.equal(byId.wait_one_closed_bar.fillAt, '2026-08-12T10:02:00.000Z');
  assert.equal(byId.wait_one_closed_bar.outcome, 'take_profit');
  assert.equal(byId.wait_one_closed_bar.rMultipleGross, 2);
  assert.equal(byId.wait_one_closed_bar.rMultipleNet, 1.95);
  assert.equal(result.marketStructureGeometryV2.contractVersion, 'market-structure-geometry-v2');
  assert.equal(result.marketStructureGeometryV2.currentExecutableGeometry.stopLoss, 99);
  assert.equal(result.marketStructureGeometryV2.currentExecutableGeometry.takeProfit, 102);
  assert.equal(result.marketStructureGeometryV2.executionAuthority, false);
  assert.equal(result.marketStructureGeometryV2.automaticOrderMutation, false);
  assert.equal(result.executionAuthority, false);
});

test('same M1 candle touching stop and target is ambiguous and never receives an R value', () => {
  const values = candles();
  values[27] = candle(baseAt + 2 * MINUTE, {
    open: 100, high: 102.2, low: 98.8, close: 100
  });
  const result = buildEntryTimingReplay(trade(), values) as Record<string, any>;
  const wait = variants(result).wait_one_closed_bar;
  assert.equal(wait.status, 'ambiguous');
  assert.equal(wait.outcome, 'ambiguous');
  assert.equal(wait.rMultipleGross, null);
  assert.equal(wait.rMultipleNet, null);
});

test('buy sweep/reclaim is an observable closed-bar trigger and enters only at the following open', () => {
  const values = candles();
  // The 20 prior bars have a low of 99.8. The first post-entry closed bar
  // sweeps it and closes back above it; the fill is the next bar open.
  values[26] = candle(baseAt + MINUTE, {
    open: 100, high: 100.2, low: 99.6, close: 99.9
  });
  values[27] = candle(baseAt + 2 * MINUTE, {
    open: 100.1, high: 102.2, low: 99.9, close: 102
  });
  const result = buildEntryTimingReplay(trade(), values) as Record<string, any>;
  const sweep = variants(result).adverse_sweep_reclaim_then_next_open;
  assert.equal(sweep.triggerAt, '2026-08-12T10:01:00.000Z');
  assert.equal(sweep.fillAt, '2026-08-12T10:02:00.000Z');
  assert.equal(sweep.outcome, 'take_profit');
  assert.equal(result.triggerSemantics.participantIntentClaim, false);
});

test('directional confirmation is symmetric for sells and missing cost never becomes zero', () => {
  const values = candles();
  values[26] = candle(baseAt + MINUTE, {
    open: 100, high: 100.1, low: 99.4, close: 99.45
  });
  values[27] = candle(baseAt + 2 * MINUTE, {
    open: 100, high: 100.2, low: 97.8, close: 98
  });
  const result = buildEntryTimingReplay(trade({
    direction: 'sell', entryPrice: 100, stopLoss: 101, takeProfit: 98,
    exitPrice: 101,
    exitReasonEvidence: {
      schemaVersion: 'mt5-public-exit-reason-v1', source: 'mt5_immutable_exit_deal_history',
      reasonCodes: [4], lastReasonCode: 4, initialStopLoss: 101, finalStopLoss: 101
    },
    auditLineage: {}
  }), values) as Record<string, any>;
  const confirmation = variants(result).directional_confirmation_then_next_open;
  assert.equal(confirmation.outcome, 'take_profit');
  assert.equal(confirmation.costStatus, 'unavailable');
  assert.equal(confirmation.rMultipleGross, 2);
  assert.equal(confirmation.rMultipleNet, null);
});

test('post-stop continuation starts with the first full candle after the immutable exit clock', () => {
  const values = candles();
  // This is the boundary candle containing the 10:05:30 exit. It must not be
  // used as post-stop evidence even though it reaches the original TP.
  values[30] = candle(baseAt + 5 * MINUTE, {
    open: 99, high: 102.2, low: 98.8, close: 101.8
  });
  // The first full post-exit candle begins at 10:06 and only reclaims entry.
  values[31] = candle(baseAt + 6 * MINUTE, {
    open: 99.2, high: 100.2, low: 99, close: 100
  });
  const result = buildEntryTimingReplay(trade(), values) as Record<string, any>;
  assert.equal(result.postStopContinuation.windowStartsAt, '2026-08-12T10:06:00.000Z');
  assert.equal(result.postStopContinuation.reclaimedEntry, true);
  assert.equal(result.postStopContinuation.reachedOriginalTp, false);
});

test('a PIT clock defect or a missing M1 minute fails the affected replay closed', () => {
  const values = candles();
  values[27] = { ...values[27], availableTime: new Date(baseAt + 2 * MINUTE + 80_000) };
  const result = buildEntryTimingReplay(trade(), values) as Record<string, any>;
  assert.equal(variants(result).wait_one_closed_bar.status, 'insufficient_path');
  assert.notEqual(variants(result).wait_one_closed_bar.outcome, 'take_profit');
});

test('broker minimum geometry accepts only immutable versioned MT5 lineage', () => {
  const exact = {
    brokerMinimumDistanceLineage: {
      contractVersion: 'broker-minimum-distance-lineage-v1',
      brokerSymbol: 'XAUUSD',
      stopsLevel: 25,
      point: .01,
      brokerMinimumDistancePrice: .25,
      observedAt: '2026-08-12T09:59:59.000Z',
      metadataVersion: 'mt5-symbol-info-runtime-v1',
      provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point'
    }
  };
  assert.equal(brokerMinimumDistancePrice({
    openedAt: '2026-08-12T10:00:00.000Z',
    auditLineage: exact
  }), .25);
  assert.equal(brokerMinimumDistancePrice({
    openedAt: '2026-08-12T10:00:00.000Z',
    auditLineage: {
      factorSnapshot: { factors: { brokerMinimumDistancePrice: .25 } }
    }
  }), null);
  assert.equal(brokerMinimumDistancePrice({
    openedAt: '2026-08-12T10:00:00.000Z',
    auditLineage: {
      ...exact,
      brokerMinimumDistanceLineage: {
        ...exact.brokerMinimumDistanceLineage,
        brokerMinimumDistancePrice: .20
      }
    }
  }), null);
  assert.equal(brokerMinimumDistancePrice({
    openedAt: '2026-08-12T09:59:58.999Z',
    auditLineage: exact
  }), null);
});
