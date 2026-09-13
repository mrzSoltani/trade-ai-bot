import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildMarketStructureGeometryV2,
  MARKET_STRUCTURE_GEOMETRY_VERSION,
  MARKET_STRUCTURE_LEVEL_VERSION,
  MARKET_STRUCTURE_PROBABILITY_REPLAY_VERSION
} from '../src/experiences/market-structure-geometry-v2';

const MINUTE = 60_000;
const decisionMinute = Date.parse('2026-08-12T10:00:00.000Z');
const decisionAt = decisionMinute + 15_000;

const candle = (
  timestamp: number,
  prices: Partial<{ open: number; high: number; low: number; close: number }> = {}
) => ({
  timestamp: new Date(timestamp),
  eventTime: new Date(timestamp),
  availableTime: new Date(timestamp + MINUTE),
  open: prices.open ?? 100,
  high: prices.high ?? 100.2,
  low: prices.low ?? 99.5,
  close: prices.close ?? 100,
  spread: 2,
  spreadPrice: .02,
  isClosed: true,
  schemaVersion: 'market-observation-v2',
  source: 'MT5'
});

const candles = () => {
  const values = Array.from({ length: 75 }, (_, index) =>
    candle(decisionMinute - 30 * MINUTE + index * MINUTE)
  );
  // A visible, still-unbroken liquidity high. Its large range is outside the
  // final ATR window, so it does not manufacture a wide stop buffer.
  values[8] = candle(decisionMinute - 22 * MINUTE, {
    open: 100, high: 103, low: 99.5, close: 100.1
  });
  // A nearer high does not meet net 2R and must be skipped for the first
  // farther opposing-liquidity level that does.
  values[18] = candle(decisionMinute - 12 * MINUTE, {
    open: 100, high: 100.45, low: 99.5, close: 100.1
  });
  // A confirmed, unbroken swing low supplies a causal invalidation level even
  // though the bounded fixture does not contain the full UTC session.
  values[20] = candle(decisionMinute - 10 * MINUTE, {
    open: 100, high: 100.2, low: 99.3, close: 99.9
  });
  // The label path starts at 10:01 because the 10:00 candle is partial at the
  // 10:00:15 decision clock.
  values[32] = candle(decisionMinute + 2 * MINUTE, {
    open: 100, high: 103.1, low: 99.9, close: 102.8
  });
  return values;
};

const input = (overrides: Record<string, unknown> = {}) => ({
  experienceId: 'demo_exp_geometry-v2',
  symbol: 'XAUUSD',
  trainingSymbol: 'XAUUSD',
  direction: 'buy',
  decisionAt: new Date(decisionAt),
  entryPrice: 100,
  currentStopLoss: 98,
  currentTakeProfit: 102,
  transactionCostR: .02,
  brokerMinimumDistancePrice: .01,
  candles: candles(),
  replayHorizonBars: 30,
  ...overrides
});

test('builds versioned causal levels and a research-only TP-before-SL row without mutating executable geometry', () => {
  const result = buildMarketStructureGeometryV2(input()) as Record<string, any>;

  assert.equal(result.contractVersion, MARKET_STRUCTURE_GEOMETRY_VERSION);
  assert.equal(result.levelContractVersion, MARKET_STRUCTURE_LEVEL_VERSION);
  assert.equal(result.snapshotStatus, 'evaluated');
  assert.equal(result.currentExecutableGeometry.stopLoss, 98);
  assert.equal(result.currentExecutableGeometry.takeProfit, 102);
  assert.equal(result.currentExecutableGeometry.preservedUnchanged, true);
  assert.equal(result.shadowCandidate.status, 'ready_shadow');
  assert.equal(result.shadowCandidate.action, 'eligible_shadow_replay');
  assert.ok(result.shadowCandidate.stopLoss > 98);
  assert.equal(result.shadowCandidate.takeProfit, 103);
  assert.ok(result.shadowCandidate.netRewardToRisk >= 2);
  assert.equal(result.shadowCandidate.wouldWidenExecutableStop, false);
  assert.equal(result.shadowCandidate.existingOrderMutation, 'forbidden');
  assert.equal(result.executionAuthority, false);
  assert.equal(result.automaticOrderMutation, false);

  assert.ok(result.levels.some((item: Record<string, unknown>) => item.kind === 'swing_high'));
  assert.ok(result.levels.some((item: Record<string, unknown>) => item.kind === 'swing_low'));
  for (const item of result.levels) {
    assert.equal(item.schemaVersion, MARKET_STRUCTURE_LEVEL_VERSION);
    assert.equal(typeof item.price, 'number');
    assert.equal(typeof item.eventTime, 'string');
    assert.equal(typeof item.availableAt, 'string');
    assert.equal(typeof item.quality, 'number');
    assert.equal(typeof item.source, 'string');
    assert.ok(Date.parse(item.availableAt) <= decisionAt);
  }

  assert.equal(result.probabilityReplay.contractVersion, MARKET_STRUCTURE_PROBABILITY_REPLAY_VERSION);
  assert.equal(result.probabilityReplay.estimand, 'P(TP_before_SL_given_market_structure_geometry_v2)');
  assert.equal(result.probabilityReplay.probability, null);
  assert.equal(result.probabilityReplay.probabilityStatus, 'requires_out_of_sample_model_fit');
  assert.equal(result.probabilityReplay.tpBeforeSl, 1);
  assert.equal(result.probabilityReplay.outcome, 'tp_before_sl');
  assert.equal(result.probabilityReplay.rowEligibleForProbabilityTraining, true);
});

test('future candles can change the label but can never change the point-in-time geometry snapshot', () => {
  const baseline = buildMarketStructureGeometryV2(input()) as Record<string, any>;
  const changed = candles();
  for (let index = 31; index < changed.length; index += 1) {
    changed[index] = candle(decisionMinute + (index - 30) * MINUTE, {
      open: 100, high: 100.1, low: 97.5, close: 98
    });
  }
  const adverse = buildMarketStructureGeometryV2(input({ candles: changed })) as Record<string, any>;

  assert.deepEqual(adverse.levels, baseline.levels);
  assert.deepEqual(adverse.diagnostics, baseline.diagnostics);
  assert.deepEqual(adverse.shadowCandidate, baseline.shadowCandidate);
  assert.equal(baseline.probabilityReplay.tpBeforeSl, 1);
  assert.equal(adverse.probabilityReplay.tpBeforeSl, 0);
  assert.equal(adverse.observationBoundary.featureCandlesAfterDecision, 0);
});

test('a gap inside the required recent M1 history fails the snapshot closed', () => {
  const values = candles().filter((item) =>
    item.timestamp.getTime() !== decisionMinute - 8 * MINUTE
  );
  const result = buildMarketStructureGeometryV2(input({ candles: values })) as Record<string, any>;

  assert.equal(result.snapshotStatus, 'excluded');
  assert.ok(result.exclusionReasons.includes('INSUFFICIENT_CONTIGUOUS_PIT_HISTORY'));
  assert.deepEqual(result.levels, []);
  assert.equal(result.probabilityReplay.rowEligibleForProbabilityTraining, false);
});

test('missing transaction cost is never treated as zero or used to qualify a net 2R target', () => {
  const result = buildMarketStructureGeometryV2(input({ transactionCostR: undefined })) as Record<string, any>;

  assert.equal(result.transactionCostR, null);
  assert.equal(result.shadowCandidate.takeProfit, null);
  assert.ok(result.shadowCandidate.reasons.includes('TRANSACTION_COST_UNAVAILABLE'));
  assert.equal(result.probabilityReplay.tpBeforeSl, null);
  assert.equal(result.probabilityReplay.rowEligibleForProbabilityTraining, false);
});

test('missing broker minimum distance never becomes zero or produces ready geometry', () => {
  const result = buildMarketStructureGeometryV2(input({ brokerMinimumDistancePrice: undefined })) as Record<string, any>;

  assert.equal(result.diagnostics.brokerMinimumDistancePrice, null);
  assert.equal(result.diagnostics.brokerMinimumStatus, 'unavailable_zero_not_assumed_as_observed');
  assert.equal(result.diagnostics.buffer, null);
  assert.equal(result.shadowCandidate.status, 'no_quality_geometry');
  assert.equal(result.shadowCandidate.stopLoss, null);
  assert.equal(result.shadowCandidate.takeProfit, null);
  assert.ok(result.shadowCandidate.reasons.includes('BROKER_MINIMUM_DISTANCE_UNAVAILABLE'));
  assert.equal(result.probabilityReplay.rowEligibleForProbabilityTraining, false);
});

test('symbol lineage mismatch fails closed before producing levels or a probability row', () => {
  const result = buildMarketStructureGeometryV2(input({ trainingSymbol: 'EURUSD' })) as Record<string, any>;

  assert.equal(result.snapshotStatus, 'excluded');
  assert.ok(result.exclusionReasons.includes('SYMBOL_SCOPE_INVALID'));
  assert.deepEqual(result.levels, []);
  assert.equal(result.executionAuthority, false);
});

test('previous-day high and low become available only after the complete UTC day closes', () => {
  const previousStart = Date.parse('2026-08-11T00:00:00.000Z');
  const lastFutureOpen = decisionMinute + 31 * MINUTE;
  const values = Array.from({ length: (lastFutureOpen - previousStart) / MINUTE + 1 }, (_, index) =>
    candle(previousStart + index * MINUTE)
  );
  const highIndex = 12 * 60;
  const lowIndex = 13 * 60;
  values[highIndex] = candle(previousStart + highIndex * MINUTE, {
    open: 100, high: 103, low: 99.5, close: 100
  });
  values[lowIndex] = candle(previousStart + lowIndex * MINUTE, {
    open: 100, high: 100.2, low: 97, close: 100
  });
  const result = buildMarketStructureGeometryV2(input({ candles: values })) as Record<string, any>;
  const previousHigh = result.levels.find((item: Record<string, unknown>) => item.kind === 'previous_day_high');
  const previousLow = result.levels.find((item: Record<string, unknown>) => item.kind === 'previous_day_low');

  assert.equal(previousHigh.price, 103);
  assert.equal(previousLow.price, 97);
  assert.equal(previousHigh.availableAt, '2026-08-12T00:00:00.000Z');
  assert.equal(previousLow.availableAt, '2026-08-12T00:00:00.000Z');
  assert.equal(result.diagnostics.previousDayLevelsStatus, 'complete_previous_utc_day');
});

test('FVG boundaries and their later full-fill event keep separate point-in-time clocks', () => {
  const values = candles();
  values[10] = candle(decisionMinute - 20 * MINUTE, {
    open: 99.2, high: 99.4, low: 99, close: 99.3
  });
  values[11] = candle(decisionMinute - 19 * MINUTE, {
    open: 99.3, high: 100.3, low: 99.2, close: 100.1
  });
  values[12] = candle(decisionMinute - 18 * MINUTE, {
    open: 100, high: 100.4, low: 99.8, close: 100.1
  });
  values[13] = candle(decisionMinute - 17 * MINUTE, {
    open: 100, high: 100.2, low: 99.3, close: 99.8
  });
  const result = buildMarketStructureGeometryV2(input({ candles: values })) as Record<string, any>;
  const fills = result.levels.filter((item: Record<string, unknown>) => item.kind === 'fvg_fill');

  assert.ok(result.levels.some((item: Record<string, unknown>) => item.kind === 'fvg_lower_boundary'));
  assert.ok(result.levels.some((item: Record<string, unknown>) => item.kind === 'fvg_upper_boundary'));
  assert.ok(fills.some((item: Record<string, unknown>) =>
    item.eventTime === '2026-08-12T09:43:00.000Z'
    && item.availableAt === '2026-08-12T09:44:00.000Z'
    && item.status === 'filled'
  ));
});

test('a structural stop that would widen the executable stop becomes wait-for-pullback, never a candidate stop', () => {
  const result = buildMarketStructureGeometryV2(input({ currentStopLoss: 99.79 })) as Record<string, any>;

  assert.equal(result.shadowCandidate.wouldWidenExecutableStop, true);
  assert.equal(result.shadowCandidate.stopLoss, null);
  assert.equal(result.shadowCandidate.action, 'wait_for_pullback');
  assert.ok(result.shadowCandidate.reasons.includes('STRUCTURE_STOP_WOULD_WIDEN_EXECUTABLE_STOP'));
  assert.equal(result.currentExecutableGeometry.stopLoss, 99.79);
  assert.equal(result.currentExecutableGeometry.preservedUnchanged, true);
});

test('a gap in the future label path does not contaminate features and leaves the row explicitly unavailable', () => {
  const values = candles().filter((item) => item.timestamp.getTime() !== decisionMinute + 5 * MINUTE);
  const result = buildMarketStructureGeometryV2(input({ candles: values })) as Record<string, any>;

  assert.equal(result.snapshotStatus, 'evaluated');
  assert.equal(result.probabilityReplay.outcome, 'insufficient_path');
  assert.deepEqual(result.probabilityReplay.exclusionReasons, ['FUTURE_PATH_GAP']);
  assert.equal(result.probabilityReplay.rowEligibleForProbabilityTraining, false);
});
