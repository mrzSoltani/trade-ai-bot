import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { MarketTickSchema } from '../src/database/schemas';
import {
  attachEntryReplayTickEvidence,
  boundedEntryReplayTickBatches,
  deriveEntryReplayTickRequirements,
  ENTRY_REPLAY_FILL_COST_MODEL,
  sortedTickRangeSlice
} from '../src/experiences/entry-replay-tick-evidence';

const MINUTE = 60_000;
const baseAt = Date.parse('2026-08-12T10:00:00.000Z');
const openedAt = baseAt + 15_000;

const tick = (
  eventAt: number,
  bid = 100,
  ask = 100.1,
  overrides: Record<string, unknown> = {}
) => ({
  tickKey: createHash('sha256').update(JSON.stringify([eventAt, bid, ask, overrides])).digest('hex'),
  symbol: 'XAUUSD',
  brokerSymbol: 'XAUUSD.raw',
  captureMode: 'live_snapshot',
  timestamp: new Date(eventAt),
  eventTime: new Date(eventAt),
  availableTime: new Date(eventAt),
  processingTime: new Date(eventAt),
  bid,
  ask,
  spreadPrice: ask - bid,
  schemaVersion: 'market-observation-v2',
  brokerMetadataVersion: 'broker-symbol-metadata-v3',
  source: 'MT5',
  ...overrides
});

const candle = (at: number) => ({
  timestamp: new Date(at),
  eventTime: new Date(at),
  availableTime: new Date(at + MINUTE),
  processingTime: new Date(at + MINUTE),
  open: 100,
  high: 100.2,
  low: 99.8,
  close: 100,
  spread: 10,
  brokerSymbol: 'XAUUSD.raw',
  isClosed: true,
  schemaVersion: 'market-observation-v2',
  source: 'MT5'
});

const candles = () => Array.from({ length: 29 }, (_, index) =>
  candle(baseAt + (index + 1) * MINUTE)
);

const trade = (overrides: Record<string, unknown> = {}) => ({
  signalId: 'tick-replay-1',
  symbol: 'XAUUSD',
  brokerSymbol: 'XAUUSD.raw',
  direction: 'buy',
  entryPrice: 100,
  stopLoss: 99,
  takeProfit: 102,
  openedAt: new Date(openedAt),
  auditLineage: {
    brokerMinimumDistanceLineage: { brokerSymbol: 'XAUUSD.raw' }
  },
  ...overrides
});

const replay = (overrides: Record<string, unknown> = {}) => ({
  experienceId: 'demo_exp_tick-replay-1',
  signalId: 'tick-replay-1',
  symbol: 'XAUUSD',
  direction: 'buy',
  riskDistance: 1,
  transactionCostR: .05,
  variants: [{
    id: 'immediate', triggered: true, filled: true,
    status: 'insufficient_path', outcome: 'excluded',
    triggerAt: new Date(openedAt).toISOString(),
    fillAt: new Date(openedAt).toISOString(),
    entryPrice: 100, stopLoss: 99, takeProfit: 102,
    rMultipleGross: null, rMultipleNet: null,
    costR: .05, costStatus: 'known_bounded_entry_factor', barsEvaluated: 0,
    pathContract: 'fixed_original_risk_and_reward_distances_first_passage_v1'
  }, {
    id: 'wait_one_closed_bar', triggered: true, filled: true,
    status: 'evaluated', outcome: 'horizon',
    triggerAt: new Date(baseAt + MINUTE).toISOString(),
    fillAt: new Date(baseAt + 2 * MINUTE).toISOString(),
    entryPrice: 100, stopLoss: 99, takeProfit: 102,
    rMultipleGross: .6, rMultipleNet: .55,
    costR: .05, costStatus: 'known_bounded_entry_factor', barsEvaluated: 30,
    pathContract: 'fixed_original_risk_and_reward_distances_first_passage_v1'
  }],
  ...overrides
});

const exactTicks = (lateFill = false) => [
  // A pre-fill stop-like quote must never enter the control path.
  tick(openedAt - 1_000, 98.8, 98.9),
  ...Array.from({ length: 45 }, (_, index) => tick(openedAt + index * 1_000)),
  tick(baseAt + 2 * MINUTE - 500, 100, 100.1, lateFill ? {
    processingTime: new Date(baseAt + 2 * MINUTE + 1)
  } : {}),
  ...Array.from({ length: 16 }, (_, index) =>
    tick(baseAt + 30 * MINUTE + index * 1_000, 100.5, 100.6)
  )
];

const byId = (result: Record<string, any>, id: string): Record<string, any> =>
  result.variants.find((variant: Record<string, unknown>) => variant.id === id);

test('MarketTick declares the compact exact-broker replay range index', () => {
  assert.ok(MarketTickSchema.indexes().some(([keys]) =>
    JSON.stringify(keys) === JSON.stringify({
      symbol: 1, brokerSymbol: 1, eventTime: 1
    })
  ));
});

test('2,000-decision tick planning and binary slicing remain bounded', () => {
  const scopes = ['XAUUSD', 'EURUSD', 'GBPUSD', 'USDJPY', 'DJIUSD'];
  let queryCount = 0;
  const startedAt = performance.now();
  for (const symbol of scopes) {
    const ranges = Array.from({ length: 400 }, (_, index) => {
      const at = baseAt + index * 3 * MINUTE;
      return [{ symbol, startAt: at + 15_000, endAt: at + 59_999 }, {
        symbol, startAt: at + 2 * MINUTE - 2_000, endAt: at + 2 * MINUTE
      }, {
        symbol, startAt: at + 30 * MINUTE, endAt: at + 30 * MINUTE + 15_000
      }];
    }).flat();
    const batches = boundedEntryReplayTickBatches(ranges, 64, 30 * MINUTE);
    queryCount += batches.length;
    assert.ok(batches.every((batch) => batch.length <= 64));
    assert.ok(batches.every((batch) => batch.reduce(
      (sum, range) => sum + range.endAt - range.startAt + 1,
      0
    ) <= 30 * MINUTE));
  }
  const denseTicks = Array.from({ length: 20_000 }, (_, index) => ({
    eventTime: new Date(baseAt + index * 5)
  }));
  for (let index = 0; index < 64; index += 1) {
    const startAt = baseAt + index * 1_000;
    assert.ok(sortedTickRangeSlice(denseTicks, startAt, startAt + 2_000).length <= 401);
  }
  const elapsedMs = performance.now() - startedAt;

  assert.ok(queryCount <= 100, `expected <=100 bounded queries, received ${queryCount}`);
  assert.ok(elapsedMs < 1_500, `pure 2,000-row planning took ${elapsedMs.toFixed(1)}ms`);
});

test('derives only narrow exact-symbol and exact-broker replay intervals', () => {
  const result = deriveEntryReplayTickRequirements(replay(), trade());
  assert.equal(result.blockers.length, 0);
  assert.equal(result.requirements.length, 3);
  assert.ok(result.requirements.every((item) => item.symbol === 'XAUUSD'));
  assert.ok(result.requirements.every((item) => item.brokerSymbol === 'XAUUSD.raw'));
  assert.ok(result.requirements.every((item) => item.endAt - item.startAt <= MINUTE));
  assert.equal(result.requirements.filter((item) => item.kind === 'fill_quote')[0]?.endAt, baseAt + 2 * MINUTE);
});

test('prices a delayed fill with the exact quote formula and builds a causal seconds-fill control', () => {
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: candles(), ticks: exactTicks()
  }) as Record<string, any>;
  const immediate = byId(result, 'immediate');
  const delayed = byId(result, 'wait_one_closed_bar');

  assert.equal(delayed.fillSpecificCost.costModelVersion, ENTRY_REPLAY_FILL_COST_MODEL);
  assert.equal(delayed.fillSpecificCost.status, 'priced');
  assert.equal(delayed.fillSpecificCost.originalEntryCostReused, false);
  assert.equal(delayed.fillSpecificCost.actualCounterfactualSlippageObserved, false);
  assert.equal(delayed.fillSpecificCost.observedAt, '2026-08-12T10:02:00.000Z');
  assert.equal(delayed.fillSpecificCost.spreadPrice, .1);
  assert.equal(delayed.fillSpecificCost.slippageEstimatePrice, .03);
  assert.equal(delayed.fillSpecificCost.estimatedFrictionPrice, .13);
  assert.equal(delayed.fillSpecificCost.transactionCostR, .13);
  assert.equal(delayed.costR, .13);
  assert.equal(delayed.rMultipleNet, .47);
  assert.match(delayed.fillSpecificCost.sourceChecksum, /^[a-f0-9]{64}$/);

  assert.equal(immediate.status, 'evaluated');
  assert.equal(immediate.outcome, 'horizon');
  assert.equal(immediate.rMultipleGross, .5);
  assert.equal(immediate.rMultipleNet, .45);
  assert.equal(immediate.controlPathEvidence.coverageComplete, true);
  assert.equal(immediate.controlPathEvidence.pathStartsStrictlyAtOriginalFill, true);
  assert.equal(immediate.controlPathEvidence.preFillTicksUsed, false);
  assert.equal(immediate.controlPathEvidence.fullyClosedM1Bars, 29);
  assert.equal(immediate.controlPathEvidence.openingPartialTickCount, 45);
  assert.equal(immediate.controlPathEvidence.terminalPartialTickCount, 16);
  assert.equal(immediate.controlPathEvidence.horizonDurationMs, 30 * MINUTE);
  assert.match(immediate.controlPathEvidence.sourceChecksum, /^[a-f0-9]{64}$/);

  const repeated = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: candles(), ticks: exactTicks()
  }) as Record<string, any>;
  assert.equal(
    byId(repeated, 'immediate').controlPathEvidence.sourceChecksum,
    immediate.controlPathEvidence.sourceChecksum,
    'the same immutable clocks and quotes must produce the same checksum'
  );
});

test('a pre-fill tick is excluded and an ambiguous closed bar fails ranking closed', () => {
  const path = candles();
  path[0] = {
    ...path[0], high: 102.2, low: 98.8, close: 100
  };
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: path, ticks: exactTicks()
  }) as Record<string, any>;
  const immediate = byId(result, 'immediate');
  assert.equal(immediate.status, 'ambiguous');
  assert.equal(immediate.outcome, 'ambiguous');
  assert.equal(immediate.rMultipleGross, null);
  assert.equal(immediate.rMultipleNet, null);
  assert.equal(immediate.controlPathEvidence.preFillTicksUsed, false);
  assert.equal(immediate.controlPathEvidence.ambiguousBarsFailedClosed, 1);
  assert.equal(immediate.controlPathEvidence.closedBarAmbiguityPolicy, 'fail_closed_non_rankable');
});

test('missing, gapped, and wrong-scope ticks fail the hybrid control closed', () => {
  const gapped = exactTicks().filter((value) => {
    const at = (value.eventTime as Date).getTime();
    return at < openedAt + 2_000 || at > openedAt + 20_000;
  });
  const gapResult = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: candles(), ticks: gapped
  }) as Record<string, any>;
  assert.equal(byId(gapResult, 'immediate').status, 'insufficient_path');
  assert.ok(byId(gapResult, 'immediate').controlPathEvidence.blockers.includes('TICK_PATH_INTERNAL_GAP'));

  const wrongScope = exactTicks().map((value) => ({ ...value, brokerSymbol: 'XAUUSD.other' }));
  const wrongResult = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: candles(), ticks: wrongScope
  }) as Record<string, any>;
  assert.equal(byId(wrongResult, 'immediate').status, 'insufficient_path');
  assert.equal(byId(wrongResult, 'wait_one_closed_bar').costR, null);
  assert.equal(byId(wrongResult, 'wait_one_closed_bar').rMultipleNet, null);
  assert.ok(byId(wrongResult, 'wait_one_closed_bar').fillSpecificCost.blockers.includes('TICK_BROKER_SYMBOL_MISMATCH'));

  const wrongCandles = candles().map((value) => ({
    ...value, brokerSymbol: 'XAUUSD.other'
  }));
  const wrongCandleResult = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: wrongCandles, ticks: exactTicks()
  }) as Record<string, any>;
  assert.equal(byId(wrongCandleResult, 'immediate').status, 'insufficient_path');
  assert.ok(byId(wrongCandleResult, 'immediate').controlPathEvidence.blockers.includes(
    'CONTIGUOUS_CLOSED_M1_PATH_INCOMPLETE'
  ));
});

test('a historical quote processed after the fill remains diagnostic and cannot price ranking', () => {
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: candles(), ticks: exactTicks(true)
  }) as Record<string, any>;
  const delayed = byId(result, 'wait_one_closed_bar');
  assert.equal(delayed.fillSpecificCost.status, 'retrospective_diagnostic_only');
  assert.equal(delayed.fillSpecificCost.evidenceMode, 'retrospective_immutable_broker_event');
  assert.equal(delayed.fillSpecificCost.materializedAtDecision, false);
  assert.equal(delayed.fillSpecificCost.pointInTimeSafe, false);
  assert.equal(delayed.fillSpecificCost.transactionCostR, .13);
  assert.equal(delayed.costR, null);
  assert.equal(delayed.rMultipleNet, null);
  assert.equal(delayed.fillSpecificCost.promotionEligible, false);
});

test('a newer late quote cannot shadow the latest timely quote at the synthetic fill', () => {
  const fillAt = baseAt + 2 * MINUTE;
  const values = exactTicks().filter((value) =>
    (value.eventTime as Date).getTime() !== fillAt - 500
  );
  values.push(
    tick(fillAt - 800, 100, 100.2),
    tick(fillAt - 200, 100, 100.1, { processingTime: new Date(fillAt + 1) })
  );
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: candles(), ticks: values
  }) as Record<string, any>;
  const delayed = byId(result, 'wait_one_closed_bar');

  assert.equal(delayed.fillSpecificCost.status, 'priced');
  assert.equal(delayed.fillSpecificCost.materializedAtDecision, true);
  assert.equal(delayed.fillSpecificCost.quoteEventAt, '2026-08-12T10:01:59.200Z');
  assert.equal(delayed.fillSpecificCost.spreadPrice, .2);
  assert.equal(delayed.fillSpecificCost.transactionCostR, .25);
  assert.equal(delayed.fillSpecificCost.newerUnmaterializedQuotesIgnored, 1);
  assert.equal(delayed.costR, .25);
  assert.equal(delayed.rMultipleNet, .35);
});

test('identical same-clock quotes deterministically prefer timely materialization', () => {
  const fillAt = baseAt + 2 * MINUTE;
  const values = exactTicks().filter((value) =>
    (value.eventTime as Date).getTime() !== fillAt - 500
  );
  values.push(
    tick(fillAt - 300, 100, 100.1, {
      processingTime: new Date(fillAt + 1), flags: 1
    }),
    tick(fillAt - 300, 100, 100.1, {
      processingTime: new Date(fillAt - 100), flags: 2
    })
  );
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: candles(), ticks: values
  }) as Record<string, any>;
  const delayed = byId(result, 'wait_one_closed_bar');

  assert.equal(delayed.fillSpecificCost.status, 'priced');
  assert.equal(delayed.fillSpecificCost.quoteProcessingAt, '2026-08-12T10:01:59.900Z');
  assert.equal(delayed.fillSpecificCost.transactionCostR, .13);
  assert.equal(delayed.fillSpecificCost.blockers.includes('DUPLICATE_EVENT_CLOCK_AMBIGUOUS'), false);
});

test('a control path materialized after its horizon stays only in the diagnostic sidecar', () => {
  const horizonAt = openedAt + 30 * MINUTE;
  const lateTicks = exactTicks().map((value) => ({
    ...value,
    processingTime: new Date(horizonAt + 1)
  }));
  const lateCandles = candles().map((value) => ({
    ...value,
    processingTime: new Date(horizonAt + 1)
  }));
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: lateCandles, ticks: lateTicks
  }) as Record<string, any>;
  const immediate = byId(result, 'immediate');

  assert.equal(immediate.status, 'insufficient_path');
  assert.equal(immediate.rMultipleNet, null);
  assert.equal(immediate.controlPathEvidence.status, 'exact_retrospective_diagnostic');
  assert.equal(immediate.controlPathEvidence.materializedByEvaluationHorizon, false);
  assert.equal(immediate.controlPathEvidence.pointInTimeSafe, false);
  assert.equal(immediate.controlPathEvidence.promotionEligible, false);
});

test('missing broker lineage never falls back to logical symbol or a false zero cost', () => {
  const noBrokerTrade = trade({ brokerSymbol: undefined, auditLineage: {} });
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: noBrokerTrade, candles: candles(), ticks: exactTicks()
  }) as Record<string, any>;
  const delayed = byId(result, 'wait_one_closed_bar');
  assert.equal(delayed.costR, null);
  assert.equal(delayed.rMultipleNet, null);
  assert.equal(delayed.fillSpecificCost.transactionCostR, null);
  assert.ok(delayed.fillSpecificCost.blockers.includes('BROKER_SYMBOL_UNAVAILABLE'));
});

test('reversed available and processing clocks invalidate tick and candle evidence', () => {
  const reversedTicks = exactTicks().map((value) => ({
    ...value,
    availableTime: new Date((value.eventTime as Date).getTime() + 10),
    processingTime: new Date((value.eventTime as Date).getTime() + 9)
  }));
  const reversedCandles = candles().map((value) => ({
    ...value,
    processingTime: new Date((value.availableTime as Date).getTime() - 1)
  }));
  const result = attachEntryReplayTickEvidence({
    replay: replay(), trade: trade(), candles: reversedCandles, ticks: reversedTicks
  }) as Record<string, any>;
  const immediate = byId(result, 'immediate');
  const delayed = byId(result, 'wait_one_closed_bar');

  assert.equal(immediate.status, 'insufficient_path');
  assert.equal(immediate.rMultipleNet, null);
  assert.equal(delayed.costR, null);
  assert.equal(delayed.rMultipleNet, null);
  assert.ok(delayed.fillSpecificCost.blockers.includes('TICK_SOURCE_CONTRACT_INVALID'));
});
