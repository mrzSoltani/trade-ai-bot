import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CAUSAL_TRADE_OUTCOME_VERSION,
  causalTradeOutcomeProjection,
  deriveCausalTradeOutcome
} from '../src/reports/trade-outcome-contract';

const evidence = (reasonCode: number, overrides: Record<string, unknown> = {}) => ({
  schemaVersion: 'mt5-public-exit-reason-v1',
  source: 'mt5_immutable_exit_deal_history',
  reasonCodes: [reasonCode],
  lastReasonCode: reasonCode,
  initialStopLoss: 99,
  finalStopLoss: 99,
  ...overrides
});

const closedTrade = (overrides: Record<string, unknown> = {}) => ({
  signalId: 'signal-outcome-contract',
  direction: 'buy',
  entryPrice: 100,
  exitPrice: 102,
  stopLoss: 99,
  takeProfit: 102,
  pnl: 20,
  rMultiple: 2,
  maxFavorableR: 2,
  maxAdverseR: -.2,
  peakToExitGivebackR: 0,
  barsHeld: 4,
  result: 'win',
  reason: 'verified broker close',
  exitReasonCategory: 'full_take_profit',
  exitReasonEvidence: evidence(5),
  openedAt: new Date('2026-08-12T10:00:00.000Z'),
  closedAt: new Date('2026-08-12T10:04:00.000Z'),
  ...overrides
});

test('causal outcome keeps full TP and initial SL mutually exclusive', () => {
  const fullTakeProfit = deriveCausalTradeOutcome(closedTrade());
  const initialStopLoss = deriveCausalTradeOutcome(closedTrade({
    exitPrice: 99,
    pnl: -10,
    rMultiple: -1,
    maxFavorableR: .12,
    maxAdverseR: -1,
    peakToExitGivebackR: 1.12,
    result: 'loss',
    exitReasonCategory: 'initial_stop_loss',
    exitReasonEvidence: evidence(4)
  }));

  assert.equal(fullTakeProfit.schemaVersion, CAUSAL_TRADE_OUTCOME_VERSION);
  assert.equal(fullTakeProfit.exitReasonCategory, 'full_take_profit');
  assert.equal(fullTakeProfit.exitOutcomeClass, 'full_take_profit');
  assert.equal(fullTakeProfit.trailingCaptureClass, 'not_trailing');
  assert.equal(fullTakeProfit.netResultClass, 'profit');
  assert.equal(fullTakeProfit.plannedRewardR, 2);

  assert.equal(initialStopLoss.exitReasonCategory, 'initial_stop_loss');
  assert.equal(initialStopLoss.exitOutcomeClass, 'initial_stop_loss');
  assert.equal(initialStopLoss.trailingCaptureClass, 'not_trailing');
  assert.equal(initialStopLoss.netResultClass, 'loss');
});

test('causal outcome separates every trailing-stop capture class', () => {
  const cases = [
    { pnl: 8, rMultiple: .8, expectedOutcome: 'trailing_stop_profit_strong', expectedCapture: 'strong_profit' },
    { pnl: 2, rMultiple: .2, expectedOutcome: 'trailing_stop_profit_small', expectedCapture: 'small_profit' },
    { pnl: 0, rMultiple: 0, expectedOutcome: 'trailing_stop_breakeven', expectedCapture: 'breakeven' },
    { pnl: -2, rMultiple: -.2, expectedOutcome: 'trailing_stop_loss', expectedCapture: 'loss' }
  ] as const;

  for (const item of cases) {
    const outcome = deriveCausalTradeOutcome(closedTrade({
      exitPrice: 100 + item.rMultiple,
      pnl: item.pnl,
      rMultiple: item.rMultiple,
      maxFavorableR: 1,
      peakToExitGivebackR: 1 - item.rMultiple,
      result: item.pnl > 0 ? 'win' : item.pnl < 0 ? 'loss' : 'breakeven',
      exitReasonCategory: 'trailing_stop_loss',
      exitReasonEvidence: evidence(4, { finalStopLoss: 100 + item.rMultiple })
    }));

    assert.equal(outcome.exitOutcomeClass, item.expectedOutcome);
    assert.equal(outcome.trailingCaptureClass, item.expectedCapture);
  }
});

test('causal outcome fails closed when immutable broker evidence is absent, malformed, or contradictory', () => {
  const absent = deriveCausalTradeOutcome(closedTrade({ exitReasonEvidence: undefined }));
  const malformed = deriveCausalTradeOutcome(closedTrade({
    exitReasonEvidence: evidence(5, { source: 'request_text' })
  }));
  const contradictory = deriveCausalTradeOutcome(closedTrade({
    exitReasonCategory: 'full_take_profit',
    exitReasonEvidence: evidence(4)
  }));
  const rawTextOnly = deriveCausalTradeOutcome(closedTrade({
    reason: 'full_take_profit',
    exitReasonEvidence: null
  }));
  const missingStopGeometry = deriveCausalTradeOutcome(closedTrade({
    exitPrice: 100.2,
    pnl: 2,
    rMultiple: .2,
    exitReasonCategory: 'trailing_stop_loss',
    exitReasonEvidence: evidence(4, { initialStopLoss: undefined, finalStopLoss: undefined })
  }));
  const contradictoryStopGeometry = deriveCausalTradeOutcome(closedTrade({
    exitPrice: 99,
    pnl: -10,
    rMultiple: -1,
    exitReasonCategory: 'trailing_stop_loss',
    exitReasonEvidence: evidence(4, { finalStopLoss: 99 })
  }));

  for (const outcome of [
    absent,
    malformed,
    contradictory,
    rawTextOnly,
    missingStopGeometry
  ]) {
    assert.equal(outcome.exitReasonCategory, 'other');
  }
  assert.equal(absent.exitOutcomeClass, 'other_profit');
  assert.equal(malformed.exitOutcomeClass, 'other_profit');
  assert.equal(contradictory.exitOutcomeClass, 'other_profit');
  assert.equal(rawTextOnly.exitOutcomeClass, 'other_profit');
  assert.equal(missingStopGeometry.exitOutcomeClass, 'other_profit');
  assert.equal(contradictoryStopGeometry.exitReasonCategory, 'initial_stop_loss');
  assert.equal(contradictoryStopGeometry.exitOutcomeClass, 'initial_stop_loss');
  assert.equal(absent.provenance.brokerReasonSource, 'unavailable');
  assert.equal(contradictory.provenance.categoryEvidence, 'unavailable');
  assert.equal(rawTextOnly.provenance.requestedReason, 'full_take_profit');
  assert.equal(rawTextOnly.provenance.requestedReasonSource, 'internal_close_request');
});

test('read-time attribution repairs historical other rows only from immutable deal and stop geometry', () => {
  const trailing = deriveCausalTradeOutcome(closedTrade({
    exitReasonCategory: 'other',
    reason: 'unified_learning_canary_broker_exit_reconciled_reason_4',
    exitPrice: 100.2,
    pnl: 2,
    rMultiple: .2,
    maxFavorableR: 1,
    peakToExitGivebackR: .8,
    exitReasonEvidence: evidence(4, { finalStopLoss: 100.5 })
  }));
  const initial = deriveCausalTradeOutcome(closedTrade({
    exitReasonCategory: 'other',
    exitPrice: 98.6,
    pnl: -14,
    rMultiple: -1.4,
    result: 'loss',
    exitReasonEvidence: evidence(4)
  }));
  const strategy = deriveCausalTradeOutcome(closedTrade({
    exitReasonCategory: 'other',
    reason: 'unified_learning_canary_adaptive_profit_protection_exit',
    exitPrice: 100.3,
    pnl: 3,
    rMultiple: .3,
    exitReasonEvidence: evidence(3)
  }));

  assert.equal(trailing.exitReasonCategory, 'trailing_stop_loss');
  assert.equal(trailing.exitOutcomeClass, 'trailing_stop_profit_small');
  assert.equal(trailing.provenance.persistedExitReasonCategory, 'other');
  assert.equal(trailing.provenance.categoryDerivation, 'immutable_broker_deal_and_stop_geometry');
  assert.equal(trailing.provenance.requestedReason, 'unified_learning_canary_broker_exit_reconciled_reason_4');
  assert.equal(initial.exitReasonCategory, 'initial_stop_loss');
  assert.equal(strategy.exitReasonCategory, 'strategy_exit');
  assert.equal(strategy.exitOutcomeClass, 'strategy_profit');
});

test('read-time projection labels historical rows without mutating them', () => {
  const historical = closedTrade({
    exitPrice: 100.25,
    pnl: 2.5,
    rMultiple: .25,
    maxFavorableR: 1,
    peakToExitGivebackR: .75,
    exitReasonCategory: 'trailing_stop_loss',
    exitReasonEvidence: evidence(4, { finalStopLoss: 100.25 })
  });
  const before = structuredClone(historical);

  const projection = causalTradeOutcomeProjection(historical) as Record<string, any>;

  assert.deepEqual(historical, before);
  assert.equal('outcomeContract' in historical, false);
  assert.equal(projection.outcomeContract.derivation, 'retroactive_read_time_from_immutable_trade_record');
  assert.equal(projection.exitOutcomeClass, 'trailing_stop_profit_small');
  assert.equal(projection.trailingCaptureClass, 'small_profit');
  assert.equal(projection.realizedR, .25);
  assert.equal(projection.profitCaptureRatio, .25);
  assert.equal(projection.givebackRatio, .75);
  assert.equal(projection.holdingTimeClass, 'fast');
});
