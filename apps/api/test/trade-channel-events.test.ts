import test from 'node:test';
import assert from 'node:assert/strict';
import {
  brokerPositionClosedAt,
  brokerPositionOpenedAt,
  chooseTradeChartTimeframe,
  isManagedTradeChannelStrategy,
  isClosedAtProvenance,
  normalizeTradeChannelExitReason,
  normalizeTradeChannelDelivery,
  parseTradeChannelSources,
  realizedPnlHistoryAvailable,
  safeTradeChannelEventId,
  tradeChannelSignalDisclosure,
  tradeChannelGeometry,
  tradeChartWindow
} from '../src/execution/trade-channel-events';

const exitOutcome = (reasonCodes: number[], lastReasonCode = reasonCodes.at(-1)) => ({
  realized_pnl_history_available: true,
  exit_deal_count: Math.max(1, reasonCodes.length),
  exit_reason_codes: reasonCodes,
  last_exit_reason_code: lastReasonCode
});

test('trade channel source parsing is bounded to broker-backed demo/live rows', () => {
  assert.deepEqual(parseTradeChannelSources(undefined), ['demo']);
  assert.deepEqual(parseTradeChannelSources('live,demo,live,paper'), ['live', 'demo']);
  assert.deepEqual(parseTradeChannelSources('paper'), ['demo']);
});

test('chart timeframe expands only when the real trade duration needs it', () => {
  const opened = new Date('2026-08-10T10:00:00.000Z');
  assert.equal(chooseTradeChartTimeframe(opened, new Date('2026-08-10T12:00:00.000Z')), 'M1');
  assert.equal(chooseTradeChartTimeframe(opened, new Date('2026-08-10T18:00:00.000Z')), 'M5');
  assert.equal(chooseTradeChartTimeframe(opened, new Date('2026-08-12T10:00:00.000Z')), 'M15');
  assert.equal(chooseTradeChartTimeframe(opened, new Date('2026-08-20T10:00:00.000Z')), 'H1');
});

test('chart window includes causal pre-entry context and the full recorded path', () => {
  const opened = new Date('2026-08-10T10:00:00.000Z');
  const closed = new Date('2026-08-10T11:00:00.000Z');
  const window = tradeChartWindow(opened, closed, 'M5', 12);
  assert.equal(window.start.toISOString(), '2026-08-10T09:00:00.000Z');
  assert.equal(window.end.toISOString(), '2026-08-10T11:05:00.000Z');
});

test('delivery identifiers reject path tricks and unbounded input', () => {
  assert.equal(safeTradeChannelEventId('mt5_pos_123:demo'), 'mt5_pos_123:demo');
  assert.equal(safeTradeChannelEventId('../position'), null);
  assert.equal(safeTradeChannelEventId(''), null);
});

test('publication geometry accepts only positive direction-correct BUY/SELL plans', () => {
  assert.deepEqual(tradeChannelGeometry('buy', 1.1, 1.09, 1.12), {
    direction: 'buy', entryPrice: 1.1, initialStopLoss: 1.09, takeProfit: 1.12
  });
  assert.deepEqual(tradeChannelGeometry('sell', 1.1, 1.12, 1.08), {
    direction: 'sell', entryPrice: 1.1, initialStopLoss: 1.12, takeProfit: 1.08
  });
  assert.equal(tradeChannelGeometry('buy', 1.1, 1.11, 1.12), null);
  assert.equal(tradeChannelGeometry('sell', 1.1, 1.09, 1.08), null);
  assert.equal(tradeChannelGeometry('wait', 1.1, 1.09, 1.12), null);
  assert.equal(tradeChannelGeometry('buy', 1.1, 1.1, 1.12), null);
  assert.equal(tradeChannelGeometry('buy', Number.NaN, 1.09, 1.12), null);
});

test('managed trade publication accepts only application broker strategies', () => {
  for (const strategy of [
    'standard',
    'fast_scalp',
    'rl_demo',
    'unified_candidate',
    'unified_learning_canary'
  ]) {
    assert.equal(isManagedTradeChannelStrategy(strategy), true);
  }
  assert.equal(isManagedTradeChannelStrategy('paper'), false);
  assert.equal(isManagedTradeChannelStrategy(undefined), false);
});

test('signal disclosure never calls the same-cycle audit signal a pre-entry plan', () => {
  assert.deepEqual(tradeChannelSignalDisclosure({
    durable: false,
    planId: 'same-cycle-signal',
    planCreatedAt: '2026-08-10T10:00:00.000Z',
    decisionAt: '2026-08-10T10:00:01.000Z',
    activationConditions: ['edge confirmed']
  }), {
    signalTiming: 'real_time_condition_confirmed',
    planType: 'runtime_same_cycle_decision',
    durablePlanCreatedAt: null
  });
});

test('preplanned disclosure requires a durable conditional plan created before its decision', () => {
  assert.deepEqual(tradeChannelSignalDisclosure({
    durable: true,
    planId: 'plan-1',
    planCreatedAt: '2026-08-10T09:50:00.000Z',
    decisionAt: '2026-08-10T10:00:00.000Z',
    activationConditions: ['closed M1 edge exceeds threshold']
  }), {
    signalTiming: 'durable_pre_entry_plan',
    planType: 'durable_conditional_pre_entry_plan',
    durablePlanCreatedAt: '2026-08-10T09:50:00.000Z'
  });
  assert.equal(
    tradeChannelSignalDisclosure({
      durable: true,
      planId: 'plan-2',
      planCreatedAt: '2026-08-10T10:01:00.000Z',
      decisionAt: '2026-08-10T10:00:00.000Z',
      activationConditions: ['late plan']
    }).signalTiming,
    'real_time_condition_confirmed'
  );
});

test('broker position snapshot milliseconds are preferred with seconds fallback', () => {
  assert.equal(brokerPositionOpenedAt({
    mt5Response: { position_snapshot: { time_msc: 1_723_286_400_123, time: 1 } }
  })?.toISOString(), '2024-08-10T10:40:00.123Z');
  assert.equal(brokerPositionOpenedAt({
    mt5Response: { position_snapshot: { time_msc: 0, time: 1_723_286_400 } }
  })?.toISOString(), '2024-08-10T10:40:00.000Z');
  assert.equal(brokerPositionOpenedAt({ mt5Response: {} }), null);
  assert.equal(brokerPositionOpenedAt({ mt5Response: { position_snapshot: { time_msc: '1723286400123' } } }), null);
});

test('broker exit clock is strict, consistent, and distinguishes missing evidence', () => {
  const milliseconds = brokerPositionClosedAt({
    exit_time_msc: 1_723_286_400_123,
    exit_time: 1_723_286_400
  });
  assert.equal(milliseconds.status, 'available');
  assert.equal(milliseconds.closedAt?.toISOString(), '2024-08-10T10:40:00.123Z');
  assert.equal(milliseconds.provenance, 'mt5_exit_deal_time_msc');

  const seconds = brokerPositionClosedAt({ exit_time: 1_723_286_400 });
  assert.equal(seconds.status, 'available');
  assert.equal(seconds.closedAt?.toISOString(), '2024-08-10T10:40:00.000Z');
  assert.equal(seconds.provenance, 'mt5_exit_deal_time');

  assert.deepEqual(brokerPositionClosedAt({}), {
    status: 'missing', closedAt: null, provenance: null
  });
  assert.equal(brokerPositionClosedAt({ exit_time_msc: '1723286400123' }).status, 'invalid');
  assert.equal(brokerPositionClosedAt({ exit_time_msc: 1_723_286_400_123.5 }).status, 'invalid');
  assert.equal(brokerPositionClosedAt({
    exit_time_msc: 1_723_286_400_123,
    exit_time: 1_723_286_500
  }).status, 'invalid');
  assert.equal(isClosedAtProvenance('api_receipt_after_verified_history_clock_missing'), true);
  assert.equal(isClosedAtProvenance('local_clock'), false);
});

test('close history fails closed and explicit false overrides reconciliation evidence', () => {
  assert.equal(realizedPnlHistoryAvailable({ realized_pnl_history_available: true }), true);
  assert.equal(realizedPnlHistoryAvailable({ realized_pnl_history_available: false, reconciled: true, exit_deal_count: 1 }), false);
  assert.equal(realizedPnlHistoryAvailable({ reconciled: true, exit_deal_count: 2 }), true);
  assert.equal(realizedPnlHistoryAvailable({ reconciled: true, exit_deal_count: 0 }), false);
  assert.equal(realizedPnlHistoryAvailable({ realized_pnl: 12.5 }), false);
});

test('public exit reasons map only immutable MT5 deal evidence', () => {
  const base = {
    requestedReason: null,
    direction: 'buy',
    entryPrice: 100,
    exitPrice: 102,
    initialStopLoss: 99,
    finalStopLoss: 99,
    realizedPnl: 2
  };
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    mt5Outcome: exitOutcome([5])
  }), 'full_take_profit');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    exitPrice: 99,
    realizedPnl: -1,
    mt5Outcome: exitOutcome([4])
  }), 'initial_stop_loss');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    exitPrice: 100.5,
    finalStopLoss: 100.5,
    realizedPnl: .5,
    mt5Outcome: exitOutcome([4])
  }), 'trailing_stop_loss');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    exitPrice: 98.6,
    realizedPnl: -1.4,
    mt5Outcome: exitOutcome([4])
  }), 'initial_stop_loss');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    exitPrice: 100.2,
    finalStopLoss: 100.5,
    realizedPnl: .2,
    mt5Outcome: exitOutcome([4])
  }), 'trailing_stop_loss');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    mt5Outcome: exitOutcome([0])
  }), 'manual_exit');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    requestedReason: 'unified_candidate_max_hold_exit',
    mt5Outcome: exitOutcome([3])
  }), 'strategy_exit');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    exitPrice: 100,
    realizedPnl: 0,
    mt5Outcome: exitOutcome([3])
  }), 'breakeven');
});

test('public exit reason normalization fails closed on mixed, missing or contradictory evidence', () => {
  const base = {
    requestedReason: 'made_up_strategy_exit',
    direction: 'buy',
    entryPrice: 100,
    exitPrice: 98,
    initialStopLoss: 99,
    finalStopLoss: 98,
    realizedPnl: -2
  };
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    mt5Outcome: exitOutcome([4, 5], 5)
  }), 'other');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    mt5Outcome: exitOutcome([4])
  }), 'other');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    finalStopLoss: 99,
    exitPrice: 100.5,
    mt5Outcome: exitOutcome([4])
  }), 'other');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    mt5Outcome: {
      realized_pnl_history_available: true,
      exit_deal_count: 1,
      last_exit_reason_code: 5
    }
  }), 'other');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    mt5Outcome: exitOutcome([3])
  }), 'other');
  assert.equal(normalizeTradeChannelExitReason({
    ...base,
    direction: 'buy',
    entryPrice: 100,
    initialStopLoss: 99,
    finalStopLoss: 98.5,
    exitPrice: 98.5,
    mt5Outcome: exitOutcome([4])
  }), 'other');
});

test('delivery normalization rejects fractional Telegram ids and preserves topic ids', () => {
  assert.deepEqual(normalizeTradeChannelDelivery('-100123', 42, 7), {
    channelId: '-100123', messageId: 42, threadId: 7
  });
  assert.deepEqual(normalizeTradeChannelDelivery('@signals', 42), {
    channelId: '@signals', messageId: 42, threadId: null
  });
  assert.equal(normalizeTradeChannelDelivery('-100123', 42.5), null);
  assert.equal(normalizeTradeChannelDelivery('-100123', 42, 7.5), null);
});
