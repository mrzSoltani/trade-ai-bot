import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateLossReentryGuard } from '../src/loss-reentry-guard';

const now = Date.parse('2026-08-05T13:40:00.000Z');
const loss = (closedAt: string, direction = 'buy', symbol = 'USDJPY') => ({
  symbol,
  direction,
  result: 'loss',
  rMultiple: -1,
  closedAt
});

test('one same-direction loss creates only a short symbol-direction pause', () => {
  const guard = evaluateLossReentryGuard({
    trades: [loss('2026-08-05T13:39:00.000Z')],
    symbol: 'USDJPY',
    direction: 'buy',
    nowMs: now
  });
  assert.equal(guard.status, 'blocked');
  assert.equal(guard.cooldownMinutes, 3);
  assert.deepEqual(guard.reasons, ['SAME_DIRECTION_LOSS_REENTRY_COOLDOWN']);
});

test('two correlated same-direction losses create the longer cluster pause', () => {
  const guard = evaluateLossReentryGuard({
    trades: [
      loss('2026-08-05T13:39:00.000Z'),
      loss('2026-08-05T13:34:00.000Z')
    ],
    symbol: 'USDJPY',
    direction: 'buy',
    nowMs: now
  });
  assert.equal(guard.status, 'blocked');
  assert.equal(guard.cooldownMinutes, 15);
  assert.equal(guard.consecutiveSameDirectionLosses, 2);
  assert.deepEqual(guard.reasons, ['CORRELATED_SAME_DIRECTION_LOSS_CLUSTER_COOLDOWN']);
});

test('opposite direction, another symbol, a later win or an expired pause stays clear', () => {
  const trades = [
    { ...loss('2026-08-05T13:39:00.000Z'), result: 'win', rMultiple: .5 },
    loss('2026-08-05T13:38:00.000Z'),
    loss('2026-08-05T13:37:00.000Z', 'sell'),
    loss('2026-08-05T13:36:00.000Z', 'buy', 'EURUSD')
  ];
  assert.equal(evaluateLossReentryGuard({ trades, symbol: 'USDJPY', direction: 'buy', nowMs: now }).status, 'clear');
  assert.equal(evaluateLossReentryGuard({ trades: [loss('2026-08-05T13:30:00.000Z')], symbol: 'USDJPY', direction: 'buy', nowMs: now }).status, 'clear');
  assert.equal(evaluateLossReentryGuard({ trades: null, symbol: 'USDJPY', direction: 'buy', nowMs: now }).status, 'history_unavailable');
});
