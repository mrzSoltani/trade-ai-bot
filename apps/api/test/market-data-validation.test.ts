import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { marketCandleValidationReasons } from '../src/research/market-data.dto';

const valid = {
  timestamp: '2026-07-22T11:59:00.000Z',
  open: 1.1,
  high: 1.101,
  low: 1.099,
  close: 1.1005,
  tickVolume: 100,
  spread: 8
};

test('market candle validation accepts a closed geometrically valid candle', () => {
  assert.deepEqual(
    marketCandleValidationReasons(valid, 'M1', new Date('2026-07-22T12:00:00.000Z')),
    []
  );
});

test('market candle validation rejects malformed OHLC, negative fields and an open bar', () => {
  const reasons = marketCandleValidationReasons({
    ...valid,
    timestamp: '2026-07-22T12:00:00.000Z',
    high: 1.09,
    low: 1.11,
    tickVolume: -1,
    realVolume: -2,
    spread: -3
  }, 'M1', new Date('2026-07-22T12:00:30.000Z'));

  assert.ok(reasons.includes('LOW_ABOVE_BODY'));
  assert.ok(reasons.includes('HIGH_BELOW_BODY'));
  assert.ok(reasons.includes('HIGH_BELOW_LOW'));
  assert.ok(reasons.includes('INVALID_TICK_VOLUME'));
  assert.ok(reasons.includes('INVALID_REAL_VOLUME'));
  assert.ok(reasons.includes('INVALID_SPREAD'));
  assert.ok(reasons.includes('CANDLE_NOT_CLOSED'));
});
