import assert from 'node:assert/strict';
import test from 'node:test';
import { contiguousReactionWindow } from '../src/research/research.module';

const minuteCandles = (count: number): Array<Record<string, unknown>> => Array.from({ length: count }, (_, index) => ({
  timestamp: new Date(Date.parse('2026-07-22T11:59:00Z') + index * 60_000),
  open: 1, high: 1.001, low: .999, close: 1 + index * .00001, spread: 10
}));

test('economic reaction horizons require exact contiguous M1 candles', () => {
  const releaseAt = new Date('2026-07-22T12:00:01Z');
  const complete = contiguousReactionWindow(minuteCandles(61), releaseAt);
  assert.ok(complete);
  assert.equal(new Date(complete.one.timestamp).toISOString(), '2026-07-22T12:00:00.000Z');
  assert.equal(new Date(complete.five.timestamp).toISOString(), '2026-07-22T12:04:00.000Z');
  assert.equal(new Date(complete.sixty.timestamp).toISOString(), '2026-07-22T12:59:00.000Z');

  const missingMinute = minuteCandles(61).filter((_, index) => index !== 6);
  assert.equal(contiguousReactionWindow(missingMinute, releaseAt), null);
});
