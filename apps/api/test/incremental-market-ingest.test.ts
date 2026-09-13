import assert from 'node:assert/strict';
import test from 'node:test';

import { persistedClosedCandleMatches } from '../src/research/research.module';

const candle = {
  timestamp: new Date('2026-07-31T12:00:00.000Z'),
  eventTime: new Date('2026-07-31T12:00:00.000Z'),
  availableTime: new Date('2026-07-31T12:05:00.000Z'),
  sourceTime: new Date('2026-07-31T12:00:00.000Z'),
  ingestionTime: new Date('2026-07-31T12:05:01.000Z'),
  processingTime: new Date('2026-07-31T12:05:01.000Z'),
  brokerTime: new Date('2026-07-31T15:00:00.000Z'),
  brokerTimeOffsetSeconds: 10_800,
  brokerSymbol: 'EURUSD',
  brokerMetadataVersion: 'broker-v2',
  open: 1.10,
  high: 1.11,
  low: 1.09,
  close: 1.105,
  tickVolume: 100,
  realVolume: 0,
  spread: 12,
  qualityFlags: ['closed']
};

test('incremental candle comparison ignores only polling clocks', () => {
  const persisted = {
    ...candle,
    ingestionTime: new Date('2026-07-31T13:00:00.000Z'),
    processingTime: new Date('2026-07-31T13:00:00.000Z')
  };
  assert.equal(persistedClosedCandleMatches(persisted, candle), true);
});

test('incremental candle comparison detects a real broker revision', () => {
  assert.equal(persistedClosedCandleMatches({ ...candle, close: 1.106 }, candle), false);
  assert.equal(persistedClosedCandleMatches({ ...candle, spread: 13 }, candle), false);
  assert.equal(persistedClosedCandleMatches({ ...candle, availableTime: new Date('2026-07-31T12:06:00.000Z') }, candle), false);
});

