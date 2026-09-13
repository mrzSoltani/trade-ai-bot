import assert from 'node:assert/strict';
import test from 'node:test';
import {
  brokerMetadataAsOf,
  buildBrokerMetadataTimeline
} from '../src/research/research.module';

test('broker metadata uses the vintage available at each historical decision', () => {
  const timeline = buildBrokerMetadataTimeline([
    {
      metadataVersion: 'broker-v3',
      point: 0.001,
      availableTime: '2026-03-01T00:00:00.000Z'
    },
    {
      metadataVersion: 'broker-v1',
      point: 0.00001,
      availableTime: '2026-01-01T00:00:00.000Z'
    },
    {
      metadataVersion: 'broker-v2',
      point: 0.0001,
      availableTime: '2026-02-01T00:00:00.000Z'
    }
  ]);

  assert.equal(
    brokerMetadataAsOf(timeline, new Date('2026-01-15T00:00:00.000Z'))?.metadataVersion,
    'broker-v1'
  );
  assert.equal(
    brokerMetadataAsOf(timeline, new Date('2026-02-15T00:00:00.000Z'))?.metadataVersion,
    'broker-v2'
  );
  assert.equal(
    brokerMetadataAsOf(timeline, new Date('2026-03-15T00:00:00.000Z'))?.metadataVersion,
    'broker-v3'
  );
});

test('future broker metadata cannot leak into an older candle', () => {
  const timeline = buildBrokerMetadataTimeline([
    {
      metadataVersion: 'future-broker-v2',
      point: 0.001,
      availableTime: '2026-08-01T12:00:00.000Z'
    }
  ]);

  assert.equal(
    brokerMetadataAsOf(timeline, new Date('2026-08-01T11:59:59.999Z')),
    null
  );
  assert.equal(
    brokerMetadataAsOf(timeline, new Date('2026-08-01T12:00:00.000Z'))?.metadataVersion,
    'future-broker-v2'
  );
});

test('invalid availability is excluded and equal-time vintages resolve deterministically', () => {
  const timeline = buildBrokerMetadataTimeline([
    { metadataVersion: 'invalid', point: 9, availableTime: 'not-a-date' },
    { metadataVersion: 'same-time-first', point: 0.01, availableTime: '2026-08-01T12:00:00.000Z' },
    { metadataVersion: 'same-time-last', point: 0.001, availableTime: '2026-08-01T12:00:00.000Z' }
  ]);

  assert.equal(timeline.length, 2);
  assert.equal(
    brokerMetadataAsOf(timeline, new Date('2026-08-01T12:00:00.000Z'))?.metadataVersion,
    'same-time-last'
  );
  assert.equal(brokerMetadataAsOf(timeline, Number.NaN), null);
});
